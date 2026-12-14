"""End-to-end reproducible pipeline: data -> ledger -> EDA -> model selection -> hold-out -> simulation -> acceptance evidence -> deploy model.
Run:  python scripts/run_pipeline.py            (idempotent; regenerates every artefact in reports/, evidence/, models/)"""
from __future__ import annotations
import json, time, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import *
from .datagen import generate
from .ledger import build_ledger
from .eda import run_eda
from .models import (Forecaster, run_model_selection, split_dates, evaluate_rows, subset_errors, attach_truth, log_experiment, MODEL_NAMES)
from .simulate import forecast_rows, replay, summarize, bootstrap_saving, rolling_backtest, POLICIES
from .evidence import at01_best_seller_sells_out_early, at02_event_cancelled, at03_penalty_change, surprise_day_report
from .recommend import Planner
from . import policy as P

def _cov(rows, fc, lo=.1, hi=.9, col="eval_demand"):
    ok = []
    for _, r in rows.iterrows():
        s = r.pred * fc.ratio_for(r.item_id); a, b = np.quantile(s, [lo, hi]); ok.append(a <= r[col] <= b)
    return np.array(ok)

def run_all(regenerate=False, verbose=True):
    t0 = time.time(); say = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    for d in (REPORTS, FIGS, EVID, MODELS, PROC, EXPS): d.mkdir(parents=True, exist_ok=True)
    (EXPS / "experiment_log.jsonl").unlink(missing_ok=True); cfg = load_config(); R = {}
    for old in MODELS.glob("*"): old.unlink()          # stale model versions would confuse reviewers
    if regenerate or not (RAW / "canteen_log.csv").exists(): say("[T2] generating transparent synthetic data"); generate(cfg)
    say("[T2/FR-01] ledger reconciliation + cleaning"); ledger, clog = build_ledger(cfg=cfg)
    R["ledger"] = dict(rows=len(ledger), status=ledger.ledger_status.value_counts().to_dict(), censored=int(((ledger.stockout_flag == 1) & (ledger.excluded == "")).sum()),
                       excluded=int((ledger.excluded != "").sum()), cleaning=clog.to_dict("records"))
    say("[T3] EDA + leakage test"); R["eda"] = run_eda(ledger, cfg)
    sd = split_dates(cfg); R["split"] = {k: str(v.date()) for k, v in sd.items()}
    say("[T4] model selection on validation weeks"); sel, best = run_model_selection(ledger, cfg); R["best_model"] = best; sel.to_csv(REPORTS / "model_selection_validation.csv", index=False)
    say(f"     selected: {best}")
    # ---------------- hold-out (touched once, after selection)
    hold = {}; rows_h = {}
    for name in MODEL_NAMES:
        for ca in ([True, False] if name == best else [True]):
            fc = Forecaster(cfg, name, ca, cfg["seed"]).fit(ledger, sd["val_end"]); rows = forecast_rows(fc, ledger, sd["hold_start"], sd["hold_end"])
            m = evaluate_rows(rows, "pred", "true_demand"); m.update(model=name, censor_aware=ca, coverage_p10_p90=float(_cov(rows, fc).mean())); hold[(name, ca)] = m; rows_h[(name, ca)] = (fc, rows)
            log_experiment("holdout", dict(model=name, censor_aware=ca, train_end=str(sd["val_end"].date()), holdout=f"{sd['hold_start'].date()}..{sd['hold_end'].date()}", seed=cfg["seed"]), m)
    H = pd.DataFrame(hold.values()); H.to_csv(REPORTS / "holdout_metrics.csv", index=False); R["holdout"] = H.to_dict("records")
    fc_dev, rows_dev = rows_h[(best, True)]; fc_dev.save("dev")
    sub = subset_errors(rows_dev, "pred", "true_demand"); sub.to_csv(REPORTS / "holdout_errors_by_subset.csv", index=False)
    surprise = pd.Timestamp(json.loads((RAW.parent / "source_manifest.json").read_text())["known_surprise_day_synthetic"])
    ex = rows_dev[rows_dev.service_date != surprise]; R["holdout_excl_surprise"] = evaluate_rows(ex, "pred", "true_demand")
    errs = rows_dev.assign(err=rows_dev.pred - rows_dev.eval_demand, abs_err=lambda d: (d.pred - d.eval_demand).abs()).sort_values("abs_err", ascending=False).head(3)
    errs[["service_date", "item_id", "day_type", "event_flag", "rain_flag", "units_prepared", "units_sold", "stockout_flag", "pred", "eval_demand", "err"]].to_csv(REPORTS / "three_error_examples.csv", index=False)
    # ---------------- simulation
    say("[FR-04] policy replay on hold-out + rolling-origin backtest")
    Lh = replay(rows_dev, fc_dev, cfg); Sh = summarize(Lh); Sh.to_csv(REPORTS / "policy_costs_holdout.csv", index=False)
    R["policy_holdout"] = Sh.to_dict("records"); R["saving_holdout"] = bootstrap_saving(Lh); R["saving_holdout_vs_B"] = bootstrap_saving(Lh, pol="C_cost_optimal", base="B_forecast_mean")
    Lb, Rb = rolling_backtest(ledger, cfg, best, censor_aware=True); Ln, Rn = rolling_backtest(ledger, cfg, best, censor_aware=False)
    Sb = summarize(Lb); Sb.to_csv(REPORTS / "policy_costs_rolling.csv", index=False); Sn = summarize(Ln[Ln.policy == "C_cost_optimal"]).assign(policy="C_ignoring_censoring")
    R["policy_rolling"] = pd.concat([Sb, Sn]).to_dict("records"); R["saving_rolling"] = bootstrap_saving(Lb); R["saving_rolling_vs_B"] = bootstrap_saving(Lb, pol="C_cost_optimal", base="B_forecast_mean")
    R["saving_rolling_naive_model"] = bootstrap_saving(Ln); R["rolling_forecast"] = evaluate_rows(Rb, "pred", "true_demand"); R["rolling_forecast_naive"] = evaluate_rows(Rn, "pred", "true_demand")
    R["rolling_n_days"] = int(Lb.service_date.nunique()); subset_errors(Rb, "pred", "true_demand").to_csv(REPORTS / "rolling_errors_by_subset.csv", index=False)
    R["reference_informed_manager_cost"] = float(Sb[Sb.policy == "R_informed_manager_REFERENCE"].total_cost.iloc[0])
    for nm, L_ in (("rolling_censor_aware", Lb), ("rolling_ignoring_censoring", Ln)):
        log_experiment("policy_replay", dict(variant=nm, model=best, first_week=5, seed=cfg["seed"]), {r.policy: float(r.total_cost) for r in summarize(L_).itertuples()})
    # operational calibration = the dev model's rolling-origin out-of-fold ratios, scored on the untouched hold-out
    R["coverage_holdout"] = float(_cov(rows_dev, fc_dev).mean()); R["n_oof_calibration"] = int(fc_dev.n_oof)
    # ---------------- acceptance evidence
    say("[T5] acceptance tests AT-01..03 + surprise day"); R["AT01"] = at01_best_seller_sells_out_early(ledger, cfg, best); R["AT02"] = at02_event_cancelled(ledger, cfg, best); R["AT03"] = at03_penalty_change(ledger, cfg, best)
    R["surprise"] = surprise_day_report(Rb, cfg)
    # ---------------- deploy model + live demo output
    say("[T6] fit deploy model on ALL data and write a sample next-service plan")
    last = ledger.service_date.max(); fc_dep = Forecaster(cfg, best, True, cfg["seed"]).fit(ledger, last); fc_dep.save("deploy")
    pl = Planner("deploy", cfg=cfg, ledger=ledger); nxt = pl.next_service_date(); plan = pl.recommend(nxt, log_overrides=False); plan.to_csv(REPORTS / "next_service_plan.csv", index=False)
    R["next_service"] = dict(date=str(nxt.date()), calendar_source=plan.attrs["calendar_source"], event_flag=plan.attrs["event_flag"], model_version=plan.attrs["model_version"], total_qty=int(plan.rec_qty.sum()))
    R["spot_counts"] = validate_spot_counts(ledger, pl, cfg)
    # ---------------- figures + tables
    say("[T5] figures and tables"); make_figures(cfg, ledger, best, fc_dev, rows_dev, rows_h, Rb, Lh, Lb, Ln, sel); write_cost_sheet(cfg); write_results_table(R, cfg)
    R["runtime_s"] = round(time.time() - t0, 1); (REPORTS / "results.json").write_text(json.dumps(R, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    say(f"done in {R['runtime_s']}s -> reports/results.json"); return R

def validate_spot_counts(ledger, planner, cfg):
    """2 real days of observed counts: sanity-check them and compare against what the model WOULD have forecast (external validity)."""
    p = RAW / "spot_counts.csv"; df = pd.read_csv(p) if p.exists() else pd.DataFrame()
    if df.empty: return dict(status="NOT_PROVIDED", note="data/raw/spot_counts.csv is an empty template - record 2 real days (SRS s05) and re-run the pipeline.")
    need = ["service_date", "meal_slot", "item_id", "units_prepared_observed", "units_sold_observed", "leftover_observed", "observer"]
    if any(c not in df for c in need) or df.observer.isna().any() or (df.observer.astype(str).str.strip() == "").any():
        return dict(status="INVALID", note=f"spot_counts.csv needs columns {need} and a named observer on every row (CP-2: no fabricated observed sales).")
    out = []
    for d, g in df.groupby("service_date"):
        try: rec = planner.recommend(d, log_overrides=False)
        except Exception as e: out.append(dict(date=d, note=str(e))); continue
        m = g.merge(rec[["item_id", "forecast", "p10", "p90"]], on="item_id")
        out.append(dict(date=d, items=len(m), within_p10_p90=float(((m.units_sold_observed >= m.p10) & (m.units_sold_observed <= m.p90)).mean()),
                        mean_abs_err=float((m.units_sold_observed - m.forecast).abs().mean()), ledger_ok=bool((g.units_prepared_observed - g.units_sold_observed - g.leftover_observed == 0).all())))
    return dict(status="PROVIDED", days=out)

# ------------------------------------------------------------------ figures
def make_figures(cfg, ledger, best, fc, rows, rows_h, Rb, Lh, Lb, Ln, sel):
    items = [i["item_id"] for i in cfg["items"]]
    # Fig 4: forecasts vs actual, two items, with baselines + P10-P90
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    for a, it in zip(axs, ["samosa", "chicken_biryani"]):
        r = rows[rows.item_id == it].sort_values("service_date"); ratio = fc.ratio_for(it)
        lo, hi = zip(*[np.quantile(p * ratio, [.1, .9]) for p in r.pred]); a.fill_between(r.service_date, lo, hi, color="#2ca02c", alpha=.18, label="P10-P90 (model)")
        a.plot(r.service_date, r.pred, "o-", color="#2ca02c", ms=3, label=f"model ({best})"); a.plot(r.service_date, r.same_dow_mean3, "--", color="#1f77b4", lw=1, label="baseline: rolling same-weekday mean")
        a.plot(r.service_date, r.lag_same_dow, ":", color="#9467bd", lw=1, label="baseline: last week same weekday")
        a.plot(r.service_date, r.eval_demand, "k-", lw=1.6, label="true demand (synthetic)"); c = r[r.stockout_flag == 1]; a.scatter(c.service_date, c.units_sold, color="#d62728", s=16, zorder=4, label="observed sales (stocked out)")
        a.set_title(it, fontsize=9)
    axs[0].legend(fontsize=7, ncol=3); fig.suptitle("Fig 4. Hold-out forecasts vs baselines"); fig.autofmt_xdate(); plt.tight_layout(); plt.savefig(FIGS / "fig4_holdout_forecasts_vs_baselines.png"); plt.close()
    # Fig 5: WAPE by subset on rolling rows
    sub = subset_errors(Rb, "pred", "true_demand"); sub = sub[sub.subset.isin(["event", "rain", "day_type", "censored", "item_id"])]
    sub["lab"] = sub.subset.str.replace("item_id", "item") + ": " + sub.level.astype(str); sub = sub.sort_values("WAPE")
    fig, ax = plt.subplots(figsize=(8, 6)); ax.barh(sub.lab, 100 * sub.WAPE, color=["#d62728" if w > .26 else "#1f77b4" for w in sub.WAPE]); ax.set_xlabel("WAPE vs true demand (%)"); ax.set_title("Fig 5. Rolling-backtest error by data subset (red > 26%)")
    for i, (w, n) in enumerate(zip(sub.WAPE, sub.n)): ax.text(100 * w + .3, i, f"n={n}", va="center", fontsize=7)
    plt.tight_layout(); plt.savefig(FIGS / "fig5_error_by_subset.png"); plt.close()
    # Fig 6: policy costs
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for a, L, ttl in ((axs[0], Lh, "6a. Hold-out (12 days)"), (axs[1], Lb, "6b. Rolling backtest (35 days)")):
        S = summarize(L); 
        if L is Lb: S = pd.concat([S, summarize(Ln[Ln.policy == "C_cost_optimal"]).assign(policy="C_ignoring_censoring")], ignore_index=True)
        S["name"] = S.policy.str.replace("_", " ").str.replace("REFERENCE", "(ref, synthetic only)"); a.bar(S.name, S.waste_cost, label="waste cost", color="#ff7f0e"); a.bar(S.name, S.lost_cost, bottom=S.waste_cost, label="lost-sales cost", color="#d62728")
        a.set_ylabel(f"total cost ({cfg['currency']})"); a.set_title("Fig " + ttl); a.tick_params(axis="x", rotation=28, labelsize=7)
        for i, t in enumerate(S.total_cost): a.text(i, t, f"{t:,.0f}", ha="center", va="bottom", fontsize=7)
    axs[0].legend(); plt.tight_layout(); plt.savefig(FIGS / "fig6_policy_costs.png"); plt.close()
    # Fig 7: interval calibration (rolling rows scored with the operational dev model's ratios)
    qs = np.arange(.1, .91, .1); emp = [np.mean([r.eval_demand <= r.pred * np.quantile(fc.ratio_for(r.item_id), q) for _, r in rows.iterrows()]) for q in qs]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].plot(qs, emp, "o-"); ax[0].set_xlabel("nominal quantile"); ax[0].set_ylabel("share of hold-out demand below it"); ax[0].set_title("Fig 7a. Quantile calibration (hold-out)")
    cv = rows.assign(ok=_cov(rows, fc)).groupby("item_id").ok.mean().reindex(items); ax[1].bar(cv.index, 100 * cv.values, color="#1f77b4"); ax[1].axhline(80, color="k", ls="--", lw=.8); ax[1].set_ylabel("P10-P90 coverage (%)"); ax[1].tick_params(axis="x", rotation=30); ax[1].set_title("Fig 7b. Interval coverage by item (target 80%)")
    plt.tight_layout(); plt.savefig(FIGS / "fig7_uncertainty_calibration.png"); plt.close()

def write_cost_sheet(cfg):
    it = pd.DataFrame(cfg["items"]); it["Cu_per_missed_unit"] = it.price - it.unit_cost + it.shortage_penalty; it["Co_per_left_unit"] = it.unit_cost * (1 - it.salvage_frac); it["critical_ratio"] = (it.Cu_per_missed_unit / (it.Cu_per_missed_unit + it.Co_per_left_unit)).round(3)
    cols = ["item_id", "meal_slot", "price", "unit_cost", "salvage_frac", "shortage_penalty", "shelf_life_hours", "max_capacity", "Cu_per_missed_unit", "Co_per_left_unit", "critical_ratio"]
    md = [f"# Cost assumption sheet (NFR-02) - team {cfg['team_id']}, variant {cfg['variant']}\n", f"All money in **{cfg['currency']}**. Edit `config/team_config.json` to change (the mentor's cost matrix lives here).\n", it[cols].to_markdown(index=False) + "\n",
          "## Definitions\n* **Cu** (cost of one unit short) = price - unit_cost (lost margin) + shortage_penalty x penalty_multiplier (goodwill/queue loss).\n* **Co** (cost of one unit left over) = unit_cost x (1 - salvage_frac). salvage_frac = share of ingredient cost recovered (discount/donation/reusable base). 0 = fully perishable.\n* **Critical ratio** = Cu/(Cu+Co): the service level the cost-optimal plan targets.\n",
          "## Assumptions every savings figure inherits\n* Each service window is a fresh batch; **no leftover carry-over beyond shelf life** is ever assumed (NFR-01). Shelf life (hours) is a canteen-supplied input; the system makes **no food-safety judgement** (SRS s04).\n* Lost sales are not recovered later and customers do not substitute to other items (conservative for lost-sales cost).\n* Prep quantity is chosen once per service before demand is known; there is no mid-service re-cook.\n* Unit prices/costs are constant over the horizon; no waste-disposal fee is modelled.\n* Savings are **expected** values over the stated horizon (hold-out: 12 service days; rolling backtest: 35 service days). On synthetic data they measure the method against a *simulated* manager, not a real canteen.\n"]
    (REPORTS / "cost_assumption_sheet.md").write_text("\n".join(md))

def write_results_table(R, cfg):
    H = pd.DataFrame(R["holdout"]); H["model"] = H.model + np.where(H.censor_aware, "", " (ignores censoring)")
    t = H[["model", "MAE_truth", "WAPE_truth", "bias_truth", "CMAE", "coverage_p10_p90"]].round(3)
    S = pd.DataFrame(R["policy_rolling"]); S = S[["policy", "prepared_units", "waste_units", "lost_units", "waste_cost", "lost_cost", "total_cost", "stockout_rate", "fill_rate"]].round(3)
    Sh = pd.DataFrame(R["policy_holdout"])[["policy", "prepared_units", "waste_units", "lost_units", "waste_cost", "lost_cost", "total_cost", "stockout_rate", "fill_rate"]].round(3)
    sv = lambda d: f"{d['mean_saving_per_day']:.0f}/day (95% CI {d['ci_low']:.0f} to {d['ci_high']:.0f}); {100 * d['pct_saving']:.1f}% of baseline cost over {d['n_days']} days"
    md = ["# Results table\n", f"Model selected on validation weeks: **{R['best_model']}**.  Splits: {R['split']}\n", "## Forecast accuracy on the 2 untouched hold-out weeks\n", t.to_markdown(index=False) + "\n",
          "## Policy simulation - hold-out (12 service days)\n", Sh.to_markdown(index=False) + "\n", f"Saving of C vs manager: {sv(R['saving_holdout'])}\n", "## Policy simulation - rolling-origin backtest (35 service days)\n", S.to_markdown(index=False) + "\n",
          f"Saving of C vs manager: {sv(R['saving_rolling'])}\n\nSaving of C vs B (forecast-mean): {sv(R['saving_rolling_vs_B'])}\n\nSame method *ignoring censoring* vs manager: {sv(R['saving_rolling_naive_model'])}\n",
          f"Costs in {cfg['currency']}; horizon, assumptions and cost matrix: `reports/cost_assumption_sheet.md`. `R_informed_manager_REFERENCE` is a synthetic-only near-oracle benchmark, not one of the three SRS policies.\n"]
    (REPORTS / "results_table.md").write_text("\n".join(md))
