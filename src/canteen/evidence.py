"""Acceptance tests AT-01..AT-03 + surprise-day documentation (SRS s08, s10). Every function returns a dict with PASS/FAIL plus a table,
and writes evidence/*.md so screenshots/logs can be attached.  Reproduce with:  python scripts/run_pipeline.py   or   pytest tests/ -v"""
from __future__ import annotations
import json, copy
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import EVID, FIGS, DOW, RAW, TRUTH, REPORTS, PROC
from .models import Forecaster, split_dates
from .recommend import Planner
from .simulate import penalty_sweep, forecast_rows, perishability_sweep
from . import policy as P

def _md(df): return df.to_markdown(index=False, floatfmt=".1f")

# ------------------------------------------------------------------ AT-01
def at01_best_seller_sells_out_early(ledger, cfg, model_name, write=True):
    """AT-01 'A best-selling item sells out early' -> 'Model cannot assume observed sales equal unconstrained demand.'"""
    sd = split_dates(cfg); aware = Forecaster(cfg, model_name, True, cfg["seed"]).fit(ledger, sd["val_end"])
    naive = Forecaster(cfg, model_name, False, cfg["seed"]).fit(ledger, sd["val_end"])
    L = ledger[ledger.excluded == ""]; best = L.groupby("item_id").units_sold.sum().idxmax(); it = next(i for i in cfg["items"] if i["item_id"] == best)
    slot = cfg["slots"][it["meal_slot"]]
    # (1) evidence from the real (logged) early sell-outs of the best seller
    panel = aware.features(ledger); b = panel[(panel.item_id == best) & (panel.stockout_flag == 1) & panel.sellout_hour.notna() & (panel.excluded == "")].copy()
    b["window_used_%"] = (100 * (b.sellout_hour - slot["start_hour"]) / slot["window_hours"]).round(0)
    b = b.sort_values("window_used_%").head(6)
    t1 = b[["service_date", "units_prepared", "units_sold", "sellout_hour", "window_used_%", "demand_est"]].assign(
        service_date=lambda d: d.service_date.dt.date, uplift_units=lambda d: d.demand_est - d.units_sold)
    allc = panel[(panel.stockout_flag == 1) & (panel.excluded == "")]
    never_below = bool((allc.demand_est >= allc.units_sold - 1e-9).all())
    tr = pd.read_csv(TRUTH / "true_demand.csv", parse_dates=["service_date"]); m = allc.merge(tr, on=["service_date", "item_id"])
    bias = dict(naive_sold_minus_truth=float((m.units_sold - m.true_demand).mean()), aware_est_minus_truth=float((m.demand_est - m.true_demand).mean()),
                naive_mae=float((m.units_sold - m.true_demand).abs().mean()), aware_mae=float((m.demand_est - m.true_demand).abs().mean()), n=int(len(m)))
    # (2) controlled injection: yesterday and last-week same weekday the best seller sold out early after an under-prep
    target = sd["hold_start"] + pd.Timedelta(days=9)         # a hold-out weekday with >=1 week of history before it
    while target.dayofweek == 6 or target.dayofweek == 0: target += pd.Timedelta(days=1)
    led2 = ledger.copy(); hit = led2.service_date.isin([target - pd.Timedelta(days=7), target - pd.Timedelta(days=1)]) & (led2.item_id == best)
    led2.loc[hit, "units_prepared"] = (led2.loc[hit, "units_prepared"] * 0.7).round(); led2.loc[hit, "units_sold"] = led2.loc[hit, "units_prepared"]
    led2.loc[hit, ["leftover_units", "residual_units", "other_disposal_units"]] = 0; led2.loc[hit, "stockout_flag"] = 1; led2.loc[hit, "sellout_hour"] = slot["start_hour"] + 1.0
    rec = {}
    for tag, fc in (("aware", aware), ("naive", naive)):
        for lab, led in (("base", ledger), ("injected", led2)):
            r = Planner(cfg=cfg, ledger=led, forecaster=fc).recommend(target, log_overrides=False); rr = r[r.item_id == best].iloc[0]; rec[f"{tag}_{lab}"] = (float(rr.forecast), int(rr.rec_qty))
    drop_naive = (rec["naive_base"][1] - rec["naive_injected"][1]) / rec["naive_base"][1]; drop_aware = (rec["aware_base"][1] - rec["aware_injected"][1]) / rec["aware_base"][1]
    gap_inj = (rec["aware_injected"][1] - rec["naive_injected"][1]) / rec["naive_injected"][1]
    t2 = pd.DataFrame([dict(model=k.split("_")[0], ledger=k.split("_")[1], forecast=v[0], recommended_qty=v[1]) for k, v in rec.items()])
    passed = never_below and gap_inj > 0.05 and bias["naive_mae"] > bias["aware_mae"] and abs(bias["aware_est_minus_truth"]) < abs(bias["naive_sold_minus_truth"])
    res = dict(id="AT-01", passed=bool(passed), best_seller=best, never_below_sold=never_below, drop_naive_pct=100 * drop_naive, drop_aware_pct=100 * drop_aware, aware_vs_naive_qty_gap_pct=100 * gap_inj,
               bias=bias, target_date=str(target.date()), injected=t2.to_dict("records"))
    if write:
        md = [f"# AT-01 - A best-selling item sells out early\n", f"**Expected evidence:** model cannot assume observed sales equal unconstrained demand.  **Verdict: {'PASS' if passed else 'FAIL'}**\n",
              f"Best seller (most units sold): **{best}** (slot {it['meal_slot']}, window {slot['window_hours']}h from {slot['start_hour']}:00).\n",
              "## A. Its earliest real sell-outs in the log and the censoring-adjusted demand\n", _md(t1.round(1)) + "\n",
              f"* Check 1: on **every** stocked-out row (n={len(allc)}) `demand_est >= units_sold` -> **{never_below}**.\n",
              f"## B. Accuracy on all {bias['n']} stocked-out rows vs hidden true demand (synthetic validation)\n",
              f"| estimator | mean error (units) | MAE |\n|---|---|---|\n| naive: demand = sold | {bias['naive_sold_minus_truth']:.1f} | {bias['naive_mae']:.1f} |\n| censoring-aware (Tobit-EM) | {bias['aware_est_minus_truth']:.1f} | {bias['aware_mae']:.1f} |\n",
              f"\n## C. Controlled injection for {target.date()}: {best} is cut to 70% prep and sells out in the first hour both yesterday and one week ago\n", _md(t2) + "\n",
              f"On identical (censored) observations the censoring-aware model recommends **{100 * gap_inj:+.0f}%** more than the naive model that treats sales as demand "
              f"({rec['aware_injected'][1]} vs {rec['naive_injected'][1]} units). Both models lose information when a signal is replaced by 'sold out at lower prep' "
              f"(aware: {100 * drop_aware:.0f}% vs its own un-injected run, naive: {100 * drop_naive:.0f}%), so the *pass criterion is the gap between them*, not the drop: "
              "the naive model reads the capped sales as the demand level.\n",
              "\nReproduce: `pytest tests/test_requirements.py -k AT01 -v` or `python scripts/run_pipeline.py`.\n"]
        (EVID / "AT-01_best_seller_sells_out_early.md").write_text("\n".join(md))
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); ax[0].bar(["naive\n(sold=demand)", "censoring-\naware"], [bias["naive_sold_minus_truth"], bias["aware_est_minus_truth"]], color=["#d62728", "#2ca02c"])
        ax[0].axhline(0, color="k", lw=.8); ax[0].set_ylabel("mean error vs true demand (units)"); ax[0].set_title("Fig 8a. Bias on stocked-out days")
        ax[1].bar(["naive", "aware"], [rec["naive_injected"][1], rec["aware_injected"][1]], color=["#d62728", "#2ca02c"]); ax[1].set_ylabel("recommended units"); ax[1].set_title(f"Fig 8b. Next-day advice for {best} after early sell-outs")
        plt.tight_layout(); plt.savefig(FIGS / "fig8_at01_censoring.png"); plt.close()
    return res

# ------------------------------------------------------------------ AT-02
def at02_event_cancelled(ledger, cfg, model_name, write=True):
    """AT-02 'One planned event is cancelled' -> 'New prep advice responds to the changed event feature.'"""
    sd = split_dates(cfg); fc = Forecaster(cfg, model_name, True, cfg["seed"]).fit(ledger, sd["val_end"]); pl = Planner(cfg=cfg, ledger=ledger, forecaster=fc)
    ev = ledger[(ledger.event_flag == 1) & (ledger.service_date >= sd["hold_start"])].service_date.drop_duplicates().sort_values()
    d = ev.iloc[0]; planned = pl.recommend(d, event_flag=1, log_overrides=False); cancelled = pl.recommend(d, event_flag=0, log_overrides=False)
    t = planned[["item_id", "forecast", "rec_qty"]].merge(cancelled[["item_id", "forecast", "rec_qty"]], on="item_id", suffixes=("_event", "_cancelled"))
    t["delta_qty"] = t.rec_qty_cancelled - t.rec_qty_event; t["delta_%"] = 100 * t.delta_qty / t.rec_qty_event
    # data-driven expectation: historical event-vs-no-event demand ratio per item (training period only)
    hist = ledger[(ledger.service_date <= sd["val_end"]) & (ledger.excluded == "")]; imp = fc.imputer.transform(hist); imp = imp[imp.excluded == ""]
    mu = imp.groupby(["item_id", "event_flag"]).demand_est.mean().unstack(); t["hist_event_lift_%"] = (100 * (mu[1] / mu[0] - 1)).reindex(t.item_id).values
    strong = t[t["hist_event_lift_%"].abs() > 10]; agree = bool((np.sign(strong.delta_qty) == -np.sign(strong["hist_event_lift_%"])).all()) if len(strong) else False
    changed = int((t.delta_qty != 0).sum()); passed = changed >= 1 and agree
    res = dict(id="AT-02", passed=bool(passed), date=str(d.date()), items_changed=changed, direction_agrees_with_history=agree, table=t.round(1).to_dict("records"))
    if write:
        md = ["# AT-02 - One planned event is cancelled\n", f"**Expected evidence:** new prep advice responds to the changed event feature.  **Verdict: {'PASS' if passed else 'FAIL'}**\n",
              f"Service date **{d.date()}** carries `event_flag=1` in the calendar. Same model version, same history, only `event_flag` flipped 1 -> 0.\n", _md(t.round(1)) + "\n",
              f"* Items whose recommendation changed: **{changed}/6**; total quantity {int(t.rec_qty_event.sum())} -> {int(t.rec_qty_cancelled.sum())}.\n",
              f"* Direction of change agrees with each item's historical event lift (items with |lift|>10%): **{agree}**.\n", "\nReproduce: `python -m canteen.cli recommend --date %s --event 0` vs `--event 1`.\n" % d.date()]
        (EVID / "AT-02_event_cancelled.md").write_text("\n".join(md))
        fig, ax = plt.subplots(figsize=(7.5, 3.6)); x = np.arange(len(t)); ax.bar(x - .2, t.rec_qty_event, .4, label="event planned", color="#1f77b4"); ax.bar(x + .2, t.rec_qty_cancelled, .4, label="event cancelled", color="#ff7f0e")
        ax.set_xticks(x, t.item_id, rotation=25); ax.set_ylabel("recommended prep (units)"); ax.set_title(f"Fig 9. AT-02 prep advice on {d.date()}"); ax.legend(); plt.tight_layout(); plt.savefig(FIGS / "fig9_at02_event_cancelled.png"); plt.close()
    return res

# ------------------------------------------------------------------ AT-03
def at03_penalty_change(ledger, cfg, model_name, write=True):
    """AT-03 'Mentor changes shortage penalty' -> 'Show impact on quantity and expected cost trade-off.'"""
    sd = split_dates(cfg); fc = Forecaster(cfg, model_name, True, cfg["seed"]).fit(ledger, sd["val_end"])
    d = sd["hold_start"] + pd.Timedelta(days=1); rows = forecast_rows(fc, ledger, d, d)
    mults = (0.0, 0.5, 1.0, 2.0, 4.0); sw = penalty_sweep(rows, fc, cfg, mults)
    agg = sw.groupby("penalty_mult").agg(total_qty=("qty", "sum"), exp_waste_units=("exp_waste_units", "sum"), exp_lost_units=("exp_lost_units", "sum"),
                                         mean_stockout_prob=("stockout_prob", "mean"), exp_waste_cost=("exp_waste_cost", "sum"), exp_lost_cost=("exp_lost_cost", "sum"),
                                         exp_total_cost=("exp_total_cost", "sum")).reset_index()
    # cost of keeping the OLD plan (penalty x1) once the mentor changes the penalty, vs re-planning
    base_q = sw[sw.penalty_mult == 1.0].set_index("item_id").qty; items = {i["item_id"]: i for i in cfg["items"]}; cmp_rows = []
    for m in mults:
        stale = sum(P.expected_outcomes(int(base_q[r.item_id]), r.pred, fc.ratio_for(r.item_id), items[r.item_id], m)["exp_total_cost"] for _, r in rows.iterrows())
        new = sw[sw.penalty_mult == m].exp_total_cost.sum(); cmp_rows.append(dict(penalty_mult=m, qty_old_plan=int(base_q.sum()), qty_new_plan=int(sw[sw.penalty_mult == m].qty.sum()),
                                                                              exp_cost_old_plan=stale, exp_cost_new_plan=new, saving_from_replanning=stale - new))
    cmp_ = pd.DataFrame(cmp_rows)
    piv = sw.pivot(index="item_id", columns="penalty_mult", values="qty"); mono = bool(((piv.diff(axis=1).iloc[:, 1:]) >= 0).all().all())
    waste_up = bool((agg.exp_waste_units.diff().dropna() >= -1e-6).all()); lost_dn = bool((agg.exp_lost_units.diff().dropna() <= 1e-6).all())
    replan_ok = bool((cmp_.saving_from_replanning >= -1e-6).all()); passed = mono and waste_up and lost_dn and replan_ok
    res = dict(id="AT-03", passed=bool(passed), date=str(d.date()), qty_monotone=mono, waste_units_nondecreasing=waste_up, lost_units_nonincreasing=lost_dn,
               replanning_never_worse=replan_ok, summary=agg.round(1).to_dict("records"), replan=cmp_.round(1).to_dict("records"))
    if write:
        md = ["# AT-03 - Mentor changes the shortage penalty\n", f"**Expected evidence:** show impact on quantity and expected cost trade-off.  **Verdict: {'PASS' if passed else 'FAIL'}**\n",
              f"Service date {d.date()}; the penalty multiplier scales every item's `shortage_penalty` (default 1.0). The forecasting model is untouched - only the cost matrix changes.\n",
              "## Quantity trade-off (whole menu)\n", _md(agg[["penalty_mult", "total_qty", "exp_waste_units", "exp_lost_units", "mean_stockout_prob"]].round(2)) + "\n",
              "## Expected cost under the NEW penalty: keep yesterday's plan vs re-plan\n", _md(cmp_.round(1)) + "\n",
              "## Recommended quantity per item\n", piv.reset_index().to_markdown(index=False) + "\n",
              f"* Quantity never decreases as the penalty rises: **{mono}**; expected waste units non-decreasing: **{waste_up}**; expected lost units non-increasing: **{lost_dn}**; re-planning never costs more than keeping the old plan: **{replan_ok}**.\n",
              "* Note: *lost-sales cost in currency* can rise with the penalty even though lost *units* fall, because each missed unit is priced higher.\n",
              "\nReproduce: `python -m canteen.cli recommend --date %s --penalty-mult 2`.\n" % d.date()]
        (EVID / "AT-03_penalty_change.md").write_text("\n".join(md))
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); ax[0].plot(agg.penalty_mult, agg.total_qty, "o-"); ax[0].set_xlabel("shortage-penalty multiplier"); ax[0].set_ylabel("total units to prepare"); ax[0].set_title("Fig 10a. Quantity response")
        ax[1].plot(agg.penalty_mult, agg.exp_waste_units, "o-", color="#ff7f0e", label="expected leftover units"); ax[1].plot(agg.penalty_mult, agg.exp_lost_units, "s-", color="#d62728", label="expected unmet units")
        ax[1].set_xlabel("shortage-penalty multiplier"); ax[1].set_title("Fig 10b. Waste vs shortage (units)"); ax[1].legend(fontsize=8)
        ax[2].plot(cmp_.penalty_mult, cmp_.exp_cost_old_plan, "o--", color="#999", label="keep old plan (x1.0)"); ax[2].plot(cmp_.penalty_mult, cmp_.exp_cost_new_plan, "o-", color="#2ca02c", label="re-plan")
        ax[2].set_xlabel("new shortage-penalty multiplier"); ax[2].set_ylabel(f"expected cost ({cfg['currency']})"); ax[2].set_title("Fig 10c. Cost of re-planning vs not"); ax[2].legend(fontsize=8)
        plt.tight_layout(); plt.savefig(FIGS / "fig10_at03_penalty.png"); plt.close()
    return res

# ------------------------------------------------------------------ surprise day (SRS s08)
def surprise_day_report(rows_bt: pd.DataFrame, cfg, write=True):
    """Document the surprising day (known from the synthetic manifest) and test how visible it was in the data.
    Reports the rank of that day under three data-only detectors; a real team documents a day it actually observed."""
    r = rows_bt.copy(); r["resid_est"] = r.demand_est - r.pred; r["resid_sold"] = r.units_sold - r.pred
    day = r.groupby("service_date").agg(pred=("pred", "sum"), est=("demand_est", "sum"), sold=("units_sold", "sum"), truth=("true_demand", "sum"),
                                        n_stockout=("stockout_flag", "sum"), earliest_sellout=("sellout_hour", "min"), event_flag=("event_flag", "first"), day_type=("day_type", "first")).reset_index()
    day["sold_vs_forecast_%"] = 100 * (day.sold - day.pred) / day.pred; day["est_vs_forecast_%"] = 100 * (day.est - day.pred) / day.pred; day["truth_vs_forecast_%"] = 100 * (day.truth - day.pred) / day.pred
    known = pd.Timestamp(json.loads((RAW.parent / "source_manifest.json").read_text())["known_surprise_day_synthetic"])
    n = len(day); rk = lambda col, asc=False: int(day[col].rank(ascending=asc, method="min")[day.service_date == known].iloc[0])
    ranks = dict(rank_truth=rk("truth_vs_forecast_%"), rank_est_residual=rk("est_vs_forecast_%"), rank_sales_residual=rk("sold_vs_forecast_%"), n_days=n)
    d = day[day.service_date == known].iloc[0]; rows = r[r.service_date == known][["item_id", "pred", "units_prepared", "units_sold", "demand_est", "true_demand", "stockout_flag", "sellout_hour"]].round(1)
    rows = rows.rename(columns={"pred": "forecast", "demand_est": "demand_estimate", "true_demand": "true_demand (synthetic)"})
    if write:
        md = ["# Unique team constraint (SRS s08): one genuinely surprising demand day\n",
              f"**Day documented: {known.date()}** (Friday, week 9). Calendar says `event_flag={int(d.event_flag)}`, day type `{d.day_type}` - nothing was scheduled. "
              "Synthetic cause (generator manifest): an unannounced alumni meet + industrial-visit return pushed lunch demand up sharply.\n",
              "## What the data shows\n", _md(rows) + "\n",
              f"| measure (whole day, all items) | value |\n|---|---|\n| true demand vs forecast (synthetic truth) | **{d['truth_vs_forecast_%']:+.0f}%** |\n"
              f"| censoring-adjusted demand estimate vs forecast | {d['est_vs_forecast_%']:+.0f}% |\n| **observed sales vs forecast** | **{d['sold_vs_forecast_%']:+.0f}%** |\n| items stocked out | {int(d.n_stockout)}/6 |\n",
              "\n## How visible was it? (rank of this day among the %d backtest days, 1 = most extreme)\n" % n,
              f"| detector (uses only observable data) | rank |\n|---|---|\n| true demand excess (needs ground truth, not available in real life) | {ranks['rank_truth']} |\n"
              f"| censoring-adjusted estimate vs forecast | {ranks['rank_est_residual']} |\n| raw sales vs forecast | {ranks['rank_sales_residual']} |\n",
              "\n**Finding:** the surprise was almost invisible in sales, because the manager prepared close to normal and the items sold out - sales were capped, not high. "
              "The Tobit-style estimator recovers only part of the excess because it shrinks censored rows toward the calendar-based prior (E[D | D >= sold]). "
              "Lesson for the canteen: *a stock-out on an unexpected day is the signal*; logging the sell-out hour (and why) is what makes a surprise recoverable.\n",
              "\n## System response\n* The day is **kept** in training (deleting it would teach the model surprises never happen).\n"
              "* It enters the rolling-origin residual distribution, widening P10-P90 and the safe-quantity buffer for high-penalty items.\n"
              "* The model cannot *predict* an unannounced event; the manager-override feature (FR-05) exists for exactly this case.\n"
              "* It sits inside the hold-out weeks, so hold-out error is reported both with and without it.\n",
              "\n> **Action for the team (required for the real submission):** document one *real* surprising day from your own canteen log or spot counts (date, cause, evidence, photo/log entry). "
              "The day above is synthetic and demonstrates the workflow only.\n"]
        (EVID / "surprise_day_report.md").write_text("\n".join(md))
    return dict(date=str(known.date()), **ranks, truth_pct=float(d["truth_vs_forecast_%"]), sales_pct=float(d["sold_vs_forecast_%"]), est_pct=float(d["est_vs_forecast_%"]))
