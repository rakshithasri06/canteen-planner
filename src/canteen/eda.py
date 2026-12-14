"""T3: EDA and validity - missing values, distributions, outliers, grouping, time ordering, target/feature leakage (with an automated leakage test)."""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import PROC, FIGS, REPORTS, RAW, DOW, load_config
from .ledger import load_raw
from .demand import CensoredDemandImputer, build_features, add_calendar_cols, FEAT_LAGS

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

def check_no_leakage(ledger, cfg, n_trials=5, seed=0):
    """Automated leakage test: wreck every demand value on/after a random date D, rebuild features, and verify the features of every row
    strictly BEFORE-or-ON D are unchanged. If any past/same-day feature moved, future information is leaking in."""
    rng = np.random.default_rng(seed); imp = CensoredDemandImputer(cfg).fit(ledger); panel = imp.transform(ledger)
    base = build_features(panel, cfg); dates = sorted(panel.service_date.unique())[10:-2]; ok = True; worst = 0.0
    for _ in range(n_trials):
        D = pd.Timestamp(rng.choice(dates)); p2 = panel.copy(); p2.loc[p2.service_date >= D, "demand_est"] = 99999.0
        f2 = build_features(p2, cfg); m = base.service_date <= D
        a, b = base.loc[m, FEAT_LAGS].reset_index(drop=True), f2.loc[m, FEAT_LAGS].reset_index(drop=True)
        diff = float(np.nanmax(np.abs(a.values - b.values))); worst = max(worst, diff); ok &= diff < 1e-9
    return ok, worst

def run_eda(ledger, cfg, raw=None):
    FIGS.mkdir(parents=True, exist_ok=True); raw = raw if raw is not None else load_raw(); L = ledger[ledger.excluded == ""].copy()
    imp = CensoredDemandImputer(cfg).fit(ledger); P = imp.transform(ledger); P = P[P.excluded == ""]
    P["weekday"] = P.dow.map(lambda i: DOW[i])
    md = ["# EDA & validity report (T3)\n", f"Generated from `data/raw/canteen_log.csv` ({len(raw)} raw rows -> {len(ledger)} cleaned rows).\n"]
    # --- missing values
    miss = raw.isna().sum().rename("missing").to_frame(); miss["pct"] = (100 * miss.missing / len(raw)).round(1)
    md += ["## 1. Missing values (raw file)\n", miss[miss.missing > 0].to_markdown() + "\n",
           "`sellout_hour` is blank when no sell-out time was written down (it is only filled for ~70% of stock-outs), so a blank does **not** mean 'did not sell out'. "
           "`leftover_units` blanks were derived as prepared - sold - documented disposal and stamped `leftover_derived=True`.\n"]
    # --- distributions
    d = L.groupby("item_id").agg(mean_sold=("units_sold", "mean"), sd_sold=("units_sold", "std"), min_sold=("units_sold", "min"), max_sold=("units_sold", "max"),
                                 mean_prepared=("units_prepared", "mean"), stockout_rate=("stockout_flag", "mean")).round(2); d["cv_sold"] = (d.sd_sold / d.mean_sold).round(2)
    md += ["## 2. Distributions per item (closure day excluded)\n", d.to_markdown() + "\n",
           f"Overall **{100 * L.stockout_flag.mean():.0f}%** of item-days are flagged stocked-out, so `units_sold` is a censored (lower-bound) measure of demand on roughly half the rows.\n"]
    # --- outliers
    P["robust_z"] = P.groupby(["item_id", "weekday"]).units_sold.transform(lambda s: 0.6745 * (s - s.median()) / (np.median(np.abs(s - s.median())) + 1e-9))
    out = P[P.robust_z.abs() > 3.0][["service_date", "item_id", "units_sold", "units_prepared", "robust_z", "day_type", "event_flag", "rain_flag"]]
    explained = ((out.day_type != "regular") | (out.event_flag == 1) | (out.rain_flag == 1)).mean() if len(out) else float("nan")
    md += ["## 3. Outliers (|robust z| > 3 on units_sold within item x weekday)\n", (out.round(2).to_markdown(index=False) if len(out) else "None.") + "\n",
           (f"{len(out)} outlier rows; {100 * explained:.0f}% fall on a calendar-explained date (non-regular day type, event or rain). "
            "Outliers are **kept** unless explained by a documented closure: they are real demand variation or unlogged shocks (see the surprise-day report), "
            "and deleting them would teach the model that surprises never happen. The closure day is the one genuine data anomaly (manual correction, NFR-03).\n")]
    cl = pd.read_csv(PROC / "closure_candidates.csv") if (PROC / "closure_candidates.csv").exists() else pd.DataFrame()
    md += ["## 4. Unusual closure candidates (median sell-through < 0.45)\n", (cl.round(3).to_markdown(index=False) if len(cl) else "None.") + "\n"]
    # --- grouping
    g = P.pivot_table(index="item_id", columns="day_type", values="demand_est", aggfunc="mean").round(1)
    g2 = P.pivot_table(index="item_id", columns="event_flag", values="demand_est", aggfunc="mean").round(1); g2.columns = ["no event", "event day"]
    md += ["## 5. Grouping: mean censoring-adjusted demand by day type and event\n", g.to_markdown() + "\n", g2.to_markdown() + "\n"]
    # --- time ordering
    days = pd.date_range(L.service_date.min(), L.service_date.max()); svc = [x for x in days if x.dayofweek < 6]
    gaps = sorted(set(svc) - set(L.service_date.unique()) - set(ledger[ledger.excluded != ""].service_date))
    md += ["## 6. Time ordering\n", f"* Range {L.service_date.min().date()} .. {L.service_date.max().date()}; {L.service_date.nunique()} usable service days; missing Mon-Sat days: {len(gaps)}.\n",
           "* The log is strictly time ordered; **all splits are chronological** (train weeks 1-6, validation 7-8, hold-out 9-10). No random shuffling, no k-fold across time.\n",
           "* Calibration of prediction uncertainty uses rolling-origin (walk-forward) folds only.\n"]
    ok, worst = check_no_leakage(ledger, cfg)
    md += ["## 7. Target / feature leakage risks\n",
           "| Risk | Handling |\n|---|---|\n",
           "| `units_prepared` (manager decision, itself a function of past sales, and the cap that creates censoring) | never used as a feature; only used to detect censoring |\n",
           "| same-day `units_sold` / `leftover_units` / `sellout_hour` | never used as features of the same row |\n",
           "| lags built from sold (censored) | lags use the censoring-adjusted `demand_est`, strictly from earlier days (`shift`) |\n",
           "| imputation model peeking at hold-out | imputer is fit on training dates only, then frozen |\n",
           "| `rain_flag` | treated as a day-ahead forecast input; in production use the weather forecast, not the observed weather |\n",
           "| hidden `true_demand` (synthetic only) | stored outside the feature path; used only to validate simulations |\n",
           f"\n**Automated leakage test** (scramble all demand on/after a random date and rebuild features; earlier/same-day features must not move): "
           f"{'PASSED' if ok else 'FAILED'} (max feature change {worst:.2e}, 5 random dates).\n"]
    (REPORTS / "eda_summary.md").write_text("\n".join(md)); P.to_csv(PROC / "panel_demand_est.csv", index=False)
    # ---------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    H = P.pivot_table(index="item_id", columns="weekday", values="demand_est", aggfunc="mean")[DOW[:6]]
    im = ax[0].imshow(H.values, aspect="auto", cmap="YlGnBu"); ax[0].set_xticks(range(6), DOW[:6]); ax[0].set_yticks(range(len(H)), H.index)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]): ax[0].text(j, i, f"{H.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
    ax[0].set_title("Fig 1a. Mean demand (censoring-adjusted) by weekday"); 
    P.boxplot(column="demand_est", by="item_id", ax=ax[1], rot=30, grid=False); ax[1].set_title("Fig 1b. Distribution of demand per item"); plt.suptitle(""); ax[1].set_xlabel(""); ax[1].set_ylabel("units")
    plt.tight_layout(); plt.savefig(FIGS / "fig1_demand_by_weekday_and_item.png"); plt.close()
    items = [i["item_id"] for i in cfg["items"]]; fig, axs = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    for a, it in zip(axs.ravel(), items):
        s = P[P.item_id == it].sort_values("service_date"); a.plot(s.service_date, s.units_prepared, color="#999", lw=1, label="prepared (manager)")
        a.plot(s.service_date, s.units_sold, color="#1f77b4", lw=1.2, label="sold (observed)"); a.plot(s.service_date, s.demand_est, color="#2ca02c", lw=1, ls="--", label="demand (censoring-adjusted)")
        c = s[s.stockout_flag == 1]; a.scatter(c.service_date, c.units_sold, s=14, color="#d62728", zorder=3, label="stocked out (censored)"); a.set_title(it, fontsize=9)
    axs[0, 0].legend(fontsize=7); fig.suptitle("Fig 2. Prepared vs sold vs adjusted demand - red dots = sales hide true demand"); fig.autofmt_xdate(); plt.tight_layout(); plt.savefig(FIGS / "fig2_timeseries_censoring.png"); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    so = L.groupby("item_id").stockout_flag.mean().reindex(items); ax[0].bar(so.index, 100 * so.values, color="#d62728"); ax[0].set_ylabel("% item-days stocked out"); ax[0].tick_params(axis="x", rotation=30); ax[0].set_title("Fig 3a. Stock-out frequency by item")
    wst = (L.assign(w=(L.units_prepared - L.units_sold).clip(lower=0)).groupby("item_id").apply(lambda x: x.w.sum() / x.units_prepared.sum(), include_groups=False)).reindex(items)
    ax[1].bar(wst.index, 100 * wst.values, color="#ff7f0e"); ax[1].set_ylabel("% prepared units left over"); ax[1].tick_params(axis="x", rotation=30); ax[1].set_title("Fig 3b. Leftover share of prepared units")
    plt.tight_layout(); plt.savefig(FIGS / "fig3_stockout_and_leftover_by_item.png"); plt.close()
    return dict(leakage_ok=ok, leakage_worst=worst, stockout_rate=float(L.stockout_flag.mean()))
