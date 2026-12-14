"""FR-04: simulate waste cost and lost-sales cost under three policies on the untouched hold-out weeks.

Policy A  manager_as_logged   what the manager actually prepared (units_prepared in the log)
Policy B  forecast_mean       prepare = forecast (cost-blind point forecast, ignores asymmetry)
Policy C  cost_optimal        newsvendor quantile of the predictive distribution (this project's recommendation)
Outcome demand: hidden true demand if the data is synthetic (validation only), else the censoring-aware estimate.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from .models import Forecaster, attach_truth
from .demand import usable
from . import policy as P
from .config import DOW as DOWN

POLICIES = {"A_manager_as_logged": "Manager as logged", "B_forecast_mean": "Forecast mean (cost-blind)", "C_cost_optimal": "Cost-optimal quantile (recommended)"}

def forecast_rows(fc: Forecaster, ledger, start, end):
    feat = attach_truth(fc.features(ledger))
    rows = feat[usable(feat) & (feat.service_date >= pd.Timestamp(start)) & (feat.service_date <= pd.Timestamp(end))].copy()
    rows["pred"] = fc.predict(rows)
    rows["eval_demand"] = rows.true_demand.where(rows.true_demand.notna(), rows.demand_est)
    rows["demand_source"] = np.where(rows.true_demand.notna(), "hidden true demand (synthetic validation)", "censoring-aware estimate")
    return rows.reset_index(drop=True)

def replay(rows: pd.DataFrame, fc: Forecaster, cfg: dict, penalty_mult=None):
    pm = cfg["global"]["penalty_multiplier"] if penalty_mult is None else penalty_mult
    items = {i["item_id"]: i for i in cfg["items"]}; out = []
    for _, r in rows.iterrows():
        it = items[r.item_id]; ratio = fc.ratio_for(r.item_id)
        qs = {"A_manager_as_logged": int(r.units_prepared), "B_forecast_mean": int(min(round(r.pred), it["max_capacity"])),
              "C_cost_optimal": P.newsvendor_qty(r.pred, ratio, it, pm)}
        if r.true_demand == r.true_demand:       # synthetic-only reference: near-oracle manager (not one of the 3 SRS policies)
            from .datagen import informed_known
            qs["R_informed_manager_REFERENCE"] = int(min(round(informed_known(cfg, r.item_id, DOWN[int(r.dow)], r.day_type, r.event_flag) * cfg["generator"]["manager_buffer"]), it["max_capacity"]))
        for pol, q in qs.items():
            o = P.realised_outcomes(q, r.eval_demand, it, pm)
            out.append(dict(service_date=r.service_date, item_id=r.item_id, policy=pol, qty=q, demand=r.eval_demand, **o))
    L = pd.DataFrame(out); L["total_cost"] = L.waste_cost + L.lost_cost; return L

def summarize(L: pd.DataFrame, by=None):
    g = L.groupby(["policy"] + ([by] if by else []))
    s = g.agg(prepared_units=("qty", "sum"), demand_units=("demand", "sum"), waste_units=("waste_units", "sum"), lost_units=("lost_units", "sum"),
              waste_cost=("waste_cost", "sum"), lost_cost=("lost_cost", "sum"), total_cost=("total_cost", "sum"), stockout_rate=("stockout", "mean"),
              item_days=("qty", "size")).reset_index()
    s["fill_rate"] = 1 - s.lost_units / s.demand_units; s["waste_pct_of_prepared"] = s.waste_units / s.prepared_units
    return s

def bootstrap_saving(L, base="A_manager_as_logged", pol="C_cost_optimal", n=3000, seed=0):
    """Resample service days; saving = cost(base) - cost(pol) per service day. Returns mean, 95% CI, % saving."""
    d = L.pivot_table(index="service_date", columns="policy", values="total_cost", aggfunc="sum")
    rng = np.random.default_rng(seed); idx = np.arange(len(d)); v = d[base].values - d[pol].values; b = []
    for _ in range(n):
        s = rng.choice(idx, len(idx)); b.append(v[s].mean())
    return dict(mean_saving_per_day=float(v.mean()), ci_low=float(np.percentile(b, 2.5)), ci_high=float(np.percentile(b, 97.5)),
                pct_saving=float(v.sum() / d[base].sum()), n_days=int(len(d)), baseline_cost_per_day=float(d[base].mean()))

def penalty_sweep(rows_one_day: pd.DataFrame, fc: Forecaster, cfg: dict, mults=(0.0, 0.5, 1.0, 2.0, 4.0)):
    """AT-03 / CP-5: how the mentor changing the shortage penalty moves quantity and expected cost."""
    items = {i["item_id"]: i for i in cfg["items"]}; out = []
    for m in mults:
        for _, r in rows_one_day.iterrows():
            it = items[r.item_id]; ratio = fc.ratio_for(r.item_id); q = P.newsvendor_qty(r.pred, ratio, it, m)
            out.append(dict(penalty_mult=m, item_id=r.item_id, forecast=float(r.pred), critical_ratio=P.critical_ratio(it, m), qty=q,
                            **P.expected_outcomes(q, r.pred, ratio, it, m)))
    return pd.DataFrame(out)

def perishability_sweep(rows_one_day, fc, cfg, salvage_values=(0.0, 0.25, 0.5)):
    """CP-5: vary perishability (salvage recovery of leftovers: 0 = fully perishable)."""
    from .config import with_overrides
    out = []
    for s in salvage_values:
        c = with_overrides(cfg, salvage_frac=s); items = {i["item_id"]: i for i in c["items"]}
        for _, r in rows_one_day.iterrows():
            it = items[r.item_id]; ratio = fc.ratio_for(r.item_id); q = P.newsvendor_qty(r.pred, ratio, it)
            out.append(dict(salvage_frac=s, item_id=r.item_id, qty=q, **P.expected_outcomes(q, r.pred, ratio, it)))
    return pd.DataFrame(out)

def rolling_backtest(ledger, cfg, model_name, first_week=5, censor_aware=True):
    """Extra statistical power beyond the 12-day hold-out: retrain every week on data up to the previous week, forecast the next week,
    replay all three policies.  Each forecast only ever sees earlier days (walk-forward)."""
    start = pd.Timestamp(cfg["start_date"]); last_w = cfg["n_weeks"]; Ls, Rs = [], []
    for w in range(first_week, last_w + 1):
        wk_start = start + pd.Timedelta(days=7 * (w - 1)); wk_end = wk_start + pd.Timedelta(days=6)
        fc = Forecaster(cfg, model_name, censor_aware=censor_aware, seed=cfg["seed"]).fit(ledger, wk_start - pd.Timedelta(days=1))
        rows = forecast_rows(fc, ledger, wk_start, wk_end); rows["bt_week"] = w
        Ls.append(replay(rows, fc, cfg).assign(bt_week=w)); Rs.append(rows)
    return pd.concat(Ls, ignore_index=True), pd.concat(Rs, ignore_index=True)
