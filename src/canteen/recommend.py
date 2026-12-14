"""FR-05 + T6 core: recommend prep quantities for the next service with per-item uncertainty and manager override."""
from __future__ import annotations
import datetime as dt, time
import numpy as np, pandas as pd
from pathlib import Path
from .config import load_config, with_overrides, RAW, PROC, REPORTS
from .ledger import build_ledger, DataError
from .models import load_forecaster
from . import policy as P

class PlannerError(ValueError):
    """User-facing problem (bad date, unknown item, bad override ...). Message is safe to show verbatim."""

class Planner:
    def __init__(self, tag="deploy", cfg=None, ledger=None, forecaster=None):
        self.cfg = cfg or load_config()
        self.fc = forecaster or load_forecaster(tag)
        self.ledger = ledger if ledger is not None else build_ledger(write=False, cfg=self.cfg)[0]
        cal = RAW / "event_calendar.csv"
        self.cal = pd.read_csv(cal, parse_dates=["service_date"]).set_index("service_date") if cal.exists() else pd.DataFrame()

    def last_logged_date(self): return self.ledger.service_date.max()
    def next_service_date(self):
        d = self.last_logged_date() + pd.Timedelta(days=1)
        while d.dayofweek == 6: d += pd.Timedelta(days=1)       # canteen closed on Sunday
        return d

    def calendar_defaults(self, date):
        date = pd.Timestamp(date)
        led = self.ledger[self.ledger.service_date == date]
        if len(led): r = led.iloc[0]; return dict(event_flag=int(r.event_flag), rain_flag=int(r.rain_flag), day_type=r.day_type, source="log")
        if date in self.cal.index: r = self.cal.loc[date]; return dict(event_flag=int(r.event_flag), rain_flag=0, day_type=r.day_type, source="event_calendar.csv")
        return dict(event_flag=0, rain_flag=0, day_type="regular", source="default (no calendar entry)")

    def _validate_date(self, date):
        try: d = pd.Timestamp(date)
        except Exception: raise PlannerError(f"Could not read date {date!r}. Use YYYY-MM-DD.")
        if d.dayofweek == 6: raise PlannerError(f"{d.date()} is a Sunday - the canteen does not serve. Pick Mon-Sat.")
        if d < self.ledger.service_date.min() + pd.Timedelta(days=8): raise PlannerError("Not enough prior history before that date (need >= 1 week).")
        if d > self.next_service_date(): raise PlannerError(f"I can only plan the NEXT service ({self.next_service_date().date()}) or earlier dates as-of backtests. Log the missing days first.")
        return d

    def _rows_for(self, d, ev, rain, dtype):
        hist = self.ledger[self.ledger.service_date < d]
        fut = pd.DataFrame([dict(service_date=d, meal_slot=i["meal_slot"], item_id=i["item_id"], units_prepared=np.nan, units_sold=np.nan,
                                 leftover_units=np.nan, other_disposal_units=0, price_band=i["price_band"], event_flag=ev, day_type=dtype,
                                 rain_flag=rain, sellout_hour=np.nan, source="FUTURE", stockout_flag=0, excluded="") for i in self.cfg["items"]])
        feat = self.fc.features(pd.concat([hist, fut], ignore_index=True))
        rows = feat[feat.service_date == d].copy(); rows["pred"] = self.fc.predict(rows); return rows

    def recommend(self, date=None, event_flag=None, rain_flag=None, day_type=None, penalty_mult=None, salvage=None,
                  overrides: dict | None = None, reason: str = "", log_overrides=True) -> pd.DataFrame:
        d = self._validate_date(date or self.next_service_date())
        base = self.calendar_defaults(d)
        ev = base["event_flag"] if event_flag is None else int(event_flag); rn = base["rain_flag"] if rain_flag is None else int(rain_flag)
        dtp = base["day_type"] if day_type is None else day_type
        if dtp not in ("regular", "exam", "half_day", "pre_holiday"): raise PlannerError(f"Unknown day_type {dtp!r}.")
        pm = self.cfg["global"]["penalty_multiplier"] if penalty_mult is None else float(penalty_mult)
        if pm < 0: raise PlannerError("penalty_mult must be >= 0.")
        cfg = with_overrides(self.cfg, salvage_frac=salvage); items = {i["item_id"]: i for i in cfg["items"]}
        rows = self._rows_for(d, ev, rn, dtp); lo, hi = self.cfg["global"]["interval_low"], self.cfg["global"]["interval_high"]
        out = []
        for _, r in rows.iterrows():
            it = items[r.item_id]; ratio = self.fc.ratio_for(r.item_id); q = P.newsvendor_qty(r.pred, ratio, it, pm)
            s = P.demand_samples(r.pred, ratio); eo = P.expected_outcomes(q, r.pred, ratio, it, pm)
            out.append(dict(item_id=r.item_id, meal_slot=it["meal_slot"], forecast=round(float(r.pred), 1), p10=int(np.floor(np.quantile(s, lo))),
                            p50=int(round(np.quantile(s, .5))), p90=int(np.ceil(np.quantile(s, hi))), critical_ratio=round(P.critical_ratio(it, pm), 3),
                            rec_qty=q, stockout_prob=round(eo["stockout_prob"], 3), exp_waste_units=round(eo["exp_waste_units"], 1),
                            exp_lost_units=round(eo["exp_lost_units"], 1), exp_cost=round(eo["exp_total_cost"], 1)))
        df = pd.DataFrame(out); df["override_qty"] = np.nan; df["final_qty"] = df.rec_qty
        if overrides:
            if not reason.strip(): raise PlannerError("A reason is required whenever the manager overrides a quantity (audit trail).")
            for k, v in overrides.items():
                if k not in items: raise PlannerError(f"Unknown item {k!r}. Valid: {', '.join(items)}")
                try: v = float(v)
                except Exception: raise PlannerError(f"Override for {k} must be a number.")
                if v < 0 or v != int(v): raise PlannerError(f"Override for {k} must be a non-negative whole number.")
                if v > items[k]["max_capacity"]: raise PlannerError(f"Override {int(v)} for {k} exceeds kitchen capacity {items[k]['max_capacity']}.")
                df.loc[df.item_id == k, ["override_qty", "final_qty"]] = v
        fin_p, fin_c = [], []
        for _, r in df.iterrows():
            rr = rows[rows.item_id == r.item_id].iloc[0]; eo = P.expected_outcomes(int(r.final_qty), rr.pred, self.fc.ratio_for(r.item_id), items[r.item_id], pm)
            fin_p.append(round(eo["stockout_prob"], 3)); fin_c.append(round(eo["exp_total_cost"], 1))
        df["final_stockout_prob"] = fin_p; df["final_exp_cost"] = fin_c; df["delta_cost_vs_rec"] = (df.final_exp_cost - df.exp_cost).round(1)
        viol = P.check_constraints(df, cfg)
        df.attrs.update(date=str(d.date()), event_flag=ev, rain_flag=rn, day_type=dtp, calendar_source=base["source"], penalty_mult=pm,
                        model_version=self.fc.meta.get("version"), model=self.fc.model_name, violations=viol,
                        declaration=P.COST_DECLARATION.format(cur=self.cfg["currency"]), horizon="one service day (expected values over the predictive distribution)")
        if overrides and log_overrides: self._log_override(df, reason)
        return df

    def _log_override(self, df, reason):
        ov = df[df.override_qty.notna()]
        rec = pd.DataFrame({"logged_at": time.strftime("%Y-%m-%d %H:%M:%S"), "service_date": df.attrs["date"], "item_id": ov.item_id, "recommended_qty": ov.rec_qty,
                            "manager_qty": ov.override_qty, "reason": reason, "stockout_prob_before": df.loc[ov.index, "stockout_prob"],
                            "stockout_prob_after": ov.final_stockout_prob, "expected_cost_delta": ov.delta_cost_vs_rec, "model_version": df.attrs["model_version"]})
        REPORTS.mkdir(exist_ok=True); p = REPORTS / "override_log.csv"
        rec.to_csv(p, mode="a", header=not p.exists(), index=False)
