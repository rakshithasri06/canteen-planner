"""Transparent synthetic demand generator (SRS s05: 'transparent synthetic demand plus 2 days of observed spot counts').

What this produces (all labelled source=SYNTHETIC; nothing here is labelled as observed):
  data/raw/canteen_log.csv          messy 'manual daily log' (casing/date-format issues, blanks, a duplicate, miscounts)
  data/raw/event_calendar.csv       planned events + day types (incl. 2 future weeks for forward planning)
  data/raw/manual_corrections.csv   manager-approved closure days (NFR-03)
  data/raw/spot_counts.csv          EMPTY template - the 2 days of real observed counts must be filled in by the team
  data/ground_truth/true_demand.csv hidden true demand - used ONLY to validate simulations; never read by features/training
  data/source_manifest.json         provenance + licence statement
Stock-outs censor the log: units_sold = min(true demand, units_prepared).
"""
from __future__ import annotations
import json, datetime as dt
import numpy as np, pandas as pd
from .config import load_config, RAW, TRUTH, DOW

def _calendar(cfg):
    g = cfg["generator"]; start = dt.date.fromisoformat(cfg["start_date"])
    total_w = cfg["n_weeks"] + cfg["future_weeks_calendar"]
    ev = {(w, d): n for w, d, n in g["events"]}
    pre = {(w, d) for w, d in g["pre_holiday"]}; half = {(w, d) for w, d in g["half_day"]}
    rows = []
    for w in range(1, total_w + 1):
        for i, d in enumerate(DOW[:6]):
            date = start + dt.timedelta(days=7 * (w - 1) + i)
            if (w, d) in half: dtp = "half_day"
            elif (w, d) in pre: dtp = "pre_holiday"
            elif w in g["exam_weeks"] and d != "Sat": dtp = "exam"
            else: dtp = "regular"
            rows.append(dict(service_date=date, week=w, dow=d, day_type=dtp,
                             event_flag=int((w, d) in ev), event_name=ev.get((w, d), "")))
    return pd.DataFrame(rows)

def informed_known(cfg, iid, dow, day_type, event_flag):
    """Near-oracle manager: knows weekday profile and all PLANNED calendar effects. Used (a) by the 'informed_calendar' generator rule and
    (b) as a synthetic-only reference benchmark in the simulator. NOT available on real data."""
    g = cfg["generator"]; it = next(i for i in cfg["items"] if i["item_id"] == iid)
    base = it["base_demand"] * g["dow_profile"][dow] * g["item_dow_tilt"].get(iid, {}).get(dow, 1.0)
    planned = (g["effects"].get(day_type, {}).get(iid, 0.0) if day_type != "regular" else 0.0) + (g["effects"]["event"][iid] if event_flag else 0.0)
    return base * (1 + planned)

def generate(cfg=None, write=True):
    cfg = cfg or load_config(); g = cfg["generator"]
    rng = np.random.default_rng(cfg["seed"])
    cal = _calendar(cfg); hist_cal = cal[cal.week <= cfg["n_weeks"]].reset_index(drop=True)
    rain = (rng.random(len(hist_cal)) < g["rain_prob"]).astype(int); hist_cal["rain_flag"] = rain
    rows, truth = [], []; sold_hist = {}      # (item, weekday) -> past sales the reactive manager looks at
    for _, day in hist_cal.iterrows():
        closure = day.week == g["closure"]["week"] and day.dow == g["closure"]["dow"]
        surprise = day.week == g["surprise"]["week"] and day.dow == g["surprise"]["dow"]
        for it in cfg["items"]:
            iid = it["item_id"]
            base = it["base_demand"] * g["dow_profile"][day.dow] * g["item_dow_tilt"].get(iid, {}).get(day.dow, 1.0)
            planned = (g["effects"].get(day.day_type, {}).get(iid, 0.0) if day.day_type != "regular" else 0.0) \
                      + (g["effects"]["event"][iid] if day.event_flag else 0.0)
            full = planned + (g["effects"]["rain"][iid] if day.rain_flag else 0.0) + (g["surprise"]["lift"][iid] if surprise else 0.0)
            mu = max(base * (1 + full), 3.0) * (g["closure"]["demand_factor"] if closure else 1.0)
            k = g["nbinom_k"]; demand = int(rng.negative_binomial(k, k / (k + mu)))
            if g.get("manager_rule", "informed_calendar") == "reactive_two_week_avg":
                h = sold_hist.get((iid, day.dow), [])[-2:]
                known = float(np.mean(h)) if h else base            # first weeks: last term's rough average
            else:
                known = informed_known(cfg, iid, day.dow, day.day_type, day.event_flag)
            prepared = int(min(round(known * g["manager_buffer"] * rng.lognormal(0, g["manager_noise_sd"])), it["max_capacity"]))
            sold = min(demand, prepared); stockout = demand > prepared
            if not closure: sold_hist.setdefault((iid, day.dow), []).append(sold)   # manager discounts the closure day as abnormal
            disposal = int(rng.integers(2, 6)) if (prepared - sold >= 8 and rng.random() < g["messy_rows"]["documented_disposal_frac"] * 4) else 0
            left = prepared - sold - disposal
            slot = cfg["slots"][it["meal_slot"]]
            sellout = round((slot["start_hour"] + slot["window_hours"] * prepared / max(demand, 1)) * 2) / 2 if stockout and rng.random() < 0.7 else np.nan
            if left > 0 and rng.random() < g["messy_rows"]["unexplained_residual_frac"]:   # manual miscount
                left = max(0, left + int(rng.choice([-6, -4, -3, -2, 2, 3, 5, 7])))
            rows.append(dict(service_date=day.service_date.isoformat(), meal_slot=it["meal_slot"], item_id=iid,
                             units_prepared=prepared, units_sold=sold, leftover_units=left, other_disposal_units=disposal,
                             price_band=it["price_band"], event_flag=int(day.event_flag), day_type=day.day_type,
                             rain_flag=int(day.rain_flag), sellout_hour=sellout, source="SYNTHETIC"))
            truth.append(dict(service_date=day.service_date.isoformat(), meal_slot=it["meal_slot"], item_id=iid, true_demand=demand))
    log = pd.DataFrame(rows); truth = pd.DataFrame(truth)
    log = _make_messy(log, cfg, rng)
    corrections = pd.DataFrame([dict(
        service_date=hist_cal[(hist_cal.week == g["closure"]["week"]) & (hist_cal.dow == g["closure"]["dow"])].service_date.iloc[0].isoformat(),
        action="closure", item_id="", note="Campus shut at 10:30 (synthetic power-outage closure injected by generator); demand collapsed",
        approved_by="PENDING_MENTOR_REVIEW")])
    surprise_date = hist_cal[(hist_cal.week == g["surprise"]["week"]) & (hist_cal.dow == g["surprise"]["dow"])].service_date.iloc[0].isoformat()
    spot = pd.DataFrame(columns=["service_date", "meal_slot", "item_id", "units_prepared_observed", "units_sold_observed",
                                 "leftover_observed", "observer", "count_time", "notes"])
    manifest = dict(
        dataset="Synthetic canteen demand log (transparent generator, src/canteen/datagen.py)", team_id=cfg["team_id"], variant=cfg["variant"],
        seed=cfg["seed"], generator_params="config/team_config.json -> generator", licence="Generated by the team's own code; free to share with attribution (CC-BY-4.0).",
        weeks=cfg["n_weeks"], observed_data_status="NONE SHIPPED. data/raw/spot_counts.csv is an empty template: the team must record 2 real days of spot counts.",
        known_surprise_day_synthetic=surprise_date,
        warning="All rows in canteen_log.csv carry source=SYNTHETIC. Never relabel synthetic rows as observed sales (CP-2).")
    if write:
        RAW.mkdir(parents=True, exist_ok=True); TRUTH.mkdir(parents=True, exist_ok=True)
        log.to_csv(RAW / "canteen_log.csv", index=False); cal.drop(columns=["week"]).assign(
            service_date=lambda d: d.service_date.astype(str)).to_csv(RAW / "event_calendar.csv", index=False)
        corrections.to_csv(RAW / "manual_corrections.csv", index=False); spot.to_csv(RAW / "spot_counts.csv", index=False)
        truth.to_csv(TRUTH / "true_demand.csv", index=False)
        (RAW.parent / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
    return log, truth, cal, manifest

def _make_messy(log, cfg, rng):
    """Mimic a hand-kept log so T2 (schema fixing, raw kept untouched) is a real task."""
    m = cfg["generator"]["messy_rows"]; log = log.copy(); n = len(log)
    idx = rng.permutation(n)
    for i in idx[:m["item_case"]]:
        v = log.at[i, "item_id"]; log.at[i, "item_id"] = [v.upper(), " " + v, v.title(), v + " "][int(rng.integers(0, 4))]
    for i in idx[m["item_case"]:m["item_case"] + m["date_format"]]:
        d = dt.date.fromisoformat(log.at[i, "service_date"]); log.at[i, "service_date"] = d.strftime("%d/%m/%Y")
    cand = [i for i in idx[20:] if log.at[i, "other_disposal_units"] == 0]
    for i in cand[:m["missing_leftover"]]:
        log.at[i, "leftover_units"] = np.nan
    dup = log.iloc[[int(idx[-1])]]
    return pd.concat([log, dup], ignore_index=True)
