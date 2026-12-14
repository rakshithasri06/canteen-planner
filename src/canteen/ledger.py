"""T2 + FR-01 + NFR-03: load raw log (never modified), clean schema, reconcile inventory, flag censoring, apply manual closures.

Raw file is read-only: every fix is applied to a copy and written to a cleaning log.
FR-01  prepared = sold + leftover (+ documented other disposal).  Anything else is flagged, never silently 'fixed'.
"""
from __future__ import annotations
import re
import numpy as np, pandas as pd
from .config import RAW, PROC, load_config

REQUIRED = ["service_date", "meal_slot", "item_id", "units_prepared", "units_sold", "leftover_units",
            "price_band", "event_flag", "day_type"]

class DataError(ValueError):
    """Raised with a human-readable message when the log cannot be used."""

def _parse_date(s):
    s = str(s).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s): return pd.Timestamp(s)
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", s): return pd.to_datetime(s, format="%d/%m/%Y")
    raise DataError(f"Unrecognised date format: {s!r} (use YYYY-MM-DD)")

def load_raw(path=None) -> pd.DataFrame:
    path = path or RAW / "canteen_log.csv"
    try: df = pd.read_csv(path, dtype={"item_id": str, "meal_slot": str, "price_band": str, "day_type": str})
    except FileNotFoundError: raise DataError(f"Raw log not found at {path}. Run `python -m canteen.cli generate-data` first.")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing: raise DataError(f"Raw log is missing required columns: {missing}")
    return df

def clean(raw: pd.DataFrame, cfg=None):
    """Return (clean_df, cleaning_log).  Raw frame is untouched."""
    cfg = cfg or load_config(); df = raw.copy(); log = []
    def note(kind, n, detail): 
        if n: log.append(dict(issue=kind, rows_affected=int(n), action=detail))
    ids = df["item_id"].astype(str)
    norm = ids.str.strip().str.lower(); note("item_id casing/whitespace", (ids != norm).sum(), "stripped + lowercased"); df["item_id"] = norm
    valid = {i["item_id"] for i in cfg["items"]}; bad = ~df.item_id.isin(valid)
    if bad.any(): raise DataError(f"Unknown item_id(s) in log (not in team config): {sorted(df.loc[bad, 'item_id'].unique())}")
    raw_dates = df["service_date"].astype(str); df["service_date"] = raw_dates.map(_parse_date)
    note("non-ISO date format", (~raw_dates.str.match(r"\d{4}-\d{2}-\d{2}$")).sum(), "dd/mm/yyyy -> ISO date")
    if "other_disposal_units" not in df: df["other_disposal_units"] = 0
    for c in ["units_prepared", "units_sold", "leftover_units", "other_disposal_units"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        neg = (df[c] < 0).sum(); note(f"negative {c}", neg, "set to NaN (flagged)"); df.loc[df[c] < 0, c] = np.nan
    df["other_disposal_units"] = df["other_disposal_units"].fillna(0)
    for c in ["rain_flag"]:
        if c not in df: df[c] = 0
    if "sellout_hour" not in df: df["sellout_hour"] = np.nan
    if "source" not in df: df["source"] = "UNKNOWN"
    key = ["service_date", "item_id"]
    d = df.duplicated(subset=key, keep="first"); note("duplicate (date,item) rows", d.sum(), "kept first, dropped repeat"); df = df[~d]
    if df[["units_prepared", "units_sold"]].isna().any().any():
        raise DataError("units_prepared / units_sold contain blanks or negatives after cleaning; fix the log before modelling.")
    df["event_flag"] = df["event_flag"].fillna(0).astype(int); df["rain_flag"] = df["rain_flag"].fillna(0).astype(int)
    df = df.sort_values(["service_date", "meal_slot", "item_id"]).reset_index(drop=True)
    return df, pd.DataFrame(log, columns=["issue", "rows_affected", "action"])

def reconcile(df: pd.DataFrame) -> pd.DataFrame:
    """FR-01.  residual = prepared - sold - leftover - other_disposal.  Non-zero residual with no documented disposal => flagged."""
    df = df.copy()
    df["residual_units"] = df.units_prepared - df.units_sold - df.leftover_units - df.other_disposal_units
    st = np.where(df.leftover_units.isna(), "MISSING_LEFTOVER",
         np.where(df.residual_units == 0, "OK",
         np.where(df.residual_units > 0, "UNEXPLAINED_SHRINKAGE", "UNEXPLAINED_EXCESS")))
    df["ledger_status"] = st
    # a missing leftover can be derived (prepared - sold - documented disposal) but is stamped as derived
    m = df.leftover_units.isna()
    df["leftover_derived"] = m
    df.loc[m, "leftover_units"] = df.loc[m, "units_prepared"] - df.loc[m, "units_sold"] - df.loc[m, "other_disposal_units"]
    df.loc[m, "residual_units"] = 0
    return df

def flag_censoring(df: pd.DataFrame) -> pd.DataFrame:
    """Stock-out hides true demand: sold is only a LOWER BOUND when the item ran out.
    stockout_flag = leftover == 0  OR  a sell-out hour was logged.  (leftover==0 may also be an exact sell-out: treated as censored, conservative.)"""
    df = df.copy()
    df["stockout_flag"] = ((df.leftover_units <= 0) | df.sellout_hour.notna()).astype(int)
    return df

def detect_closure_candidates(df: pd.DataFrame, thresh=0.45) -> pd.DataFrame:
    """Days where the median sell-through collapses across items (sold/prepared) -> likely unusual closure; manager must confirm."""
    d = df.assign(st=df.units_sold / df.units_prepared.clip(lower=1)).groupby("service_date").agg(
        median_sell_through=("st", "median"), total_sold=("units_sold", "sum"), total_prepared=("units_prepared", "sum")).reset_index()
    return d[d.median_sell_through < thresh]

def load_corrections(path=None) -> pd.DataFrame:
    p = path or RAW / "manual_corrections.csv"
    try: c = pd.read_csv(p, dtype=str).fillna("")
    except FileNotFoundError: return pd.DataFrame(columns=["service_date", "action", "item_id", "note", "approved_by"])
    c["service_date"] = c.service_date.map(_parse_date); return c

def apply_corrections(df: pd.DataFrame, corr: pd.DataFrame) -> pd.DataFrame:
    """NFR-03: manual correction of unusual closure days.  Rows are kept for audit but excluded from training/evaluation."""
    df = df.copy(); df["excluded"] = ""
    for _, c in corr.iterrows():
        if c.action in ("closure", "exclude"):
            m = df.service_date == c.service_date
            if c.item_id: m &= df.item_id == c.item_id
            df.loc[m, "excluded"] = c.action
    return df

def build_ledger(raw_path=None, corr_path=None, cfg=None, write=True):
    cfg = cfg or load_config(); raw = load_raw(raw_path)
    df, clog = clean(raw, cfg); df = flag_censoring(reconcile(df)); df = apply_corrections(df, load_corrections(corr_path))
    if write:
        PROC.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROC / "ledger_clean.csv", index=False); clog.to_csv(PROC / "cleaning_log.csv", index=False)
        df[df.ledger_status != "OK"].to_csv(PROC / "ledger_exceptions.csv", index=False)
        df[(df.stockout_flag == 1) & (df.excluded == "")].to_csv(PROC / "censored_days.csv", index=False)
        detect_closure_candidates(df).to_csv(PROC / "closure_candidates.csv", index=False)
    return df, clog
