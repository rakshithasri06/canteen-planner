"""Censoring-aware demand estimation (FR-03) and leakage-safe feature building (T3/T4).

Why: when an item sells out, units_sold = min(demand, prepared) is only a LOWER BOUND of demand (AT-01).
Training on sold directly teaches the model that demand is capped at whatever the manager prepared.

CensoredDemandImputer = EM algorithm for a right-censored (Tobit-type) regression:
    D_i ~ Normal(mu_i, (cv_item * mu_i)^2),  observed sold_i = min(D_i, prepared_i)
    E-step: censored rows -> E[D | D >= sold]  = mu + sigma * lambda(a),   a = (sold-mu)/sigma, lambda = phi/(1-Phi)
            and the matching second moment (for sigma update)
    M-step: ridge regression of completed demand on calendar features (item-specific effects), update cv per item.
Features never use units_prepared / units_sold of the *current* row - only demand_est of strictly earlier days.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from .config import DOW, DAY_TYPES, PRICE_TIER

CAL_FLAGS = ["event_flag", "rain_flag"] + [f"dt_{d}" for d in DAY_TYPES[1:]]

def add_calendar_cols(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df.service_date.dt.dayofweek
    start = pd.Timestamp(cfg["start_date"]); df["week_idx"] = ((df.service_date - start).dt.days // 7) + 1
    for d in DAY_TYPES[1:]: df[f"dt_{d}"] = (df.day_type == d).astype(int)
    for i in range(6): df[f"dow_{i}"] = (df.dow == i).astype(int)
    for it in cfg["items"]: df[f"item_{it['item_id']}"] = (df.item_id == it["item_id"]).astype(int)
    df["price_tier"] = df.price_band.map(PRICE_TIER)
    return df

def _design(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Item-specific effects of every calendar driver (each item gets its own dow / event / rain / day-type coefficients)."""
    cols = []
    items = [f"item_{i['item_id']}" for i in cfg["items"]]
    drivers = CAL_FLAGS + [f"dow_{i}" for i in range(6)]
    for it in items:
        cols.append(df[it].values[:, None].astype(float))
        for dv in drivers: cols.append((df[it] * df[dv]).values[:, None].astype(float))
    return np.hstack(cols)

class CensoredDemandImputer:
    def __init__(self, cfg, alpha=2.0, n_iter=40):
        self.cfg, self.alpha, self.n_iter = cfg, alpha, n_iter
        self.ridge = None; self.cv = {}; self.history_ = []

    def fit(self, df: pd.DataFrame):
        d = add_calendar_cols(df[df.excluded == ""], self.cfg).reset_index(drop=True)
        X = _design(d, self.cfg); sold = d.units_sold.values.astype(float); cens = d.stockout_flag.values.astype(bool)
        y = sold.copy(); cv = {i["item_id"]: 0.2 for i in self.cfg["items"]}
        for it in range(self.n_iter):
            self.ridge = Ridge(alpha=self.alpha).fit(X, y)
            mu = np.maximum(self.ridge.predict(X), 5.0)
            cvv = d.item_id.map(cv).values; sig = cvv * mu
            a = (sold - mu) / sig; lam = norm.pdf(a) / np.clip(norm.sf(a), 1e-9, None)
            ey = np.where(cens, mu + sig * lam, sold)
            m2 = np.where(cens, sig ** 2 * (1 + a * lam), (sold - mu) ** 2)
            new_cv = (pd.Series(m2 / mu ** 2, index=d.index).groupby(d.item_id).mean() ** 0.5).clip(0.05, 0.6).to_dict()
            delta = np.abs(ey - y).max(); y, cv = ey, new_cv; self.history_.append(float(delta))
            if delta < 1e-3: break
        self.cv = cv
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds demand_est (censoring-aware), demand_naive (= sold) and imputed flag. Frozen model: safe to apply to later data."""
        out = add_calendar_cols(df, self.cfg).reset_index(drop=True)
        mu = np.maximum(self.ridge.predict(_design(out, self.cfg)), 5.0)
        sig = out.item_id.map(self.cv).values * mu
        sold = out.units_sold.values.astype(float); a = (sold - mu) / sig
        lam = norm.pdf(a) / np.clip(norm.sf(a), 1e-9, None)
        cens = out.stockout_flag.values.astype(bool)
        out["demand_est"] = np.where(cens, np.maximum(sold, mu + sig * lam), sold)
        out["demand_naive"] = sold; out["imputed"] = cens; out["imp_mu"] = mu; out["imp_sig"] = sig
        out.loc[out.excluded != "", ["demand_est", "demand_naive"]] = np.nan
        return out

    def expected_mu(self, df):  # prior mean of demand from calendar alone (diagnostics)
        return np.maximum(self.ridge.predict(_design(add_calendar_cols(df, self.cfg), self.cfg)), 5.0)

# ---------------------------------------------------------------- features
FEAT_LAGS = ["lag1", "lag_same_dow", "same_dow_mean3", "roll6"]

def build_features(panel: pd.DataFrame, cfg: dict, target_col="demand_est") -> pd.DataFrame:
    """Strictly past-only features.  `panel` may contain future rows (target NaN).  Excluded days stay NaN so they never leak as history."""
    p = add_calendar_cols(panel, cfg) if "dow_0" not in panel else panel.copy()
    wide = p.groupby(["service_date", "item_id"])[target_col].first().unstack("item_id")   # keeps all-NaN (future) dates
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D"); wide = wide.reindex(full)
    lag1 = wide.ffill().shift(1)
    l7, l14, l21 = wide.shift(7), wide.shift(14), wide.shift(21)
    mean3 = pd.concat([l7.stack(), l14.stack(), l21.stack()], axis=1).mean(axis=1).unstack().reindex(full)
    roll6 = wide.rolling(7, min_periods=1).mean().shift(1)
    expm = wide.expanding(min_periods=1).mean().shift(1)
    def pick(w, name):
        s = w.stack(); s.name = name; s.index.names = ["service_date", "item_id"]; return s.rename(name)
    feats = pd.concat([pick(lag1, "lag1"), pick(l7, "lag_same_dow"), pick(mean3, "same_dow_mean3"), pick(roll6, "roll6"), pick(expm, "item_expmean")], axis=1)
    p = p.merge(feats.reset_index(), on=["service_date", "item_id"], how="left")
    p["has_dow_history"] = p.same_dow_mean3.notna()
    ref = p.roll6.fillna(p.item_expmean)
    p["lag_same_dow"] = p.lag_same_dow.fillna(p.same_dow_mean3).fillna(ref)
    p["same_dow_mean3"] = p.same_dow_mean3.fillna(ref)
    p["roll6"] = p.roll6.fillna(p.item_expmean)
    p["lag1"] = p.lag1.fillna(p.roll6)
    return p

def usable(p: pd.DataFrame) -> pd.Series:
    return p[FEAT_LAGS].notna().all(axis=1) & p.has_dow_history & (p.excluded == "")
