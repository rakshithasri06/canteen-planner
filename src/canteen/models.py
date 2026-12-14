"""T4: baselines + ML candidates, reproducible split, logged experiments, calibrated per-item uncertainty, saved model version.

Candidates   naive_last_week | rolling_mean (seasonal baselines)  ridge_log | gbm_log | blend (ML)
Target       censoring-aware demand estimate (or raw sold for the 'naive' ablation)
Uncertainty  empirical ratio distribution r = demand / forecast, collected from ROLLING-ORIGIN out-of-fold forecasts (split-conformal style).
"""
from __future__ import annotations
import json, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from scipy.stats import truncnorm
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from .config import MODELS, EXPS, load_config, DOW
from .demand import CensoredDemandImputer, build_features, usable, add_calendar_cols, CAL_FLAGS, FEAT_LAGS

MODEL_NAMES = ["naive_last_week", "rolling_mean", "ridge_log", "ridge_log_a0.3", "ridge_log_a3", "gbm_log", "blend"]

# ------------------------------------------------------------------ design matrices
def _logs(p): return np.log1p(p[FEAT_LAGS].values.astype(float))

def ridge_X(p, cfg):
    items = [f"item_{i['item_id']}" for i in cfg["items"]]; cols = [p[items].values.astype(float)]
    cols += [p[[f"dow_{i}" for i in range(6)]].values.astype(float), p[CAL_FLAGS].values.astype(float), _logs(p)]
    for it in items: cols.append(p[CAL_FLAGS].values * p[[it]].values)
    return np.hstack(cols)

def gbm_X(p, cfg):
    items = [f"item_{i['item_id']}" for i in cfg["items"]]
    return np.hstack([p[items].values.astype(float), p[["dow", "price_tier"]].values.astype(float), p[CAL_FLAGS].values.astype(float), _logs(p)])

class _Model:
    def __init__(self, name, cfg, seed=0):
        self.name, self.cfg, self.seed = name, cfg, seed; self.m = {}
    def fit(self, p, y):
        ly = np.log1p(y)
        if self.name.startswith("ridge_log") or self.name == "blend":
            alpha = float(self.name.split("_a")[1]) if "_a" in self.name else 1.0
            self.m["ridge"] = Ridge(alpha=alpha).fit(ridge_X(p, self.cfg), ly)
        if self.name in ("gbm_log", "blend"):
            self.m["gbm"] = GradientBoostingRegressor(n_estimators=250, learning_rate=0.04, max_depth=3, subsample=0.8,
                                                      min_samples_leaf=5, random_state=self.seed).fit(gbm_X(p, self.cfg), ly)
        return self
    def predict(self, p):
        if self.name == "naive_last_week": return p.lag_same_dow.values.astype(float)
        if self.name == "rolling_mean": return p.same_dow_mean3.values.astype(float)
        outs = []
        if "ridge" in self.m: outs.append(np.expm1(self.m["ridge"].predict(ridge_X(p, self.cfg))))
        if "gbm" in self.m: outs.append(np.expm1(self.m["gbm"].predict(gbm_X(p, self.cfg))))
        return np.maximum(np.mean(outs, axis=0), 1.0)

# ------------------------------------------------------------------ forecaster
class Forecaster:
    """Imputer + model + calibrated residual distribution; one object = one saved model version."""
    def __init__(self, cfg, model_name="ridge_log", censor_aware=True, seed=0):
        self.cfg, self.model_name, self.censor_aware, self.seed = cfg, model_name, censor_aware, seed
        self.imputer = None; self.model = None; self.ratio = {}; self.cutoff = None; self.meta = {}

    # ---- panel preparation (frozen imputer => later days never influence earlier estimates)
    def _panel(self, ledger):
        if self.censor_aware: p = self.imputer.transform(ledger)
        else:
            p = add_calendar_cols(ledger, self.cfg).reset_index(drop=True); p["demand_est"] = p.units_sold.astype(float); p["demand_naive"] = p.demand_est; p["imputed"] = False
            p.loc[p.excluded != "", ["demand_est", "demand_naive"]] = np.nan
        return build_features(p, self.cfg)

    def fit(self, ledger: pd.DataFrame, cutoff):
        self.cutoff = pd.Timestamp(cutoff); train_led = ledger[ledger.service_date <= self.cutoff]
        if self.censor_aware: self.imputer = CensoredDemandImputer(self.cfg).fit(train_led)
        feat = self._panel(ledger); ok = usable(feat) & (feat.service_date <= self.cutoff) & feat.demand_est.notna()
        tr = feat[ok]; self.model = _Model(self.model_name, self.cfg, self.seed).fit(tr, tr.demand_est.values)
        self._calibrate(feat[ok])
        dh = hashlib.sha1(pd.util.hash_pandas_object(train_led[["service_date", "item_id", "units_sold", "units_prepared", "stockout_flag"]].reset_index(drop=True)).values.tobytes()).hexdigest()[:8]
        self.meta = dict(model=self.model_name, censor_aware=self.censor_aware, cutoff=str(self.cutoff.date()), n_train=int(ok.sum()),
                         seed=self.seed, data_hash=dh, imputer_cv=getattr(self.imputer, "cv", {}), trained_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        return self

    def _calibrate(self, tr, k_draws=8):
        """Rolling-origin out-of-fold ratios r = demand/forecast, per item (pooled fallback).
        Censored rows are MULTIPLY IMPUTED: demand ~ TruncNormal(mu, sigma, lower=sold) (k draws), so the ratio distribution keeps the
        uncertainty about hidden demand instead of collapsing it to the conditional mean (which made P10-P90 too narrow)."""
        res = []; weeks = sorted(tr.week_idx.unique()); min_rows = 40; rng = np.random.default_rng(self.seed + 7)
        for w in weeks:
            fit_rows = tr[tr.week_idx < w]; te = tr[tr.week_idx == w]
            if len(fit_rows) < min_rows or te.empty: continue
            pred = np.maximum(_Model(self.model_name, self.cfg, self.seed).fit(fit_rows, fit_rows.demand_est.values).predict(te), 1.0)
            for i, (_, r) in enumerate(te.iterrows()):
                if self.censor_aware and bool(r.get("imputed", False)) and np.isfinite(r.get("imp_sig", np.nan)):
                    a_ = (r.units_sold - r.imp_mu) / r.imp_sig; d = truncnorm.rvs(a_, np.inf, loc=r.imp_mu, scale=r.imp_sig, size=k_draws, random_state=rng)
                    d = np.minimum(d, 3 * max(r.units_sold, 1.0))
                else: d = np.full(k_draws, r.demand_est)
                res.append(pd.DataFrame({"item_id": r.item_id, "r": d / pred[i]}))
        if not res: raise ValueError("Not enough history to calibrate uncertainty (need >= 3 weeks of usable rows).")
        R = pd.concat(res); self.pooled = R.r.values; self.n_oof = int(len(R) / k_draws)
        mn = self.cfg["global"]["min_residual_samples"] * k_draws
        self.ratio = {i: (R[R.item_id == i].r.values if (R.item_id == i).sum() >= mn else self.pooled) for i in {it["item_id"] for it in self.cfg["items"]}}

    def predict(self, feat_rows: pd.DataFrame) -> np.ndarray:
        return self.model.predict(feat_rows)

    def ratio_for(self, item): return self.ratio.get(item, self.pooled)

    def features(self, ledger): return self._panel(ledger)

    def save(self, tag="dev"):
        MODELS.mkdir(parents=True, exist_ok=True)
        ver = hashlib.sha1(json.dumps({k: v for k, v in self.meta.items() if k not in ("trained_at", "version", "path")}, sort_keys=True, default=str).encode()).hexdigest()[:8]
        path = MODELS / f"forecaster_{tag}_{self.model_name}_{ver}.joblib"; self.meta["version"] = ver; self.meta["path"] = path.name
        joblib.dump(self, path)
        (MODELS / f"latest_{tag}.json").write_text(json.dumps(self.meta, indent=2, default=str)); return path

def load_forecaster(tag="deploy") -> Forecaster:
    meta = MODELS / f"latest_{tag}.json"
    if not meta.exists(): raise FileNotFoundError(f"No saved '{tag}' model. Run `python scripts/run_pipeline.py` (or `python -m canteen.cli train`) first.")
    return joblib.load(MODELS / json.loads(meta.read_text())["path"])

# ------------------------------------------------------------------ evaluation
def evaluate_rows(df: pd.DataFrame, pred_col="pred", truth_col=None):
    """Observable metrics (work on real data) and, for synthetic data, metrics against the hidden true demand.
    CMAE = censoring-aware MAE: uncensored rows |pred-sold|; censored rows only penalised when pred < sold (the known lower bound)."""
    d = df.copy(); unc = d.stockout_flag == 0
    e_unc = (d.loc[unc, pred_col] - d.loc[unc, "units_sold"])
    under = (d.loc[~unc, "units_sold"] - d.loc[~unc, pred_col]).clip(lower=0)
    out = dict(n=len(d), n_uncensored=int(unc.sum()), MAE_uncensored=float(e_unc.abs().mean()),
               WAPE_uncensored=float(e_unc.abs().sum() / d.loc[unc, "units_sold"].sum()), bias_uncensored=float(e_unc.mean()),
               CMAE=float((e_unc.abs().sum() + under.sum()) / len(d)), censored_lower_bound_violation_rate=float((under > 0).mean()) if (~unc).any() else 0.0)
    if truth_col and truth_col in d:
        e = d[pred_col] - d[truth_col]
        out.update(MAE_truth=float(e.abs().mean()), WAPE_truth=float(e.abs().sum() / d[truth_col].sum()), bias_truth=float(e.mean()),
                   RMSE_truth=float(np.sqrt((e ** 2).mean())))
    return out

def subset_errors(df, pred_col="pred", truth_col=None):
    """T5: errors by data subset (item, weekday, day type, event, rain, censored)."""
    d = df.copy(); err = (d[pred_col] - d[truth_col]) if truth_col else (d[pred_col] - d["demand_est"])
    d["abs_err"] = err.abs(); d["err"] = err; d["weekday"] = d.dow.map(lambda i: DOW[i])
    d["event"] = np.where(d.event_flag == 1, "event day", "no event"); d["rain"] = np.where(d.rain_flag == 1, "rain", "dry")
    d["censored"] = np.where(d.stockout_flag == 1, "stocked-out (censored)", "uncensored")
    rows = []
    for col in ["item_id", "weekday", "day_type", "event", "rain", "censored"]:
        g = d.groupby(col).agg(n=("abs_err", "size"), MAE=("abs_err", "mean"), bias=("err", "mean"), mean_demand=((truth_col or "demand_est"), "mean"))
        g["WAPE"] = g.MAE / g.mean_demand; g = g.reset_index().rename(columns={col: "level"}); g.insert(0, "subset", col); rows.append(g)
    return pd.concat(rows, ignore_index=True)

def log_experiment(name, settings, metrics, path=None):
    EXPS.mkdir(parents=True, exist_ok=True); path = path or EXPS / "experiment_log.jsonl"
    rec = dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), experiment=name, settings=settings, metrics=metrics)
    with open(path, "a") as f: f.write(json.dumps(rec, default=float) + "\n")

def split_dates(cfg):
    s = pd.Timestamp(cfg["start_date"]); sp = cfg["split"]
    tr_end = s + pd.Timedelta(days=7 * sp["train_weeks"] - 1); va_end = tr_end + pd.Timedelta(days=7 * sp["val_weeks"])
    ho_end = va_end + pd.Timedelta(days=7 * sp["holdout_weeks"])
    return dict(train_end=tr_end, val_start=tr_end + pd.Timedelta(days=1), val_end=va_end, hold_start=va_end + pd.Timedelta(days=1), hold_end=ho_end)

def attach_truth(feat: pd.DataFrame):
    from .config import TRUTH
    p = TRUTH / "true_demand.csv"
    if not p.exists(): return feat.assign(true_demand=np.nan)
    t = pd.read_csv(p, parse_dates=["service_date"])[["service_date", "item_id", "true_demand"]]
    return feat.merge(t, on=["service_date", "item_id"], how="left")

def run_model_selection(ledger, cfg, log=True):
    """Fit every candidate on TRAIN, score on VALIDATION (hold-out weeks untouched). Selection uses the observable CMAE metric only."""
    sd = split_dates(cfg); rows = []; fitted = {}
    for ca in (True, False):
        for name in MODEL_NAMES:
            if not ca and name not in ("ridge_log",): continue       # ablation: raw-sold target (no censoring handling)
            f = Forecaster(cfg, name, censor_aware=ca, seed=cfg["seed"]).fit(ledger, sd["train_end"])
            feat = attach_truth(f.features(ledger)); va = feat[usable(feat) & (feat.service_date >= sd["val_start"]) & (feat.service_date <= sd["val_end"])].copy()
            va["pred"] = f.predict(va); m = evaluate_rows(va, "pred", "true_demand" if va.true_demand.notna().all() else None)
            m.update(model=name, censor_aware=ca); rows.append(m); fitted[(name, ca)] = f
            if log: log_experiment("model_selection_val", dict(model=name, censor_aware=ca, train_end=str(sd["train_end"].date()), val=f"{sd['val_start'].date()}..{sd['val_end'].date()}", seed=cfg["seed"]), m)
    res = pd.DataFrame(rows); cand = res[res.censor_aware]
    best = cand.sort_values("CMAE").iloc[0].model
    return res, best
