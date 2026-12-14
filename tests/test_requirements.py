"""Requirement-to-test mapping (see docs/traceability.md).  Run: pytest tests/ -v | tee evidence/pytest_log.txt
Needs artefacts from `python scripts/run_pipeline.py` for the results-based tests."""
import json, hashlib, copy
from pathlib import Path
import numpy as np, pandas as pd, pytest
from canteen import policy as P
from canteen.config import load_config, RAW, REPORTS, ROOT, with_overrides
from canteen.ledger import load_raw, clean, reconcile, flag_censoring, apply_corrections, load_corrections, build_ledger
from canteen.demand import CensoredDemandImputer
from canteen.models import Forecaster, split_dates, evaluate_rows
from canteen.recommend import Planner, PlannerError
from canteen.eda import check_no_leakage
from canteen import evidence as EV
from canteen.cli import main as cli_main

cfg = load_config()
@pytest.fixture(scope="module")
def ledger(): return build_ledger(write=False)[0]
@pytest.fixture(scope="module")
def R(): return json.loads((REPORTS / "results.json").read_text())
@pytest.fixture(scope="module")
def planner(ledger):
    sd = split_dates(cfg); fc = Forecaster(cfg, "ridge_log_a3", True, cfg["seed"]).fit(ledger, sd["val_end"]); return Planner(cfg=cfg, ledger=ledger, forecaster=fc)

# ---------------- T2 / FR-01
def test_FR01_raw_file_is_never_modified():
    p = RAW / "canteen_log.csv"; h = hashlib.sha1(p.read_bytes()).hexdigest(); build_ledger(write=False); assert hashlib.sha1(p.read_bytes()).hexdigest() == h

def test_FR01_reconciliation_flags_unexplained_residual(ledger):
    chk = ledger.units_prepared - ledger.units_sold - ledger.leftover_units - ledger.other_disposal_units
    ok = ledger.ledger_status.isin(["OK", "MISSING_LEFTOVER"])
    assert (chk[ok] == 0).all(), "OK rows must satisfy prepared = sold + leftover + documented disposal"
    assert ledger[~ok].ledger_status.isin(["UNEXPLAINED_SHRINKAGE", "UNEXPLAINED_EXCESS"]).all() and (ledger[~ok].residual_units != 0).all()

def test_FR01_documented_disposal_is_not_flagged():
    df = pd.DataFrame(dict(units_prepared=[100], units_sold=[80], leftover_units=[15], other_disposal_units=[5], sellout_hour=[np.nan]))
    assert reconcile(df).ledger_status.iloc[0] == "OK"

def test_T2_schema_cleaning_logged():
    _, log = clean(load_raw(), cfg); assert {"item_id casing/whitespace", "non-ISO date format", "duplicate (date,item) rows"} <= set(log.issue)

# ---------------- T3
def test_T3_leakage_check_passes(ledger): assert check_no_leakage(ledger, cfg, n_trials=3)[0]
def test_T3_splits_are_chronological_and_disjoint():
    s = split_dates(cfg); assert s["train_end"] < s["val_start"] <= s["val_end"] < s["hold_start"] <= s["hold_end"]
def test_T3_truth_never_in_feature_path():
    for f in ("demand.py", "ledger.py", "models.py"):
        src = (ROOT / "src" / "canteen" / f).read_text()
        if f == "models.py": assert "true_demand" not in src.split("def attach_truth")[0].split("class Forecaster")[1], "Forecaster must not touch true_demand"
        else: assert "true_demand" not in src

# ---------------- FR-02 / FR-03
def test_FR02_model_beats_baselines_on_validation():
    s = pd.read_csv(REPORTS / "model_selection_validation.csv"); s = s[s.censor_aware]
    assert s[~s.model.isin(["naive_last_week", "rolling_mean"])].CMAE.min() < s[s.model.isin(["naive_last_week", "rolling_mean"])].CMAE.min()

def test_FR03_censored_demand_never_below_sold(ledger):
    p = CensoredDemandImputer(cfg).fit(ledger).transform(ledger); c = p[(p.imputed) & (p.excluded == "")]; assert (c.demand_est >= c.units_sold - 1e-9).all() and len(c) > 20

def test_FR03_newsvendor_quantity_monotone_in_critical_ratio():
    it = cfg["items"][0]; ratio = np.random.default_rng(0).lognormal(0, .25, 500); q = [P.newsvendor_qty(100, ratio, with_overrides(cfg, penalty_mult=m)["items"][0], m) for m in (0, 1, 2, 4)]
    assert q == sorted(q) and q[-1] > q[0]

def test_FR03_quantity_respects_capacity():
    it = dict(cfg["items"][0]); it["max_capacity"] = 50; assert P.newsvendor_qty(500, np.ones(100), it) == 50

# ---------------- FR-04
def test_FR04_three_policies_simulated(R):
    assert {"A_manager_as_logged", "B_forecast_mean", "C_cost_optimal"} <= {r["policy"] for r in R["policy_rolling"]} and all("waste_cost" in r and "lost_cost" in r for r in R["policy_holdout"])

def test_FR04_cost_optimal_beats_manager_with_positive_ci(R):
    assert R["saving_rolling"]["ci_low"] > 0, "rolling backtest saving vs manager must be statistically positive"

def test_FR04_ignoring_censoring_is_worse_than_aware(R):
    assert R["saving_rolling_naive_model"]["mean_saving_per_day"] < R["saving_rolling"]["mean_saving_per_day"]

# ---------------- FR-05 / T6
def test_FR05_intervals_ordered_and_probabilities_valid(planner):
    r = planner.recommend("2026-10-05", log_overrides=False); assert (r.p10 <= r.p50).all() and (r.p50 <= r.p90).all() and r.stockout_prob.between(0, 1).all()

def test_FR05_override_requires_reason_and_is_logged(planner, tmp_path, monkeypatch):
    import canteen.recommend as rec; monkeypatch.setattr(rec, "REPORTS", tmp_path)
    with pytest.raises(PlannerError): planner.recommend("2026-10-05", overrides={"samosa": 100}, reason="")
    r = planner.recommend("2026-10-05", overrides={"samosa": 100}, reason="test"); assert (tmp_path / "override_log.csv").exists() and r.loc[r.item_id == "samosa", "final_qty"].iloc[0] == 100

def test_FR05_override_validation(planner):
    for bad in ({"nope": 5}, {"samosa": -1}, {"samosa": 10_000}, {"samosa": 2.5}):
        with pytest.raises(PlannerError): planner.recommend("2026-10-05", overrides=bad, reason="x", log_overrides=False)

def test_T6_graceful_errors():
    assert cli_main(["recommend", "--date", "2026-10-11"]) == 2 and cli_main(["recommend", "--date", "garbage"]) == 2

# ---------------- NFR
def test_NFR01_constraints_checked_and_violations_detected(planner):
    plan = planner.recommend("2026-10-05", log_overrides=False); assert plan.attrs["violations"] == []
    bad = copy.deepcopy(cfg); bad["items"][0]["shelf_life_hours"] = 1; assert any("shelf life" in v for v in P.check_constraints(plan, bad))
    over = plan.copy(); over.loc[0, "final_qty"] = 10_000; assert any("capacity" in v for v in P.check_constraints(over, cfg))

def test_NFR02_costs_assumptions_horizon_declared(planner):
    r = planner.recommend("2026-10-05", log_overrides=False); assert "unit_cost" in r.attrs["declaration"] and r.attrs["horizon"]
    assert "Assumptions every savings figure inherits" in (REPORTS / "cost_assumption_sheet.md").read_text()

def test_NFR03_closure_day_is_excluded_and_changes_training(ledger):
    assert (ledger.excluded == "closure").sum() == len(cfg["items"])
    raw_led = apply_corrections(ledger, pd.DataFrame(columns=["service_date", "action", "item_id", "note", "approved_by"]))
    sd = split_dates(cfg); a = Forecaster(cfg, "ridge_log", True, 0).fit(ledger, sd["val_end"]); b = Forecaster(cfg, "ridge_log", True, 0).fit(raw_led, sd["val_end"])
    assert a.meta["n_train"] < b.meta["n_train"]

# ---------------- acceptance tests
def test_AT01_best_seller_sells_out_early(ledger): r = EV.at01_best_seller_sells_out_early(ledger, cfg, "ridge_log_a3", write=False); assert r["passed"], r
def test_AT02_event_cancelled(ledger): r = EV.at02_event_cancelled(ledger, cfg, "ridge_log_a3", write=False); assert r["passed"], r
def test_AT03_penalty_change(ledger): r = EV.at03_penalty_change(ledger, cfg, "ridge_log_a3", write=False); assert r["passed"], r

# ---------------- CP-2 / provenance
def test_CP2_no_fabricated_observed_sales():
    assert set(load_raw().source.unique()) == {"SYNTHETIC"}
    m = json.loads((RAW.parent / "source_manifest.json").read_text()); assert "NONE SHIPPED" in m["observed_data_status"]
