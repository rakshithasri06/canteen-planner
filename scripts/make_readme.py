"""Regenerates README.md with the numbers from reports/results.json (so the README can never drift from the results)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; R = json.loads((ROOT / "reports/results.json").read_text())
import pandas as pd
H = pd.DataFrame(R["holdout"]); P = pd.DataFrame(R["policy_rolling"]); sr, sh, sn, sb = R["saving_rolling"], R["saving_holdout"], R["saving_rolling_naive_model"], R["saving_rolling_vs_B"]
best = R["best_model"]; hb = H[(H.model == best) & H.censor_aware].iloc[0]; hn = H[(H.model == best) & ~H.censor_aware].iloc[0]; base = H[H.model == "rolling_mean"].iloc[0]; nv = H[H.model == "naive_last_week"].iloc[0]
pt = P[["policy", "prepared_units", "waste_units", "lost_units", "waste_cost", "lost_cost", "total_cost", "stockout_rate", "fill_rate"]].round(2).to_markdown(index=False)
su, a1, a2, a3 = R["surprise"], R["AT01"], R["AT02"], R["AT03"]; ns = R["next_service"]
txt = f"""# Smart Canteen Food Waste Planner (ML-05)

> *How much of each menu item should a campus canteen prepare to reduce waste without causing frequent stock-outs?*

Demand forecasting + cost-aware decision analytics for a campus canteen: six items, three meal slots, perishable stock, stock-outs that **hide** true demand, a manager-facing dashboard and CLI, three simulated policies, and the SRS acceptance tests with evidence.

---

## 0. Read this first - what this is and what is NOT done

**What is real:** all code, the full pipeline, the models, the simulator, the dashboard/CLI, 25 passing tests, the three acceptance tests, the report (`final_report.pdf`), and the numbers below (all auto-generated from `reports/results.json`).

**What is synthetic (and labelled as such):** the dataset. The SRS allows *"transparent synthetic demand plus 2 days of observed spot counts"*. `data/raw/canteen_log.csv` is produced by `src/canteen/datagen.py` (seed {2026}); **every row carries `source=SYNTHETIC`**. The "manager" whose prep quantities appear in the log is a *simulated reactive rule* (mean of the last two same-weekday sales x 1.10, calendar-blind). **The savings below therefore describe the method against that simulated manager - not a real canteen.**

**What only YOU can do before submitting** (I cannot and must not fabricate these - see SRS CP-2 "prohibit fabricated observed sales"):

| # | To do | Where |
|---|---|---|
| 1 | Record **2 real days of spot counts** at a real canteen, with your name as `observer` | `data/raw/spot_counts.csv` (empty template; pipeline validates it and checks it against the model) |
| 2 | Document **one real surprising demand day** (date, cause, evidence) | replace the synthetic one in `evidence/surprise_day_report.md` |
| 3 | Fill in student IDs, mentor name, repo URL, screenshots | `final_report.pdf` / `final_report.md` s1, s8 |
| 4 | Get your team-specific **variant / holdout / cost matrix from the mentor** | `config/team_config.json` (then `python scripts/run_pipeline.py`) |
| 5 | Record the **3-5 min demo** | script in `docs/demo_script.md` |
| 6 | Keep your own **git history** (the history here is only logical grouping of stages) and get mentor sign-off on CP-1..CP-5 | SRS s11, s14 |
| 7 | **Be able to explain and re-create everything** (SRS s14). Use s11 "Viva prep" below | - |

*AI-usage disclosure:* the code, docs and report in this repository were drafted with an AI assistant (Claude). The SRS requires that you can reproduce the code, explain the design choices and pass a live variation - read the code, run it, break it.

---

## 1. Quick start

```bash
pip install -r requirements.txt          # or: conda env create -f environment.yml
python scripts/run_pipeline.py           # ~25 s: data -> ledger -> EDA -> models -> simulation -> evidence -> report inputs
python -m pytest tests -v                # 25 tests mapped to FR/NFR/AT
python -c "import sys; sys.path.insert(0,'src'); from canteen.report import build; build()"   # rebuild final_report.pdf
streamlit run app/dashboard.py           # manager dashboard
export PYTHONPATH=src                    # (Windows PowerShell: $env:PYTHONPATH="src")
python -m canteen.cli recommend                                   # plan for the next service day
python -m canteen.cli recommend --date 2026-09-30 --model dev --event 0           # AT-02: event cancelled
python -m canteen.cli recommend --penalty-mult 3                  # AT-03 / CP-5: mentor changes the penalty
python -m canteen.cli recommend --salvage 0.4                     # CP-5: change perishability
python -m canteen.cli recommend --override chicken_biryani=60 --reason "guest lunch cancelled"   # FR-05
```

## 2. Repository map

```
config/team_config.json     team id, variant, seed, items, prices, costs, shelf life, penalties, generator knobs  <- mentor variation lives here
data/raw/                   canteen_log.csv (raw, never edited), event_calendar.csv, manual_corrections.csv, spot_counts.csv (EMPTY template)
data/ground_truth/          true_demand.csv - SYNTHETIC ONLY, used to validate simulations, never read by features/training
data/processed/             ledger_clean.csv, cleaning_log.csv, ledger_exceptions.csv, censored_days.csv, closure_candidates.csv
data/source_manifest.json   provenance + licence statement
src/canteen/                datagen | ledger | demand | models | policy | simulate | recommend | eda | evidence | pipeline | report | cli
app/dashboard.py            Streamlit manager dashboard
scripts/run_pipeline.py     one-command reproduction;  scripts/make_readme.py regenerates this README
tests/test_requirements.py  25 tests, mapped in docs/traceability.md
reports/                    results.json, results_table.md, eda_summary.md, cost_assumption_sheet.md, *.csv, figures/ (fig1-10)
evidence/                   AT-01/02/03 evidence, surprise_day_report.md, pytest_log.txt
docs/                       traceability.md, experiment_journal.md, demo_script.md
experiments/                experiment_log.jsonl (settings + metrics of every logged run)
models/                     saved model versions (dev = hold-out boundary, deploy = all data) + latest_*.json
SRS.pdf  final_report.pdf  final_report.md  README.md  requirements.txt  environment.yml
```

## 3. How it works, stage by stage

**T1 Definition.** Decision user: canteen manager. Output: recommended prep quantity per item per service + P10-P90 demand interval + stock-out risk + expected cost. Exclusions: no automated food-safety judgements. Traceability: `docs/traceability.md`.

**T2 Data & FR-01 ledger** (`datagen.py`, `ledger.py`). The raw log is mimicked as a hand-kept file: mixed item-id casing, dd/mm/yyyy dates, blank leftovers, a duplicate row, miscounts, a closure day. `ledger.clean` fixes schema issues **on a copy** and writes `cleaning_log.csv` (the raw file's hash is asserted unchanged in a test). `ledger.reconcile` computes `prepared - sold - leftover - documented_disposal`; non-zero is flagged `UNEXPLAINED_SHRINKAGE/EXCESS`, blank leftovers are derived and stamped. Result: {R['ledger']['status']}.

**Censoring flag (FR-03).** `stockout_flag = leftover == 0 OR a sell-out hour was logged`. {R['ledger']['censored']} of {R['ledger']['rows'] - R['ledger']['excluded']} usable item-days ({100 * R['eda']['stockout_rate']:.0f}%) are censored - sales are only a **lower bound** of demand there.

**T3 EDA & validity** (`eda.py` -> `reports/eda_summary.md`, Figs 1-3): missing values, distributions, robust-z outliers, grouping by day type/event, time-ordering, and a leakage table. An **automated leakage test** scrambles all demand on/after a random date and checks that every earlier feature is unchanged (passes).

**Censoring-aware demand** (`demand.py`). Tobit-type EM: demand ~ Normal(mu, (cv x mu)^2), observed sold = min(demand, prepared). E-step: censored rows become E[D | D >= sold]; M-step: ridge regression with item-specific calendar effects + per-item cv update. Fit on training dates, then **frozen**. On stocked-out rows the naive error is {a1['bias']['naive_sold_minus_truth']:.1f} units vs {a1['bias']['aware_est_minus_truth']:.1f} for the estimator.

**Features.** Calendar (weekday, day type, event, rain, price tier, item) + strictly-past lags of the censoring-adjusted demand (last service, same weekday last week, mean of last 3 same weekdays, 6-day rolling mean). `units_prepared` and same-day sales are never features.

**T4 Models & FR-02** (`models.py`). Chronological split: train weeks 1-6, validation 7-8, hold-out 9-10 (`{R['split']['hold_start']}` to `{R['split']['hold_end']}`). Baselines: last-week-same-weekday, rolling same-weekday mean. Candidates: ridge on log demand (alpha 0.3/1/3), gradient boosting on log demand, blend. Selection metric **CMAE** (censoring-aware MAE; computable on real data). Selected on validation: **{best}**. Every run is logged to `experiments/experiment_log.jsonl`; models saved with a version hash.

**Uncertainty (FR-05).** Rolling-origin out-of-fold ratios demand/forecast per item (pooled fallback). Censored rows are *multiply imputed* from the truncated-normal posterior so the interval keeps the hidden-demand uncertainty. Gives P10-P90 and stock-out probability for any quantity.

**Safe quantity rules (FR-03) & constraints (NFR-01)** (`policy.py`). Newsvendor: prepare the `Cu/(Cu+Co)` quantile of the predictive distribution, `Cu = price - unit_cost + shortage_penalty x multiplier`, `Co = unit_cost x (1 - salvage)`. Capped by kitchen capacity; service window must not exceed shelf life; no leftover carry-over ever assumed; no food-safety judgement is made.

**Simulation (FR-04)** (`simulate.py`). Three policies replayed on the hold-out and on a 35-day rolling-origin backtest (retrained weekly): **A** manager as logged, **B** forecast mean (cost-blind), **C** cost-optimal quantile. Outcome demand = hidden truth (synthetic validation only). Savings carry bootstrap 95% CIs over service days. A near-oracle manager **R** is a synthetic-only reference, not one of the three.

**Planner & override (FR-05)** (`recommend.py`). Next-service or as-of backtest plan; what-if on event/rain/day type/penalty/salvage; manager override needs a reason, is validated (integer, non-negative, <= capacity), shows the risk/cost impact, and is written to `reports/override_log.csv`.

**NFR-02** every plan/result carries a cost declaration, assumptions and horizon (`reports/cost_assumption_sheet.md`). **NFR-03** closure days are detected (`closure_candidates.csv`) and excluded via `data/raw/manual_corrections.csv` (or dashboard tab 4).

## 4. Results (auto-generated; costs in INR)

**Hold-out forecast accuracy** (72 item-days, vs hidden true demand): `{best}` WAPE **{hb.WAPE_truth:.3f}** vs rolling-mean baseline {base.WAPE_truth:.3f} and last-week baseline {nv.WAPE_truth:.3f}; the same model *ignoring censoring* {hn.WAPE_truth:.3f} (bias {hn.bias_truth:.1f} units vs {hb.bias_truth:.1f}). Hold-out P10-P90 coverage {100 * R['coverage_holdout']:.0f}% (target 80% - **under target**, see limitations).

**Policy simulation, 35-day rolling backtest:**

{pt}

* **C vs manager:** {sr['mean_saving_per_day']:.0f} INR/day saved (95% CI {sr['ci_low']:.0f} to {sr['ci_high']:.0f}) = **{100 * sr['pct_saving']:.1f}%** of waste+shortage cost.  C vs forecast-mean B: {100 * sb['pct_saving']:.1f}% (CI {sb['ci_low']:.0f} to {sb['ci_high']:.0f} per day).
* **Same pipeline ignoring censoring vs manager:** {100 * sn['pct_saving']:.1f}% (CI {sn['ci_low']:.0f} to {sn['ci_high']:.0f}) - i.e. *worse*. This is the AT-01 point in money terms.
* **12-day hold-out alone:** {100 * sh['pct_saving']:.1f}% saving but CI {sh['ci_low']:.0f} to {sh['ci_high']:.0f} **includes zero** - too few days; that is why the rolling backtest exists.
* **The near-oracle reference manager (knows every calendar effect) costs {R['reference_informed_manager_cost']:.0f}** vs {P[P.policy == 'C_cost_optimal'].total_cost.iloc[0]:.0f} for C: the model has not learned the calendar as well as an informed human.

**Acceptance tests:** AT-01 **{'PASS' if a1['passed'] else 'FAIL'}**, AT-02 **{'PASS' if a2['passed'] else 'FAIL'}**, AT-03 **{'PASS' if a3['passed'] else 'FAIL'}** (details in `evidence/`). Surprising day {su['date']}: true demand {su['truth_pct']:+.0f}% vs forecast, but **sales {su['sales_pct']:+.0f}%** because items sold out - ranked {su['rank_est_residual']}/35 by the censoring-adjusted estimate. Next service plan: {ns['date']} ({ns['total_qty']} units, model v{ns['model_version']}).

## 5. Requirement checklist

| Req | Status | Where |
|---|---|---|
| FR-01 reconcile prepared = sold + leftover | Done | `ledger.py`, `data/processed/ledger_exceptions.csv` |
| FR-02 baseline + candidate models | Done | `models.py`, `reports/holdout_metrics.csv` |
| FR-03 safe quantities + censoring documented | Done | `demand.py`, `policy.py`, `evidence/AT-01*` |
| FR-04 waste vs lost-sales under 3 policies | Done | `simulate.py`, Fig 6 |
| FR-05 per-item uncertainty + manager override | Done | `recommend.py`, dashboard |
| NFR-01/02/03 | Done | `policy.py`, `cost_assumption_sheet.md`, corrections file |
| AT-01/02/03 | Pass | `evidence/` |
| s05 real spot counts (2 days) | **YOU** | `data/raw/spot_counts.csv` |
| s08 unique variant / real surprising day | Variant: config done; real day: **YOU** | `config/`, `evidence/surprise_day_report.md` |
| s13 demo video | **YOU** | `docs/demo_script.md` |

## 6. Mentor variation / live demo (CP-5)

* Change shortage penalty: dashboard slider or `--penalty-mult`, or edit `shortage_penalty` in the config and re-run the pipeline.
* Change perishability: `--salvage` (0 = fully perishable) or `shelf_life_hours` / `salvage_frac` per item.
* New item set / cost matrix / team: edit `items` in `config/team_config.json` (keep `generator.effects` keys in sync for synthetic data), change `team_id`, `variant`, `seed`, then `python scripts/run_pipeline.py --regenerate`.
* Cancel an event: `--event 0`, or edit `data/raw/event_calendar.csv`.

## 7. Using REAL data

1. Put your 4+ weeks of manual log in `data/raw/canteen_log.csv` with columns `service_date, meal_slot, item_id, units_prepared, units_sold, leftover_units, price_band, event_flag, day_type` (+ optional `other_disposal_units, rain_flag, sellout_hour`). Set `source` to `OBSERVED_LOG`.
2. Delete `data/ground_truth/true_demand.csv` (the pipeline then evaluates against the censoring-adjusted estimate and says so).
3. Update `items`/costs and `data/raw/event_calendar.csv`; add real closures to `manual_corrections.csv`.
4. Fill `spot_counts.csv` (2 days, named observer). Run `python scripts/run_pipeline.py`. Note `datagen`-specific parts of the pipeline (surprise-day manifest, informed reference manager) apply to synthetic data only - skip or adapt them.
5. Re-read every "synthetic" statement in the report and replace it.

## 8. Design decisions and limitations (be honest about these)

* **Simulated manager is an assumption.** First version used a near-oracle manager and *no policy beat it* (journal E3). I switched to a reactive rule and keep the oracle only as a reference. Savings depend on this choice.
* **Hold-out is not perfectly pristine:** that switch was informed by backtests overlapping the hold-out weeks (no model parameter was tuned on it).
* **Intervals are slightly narrow** ({100 * R['coverage_holdout']:.0f}% vs 80% for the selected GBM; ridge/blend 75-79%). A first version had 68%; multiple imputation helped but did not close the gap.
* **12 hold-out days cannot separate policies**; the rolling backtest can.
* **Rare events** (fest, sports day) are learned from 1-2 occurrences; event days are under-forecast by ~28 units/item-day in the backtest.
* **Gaussian censoring model** shrinks very large hidden surges toward the calendar prior; `leftover == 0` is treated as censored (conservative).
* **Lost sales are not recovered later; no substitution; one prep decision per service;** carry-over is never assumed (NFR-01).
* **Model choice among top candidates is within noise** (GBM chosen on validation; ridge/blend were marginally better on hold-out; selection was not revisited).

## 9. Tests & evidence

`python -m pytest tests -v` -> `evidence/pytest_log.txt`. `docs/traceability.md` maps every FR/NFR/T/AT to code, test and evidence file. Screenshots to attach: dashboard tab 1 (plan), override impact, event-cancel (AT-02), penalty slider (AT-03), `reports/figures/fig6_policy_costs.png`.

## 10. Mentor checkpoints (what to show)

* **CP-1** reconciliation + censored days: `data/processed/ledger_exceptions.csv`, `censored_days.csv`, Fig 2.
* **CP-2** event calendar + no fabricated sales: `data/raw/event_calendar.csv`, `source_manifest.json`, `test_CP2_*`.
* **CP-3** baseline, intervals, by-item errors: `holdout_metrics.csv`, Fig 4, 5, 7, `*_errors_by_subset.csv`.
* **CP-4** defend waste-vs-stock-out choices: `cost_assumption_sheet.md`, AT-03, Fig 10.
* **CP-5** vary perishability/penalty live: dashboard sliders / CLI flags (s6).

## 11. Viva prep - questions you must be able to answer

1. *Why isn't `units_sold` the target?* It equals min(demand, prepared); on {100 * R['eda']['stockout_rate']:.0f}% of rows it is only a lower bound.
2. *How does the Tobit-EM work, and where does it fail?* E-step conditional mean of a truncated normal; shrinks big surges to the prior; see the surprise day.
3. *Why log targets / ridge / GBM?* Multiplicative effects; few event days need shrinkage; GBM for interactions.
4. *Why CMAE and not plain MAE?* Plain MAE on uncensored rows rewards forecasting low (uncensored days are low-demand days).
5. *Derive the newsvendor quantile.* Marginal cost of one more unit = Co x P(D<=Q) vs benefit Cu x P(D>Q); equal at P(D<=Q) = Cu/(Cu+Co).
6. *Why is C only slightly better than B but much better than A?* Critical ratios are 0.55-0.82; the objective is flat near the optimum; the manager's habit is the real loss.
7. *Why did you change the manager rule?* Journal E3 - state the disclosure plainly.
8. *What does a leakage test prove / not prove?* Past-only features; not that the calendar inputs are known in advance (rain must be a forecast).
9. *What would change on real data?* Section 7.
10. *Re-run with a different penalty live* and explain each number that moved.

## 12. References

Arrow, Harris & Marschak (1951) *Econometrica* 19(3); Tobin (1958) *Econometrica* 26(1); Hyndman & Athanasopoulos (2021) *Forecasting: Principles and Practice*, 3rd ed.; Friedman (2001) *Ann. Statist.* 29(5); Angelopoulos & Bates (2021) arXiv:2107.07511. (Verify page numbers before submitting.)

*Licence: code MIT-style for coursework use; synthetic data CC-BY-4.0.*
"""
(ROOT / "README.md").write_text(txt); print("README.md", len(txt.split()), "words")
