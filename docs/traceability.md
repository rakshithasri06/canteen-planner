# Requirement-to-test traceability (SRS s03, s06, s07, s09, s10, s11)

Run `python scripts/run_pipeline.py && pytest tests/ -v | tee evidence/pytest_log.txt`.

| Req | What the SRS asks | Implemented in | Test(s) in `tests/test_requirements.py` | Evidence file |
|---|---|---|---|---|
| FR-01 | Check prepared = sold + leftover (+ documented disposal) | `ledger.reconcile`, status codes, `data/processed/ledger_exceptions.csv` | `test_FR01_*` (3) | `data/processed/ledger_exceptions.csv`, `cleaning_log.csv` |
| FR-02 | Seasonal/rolling baseline + candidate demand model | `models.py` (`naive_last_week`, `rolling_mean`, ridge, GBM, blend) | `test_FR02_model_beats_baselines_on_validation` | `reports/model_selection_validation.csv`, `holdout_metrics.csv`, `experiments/experiment_log.jsonl` |
| FR-03 | Safe quantity rules + document stock-out censoring | `demand.CensoredDemandImputer`, `policy.newsvendor_qty` | `test_FR03_*` (3) | `reports/eda_summary.md` s2, `evidence/AT-01*.md` |
| FR-04 | Simulate waste + lost-sales cost under three policies | `simulate.replay`, `rolling_backtest`, `bootstrap_saving` | `test_FR04_*` (3) | `reports/policy_costs_*.csv`, `results_table.md`, Fig 6 |
| FR-05 | Per-item uncertainty + manager override | `recommend.Planner`, dashboard tab 1, `reports/override_log.csv` | `test_FR05_*` (3) | `reports/next_service_plan.csv`, Fig 7 |
| NFR-01 | Never ignore food-safety / shelf-life constraints | `policy.check_constraints` (capacity, shelf life >= service window, no carry-over) | `test_NFR01_*` | `reports/cost_assumption_sheet.md` |
| NFR-02 | Savings declare costs, assumptions, time horizon | `policy.COST_DECLARATION`, plan `.attrs`, `write_cost_sheet` | `test_NFR02_*` | `reports/cost_assumption_sheet.md`, `results_table.md` |
| NFR-03 | Manual correction of unusual closure days | `ledger.detect_closure_candidates/apply_corrections`, `data/raw/manual_corrections.csv`, dashboard tab 4 | `test_NFR03_*` | `data/processed/closure_candidates.csv` |
| AT-01 | Best seller sells out early -> model must not equate sales with demand | `evidence.at01_*` | `test_AT01_*` | `evidence/AT-01_*.md`, Fig 8 |
| AT-02 | Planned event cancelled -> advice responds | `evidence.at02_*` | `test_AT02_*` | `evidence/AT-02_*.md`, Fig 9 |
| AT-03 | Mentor changes shortage penalty -> quantity/cost trade-off | `evidence.at03_*`, `--penalty-mult`, dashboard slider | `test_AT03_*` | `evidence/AT-03_*.md`, Fig 10 |
| T1 | Definition + traceability | this file, README s1, report s2 | - | - |
| T2 | Data acquisition, provenance, schema fixes, raw unchanged | `datagen.py`, `ledger.clean`, `data/source_manifest.json` | `test_FR01_raw_file_is_never_modified`, `test_T2_*`, `test_CP2_*` | `data/processed/cleaning_log.csv` |
| T3 | EDA + validity: missing, distributions, outliers, grouping, time order, leakage | `eda.py` | `test_T3_*` (3) | `reports/eda_summary.md`, Figs 1-3 |
| T4 | Baseline + ML alternatives, reproducible split, logged settings | `models.py`, `config` seed, `experiment_log.jsonl` | `test_FR02_*` | `experiments/experiment_log.jsonl` |
| T5 | Acceptance tests, errors by subset, metric + uncertainty justification | `evidence.py`, `models.subset_errors` | `test_AT0*` | `reports/*_errors_by_subset.csv`, Fig 5, 7 |
| T6 | Small reliable UI/CLI, graceful errors, saved model version | `cli.py`, `app/dashboard.py`, `models/latest_*.json` | `test_T6_graceful_errors` | `docs/demo_script.md` |
| T7 | Journal, repo history, attribution, AI disclosure, README, report | `docs/experiment_journal.md`, README, `final_report.pdf` | - | - |
| s08 | Unique constraint: distinct items/cost matrix; one surprising day | `config/team_config.json`; `evidence.surprise_day_report` | - | `evidence/surprise_day_report.md` |
| CP-1..5 | Mentor checkpoints | see README s10 | - | - |
