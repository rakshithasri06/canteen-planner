# 3-5 minute live demo script (SRS s13) - record this yourself

Setup once: `pip install -r requirements.txt && python scripts/run_pipeline.py` (about 30 s). Open two terminals + the dashboard (`streamlit run app/dashboard.py`).

| Time | Show | Say |
|---|---|---|
| 0:00 | README s1 + `final_report.pdf` page 1 | Problem: how much of each item to cook. Half of item-days stock out, so sales are NOT demand. |
| 0:30 | `python -m canteen.cli ledger` | FR-01: prepared = sold + leftover; exceptions listed, raw file untouched. |
| 1:00 | Fig 2 (`reports/figures/fig2_...`) | Red dots = censored days. Tobit-EM corrects them (AT-01 evidence file). |
| 1:30 | Dashboard tab 1 for the next service date | Forecast, P10-P90, stock-out risk, expected cost per item. |
| 2:00 | Type an override (e.g. biryani 60) + reason | FR-05: risk and cost change shown; audit log written. |
| 2:30 | Sidebar: event -> "cancelled" on 2026-09-30 (use model `dev`) | AT-02: advice changes. |
| 3:00 | Sidebar: penalty slider 1 -> 3 (CP-5) | AT-03: quantity up, unmet units down, leftovers up. Move salvage slider for perishability. |
| 3:45 | Tab 3 / Fig 6 + `results_table.md` | 3 policies, 35-day replay, saving with CI; ignoring censoring is worse. |
| 4:30 | Limitations (report s7) | Synthetic data, simulated manager, interval coverage 71%, near-oracle benchmark wins. |

Be ready for the mentor's live variation: change a cost in `config/team_config.json`, re-run `python scripts/run_pipeline.py`, explain what moved.
