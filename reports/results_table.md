# Results table

Model selected on validation weeks: **gbm_log**.  Splits: {'train_end': '2026-09-13', 'val_start': '2026-09-14', 'val_end': '2026-09-27', 'hold_start': '2026-09-28', 'hold_end': '2026-10-11'}

## Forecast accuracy on the 2 untouched hold-out weeks

| model                       |   MAE_truth |   WAPE_truth |   bias_truth |   CMAE |   coverage_p10_p90 |
|:----------------------------|------------:|-------------:|-------------:|-------:|-------------------:|
| naive_last_week             |      27.636 |        0.244 |       -1.832 | 13.886 |              0.764 |
| rolling_mean                |      23.588 |        0.208 |       -2.789 | 11.21  |              0.75  |
| ridge_log                   |      21.437 |        0.189 |       -9.926 | 10.542 |              0.75  |
| ridge_log_a0.3              |      22.08  |        0.195 |      -10.153 | 11.278 |              0.792 |
| ridge_log_a3                |      21.163 |        0.187 |       -9.477 | 10.078 |              0.778 |
| gbm_log                     |      22.667 |        0.2   |       -6.634 | 11.26  |              0.708 |
| gbm_log (ignores censoring) |      26.383 |        0.233 |      -19.908 | 12.599 |              0.431 |
| blend                       |      21.024 |        0.186 |       -8.28  | 10.159 |              0.792 |

## Policy simulation - hold-out (12 service days)

| policy                       |   prepared_units |   waste_units |   lost_units |   waste_cost |   lost_cost |   total_cost |   stockout_rate |   fill_rate |
|:-----------------------------|-----------------:|--------------:|-------------:|-------------:|------------:|-------------:|----------------:|------------:|
| A_manager_as_logged          |             7759 |           640 |         1039 |      14943.4 |       36241 |      51184.4 |           0.542 |       0.873 |
| B_forecast_mean              |             7682 |           578 |         1054 |      11380.2 |       37580 |      48960.2 |           0.611 |       0.871 |
| C_cost_optimal               |             8634 |          1128 |          652 |      19661.6 |       24832 |      44493.6 |           0.403 |       0.92  |
| R_informed_manager_REFERENCE |             8725 |          1050 |          483 |      20787.8 |       19747 |      40534.8 |           0.347 |       0.941 |

Saving of C vs manager: 558/day (95% CI -55 to 1387); 13.1% of baseline cost over 12 days

## Policy simulation - rolling-origin backtest (35 service days)

| policy                       |   prepared_units |   waste_units |   lost_units |   waste_cost |   lost_cost |   total_cost |   stockout_rate |   fill_rate |
|:-----------------------------|-----------------:|--------------:|-------------:|-------------:|------------:|-------------:|----------------:|------------:|
| A_manager_as_logged          |            22321 |          2123 |         3048 |      42225.4 |      106291 |       148516 |           0.538 |       0.869 |
| B_forecast_mean              |            22318 |          1964 |         2892 |      36895.6 |      103484 |       140380 |           0.538 |       0.876 |
| C_cost_optimal               |            24740 |          3437 |         1943 |      55578.2 |       75209 |       130787 |           0.405 |       0.916 |
| R_informed_manager_REFERENCE |            25708 |          3492 |         1030 |      66498   |       40089 |       106587 |           0.305 |       0.956 |
| C_ignoring_censoring         |            21370 |          1618 |         3494 |      28627.4 |      124681 |       153308 |           0.624 |       0.85  |

Saving of C vs manager: 507/day (95% CI 51 to 962); 11.9% of baseline cost over 35 days

Saving of C vs B (forecast-mean): 274/day (95% CI 42 to 520); 6.8% of baseline cost over 35 days

Same method *ignoring censoring* vs manager: -137/day (95% CI -411 to 144); -3.2% of baseline cost over 35 days

Costs in INR; horizon, assumptions and cost matrix: `reports/cost_assumption_sheet.md`. `R_informed_manager_REFERENCE` is a synthetic-only near-oracle benchmark, not one of the three SRS policies.
