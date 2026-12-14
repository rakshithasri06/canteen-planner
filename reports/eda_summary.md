# EDA & validity report (T3)

Generated from `data/raw/canteen_log.csv` (361 raw rows -> 360 cleaned rows).

## 1. Missing values (raw file)

|                |   missing |   pct |
|:---------------|----------:|------:|
| leftover_units |         4 |   1.1 |
| sellout_hour   |       239 |  66.2 |

`sellout_hour` is blank when no sell-out time was written down (it is only filled for ~70% of stock-outs), so a blank does **not** mean 'did not sell out'. `leftover_units` blanks were derived as prepared - sold - documented disposal and stamped `leftover_derived=True`.

## 2. Distributions per item (closure day excluded)

| item_id         |   mean_sold |   sd_sold |   min_sold |   max_sold |   mean_prepared |   stockout_rate |   cv_sold |
|:----------------|------------:|----------:|-----------:|-----------:|----------------:|----------------:|----------:|
| chicken_biryani |       79.49 |     16.05 |         42 |        122 |           90    |            0.53 |      0.2  |
| cold_coffee     |       70.93 |     20.26 |         23 |         96 |           79.47 |            0.49 |      0.29 |
| idli_set        |       96.66 |     18.49 |         55 |        132 |          106.14 |            0.58 |      0.19 |
| masala_dosa     |       54.56 |     15.56 |         20 |         85 |           63.24 |            0.51 |      0.29 |
| samosa          |      156.14 |     40.83 |         73 |        227 |          172.32 |            0.58 |      0.26 |
| veg_meals       |      134.61 |     38.88 |         59 |        203 |          150    |            0.47 |      0.29 |

Overall **53%** of item-days are flagged stocked-out, so `units_sold` is a censored (lower-bound) measure of demand on roughly half the rows.

## 3. Outliers (|robust z| > 3 on units_sold within item x weekday)

| service_date        | item_id     |   units_sold |   units_prepared |   robust_z | day_type    |   event_flag |   rain_flag |
|:--------------------|:------------|-------------:|-----------------:|-----------:|:------------|-------------:|------------:|
| 2026-08-06 00:00:00 | masala_dosa |           84 |               84 |       3.2  | regular     |            0 |           0 |
| 2026-08-08 00:00:00 | veg_meals   |          105 |              105 |       3.58 | regular     |            0 |           0 |
| 2026-08-15 00:00:00 | cold_coffee |           23 |               39 |      -5.4  | half_day    |            0 |           0 |
| 2026-08-20 00:00:00 | masala_dosa |           85 |               85 |       3.54 | exam        |            0 |           0 |
| 2026-08-25 00:00:00 | masala_dosa |           35 |               61 |      -3.6  | exam        |            0 |           0 |
| 2026-09-03 00:00:00 | masala_dosa |           50 |               91 |      -8.26 | regular     |            0 |           0 |
| 2026-09-12 00:00:00 | cold_coffee |           26 |               36 |      -4.05 | pre_holiday |            0 |           0 |
| 2026-09-15 00:00:00 | veg_meals   |          125 |              191 |      -3.26 | regular     |            0 |           0 |
| 2026-09-28 00:00:00 | cold_coffee |           64 |               91 |      -3.2  | regular     |            0 |           0 |
| 2026-09-30 00:00:00 | idli_set    |          124 |              124 |       3.6  | regular     |            1 |           0 |
| 2026-10-06 00:00:00 | samosa      |          180 |              180 |       3.37 | regular     |            0 |           0 |
| 2026-10-07 00:00:00 | cold_coffee |           44 |               74 |      -3.71 | half_day    |            0 |           0 |
| 2026-10-09 00:00:00 | cold_coffee |           38 |               88 |      -4.67 | regular     |            0 |           1 |
| 2026-10-10 00:00:00 | samosa      |           95 |               95 |       3.08 | pre_holiday |            0 |           0 |

14 outlier rows; 57% fall on a calendar-explained date (non-regular day type, event or rain). Outliers are **kept** unless explained by a documented closure: they are real demand variation or unlogged shocks (see the surprise-day report), and deleting them would teach the model that surprises never happen. The closure day is the one genuine data anomaly (manual correction, NFR-03).

## 4. Unusual closure candidates (median sell-through < 0.45)

| service_date   |   median_sell_through |   total_sold |   total_prepared |
|:---------------|----------------------:|-------------:|-----------------:|
| 2026-09-01     |                 0.135 |           97 |              671 |

## 5. Grouping: mean censoring-adjusted demand by day type and event

| item_id         |   exam |   half_day |   pre_holiday |   regular |
|:----------------|-------:|-----------:|--------------:|----------:|
| chicken_biryani |   85.2 |       56.5 |          67.1 |      91.3 |
| cold_coffee     |   94.6 |       33.5 |          56.3 |      80.1 |
| idli_set        |  115.6 |       98.9 |          83.9 |     109.4 |
| masala_dosa     |   70.7 |       56.5 |          39   |      62.2 |
| samosa          |  219.7 |      117.6 |         116.5 |     172   |
| veg_meals       |  161.5 |      110.2 |          87   |     150.1 |

| item_id         |   no event |   event day |
|:----------------|-----------:|------------:|
| chicken_biryani |       86.6 |       104.8 |
| cold_coffee     |       78   |       104.1 |
| idli_set        |      108.4 |       114.7 |
| masala_dosa     |       62.5 |        59.8 |
| samosa          |      171.5 |       229.1 |
| veg_meals       |      145.1 |       179.2 |

## 6. Time ordering

* Range 2026-08-03 .. 2026-10-10; 59 usable service days; missing Mon-Sat days: 0.

* The log is strictly time ordered; **all splits are chronological** (train weeks 1-6, validation 7-8, hold-out 9-10). No random shuffling, no k-fold across time.

* Calibration of prediction uncertainty uses rolling-origin (walk-forward) folds only.

## 7. Target / feature leakage risks

| Risk | Handling |
|---|---|

| `units_prepared` (manager decision, itself a function of past sales, and the cap that creates censoring) | never used as a feature; only used to detect censoring |

| same-day `units_sold` / `leftover_units` / `sellout_hour` | never used as features of the same row |

| lags built from sold (censored) | lags use the censoring-adjusted `demand_est`, strictly from earlier days (`shift`) |

| imputation model peeking at hold-out | imputer is fit on training dates only, then frozen |

| `rain_flag` | treated as a day-ahead forecast input; in production use the weather forecast, not the observed weather |

| hidden `true_demand` (synthetic only) | stored outside the feature path; used only to validate simulations |


**Automated leakage test** (scramble all demand on/after a random date and rebuild features; earlier/same-day features must not move): PASSED (max feature change 0.00e+00, 5 random dates).
