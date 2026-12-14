# Unique team constraint (SRS s08): one genuinely surprising demand day

**Day documented: 2026-10-02** (Friday, week 9). Calendar says `event_flag=0`, day type `regular` - nothing was scheduled. Synthetic cause (generator manifest): an unannounced alumni meet + industrial-visit return pushed lunch demand up sharply.

## What the data shows

| item_id         |   forecast |   units_prepared |   units_sold |   demand_estimate |   true_demand (synthetic) |   stockout_flag |   sellout_hour |
|:----------------|-----------:|-----------------:|-------------:|------------------:|--------------------------:|----------------:|---------------:|
| idli_set        |      105.2 |             84.0 |         84.0 |             104.6 |                       151 |               1 |            9.5 |
| masala_dosa     |       48.1 |             49.0 |         49.0 |              70.2 |                        59 |               1 |           10.5 |
| chicken_biryani |       91.9 |            122.0 |        122.0 |             127.2 |                       246 |               1 |           13.5 |
| veg_meals       |      137.8 |            133.0 |        133.0 |             154.7 |                       182 |               1 |           14.0 |
| cold_coffee     |       85.5 |             98.0 |         88.0 |              88.0 |                        88 |               0 |          nan   |
| samosa          |      194.3 |            145.0 |        145.0 |             180.9 |                       219 |               1 |           18.0 |

| measure (whole day, all items) | value |
|---|---|
| true demand vs forecast (synthetic truth) | **+43%** |
| censoring-adjusted demand estimate vs forecast | +9% |
| **observed sales vs forecast** | **-6%** |
| items stocked out | 5/6 |


## How visible was it? (rank of this day among the 35 backtest days, 1 = most extreme)

| detector (uses only observable data) | rank |
|---|---|
| true demand excess (needs ground truth, not available in real life) | 1 |
| censoring-adjusted estimate vs forecast | 10 |
| raw sales vs forecast | 14 |


**Finding:** the surprise was almost invisible in sales, because the manager prepared close to normal and the items sold out - sales were capped, not high. The Tobit-style estimator recovers only part of the excess because it shrinks censored rows toward the calendar-based prior (E[D | D >= sold]). Lesson for the canteen: *a stock-out on an unexpected day is the signal*; logging the sell-out hour (and why) is what makes a surprise recoverable.


## System response
* The day is **kept** in training (deleting it would teach the model surprises never happen).
* It enters the rolling-origin residual distribution, widening P10-P90 and the safe-quantity buffer for high-penalty items.
* The model cannot *predict* an unannounced event; the manager-override feature (FR-05) exists for exactly this case.
* It sits inside the hold-out weeks, so hold-out error is reported both with and without it.


> **Action for the team (required for the real submission):** document one *real* surprising day from your own canteen log or spot counts (date, cause, evidence, photo/log entry). The day above is synthetic and demonstrates the workflow only.
