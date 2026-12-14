# AT-03 - Mentor changes the shortage penalty

**Expected evidence:** show impact on quantity and expected cost trade-off.  **Verdict: PASS**

Service date 2026-09-29; the penalty multiplier scales every item's `shortage_penalty` (default 1.0). The forecasting model is untouched - only the cost matrix changes.

## Quantity trade-off (whole menu)

|   penalty_mult |   total_qty |   exp_waste_units |   exp_lost_units |   mean_stockout_prob |
|---------------:|------------:|------------------:|-----------------:|---------------------:|
|            0.0 |       726.0 |              86.2 |             60.4 |                  0.4 |
|            0.5 |       746.0 |              98.0 |             52.3 |                  0.4 |
|            1.0 |       759.0 |             106.4 |             47.7 |                  0.3 |
|            2.0 |       787.0 |             124.8 |             38.1 |                  0.3 |
|            4.0 |       819.0 |             148.1 |             29.4 |                  0.2 |

## Expected cost under the NEW penalty: keep yesterday's plan vs re-plan

|   penalty_mult |   qty_old_plan |   qty_new_plan |   exp_cost_old_plan |   exp_cost_new_plan |   saving_from_replanning |
|---------------:|---------------:|---------------:|--------------------:|--------------------:|-------------------------:|
|            0.0 |          759.0 |          726.0 |              3288.9 |              3228.4 |                     60.5 |
|            0.5 |          759.0 |          746.0 |              3507.3 |              3492.8 |                     14.5 |
|            1.0 |          759.0 |          759.0 |              3725.6 |              3725.6 |                      0.0 |
|            2.0 |          759.0 |          787.0 |              4162.3 |              4119.0 |                     43.3 |
|            4.0 |          759.0 |          819.0 |              5035.7 |              4742.2 |                    293.5 |

## Recommended quantity per item

| item_id         |   0.0 |   0.5 |   1.0 |   2.0 |   4.0 |
|:----------------|------:|------:|------:|------:|------:|
| chicken_biryani |    96 |    99 |   100 |   105 |   107 |
| cold_coffee     |    91 |    92 |    93 |    94 |    97 |
| idli_set        |   116 |   116 |   117 |   119 |   123 |
| masala_dosa     |    76 |    79 |    82 |    85 |    90 |
| samosa          |   188 |   194 |   198 |   206 |   213 |
| veg_meals       |   159 |   166 |   169 |   178 |   189 |

* Quantity never decreases as the penalty rises: **True**; expected waste units non-decreasing: **True**; expected lost units non-increasing: **True**; re-planning never costs more than keeping the old plan: **True**.

* Note: *lost-sales cost in currency* can rise with the penalty even though lost *units* fall, because each missed unit is priced higher.


Reproduce: `python -m canteen.cli recommend --date 2026-09-29 --penalty-mult 2`.
