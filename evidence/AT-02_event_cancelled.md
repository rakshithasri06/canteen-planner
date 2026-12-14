# AT-02 - One planned event is cancelled

**Expected evidence:** new prep advice responds to the changed event feature.  **Verdict: PASS**

Service date **2026-09-30** carries `event_flag=1` in the calendar. Same model version, same history, only `event_flag` flipped 1 -> 0.

| item_id         |   forecast_event |   rec_qty_event |   forecast_cancelled |   rec_qty_cancelled |   delta_qty |   delta_% |   hist_event_lift_% |
|:----------------|-----------------:|----------------:|---------------------:|--------------------:|------------:|----------:|--------------------:|
| idli_set        |            111.2 |             120 |                107.7 |                 117 |          -3 |      -2.5 |                -3.2 |
| masala_dosa     |             78.9 |              85 |                 77.0 |                  83 |          -2 |      -2.4 |                 4.6 |
| veg_meals       |            173.7 |             193 |                165.2 |                 184 |          -9 |      -4.7 |                24.2 |
| chicken_biryani |             98.5 |             105 |                 94.8 |                 101 |          -4 |      -3.8 |                21.3 |
| samosa          |            166.0 |             187 |                158.0 |                 178 |          -9 |      -4.8 |                32.5 |
| cold_coffee     |             91.8 |             118 |                 88.2 |                 114 |          -4 |      -3.4 |                29.2 |

* Items whose recommendation changed: **6/6**; total quantity 808 -> 777.

* Direction of change agrees with each item's historical event lift (items with |lift|>10%): **True**.


Reproduce: `python -m canteen.cli recommend --date 2026-09-30 --event 0` vs `--event 1`.
