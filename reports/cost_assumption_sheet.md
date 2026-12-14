# Cost assumption sheet (NFR-02) - team TEAM-RK-01, variant V1

All money in **INR**. Edit `config/team_config.json` to change (the mentor's cost matrix lives here).

| item_id         | meal_slot   |   price |   unit_cost |   salvage_frac |   shortage_penalty |   shelf_life_hours |   max_capacity |   Cu_per_missed_unit |   Co_per_left_unit |   critical_ratio |
|:----------------|:------------|--------:|------------:|---------------:|-------------------:|-------------------:|---------------:|---------------------:|-------------------:|-----------------:|
| idli_set        | breakfast   |      30 |          13 |            0   |                  5 |                  4 |            260 |                   22 |               13   |            0.629 |
| masala_dosa     | breakfast   |      45 |          20 |            0   |                  8 |                  4 |            170 |                   33 |               20   |            0.623 |
| veg_meals       | lunch       |      70 |          34 |            0.1 |                 10 |                  5 |            340 |                   46 |               30.6 |            0.601 |
| chicken_biryani | lunch       |     110 |          58 |            0   |                 20 |                  4 |            220 |                   72 |               58   |            0.554 |
| samosa          | snack       |      15 |           6 |            0.1 |                  3 |                  6 |            420 |                   12 |                5.4 |            0.69  |
| cold_coffee     | snack       |      40 |          14 |            0.5 |                  6 |                 24 |            240 |                   32 |                7   |            0.821 |

## Definitions
* **Cu** (cost of one unit short) = price - unit_cost (lost margin) + shortage_penalty x penalty_multiplier (goodwill/queue loss).
* **Co** (cost of one unit left over) = unit_cost x (1 - salvage_frac). salvage_frac = share of ingredient cost recovered (discount/donation/reusable base). 0 = fully perishable.
* **Critical ratio** = Cu/(Cu+Co): the service level the cost-optimal plan targets.

## Assumptions every savings figure inherits
* Each service window is a fresh batch; **no leftover carry-over beyond shelf life** is ever assumed (NFR-01). Shelf life (hours) is a canteen-supplied input; the system makes **no food-safety judgement** (SRS s04).
* Lost sales are not recovered later and customers do not substitute to other items (conservative for lost-sales cost).
* Prep quantity is chosen once per service before demand is known; there is no mid-service re-cook.
* Unit prices/costs are constant over the horizon; no waste-disposal fee is modelled.
* Savings are **expected** values over the stated horizon (hold-out: 12 service days; rolling backtest: 35 service days). On synthetic data they measure the method against a *simulated* manager, not a real canteen.
