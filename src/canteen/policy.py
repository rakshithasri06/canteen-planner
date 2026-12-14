"""FR-03 safe quantity rules + NFR-01 constraints + NFR-02 cost declaration.

Newsvendor logic (per item, per service):
    Cu (under-prep cost per unit short) = (price - unit_cost) + shortage_penalty * penalty_multiplier   -> lost margin + goodwill
    Co (over-prep cost per unit left)   = unit_cost * (1 - salvage_frac)                                 -> unrecovered ingredient cost
    optimal prep Q* = F^-1( Cu / (Cu + Co) ), F = predictive demand distribution (forecast * empirical residual ratio)
Safe-quantity rules applied on top of Q*:   0 <= Q <= max_capacity;  integer;  batch cooked fresh for the service window
(shelf-life check: service window must not exceed item shelf life - no leftover carry-over is ever assumed, NFR-01).
No automated food-safety judgement is made (SRS s04): shelf life is an input assumption supplied by the canteen.
"""
from __future__ import annotations
import numpy as np, pandas as pd

def unit_costs(item: dict, penalty_mult=1.0):
    cu = (item["price"] - item["unit_cost"]) + item["shortage_penalty"] * penalty_mult
    co = item["unit_cost"] * (1 - item["salvage_frac"])
    return cu, co

def critical_ratio(item, penalty_mult=1.0):
    cu, co = unit_costs(item, penalty_mult); return cu / (cu + co)

def demand_samples(forecast: float, ratio: np.ndarray) -> np.ndarray:
    return max(forecast, 1.0) * np.asarray(ratio)

def newsvendor_qty(forecast, ratio, item, penalty_mult=1.0):
    q = np.quantile(demand_samples(forecast, ratio), critical_ratio(item, penalty_mult))
    return int(min(max(np.ceil(q), 0), item["max_capacity"]))

def expected_outcomes(q, forecast, ratio, item, penalty_mult=1.0):
    """Expected waste/lost units and costs of preparing q, under the predictive distribution (NFR-02: costs are explicit)."""
    d = demand_samples(forecast, ratio); cu, co = unit_costs(item, penalty_mult)
    waste_u, lost_u = np.maximum(q - d, 0).mean(), np.maximum(d - q, 0).mean()
    return dict(exp_waste_units=float(waste_u), exp_lost_units=float(lost_u), stockout_prob=float((d > q).mean()),
                exp_waste_cost=float(waste_u * co), exp_lost_cost=float(lost_u * cu), exp_total_cost=float(waste_u * co + lost_u * cu))

def realised_outcomes(q, demand, item, penalty_mult=1.0):
    """Costs for one realised demand value (used in replay simulation)."""
    cu, co = unit_costs(item, penalty_mult)
    waste = max(q - demand, 0); lost = max(demand - q, 0)
    return dict(waste_units=waste, lost_units=lost, waste_cost=waste * co, lost_cost=lost * cu, stockout=int(demand > q))

def check_constraints(plan: pd.DataFrame, cfg: dict, qty_col="final_qty") -> list[str]:
    """NFR-01. Returns a list of violations (empty = plan is admissible)."""
    items = {i["item_id"]: i for i in cfg["items"]}; v = []
    for _, r in plan.iterrows():
        it = items[r["item_id"]]; q = r[qty_col]
        if q < 0 or q != int(q): v.append(f"{r['item_id']}: quantity must be a non-negative integer (got {q})")
        if q > it["max_capacity"]: v.append(f"{r['item_id']}: {q} exceeds kitchen capacity {it['max_capacity']}")
        if cfg["slots"][it["meal_slot"]]["window_hours"] > it["shelf_life_hours"]:
            v.append(f"{r['item_id']}: service window {cfg['slots'][it['meal_slot']]['window_hours']}h exceeds shelf life {it['shelf_life_hours']}h")
    return v

COST_DECLARATION = ("All costs in {cur}. Over-prep cost = unit_cost x (1 - salvage_frac) per unsold unit; shortage cost = (price - unit_cost + "
                    "shortage_penalty x penalty_multiplier) per unmet unit. No leftover carry-over beyond shelf life is assumed; each service "
                    "window is a fresh batch. Savings are estimates over the stated horizon only and are not food-safety judgements.")
