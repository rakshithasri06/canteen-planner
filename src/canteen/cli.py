"""T6 CLI.  python -m canteen.cli <command> --help   (run from repo root with PYTHONPATH=src, or after `pip install -e .`)

commands: generate-data | ledger | train | recommend | backtest | pipeline
Errors are caught and shown as one readable line (exit code 2) - no stack traces for user mistakes."""
from __future__ import annotations
import argparse, sys, warnings
import pandas as pd
warnings.filterwarnings("ignore")
from .config import load_config
from .ledger import DataError
from .recommend import Planner, PlannerError

def _parse_overrides(items):
    out = {}
    for s in items or []:
        if "=" not in s: raise PlannerError(f"Bad override {s!r}; use item=qty, e.g. chicken_biryani=60")
        k, v = s.split("=", 1); out[k.strip()] = v.strip()
    return out

def main(argv=None):
    ap = argparse.ArgumentParser(prog="canteen", description="Smart Canteen Food Waste Planner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate-data", help="regenerate the transparent synthetic log")
    sub.add_parser("ledger", help="clean + reconcile the raw log, print exceptions")
    sub.add_parser("pipeline", help="run everything (same as scripts/run_pipeline.py)")
    r = sub.add_parser("recommend", help="prep quantities for a service date")
    r.add_argument("--date", help="YYYY-MM-DD (default: next service day)"); r.add_argument("--event", type=int, choices=[0, 1], help="override event_flag (e.g. 0 = event cancelled)")
    r.add_argument("--rain", type=int, choices=[0, 1]); r.add_argument("--day-type", choices=["regular", "exam", "half_day", "pre_holiday"])
    r.add_argument("--penalty-mult", type=float, help="scale all shortage penalties (mentor what-if)"); r.add_argument("--salvage", type=float, help="set salvage fraction for all items (perishability what-if; 0 = fully perishable)")
    r.add_argument("--override", action="append", metavar="ITEM=QTY", help="manager override, repeatable"); r.add_argument("--reason", default="", help="required with --override")
    r.add_argument("--model", default="deploy", choices=["deploy", "dev"], help="deploy = trained on all data; dev = trained to the hold-out boundary")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "generate-data":
            from .datagen import generate; generate(); print("Synthetic data written to data/raw/ (all rows labelled source=SYNTHETIC)."); return 0
        if a.cmd == "pipeline":
            from .pipeline import run_all; run_all(); return 0
        if a.cmd == "ledger":
            from .ledger import build_ledger
            df, clog = build_ledger(); print(clog.to_string(index=False)); print("\nledger status:", df.ledger_status.value_counts().to_dict()); print("censored item-days:", int(((df.stockout_flag == 1) & (df.excluded == "")).sum()), "| excluded:", int((df.excluded != "").sum())); return 0
        pl = Planner(a.model)
        df = pl.recommend(a.date, a.event, a.rain, a.day_type, a.penalty_mult, a.salvage, _parse_overrides(a.override), a.reason)
        at = df.attrs; pd.set_option("display.width", 200)
        print(f"\nPlan for {at['date']}  (day_type={at['day_type']}, event={at['event_flag']}, rain={at['rain_flag']}; calendar: {at['calendar_source']}; penalty x{at['penalty_mult']}; model {at['model']} v{at['model_version']})\n")
        cols = ["item_id", "meal_slot", "forecast", "p10", "p90", "rec_qty", "stockout_prob", "exp_waste_units", "exp_cost"] + (["override_qty", "final_qty", "final_stockout_prob", "delta_cost_vs_rec"] if df.override_qty.notna().any() else [])
        print(df[cols].to_string(index=False)); print(f"\nTotal recommended units: {int(df.rec_qty.sum())}   expected cost: {df.exp_cost.sum():,.0f} {pl.cfg['currency']}")
        if at["violations"]: print("CONSTRAINT VIOLATIONS:", *at["violations"], sep="\n  ")
        print("\n" + at["declaration"] + f"\nHorizon: {at['horizon']}.  P10-P90 = 80% prediction interval for demand."); return 0
    except (PlannerError, DataError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr); return 2

if __name__ == "__main__": sys.exit(main())
