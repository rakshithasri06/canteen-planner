"""Central configuration + path handling. Everything team/mentor-specific lives in config/team_config.json."""
from __future__ import annotations
import json, copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "team_config.json"
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TRUTH = ROOT / "data" / "ground_truth"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
EVID = ROOT / "evidence"
EXPS = ROOT / "experiments"

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
PRICE_TIER = {"low": 0, "mid": 1, "high": 2}
DAY_TYPES = ["regular", "exam", "half_day", "pre_holiday"]

def load_config(path: Path | str | None = None) -> dict:
    with open(path or CONFIG_PATH) as f:
        return json.load(f)

def item_table(cfg: dict):
    import pandas as pd
    return pd.DataFrame(cfg["items"]).set_index("item_id")

def with_overrides(cfg: dict, penalty_mult: float | None = None, salvage_frac: dict | float | None = None,
                   shortage_penalty: dict | None = None) -> dict:
    """Return a deep copy of cfg with mentor-style what-if overrides (used by CLI, dashboard, AT-03, CP-5)."""
    c = copy.deepcopy(cfg)
    if penalty_mult is not None:
        c["global"]["penalty_multiplier"] = float(penalty_mult)
    for it in c["items"]:
        if isinstance(salvage_frac, dict) and it["item_id"] in salvage_frac:
            it["salvage_frac"] = float(salvage_frac[it["item_id"]])
        elif isinstance(salvage_frac, (int, float)):
            it["salvage_frac"] = float(salvage_frac)
        if shortage_penalty and it["item_id"] in shortage_penalty:
            it["shortage_penalty"] = float(shortage_penalty[it["item_id"]])
    return c
