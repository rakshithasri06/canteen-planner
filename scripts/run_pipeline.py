#!/usr/bin/env python
"""Run the whole project end to end:  python scripts/run_pipeline.py [--regenerate]"""
import sys, warnings, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); warnings.filterwarnings("ignore")
from canteen.pipeline import run_all
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--regenerate", action="store_true", help="regenerate the synthetic data too"); a = ap.parse_args(); run_all(regenerate=a.regenerate)
