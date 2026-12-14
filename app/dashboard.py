"""Manager-facing dashboard (T6).  streamlit run app/dashboard.py
Tabs: Plan & override | What-if simulator (penalty / perishability / event) | Evidence (backtest, ledger, censoring) | Closure corrections."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); warnings.filterwarnings("ignore")
import pandas as pd, streamlit as st
from canteen.config import REPORTS, PROC, RAW, FIGS, load_config
from canteen.recommend import Planner, PlannerError
from canteen.simulate import penalty_sweep, perishability_sweep

st.set_page_config(page_title="Smart Canteen Planner", layout="wide")

@st.cache_resource
def get_planner(tag):
    return Planner(tag)

try: pl = get_planner(st.sidebar.selectbox("Model", ["deploy", "dev"], help="deploy = trained on all logged data; dev = trained up to the hold-out boundary (for replaying hold-out days)"))
except FileNotFoundError as e: st.error(f"{e}"); st.stop()
cfg = pl.cfg; cur = cfg["currency"]
st.title("Smart Canteen Food Waste Planner")
st.caption(f"Team {cfg['team_id']} | variant {cfg['variant']} | model {pl.fc.model_name} v{pl.fc.meta.get('version')} | trained to {pl.fc.meta.get('cutoff')} | costs in {cur}")

nxt = pl.next_service_date().date(); first = (pl.ledger.service_date.min() + pd.Timedelta(days=8)).date()
date = st.sidebar.date_input("Service date", value=nxt, min_value=first, max_value=nxt)
defaults = pl.calendar_defaults(date)
st.sidebar.markdown(f"Calendar says: **{defaults['day_type']}**, event={defaults['event_flag']} ({defaults['source']})")
ev = st.sidebar.radio("Event today?", ["as calendar", "event happens", "event cancelled / none"], help="AT-02: flip to see prep advice react")
ev_v = None if ev == "as calendar" else (1 if ev == "event happens" else 0)
rain = st.sidebar.radio("Rain expected?", ["as calendar", "yes", "no"]); rain_v = None if rain == "as calendar" else int(rain == "yes")
pm = st.sidebar.slider("Shortage-penalty multiplier", 0.0, 4.0, 1.0, 0.25, help="AT-03 / CP-5: how much worse is running out than leftovers?")
salv = st.sidebar.slider("Leftover recovery (salvage) for all items", 0.0, 0.8, 0.0, 0.05, help="CP-5 perishability: 0 = fully perishable, higher = leftovers recoverable")
use_salv = st.sidebar.checkbox("Apply salvage override", value=False)

t1, t2, t3, t4 = st.tabs(["Plan & override", "What-if simulator", "Evidence", "Closure corrections"])
try: base = pl.recommend(date, ev_v, rain_v, None, pm, salv if use_salv else None, log_overrides=False)
except PlannerError as e: st.error(str(e)); st.stop()

with t1:
    at = base.attrs; st.subheader(f"Recommended prep for {at['date']}  ({at['day_type']}, event={at['event_flag']}, rain={at['rain_flag']})")
    c1, c2, c3 = st.columns(3); c1.metric("Total units", int(base.rec_qty.sum())); c2.metric(f"Expected cost ({cur})", f"{base.exp_cost.sum():,.0f}"); c3.metric("Avg stock-out risk", f"{100 * base.stockout_prob.mean():.0f}%")
    st.dataframe(base[["item_id", "meal_slot", "forecast", "p10", "p90", "rec_qty", "stockout_prob", "exp_waste_units", "exp_lost_units", "exp_cost"]].rename(columns={"p10": "demand P10", "p90": "demand P90", "rec_qty": "RECOMMENDED", "stockout_prob": "stock-out risk", "exp_waste_units": "exp. leftover", "exp_lost_units": "exp. unmet"}), hide_index=True, width="stretch")
    st.markdown("**Manager override** (FR-05) - type your own quantity; the table shows what it does to risk and cost. A reason is required and the change is logged.")
    cols = st.columns(3); ov = {}
    for i, it in enumerate(base.itertuples()):
        v = cols[i % 3].number_input(f"{it.item_id} (rec {it.rec_qty})", min_value=0, max_value=int(next(x["max_capacity"] for x in cfg["items"] if x["item_id"] == it.item_id)), value=int(it.rec_qty), step=1, key=f"ov_{it.item_id}")
        if v != it.rec_qty: ov[it.item_id] = v
    reason = st.text_input("Reason for override"); 
    if ov:
        try:
            res = pl.recommend(date, ev_v, rain_v, None, pm, salv if use_salv else None, ov, reason or "(missing)", log_overrides=False) if reason.strip() else None
            if res is None: st.warning("Enter a reason to see the impact and enable saving.")
            else:
                st.dataframe(res[res.override_qty.notna()][["item_id", "rec_qty", "final_qty", "stockout_prob", "final_stockout_prob", "exp_cost", "final_exp_cost", "delta_cost_vs_rec"]], hide_index=True, width="stretch")
                st.info(f"Net expected-cost change of your overrides: {res.delta_cost_vs_rec.sum():+,.0f} {cur}")
                if st.button("Save override to audit log"): pl.recommend(date, ev_v, rain_v, None, pm, salv if use_salv else None, ov, reason); st.success("Saved to reports/override_log.csv")
        except PlannerError as e: st.error(str(e))
    if at["violations"]: st.error("Constraint violations: " + "; ".join(at["violations"]))
    with st.expander("Assumptions & horizon (NFR-02)"): st.write(at["declaration"] + f" Horizon: {at['horizon']}.")

with t2:
    st.subheader("Mentor what-if: penalty and perishability")
    d0 = pd.Timestamp(date); rows = pl._rows_for(d0, base.attrs["event_flag"], base.attrs["rain_flag"], base.attrs["day_type"])
    sw = penalty_sweep(rows, pl.fc, cfg, (0, 0.5, 1, 2, 3, 4)); agg = sw.groupby("penalty_mult").agg(total_qty=("qty", "sum"), exp_waste_units=("exp_waste_units", "sum"), exp_lost_units=("exp_lost_units", "sum"), exp_total_cost=("exp_total_cost", "sum")).reset_index()
    a, b = st.columns(2); a.line_chart(agg.set_index("penalty_mult")[["total_qty"]]); b.line_chart(agg.set_index("penalty_mult")[["exp_waste_units", "exp_lost_units"]]); st.dataframe(agg.round(1), hide_index=True)
    ps = perishability_sweep(rows, pl.fc, cfg, (0.0, 0.25, 0.5)); st.markdown("**Perishability** (salvage fraction: 0 = fully perishable)"); st.dataframe(ps.pivot(index="item_id", columns="salvage_frac", values="qty"))

with t3:
    st.subheader("Backtest evidence"); 
    for f, c in (("fig6_policy_costs.png", "Policy costs"), ("fig4_holdout_forecasts_vs_baselines.png", "Hold-out forecasts"), ("fig7_uncertainty_calibration.png", "Uncertainty calibration")):
        if (FIGS / f).exists(): st.image(str(FIGS / f), caption=c)
    if (REPORTS / "results_table.md").exists(): st.markdown((REPORTS / "results_table.md").read_text())
    ex = PROC / "ledger_exceptions.csv"
    if ex.exists(): st.markdown("**Inventory-ledger exceptions (FR-01)**"); st.dataframe(pd.read_csv(ex)[["service_date", "item_id", "units_prepared", "units_sold", "leftover_units", "other_disposal_units", "residual_units", "ledger_status"]], hide_index=True)

with t4:
    st.subheader("Unusual closure days (NFR-03)"); cc = PROC / "closure_candidates.csv"
    if cc.exists(): st.markdown("Auto-detected candidates (median sell-through < 45%):"); st.dataframe(pd.read_csv(cc), hide_index=True)
    st.dataframe(pd.read_csv(RAW / "manual_corrections.csv"), hide_index=True)
    nd = st.date_input("Mark a date as an unusual closure", value=None, key="closure_date"); note = st.text_input("Note / who approved")
    if st.button("Add closure correction") and nd and note.strip():
        row = pd.DataFrame([dict(service_date=nd.isoformat(), action="closure", item_id="", note=note, approved_by="manager (dashboard)")]); row.to_csv(RAW / "manual_corrections.csv", mode="a", header=False, index=False)
        st.success("Saved. Re-run `python scripts/run_pipeline.py` to retrain without that day.")
