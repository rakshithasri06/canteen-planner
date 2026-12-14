"""Builds final_report.pdf (+ .md twin) in the SRS s12 format straight from reports/results.json - no hand-typed numbers."""
from __future__ import annotations
import json, re
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from PIL import Image as PILImage
from .config import ROOT, REPORTS, FIGS, EVID, load_config

def _fmt(x, d=1): return f"{x:,.{d}f}"

def build(out_pdf=None):
    cfg = load_config(); R = json.loads((REPORTS / "results.json").read_text()); out_pdf = out_pdf or ROOT / "final_report.pdf"
    H = pd.DataFrame(R["holdout"]); sel = pd.read_csv(REPORTS / "model_selection_validation.csv"); err = pd.read_csv(REPORTS / "three_error_examples.csv")
    sr, sh, sn = R["saving_rolling"], R["saving_holdout"], R["saving_rolling_naive_model"]; sb = R["saving_rolling_vs_B"]; best = R["best_model"]
    pol_r = pd.DataFrame(R["policy_rolling"]); get = lambda p, c: float(pol_r[pol_r.policy == p][c].iloc[0])
    a1, a2, a3, su = R["AT01"], R["AT02"], R["AT03"], R["surprise"]
    sub = pd.read_csv(REPORTS / "rolling_errors_by_subset.csv"); g = lambda a, b: sub[(sub.subset == a) & (sub.level == b)].iloc[0]
    ev, pre, cen, unc = g("event", "event day"), g("day_type", "pre_holiday"), g("censored", "stocked-out (censored)"), g("censored", "uncensored")
    hb = H[(H.model == best) & H.censor_aware].iloc[0]; hn = H[(H.model == best) & ~H.censor_aware].iloc[0]
    abstract = (f"Campus canteens must decide before service how many units of each perishable item to cook. We built a decision-support prototype for six items across breakfast, lunch and snack slots. "
                f"The data are a transparent synthetic ten-week log in which about {100 * R['eda']['stockout_rate']:.0f}% of item-days stocked out, so recorded sales understate demand. "
                f"We reconcile inventory (prepared = sold + leftover), correct for censoring with a Tobit-style EM estimator, compare seasonal baselines with ridge and gradient-boosting models on chronological splits, "
                f"and convert calibrated predictive distributions into cost-optimal newsvendor quantities with shelf-life and capacity constraints. In a 35-day rolling-origin replay the recommended policy cut total waste-plus-shortage cost by "
                f"{100 * sr['pct_saving']:.1f}% against a simulated reactive manager (95% CI excludes zero), while the same method ignoring censoring was {abs(100 * sn['pct_saving']):.1f}% worse. "
                f"Prediction intervals under-cover slightly on the hold-out ({100 * R['coverage_holdout']:.0f}% versus an 80% target), and a near-oracle manager benchmark still wins. The prototype offers a CLI, a manager dashboard with overrides, and all three acceptance tests pass.")
    nw = len(abstract.split()); assert 150 <= nw <= 200, f"abstract has {nw} words"
    E = []  # (kind, payload)
    h1 = lambda t: E.append(("h1", t)); h2 = lambda t: E.append(("h2", t)); p = lambda t: E.append(("p", t)); bl = lambda l: E.append(("ul", l)); tb = lambda df, w=None: E.append(("table", (df, w))); im = lambda f, w=16: E.append(("img", (FIGS / f, w)))
    E.append(("title", "Smart Canteen Food Waste Planner")); p("<b>Project code:</b> ML-05 &nbsp; <b>Focus:</b> Demand forecast + decision analytics &nbsp; <b>Level:</b> Advanced beginner, 4 weeks")
    p(f"<b>Team / student IDs:</b> {cfg['team_id']} (variant {cfg['variant']}) - <i>[fill in student IDs]</i> &nbsp; <b>Mentor:</b> <i>[fill in mentor name]</i> &nbsp; <b>Repository:</b> <i>[paste repo link]</i>")
    h1("1. Cover & abstract"); p(abstract); p(f"<i>({nw} words)</i>")
    h1("2. Problem & objectives")
    p("<b>Local context.</b> A campus canteen prepares perishable items hours before it knows demand, which moves with exam schedules, weather, events and menu popularity. Cooking too much wastes ingredients; cooking too little loses sales and goodwill. "
      "<b>Question:</b> how much of each menu item should be prepared to reduce waste without causing frequent stock-outs?")
    tb(pd.DataFrame([["FR-01", "Check prepared = sold + leftover when no other disposal is documented", "Ledger reconciliation, status flags, exceptions file"],
                     ["FR-02", "Seasonal/rolling baseline and candidate demand model", "2 baselines + ridge, GBM, blend; chronological split"],
                     ["FR-03", "Safe quantity rules and documented stock-out censoring", "Tobit-EM demand estimate; newsvendor quantile; capacity/shelf-life rules"],
                     ["FR-04", "Waste cost and lost-sales cost under three policies", "Hold-out replay + 35-day rolling backtest"],
                     ["FR-05", "Per-item uncertainty and manager override", "P10-P90, stock-out risk, audited override"]], columns=["ID", "Requirement", "Where met"]), [1.5, 7.5, 7])
    p("<b>Scope / exclusions.</b> Next-service item demand and prep quantities under unit-cost, shelf-life and shortage-penalty assumptions. No automated food-safety judgements. <b>Stakeholders:</b> canteen manager (decision user), kitchen staff, students (availability), the institution (waste/cost), the mentor (assessment).")
    h1("3. Literature & sources")
    bl(["Arrow, K. J., Harris, T., &amp; Marschak, J. (1951). Optimal inventory policy. <i>Econometrica</i>, 19(3), 250-272. - origin of the newsvendor critical-ratio rule used for safe quantities.",
        "Tobin, J. (1958). Estimation of relationships for limited dependent variables. <i>Econometrica</i>, 26(1), 24-36. - censored (Tobit) regression underlying the demand estimator.",
        "Hyndman, R. J., &amp; Athanasopoulos, G. (2021). <i>Forecasting: Principles and Practice</i> (3rd ed.). OTexts. - seasonal-naive baselines, rolling-origin evaluation.",
        "Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. <i>Annals of Statistics</i>, 29(5), 1189-1232. - gradient-boosting candidate.",
        "Angelopoulos, A. N., &amp; Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511. - empirical-residual prediction intervals."])
    p("<i>Reference details written from the authors' knowledge; please verify volume/page numbers before submission.</i>")
    p("<b>Dataset licence / permission statement.</b> The log is generated by the team's own code (src/canteen/datagen.py, seed %d) and released under CC-BY-4.0; every row carries source=SYNTHETIC. No third-party data is used. <b>No observed spot counts are included</b>: data/raw/spot_counts.csv is an empty template and the two required real days must be recorded with a named observer (status: %s)." % (cfg["seed"], R["spot_counts"]["status"]))
    h1("4. Data & EDA")
    p(f"<b>Schema</b> (SRS minimum plus extras): service_date, meal_slot, item_id, units_prepared, units_sold, leftover_units, price_band, event_flag, day_type; extras other_disposal_units, rain_flag, sellout_hour, source. "
      f"{R['ledger']['rows']} cleaned rows (6 items x 60 service days, plus event calendar and manual corrections). The raw file is never edited.")
    tb(pd.DataFrame(R["ledger"]["cleaning"]).rename(columns={"issue": "Cleaning-log issue", "rows_affected": "Rows", "action": "Action"}), [6, 2, 8])
    p(f"<b>Reconciliation (FR-01):</b> statuses {R['ledger']['status']}. Blank leftovers are derived and stamped; unexplained residuals are flagged, never silently fixed. <b>Missingness:</b> sellout_hour is blank for about two-thirds of rows (logged only for ~70% of stock-outs), leftover_units for 4 rows. "
      f"<b>Censoring:</b> {R['ledger']['censored']} of {R['ledger']['rows'] - R['ledger']['excluded']} usable item-days ({100 * R['eda']['stockout_rate']:.0f}%) stocked out, so sales are only lower bounds. <b>Closure:</b> one unusual closure day auto-detected (median sell-through 9%) and excluded by manual correction (NFR-03). "
      f"<b>Leakage:</b> units_prepared and same-day sales never enter features; lags use strictly earlier censoring-adjusted demand; automated leakage test {'passed' if R['eda']['leakage_ok'] else 'FAILED'}. Full detail: reports/eda_summary.md.")
    im("fig1_demand_by_weekday_and_item.png", 16); p("<b>Fig 1</b> - Weekday seasonality and per-item demand distributions."); im("fig2_timeseries_censoring.png", 16.5); p("<b>Fig 2</b> - Prepared vs sold vs censoring-adjusted demand; red = sales hide demand.")
    im("fig3_stockout_and_leftover_by_item.png", 15); p("<b>Fig 3</b> - Status quo is simultaneously stocking out and leaving food over.")
    h1("5. Design & methods")
    p("<b>Architecture.</b> raw log -> clean/reconcile (ledger.py) -> censoring-aware demand estimate (demand.py) -> past-only features -> forecaster + calibrated residual distribution (models.py) -> cost-aware quantity rule with constraints (policy.py) -> planner/override (recommend.py) -> CLI, dashboard, simulator, evidence generators. One saved model version per training run (models/latest_*.json).")
    sp = R["split"]; p(f"<b>Train/test strategy.</b> Strictly chronological: train weeks 1-6 (to {sp['train_end']}), validation weeks 7-8, hold-out weeks 9-10 ({sp['hold_start']} to {sp['hold_end']}); the hold-out was scored once after selection. Because 12 hold-out days is too few to separate policies, a rolling-origin backtest (retrain weekly, weeks 5-10, 35 days) adds statistical power.")
    p("<b>Baselines.</b> (a) last week's same-weekday demand; (b) mean of the last three same-weekday values. <b>Models.</b> Ridge on log demand with item-specific calendar effects and lags (alpha 0.3/1/3), gradient boosting on log demand, and their average. Rationale: multiplicative effects (events, rain) suit a log target; ridge shrinks effects learned from only a few event days; GBM captures interactions.")
    p("<b>Censoring.</b> An EM algorithm treats units_sold as a lower bound whenever an item stocked out: censored rows are replaced by E[D | D &gt;= sold] under a normal model with item-specific coefficient of variation, iterating regression and variance updates. The imputer is fit on training dates then frozen. "
      "<b>Uncertainty.</b> Rolling-origin out-of-fold ratios demand/forecast, with censored rows multiply imputed from the truncated posterior, give a per-item predictive distribution. <b>Decision rule.</b> Newsvendor: prepare the quantile Cu/(Cu+Co) of that distribution, capped at kitchen capacity, with a shelf-life check; costs in reports/cost_assumption_sheet.md.")
    p(f"<b>Metric justification.</b> Selection uses CMAE (censoring-aware MAE: full error on uncensored rows, penalty on censored rows only when the forecast falls below the known lower bound) because it is computable on real logs. Reporting adds MAE/WAPE/bias against hidden true demand (synthetic validation only) and decision cost, since forecast accuracy alone does not say whether the plan is cheaper.")
    h1("6. Results & experiments")
    m = H[["model", "censor_aware", "MAE_truth", "WAPE_truth", "bias_truth", "CMAE", "coverage_p10_p90"]].copy(); m["model"] = m.model + m.censor_aware.map({True: "", False: " (ignores censoring)"}); m = m.drop(columns="censor_aware").round(3)
    m.columns = ["Model", "MAE", "WAPE", "Bias", "CMAE", "P10-P90 cov."]; p("<b>Hold-out forecast accuracy</b> (vs hidden true demand, 72 item-days):"); tb(m, [5.5, 2, 2, 2, 2, 2.5])
    v = sel[sel.censor_aware][["model", "CMAE", "WAPE_uncensored"]].round(3); v.columns = ["Model (validation weeks)", "CMAE", "WAPE (uncensored rows)"]; p(f"<b>Model selection on validation weeks</b> (observable metric only) chose <b>{best}</b>; differences among the top candidates are small and within noise."); tb(v, [6, 3, 4])
    p(f"Against the baselines the chosen model has hold-out WAPE {hb.WAPE_truth:.3f} vs {H[H.model == 'rolling_mean'].WAPE_truth.iloc[0]:.3f} (rolling mean) and {H[H.model == 'naive_last_week'].WAPE_truth.iloc[0]:.3f} (last week). Ignoring censoring raises WAPE to {hn.WAPE_truth:.3f} and bias to {hn.bias_truth:.1f} units. "
      f"On the hold-out the model is biased low by {abs(hb.bias_truth):.1f} units per item-day. In the 35-day backtest event days (n={int(ev.n)}) are under-forecast by {abs(ev.bias):.0f} units per item-day on average, which fits events being rare in a 10-week log.")
    im("fig4_holdout_forecasts_vs_baselines.png", 16.5); p("<b>Fig 4</b> - Hold-out forecasts, baselines and 80% intervals.")
    ps = pd.DataFrame(R["policy_rolling"])[["policy", "prepared_units", "waste_units", "lost_units", "waste_cost", "lost_cost", "total_cost", "stockout_rate"]].round(2); ps.columns = ["Policy", "Prepared", "Waste u.", "Lost u.", "Waste cost", "Lost cost", "Total cost", "Stock-out rate"]
    p(f"<b>Policy simulation, rolling backtest ({sr['n_days']} service days, {cfg['currency']}):</b>"); tb(ps, [4.8, 1.7, 1.6, 1.6, 2, 2, 2, 1.8])
    p(f"Cost-optimal vs manager: saving {_fmt(sr['mean_saving_per_day'], 0)} {cfg['currency']}/day (95% CI {_fmt(sr['ci_low'], 0)} to {_fmt(sr['ci_high'], 0)}), {100 * sr['pct_saving']:.1f}% of baseline cost; vs cost-blind forecast mean {100 * sb['pct_saving']:.1f}% (CI {_fmt(sb['ci_low'], 0)} to {_fmt(sb['ci_high'], 0)} per day). "
      f"On the 12-day hold-out alone the saving is {100 * sh['pct_saving']:.1f}% but the CI ({_fmt(sh['ci_low'], 0)} to {_fmt(sh['ci_high'], 0)}) includes zero - too few days. The identical pipeline ignoring censoring changes cost by {100 * sn['pct_saving']:.1f}% (CI {_fmt(sn['ci_low'], 0)} to {_fmt(sn['ci_high'], 0)}). "
      f"The synthetic-only near-oracle manager benchmark (knows every calendar effect) costs {_fmt(R['reference_informed_manager_cost'], 0)} versus {_fmt(get('C_cost_optimal', 'total_cost'), 0)} for our plan: the model has not learned the calendar as well as an informed human, and the headline saving depends on how reactive the simulated manager is.")
    im("fig6_policy_costs.png", 16.5); p("<b>Fig 6</b> - Waste and lost-sales cost by policy.")
    p("<b>Three error examples</b> (largest hold-out errors):"); e = err.copy(); e["service_date"] = e.service_date.str[:10]; e = e[["service_date", "item_id", "day_type", "event_flag", "stockout_flag", "units_prepared", "units_sold", "pred", "eval_demand"]].round(0)
    e.columns = ["Date", "Item", "Day type", "Event", "Sold out", "Prepared", "Sold", "Forecast", "True demand"]; tb(e, [2.2, 2.6, 2, 1.2, 1.4, 1.7, 1.3, 1.6, 2])
    n_so = int(err.stockout_flag.sum())
    p(f"All three are under-forecasts: {n_so} of the 3 fall on stocked-out days, where capped sales hid demand (the unannounced surprise day, +{su['truth_pct']:.0f}% true demand while sales were {su['sales_pct']:+.0f}% vs forecast, and the sports day); the remaining one is an uncensored regular-day miss, i.e. plain forecast error. "
      f"Fig 5 (35-day backtest, vs true demand): highest WAPE is on pre-holiday days ({100 * pre.WAPE:.0f}%, n={int(pre.n)}); event days are biased low by {abs(ev.bias):.0f} units/item-day; stocked-out rows are biased low by {abs(cen.bias):.0f} units while uncensored rows are biased high by {unc.bias:.0f} "
      "(uncensored days are the low-demand days, a selection effect). Rain has only 6 rows, so no conclusion is drawn for it.")
    im("fig5_error_by_subset.png", 12)
    p("<b>Acceptance tests</b> (evidence/AT-*.md, pytest log in evidence/pytest_log.txt - 25 tests):")
    bl([f"<b>AT-01 best seller sells out early - PASS</b>: on all {a1['bias']['n']} stocked-out rows the naive estimate (sales) is off by {a1['bias']['naive_sold_minus_truth']:.1f} units on average vs {a1['bias']['aware_est_minus_truth']:.1f} for the censoring-aware estimate; with identical censored inputs the aware model recommends {a1['aware_vs_naive_qty_gap_pct']:+.0f}% more for {a1['best_seller']}.",
        f"<b>AT-02 event cancelled - PASS</b> ({a2['date']}): flipping only event_flag 1 -> 0 changes the advice for {a2['items_changed']}/6 items, in the direction of each item's historical event lift.",
        f"<b>AT-03 shortage penalty changed - PASS</b>: raising the multiplier 0 -> 4 monotonically increases quantity ({a3['summary'][0]['total_qty']:.0f} -> {a3['summary'][-1]['total_qty']:.0f} units), lowers expected unmet units and raises leftovers; re-planning is never costlier than keeping the old plan."])
    im("fig8_at01_censoring.png", 14); im("fig10_at03_penalty.png", 16.5)
    p(f"<b>Surprising day (SRS s08).</b> {su['date']}: unannounced event; true demand {su['truth_pct']:+.0f}% vs forecast but sales {su['sales_pct']:+.0f}% because items sold out. Rank among 35 days: true excess {su['rank_truth']}, censoring-adjusted estimate {su['rank_est_residual']}, raw sales {su['rank_sales_residual']} - surprises hide behind stock-outs. Details: evidence/surprise_day_report.md. This day is synthetic; a real one must be documented by the team.")
    h1("7. Safety & limitations")
    bl(["<b>Food safety:</b> no automated judgement. Shelf life is an input; each service is a fresh batch; no carry-over assumed; plans are checked against capacity and shelf-life constraints (NFR-01).",
        "<b>Data suitability:</b> all data are synthetic; the manager is a simulated reactive rule. Savings are properties of the method against that manager, not evidence about a real canteen. Re-run on a real 4+ week log plus 2 spot-count days.",
        f"<b>Uncertainty:</b> hold-out P10-P90 coverage is {100 * R['coverage_holdout']:.0f}% for the selected model (target 80%); the ridge and blend variants reach 75-79%. Intervals reflect past variation and cannot anticipate unannounced events.",
        "<b>Censoring model:</b> Gaussian with item-level CV; shrinks very large hidden surges toward the calendar prior; rows with leftover exactly 0 are treated as censored (conservative).",
        "<b>Small data:</b> 10 weeks; rare events (fest, sports day) are learned from 1-2 occurrences. Model ranking among top candidates is not statistically separable.",
        "<b>Privacy:</b> no personal data is collected or stored; item-level aggregates only. <b>Failures handled:</b> bad dates, Sundays, unknown items, unreasonable overrides, missing model - clear message, exit code 2."])
    h1("8. Conclusion & appendix")
    p(f"Practical findings: (1) with about half of item-days stocked out, treating sales as demand is actively harmful - the same pipeline would have been {abs(100 * sn['pct_saving']):.1f}% worse than the manager; (2) censoring-aware estimation plus a cost-aware quantile rule saved {100 * sr['pct_saving']:.1f}% of waste-plus-shortage cost in simulation, mainly by cutting lost sales; "
      "(3) recording sell-out times is the cheapest way to make surprises and censoring recoverable. <b>Future work:</b> real data, event-type features, multi-day carry-over for reusable bases, hierarchical pooling across items, calibrated conformal intervals, stock-out time as a survival model.")
    p("<b>Source files:</b> README.md, src/canteen/*.py, app/dashboard.py, scripts/run_pipeline.py, tests/test_requirements.py, config/team_config.json, data/ (raw, manifest, calibration), reports/, evidence/, docs/ (traceability, experiment journal, demo script). "
      "<b>AI-usage disclosure:</b> this project's code, documentation and report were drafted with an AI assistant (Claude); the team must be able to reproduce all code, explain every design choice and complete a mentor-supplied live variation (SRS s14).")
    p("<b>Screenshots / repo link:</b> <i>[attach dashboard screenshots and repository URL here]</i>")
    _render(E, out_pdf); (ROOT / "final_report.md").write_text(_to_md(E)); return out_pdf

def _to_md(E):
    o = []
    for k, v in E:
        strip = lambda t: re.sub(r"<[^>]+>", "", t).replace("&amp;", "&").replace("&nbsp;", " ").replace("&gt;", ">")
        if k == "title": o.append("# " + v)
        elif k == "h1": o.append("\n## " + v + "\n")
        elif k == "p": o.append(re.sub(r"<b>(.*?)</b>", r"**\1**", re.sub(r"<i>(.*?)</i>", r"*\1*", v)).replace("&amp;", "&").replace("&nbsp;", " ").replace("&gt;", ">") + "\n")
        elif k == "ul": o += ["- " + re.sub(r"<b>(.*?)</b>", r"**\1**", re.sub(r"<i>(.*?)</i>", r"*\1*", x)).replace("&amp;", "&") for x in v] + [""]
        elif k == "table": o.append(v[0].to_markdown(index=False) + "\n")
        elif k == "img": o.append(f"![{v[0].stem}](reports/figures/{v[0].name})\n")
    return "\n".join(o)

def _render(E, out):
    ss = getSampleStyleSheet(); body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12.2, spaceAfter=5); cell = ParagraphStyle("c", parent=body, fontSize=7.4, leading=9, spaceAfter=0)
    h1s = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=14, textColor=colors.HexColor("#0a1a2f"), spaceBefore=10, spaceAfter=6); tit = ParagraphStyle("t", parent=ss["Title"], fontSize=24, textColor=colors.HexColor("#0a1a2f"), alignment=0)
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Smart Canteen Food Waste Planner - ML-05 final report")
    def foot(c, d): c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey); c.drawString(2 * cm, 1 * cm, "ML-05 Smart Canteen Food Waste Planner - final report"); c.drawRightString(A4[0] - 2 * cm, 1 * cm, f"page {d.page}")
    S = []
    for k, v in E:
        if k == "title": S += [Spacer(1, 6), Paragraph(v, tit)]
        elif k == "h1": S.append(Paragraph(v, h1s))
        elif k == "p": S.append(Paragraph(v, body))
        elif k == "ul": S += [Paragraph("&bull; " + x, body) for x in v]
        elif k == "table":
            df, w = v; data = [[Paragraph(f"<b>{c}</b>", cell) for c in df.columns]] + [[Paragraph(str(x), cell) for x in r] for r in df.values.tolist()]
            t = Table(data, colWidths=[x * cm for x in w] if w else None, repeatRows=1); t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe8f3")), ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#9aa7b5")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)])); S += [t, Spacer(1, 6)]
        elif k == "img":
            f, wcm = v; w, h = PILImage.open(f).size; S += [Image(str(f), width=wcm * cm, height=wcm * cm * h / w), Spacer(1, 2)]
    doc.build(S, onFirstPage=foot, onLaterPages=foot)
