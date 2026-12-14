# Experiment journal (T7)

Chronological, including the things that went wrong. Settings of every model run are also in `experiments/experiment_log.jsonl`.
Seed 2026 throughout. "Truth" = hidden synthetic demand, used only to validate, never as a feature.

**E1 - generator + ledger.** Built the synthetic log (6 items, 10 weeks, Mon-Sat, negative-binomial demand with weekday, event, rain, day-type effects). Added realistic mess (casing, dd/mm/yyyy, blanks, one duplicate, miscounts, one closure day, one unannounced surprise day). Ledger reconciliation found 4 blank leftovers (derived) and 2 unexplained excess rows.

**E2 - does censoring correction work?** On training-period stocked-out rows: naive "sold = demand" had mean error -21.1 units vs -0.9 for the Tobit-EM estimate. Good sign, kept.

**E3 - first decision backtest (FAILED to separate policies).** With my first generator the simulated manager used the *true* weekday profile and half the event effect (+10% buffer). Over 35 backtest days all policies, including the manager, were within +/-5% of each other (CI crossing zero) and the naive model even looked better. **Diagnosis:** my status quo was near-oracle, so there was nothing to improve. **Decision:** change the manager to a typical reactive rule (mean of the last 2 same-weekday *sales* x 1.10, calendar-blind) and keep the near-oracle manager only as a synthetic-only reference policy. **Disclosure:** this change was motivated by backtest results over weeks 5-10, which overlap the hold-out weeks, so the hold-out is not perfectly pristine with respect to this one design decision (no model hyper-parameter was tuned on it). All savings figures are conditional on that assumed manager.

**E4 - bug.** `pivot_table` silently dropped all-NaN rows, so lag features for future dates were NaN and the planner crashed on GBM. Fixed with groupby/unstack; leakage test still passes.

**E5 - model selection (validation weeks, CMAE).** Candidates: 2 baselines, ridge (alpha 0.3/1/3), GBM, blend, and a ridge fit ignoring censoring. GBM won narrowly (CMAE 7.9 vs blend 8.2, ridge-a3 8.3). On the hold-out the Ridge/blend variants were slightly more accurate than GBM (WAPE 0.186-0.195 vs 0.200). Selection was done on validation only and **not revisited**; the differences are within noise.

**E6 - acceptance tests redesigned (my test, not the model, was wrong).** AT-01 initially compared how much each model's forecast "dropped" after an injected early sell-out, but my injection also removed real high-demand information, so both dropped. New criterion: on identical censored inputs the aware model must recommend more than the naive one and be closer to truth (+27%). AT-03 initially asserted lost-sales *cost* falls as the penalty rises; but unit cost rises with the penalty. Correct invariants: quantity up, unmet units down, leftovers up, re-planning never costlier than the old plan.

**E7 - surprise day.** The injected surprise (+43% true demand) was almost invisible in sales (-6% vs forecast) because items sold out; the censoring-adjusted estimate ranks it 10th of 35 days and raw sales 14th. I did **not** tune a detector until it found it; the report documents the finding instead (stock-outs are the signal; log sell-out hours).

**E8 - interval calibration.** Hold-out P10-P90 coverage was 68% (target 80%). Cause: censored rows entered the residual distribution at their conditional mean, understating variance. Fix: multiple imputation from the truncated posterior (8 draws). Coverage became 71% (GBM) and 75-79% (ridge/blend). Still under target; reported as a limitation, not hidden.

**E9 - final numbers.** See `reports/results_table.md` (auto-generated). 35-day backtest: cost-optimal vs manager -11.7% total cost (95% CI excludes 0); same method ignoring censoring -> worse than the manager. 12-day hold-out alone: CI includes 0.

**Not done / honest gaps:** no real data, no real spot counts, no real surprise day, no demo video; the near-oracle benchmark still beats the model.
