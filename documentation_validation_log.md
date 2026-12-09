# Validation-stage design log (test split untouched until the freeze commit)

All changes below were made after inspecting VALIDATION outputs only (2024 events). The test split
(2025-01-01..2026-08-31) was not run, scored or inspected before the freeze commit.

1. Parser: case-insensitive magnitude regex (GDACS writes "Magnitude 7.4M").
2. Effect model: fixed a parent-column ordering bug in the dowhy.gcm prediction call (in-sample r rose from -0.09 to 0.97).
3. Effect model: Y mechanism uses Poisson-loss gradient boosting (conditional mean for zero-inflated, heavy-tailed late units).
   A log-scale SCM with Duan smearing was tried and rejected (mean over-prediction 377k vs 8k on train).
4. Edge-delay pathway: case-level Poisson regressor for effect of transport delays without node outage.
5. Exposure outage size: log-link Poisson GLM instead of trees (grouped 5-fold CV on train: MAE 4.27 vs 4.89; 13.3 vs 17.1 on outages > 30).
6. Expected-loss candidates: sum over nodes with p_hit >= 0.2 of p_hit x E[Y | do(T = outage)].
7. Data/tooling fixes affecting all systems equally: country-constrained gazetteer; GDELT evidence carries the GDELT
   location coordinates (withheld under the 'partial' condition); USGS-GDACS matching requires |dM| <= 0.3;
   audit uses authoritative-source priority (USGS > GDACS > news) for numeric fields.
8. Response: stochastic twin verification over comonotone exposure scenarios; coverage plan added to MILP plans;
   verification is triggered when p_hit >= 0.5 or p_edge >= 0.5 or the DoWhy effect >= materiality, and the twin's
   scenario counterfactual (hold minus baseline) provides the materiality decision and effect estimate.
Truth (simulator) was not changed by any of these steps except that steps 7 re-shortlisted 444 hazard cases whose truth
was computed with the unchanged hazard model; 400 sampled existing truths re-generated identically.

## Post-freeze steps (disclosed in the paper)
- Re-scoring: the oracle diagnostic found a cheaper action in C-GDELT-008648 (260,787 CU). All systems were re-scored against the
  best observed action. Original frozen-reference scores kept in `results/scores_ref_test_frozen_reference.csv` (same ranking).
- Stress tests (13 Oct 2026), prespecified before running: base, A buffers x0.5, B backorder cost x2, C both, on the 400-case
  network-size subset. Truth recomputed per scenario (`ACSC_SKIP_DO=1` skips do()-truth, not needed here). Frozen models and
  thresholds; the twin check in E sees each scenario's buffers and costs. All action keys from any scenario evaluated in every
  scenario (`sensBase` is a copy of the ref truth so the main benchmark files stay unchanged).
- Twin fix found by scenario A: `_realloc` crashed when no donor warehouse remained (empty float index). Index arrays now int.
  This path never ran in the reference benchmark (it would have crashed), so earlier results are unaffected.
- Correction (13 Oct 2026, found during the clean-room audit): in the first stress-test run the backorder-cost change was
  applied twice, once by the `ACSC_BACKORDER_MULT` environment variable and once by `sim_override.json`. Scenarios B and C
  therefore ran at 4x backorder cost, not the stated 2x (truth and E's twin check were consistent with each other at 4x).
  Base and A were unaffected. The environment variable was removed, B and C were re-simulated and re-scored at 2x, and the
  4x outputs are archived in `outputs/sens_4x_archive/`. The paper reports only the corrected 2x runs.
- The OOD record files and all stress-test inputs and outputs were not in the repository (ignored or untracked) and are
  now committed, so `src/repro_check.py` can rebuild every table from a fresh clone. `src/make_scenarios.py` scripts the
  scenario inputs that were first made by hand.
