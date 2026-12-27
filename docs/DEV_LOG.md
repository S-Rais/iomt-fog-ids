# Development log — bugs found and fixed

Each entry: symptom → root cause → fix → evidence. Kept for Task-5 (refine & debug)
and Task-7 (integration) deliverables.

## BUG-01 — REDUCED tier trained on 6 features instead of 15
- **Symptom:** first `iomt-ids train` printed `REDUCED | 6 features` although the design says SHAP top-15.
- **Root cause:** `shap_ranking()` assumed multiclass SHAP output as a list or `(classes, rows, features)`.
  SHAP 0.54 returns `(rows, features, classes)` for multiclass LightGBM. With 6 classes the
  code averaged over the wrong axes and produced 6 importances (one per class).
- **Fix:** detect the feature axis by matching its length to the number of features
  (`_feature_importance()`), used by both `train.py` and `m7_explainer.py`.
- **Evidence:** after the fix the REDUCED tier reports 15 features and the explainer returns
  real feature names for alerts.

## BUG-02 — MINIMAL tier slower than FULL per window
- **Symptom:** benchmark p95 per window: FULL 0.148 ms, MINIMAL 0.185 ms — the "cheap" tier was the slowest.
- **Root cause:** scikit-learn `predict_proba()` re-validates input on every call (~0.1 ms);
  for a single row this overhead dominates a depth-6 tree, while LightGBM's raw
  `Booster.predict()` skips it.
- **Fix:** `TreeModel` walks the fitted tree arrays (`tree_.children_left/right`, `feature`,
  `threshold`, `value`) directly in NumPy — at most 6 comparisons per call.
- **Evidence:** see the benchmark table after the fix (MINIMAL p95 well below FULL).

## BUG-03 — LightGBM deprecation warning on every training run
- **Symptom:** `LGBMDeprecationWarning: The argument 'eval_set' is deprecated, use 'eval_X' and 'eval_y'`.
- **Root cause:** LightGBM 4.7 renamed the early-stopping validation argument; versions before it
  only accept `eval_set`, so hard-coding either name breaks one group of users.
- **Fix:** `_eval_kwargs()` inspects `fit()`'s signature and passes whichever form is supported.
- **Evidence:** training output is clean on LightGBM 4.7.0; older versions keep working.

## BUG-04 — Spurious FAILSAFE at the start of every attack
- **Symptom:** S2 (tiered) dropped to FAILSAFE at t = 4.0 s with p95 lag 139 ms although CPU was only ~16 %.
- **Investigation:** the worst detection lags (160–165 ms) all fell at t ≈ 4.5 s; the first alert was raised
  at t = 4.01 s and its explanation took 1,648 ms. Measured separately: `import shap` = 1,640 ms,
  `TreeExplainer(FULL)` = 451 ms.
- **Root cause:** M7 imported SHAP and built the explainer lazily on the first alert. The import holds
  Python's GIL, so the M4 detection thread stalled and the queued windows aged past the budget.
- **Fix:** `Explainer.warm_up()` imports SHAP and builds every tier's explainer, and
  `TieredDetector.warm_up()` runs a few predictions per tier, both before the replay starts.
- **Evidence:** re-run of S2 below — no FAILSAFE at attack onset.

## BUG-05 — Alert storm from a compromised patient-critical device
- **Symptom:** S6 raised 363 alerts, 359 of them "alert_only" for the same device (`infusion-02`).
- **Root cause:** after acting, M6 resets the source's evidence counter. A non-critical source is then
  restricted (and duplicate alerts are suppressed while restricted), but a patient-critical source is
  never restricted, so it re-alerted every K = 3 windows — hundreds of identical alerts for the clinician.
- **Fix:** a per-source cooldown (`restrict_seconds`) for alert-only alerts; suppressed repeats are counted
  (`repeat_alerts_suppressed`) so evidence is not lost.
- **Evidence:** re-run of S6 below.

## BUG-06 — Full-model baseline reported 0 % deadline misses at 4 s lag
- **Symptom:** S6 `--mode full`: detection lag p95 = 4,258 ms but `deadline_miss_rate = 0.0`.
- **Root cause:** to make the baseline always run ML, the gateway set its detector budget to infinity;
  the same field decides `deadline_met`, so every late window was counted as on time.
- **Fix:** separate *enforcing* the budget (`enforce_budget`, tiered mode only) from *measuring* against
  it (always 100 ms). The baseline still always runs ML, but its misses are now reported.
- **Evidence:** re-run below.

## BUG-07 — Response acted after K + 1 windows instead of K (found by testing)
- **Symptom:** test cases TC-RSP-02 and TC-RSP-03 failed: three windows scored 0.9 produced no alert.
- **Root cause:** the per-source EWMA started at 0, so the first attack window only reached
  0.5 × 0.9 = 0.45 < τ = 0.5 and did not count. The design states action after K = 3 sustained
  windows; the code needed 4 (a cold-start bias that also delays detection lag by one window).
- **Fix:** seed the EWMA with the source's first score; later windows update it as before.
- **Evidence:** TC-RSP-02/03 pass; TC-RSP-01 (single spike → no action) and TC-RSP-06 (benign evidence
  decays) still pass, so the fix did not make the response trigger-happy.

## BUG-08 — "Detection rate 0.0" reported for a benign-only scenario
- **Symptom:** `run-all` printed `S1 tiered DR=0.0` although S1 contains no attacks.
- **Root cause:** detection rate = TP / (TP + FN) was computed as TP / max(TP + FN, 1), which turns the
  undefined 0/0 into 0 — it reads as "missed every attack".
- **Fix:** report `None` (shown as n/a) when there are no attack windows, and add `attack_windows`
  to the summary so the denominator is visible.

## BUG-09 — Report crashed after the BUG-08 fix (integration regression)
- **Symptom:** `iomt-ids report` raised `TypeError: 'value' must be an instance of str or bytes, not a float`.
- **Root cause:** S1's detection rate is now "n/a"; the comparison chart passed that string together with
  floats to matplotlib, which then treated the axis as categorical.
- **Fix:** only numeric values are plotted (n/a is drawn as an empty bar); the run log prints "n/a".
- **Lesson:** a metric's type changed in M8 and broke a consumer in the report — covered by re-running
  the full report after every metrics change.
