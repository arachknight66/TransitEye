# PLAN.md

## Roadmap contract

Prepare a separate four-class cohort for automated batch triage, counting distinct verified sector observations and keeping all sectors of a TIC in one partition. Compare models at a frozen target-level review budget on a fresh representative cohort.

This is the authoritative five-phase implementation sequence. Work within a phase follows task order
unless a task explicitly states otherwise. A phase is complete only after its verification gate
passes and `PROGRESS.md` records the evidence.

## Completeness map and detection tool (approved 2026-12-12)

User request (2026-12-12): turn TransitEye into a tool that can be used to search TESS light curves
for transiting planets, with a measured answer to "what can the detector see?". The deliverable is a
completeness map, the probability of recovering a planet as a function of period and radius,
which regenerates from one command, and a known-planet audit in which every confirmed planet in the
sample is either recovered or has its miss explained. Classifier work is frozen: no new model
families, no retraining, no new held-out tests of classifiers. Candidates remain candidates; no
output may imply that a detection confirms a planet.

Shared definitions, fixed before any phase runs:

- **Search under test.** The blind search that `analyze_light_curve` runs with default
  `AnalysisSettings` (biweight v1, physical duration grid, robust out-of-transit SNR). Frozen
  protocols keep their legacy pins; no completeness or audit code may inherit them.
- **Recovered.** A candidate with SNR at or above the service threshold whose period matches the
  injected (or catalogue) period within 1%, or an alias in {1/3, 1/2, 2, 3} within 1%, and whose epoch
  lies within half a transit duration of an injected transit (after folding at the injected
  period). Alias recoveries are counted and reported separately.
- **Binomial uncertainty.** Wilson score intervals at 68% and 95% for every recovery fraction.
- **Substrate.** Real TESS light curves with TIC radius, log g and Teff. Amended 2026-12-12 after
  the Phase 2 pilot: the development cohort was selected for catalogued eclipsing binaries and
  TOIs (pilot: robust scatter 380 ppm to 19%, own signals in 20 of 28 hosts), so the map uses a
  separate frozen substrate of randomly drawn SPOC 2-minute light curves from sectors 14, 27, 40,
  55 and 67, excluding every TIC in the development manifest (split name
  `completeness_substrate`; `scripts/build_completeness_substrate.py`). It is never used for
  classifier training or evaluation. The selection, calibration and spent 631-source partitions
  are never injected into. Results are also reported for "quiet" hosts whose own blind search
  returns no candidate. Orbits with a/R* < 2 (inside the Roche limit) are excluded and counted.
- **Determinism.** Every random draw is seeded from (config seed, host id, cell, trial index).

Status on 2026-12-25 (all code merged into `main`, PRs #18 to #21; evidence in PROGRESS):

| Phase | State |
|---|---|
| 1 Search correctness | Gate passed 2026-12-12 |
| 2 Completeness map | Gate passed 2026-12-23 on map v3, after v1 and v2 failed earlier forms of it |
| 3 Known-planet audit | Audit done; the (period, radius) calibration check **failed** |
| 4 MCMC | Built; (a) interval coverage and (b) published values failed narrowly at first and **passed** when repeated on new planets under rules fixed in advance |
| 5 Tool and comparisons | Tool, TLS comparison and vetting measurement done; in the ten-star check all five planets were found and three of five binaries were found and rejected, two were missed; the release gate is open because of phase 3 |

The user decided on 2026-12-25 to merge with these failures recorded and to fix them later. Any new
coverage run needs its rule fixed here first and starts only when the user asks for it.

### Phase 1 — Search correctness and a single search entry point

Goal: the map must measure the detector the tool actually runs, not a frozen variant of it.

- [x] Extract the blind-search stage of `analyze_light_curve` (prepare → pass-1 detrend → physical
  BLS with per-band detrending → candidate list) into one public function,
  `transiteye.detection.search.blind_search`, and make the service call it. The completeness,
  audit and comparison code call the same function.
- [x] Add known-transit masking for characterisation: catalogue events passed to the service are
  added to the pass-2 detrending mask only. The blind search never sees them.
- [x] Add exposure-integrated, limb-darkened (batman, quadratic) transit injection in physical
  units: planet radius, impact parameter and host density give depth and duration, and injection
  happens on the light curve before preparation and detrending.
- [x] Run Ledger A (depth transfer function) with the physical grid on real quiet and active hosts
  from the local archive.
- Done when: (a) the service produces bit-identical candidates before and after the refactor on
  fixtures; (b) a test proves known-event masking leaves the search output unchanged and only alters
  pass-2 flux; (c) injected batman transits recover the injected depth and T14 within 2% on noiseless
  substrate and match the analytic depth k² times the limb-darkening factor; (d) Ledger A median
  measurement retention ≥ 0.95 and 5th percentile ≥ 0.85 for durations up to 13 h on real hosts.
- Verification: unit tests for (a)–(c) in CI; Ledger A result JSON recorded in PROGRESS with
  host list and hashes.
- Gate passed 2026-12-12 (PROGRESS, "Completeness plan Phase 1").

### Phase 2 — Injection-recovery engine and the completeness map

Goal: P(recovered | period, radius) with honest binomial errors, from one command.

- [x] `transiteye completeness --config configs/completeness.v1.toml --out <dir>`: grid of
  log-spaced cells (default 8 periods over 0.5–30 d × 8 radii over 0.5–16 R⊕); in each cell draw
  period and radius log-uniformly, impact parameter uniformly in [0, 0.9] and epoch uniformly; set
  a/R* from the host's TIC density and Kepler's third law; inject before detrending; run
  `blind_search`; record every trial (inputs, expected SNR, all candidates, match outcome).
- [x] Resumable per-trial checkpoints, a config hash and an input manifest hash in every output;
  parallel workers on CPU, CUDA when available.
- [x] Outputs: `trials.parquet`, `completeness.json` (cell counts, fractions, Wilson intervals),
  `completeness.png` heatmap with per-cell counts, and `recovery_vs_snr.png`.
- Done when: (a) rerunning the command with the same config reproduces `completeness.json`
  byte-for-byte; (b) recovery versus *expected* SNR rises monotonically and crosses 50% within
  ±1.5 of the detection threshold (physics check that the search behaves like a matched filter);
  (c) recovery is ≥ 0.95 in every cell where the median expected SNR exceeds 20 and at least two
  transits fall in valid data; (d) every cell has ≥ 50 trials, so 95% Wilson half-widths are ≤ 0.14.
- Verification: a white-noise synthetic substrate test (analytic expectation), the reproducibility
  test in CI on a two-cell miniature grid, and the full map on the laptop, recorded in PROGRESS.
- Gate revision (decided by the user on 2026-12-22, after map v1 failed criterion (c); recorded
  here because it changes an evaluation criterion after seeing results). Map v1 showed two flaws
  in how (c) was defined, not in the search: it counted periods beyond the searched range (about
  half the baseline; 5 of 31 strong misses), and its expected SNR assumed white noise, so hosts
  with their own variability or eclipses were called "strong" when their real SNR was lower
  (29 of 31 strong misses). Revised (c): a trial is *searchable* if at least two transits fall in
  valid data and its period is inside the searched range; a cell qualifies if its searchable
  trials have median *correlated-noise* expected SNR above 20 (depth times sqrt(covered transits)
  over the robust scatter of the host's flux averaged on the transit duration; equal to the
  white-noise value for white noise) and it has at least 50 counted trials; every qualifying cell
  must recover at least 0.95 of its searchable trials (`strong_signal_gate` in
  `completeness.json`). Criteria (a), (b) and (d) are unchanged. Because the revision was made
  after seeing v1, it is tested only on a fresh run: `configs/completeness.v2.toml` (new seed,
  so new injections; 100 trials per cell; the corrected residual search,
  which excludes masked cadences from later periodograms and their noise). Map v1 stays as
  measured. The v2 run starts only on the user's go-ahead.
  Correction (2026-12-22): this entry first said v2 had "a new host draw". It did not. Only 298 of
  the 400 substrate products are usable and the config asks for 300, so v1 and v2 used the same 298
  stars with different injections.
- Second gate revision (approved by the user on 2026-12-22, after map v2 failed the first one;
  frozen here before map v3 exists). The cell-median rule tests a mixture: a cell with median SNR
  above 20 still holds injections far below the threshold on noisy stars. Final (c): a *strong*
  trial is searchable and has its own correlated-noise expected SNR above 20. The gate passes when
  (i) the pooled 95% Wilson lower bound of strong-trial recovery is at least 0.95 and (ii) every
  cell with at least 20 strong trials recovers at least 0.95 of them
  (`strong_signal_gate_per_trial`). On v2 the pooled rate was 1,539/1,542, so v2 suggested this
  rule and cannot confirm it. The test is map v3, `configs/completeness.v3.toml`: new seed and new
  stars (sectors 17, 33, 46, 58 and 72, sharing no TIC with the development cohort or the v1/v2
  substrate); search settings unchanged from v2. If v3 fails, Phase 2 is recorded as not met and
  the gate is not revised again. The failures of v1 and v2 stay on record.
- Gate passed 2026-12-23 on map v3 (PROGRESS, "Phase 2, map v3"): 1,517 of 1,517 strong trials,
  95% Wilson lower bound 0.9975, 22 of 22 cells.
- Reliability, reported without a gate: completeness says nothing about false detections. The
  search-wide false-alarm probability at the SNR 7 threshold is measured on the v3 stars with
  sign-inverted light curves (`transiteye calibrate-fap`).

### Phase 3 — Known-planet audit

Goal: every confirmed planet in the sample is recovered, or its miss has a measured reason.

- [x] Run `blind_search` on each confirmed-planet host in the local archive (catalogue ephemerides
  are used only for scoring, never as search input).
- [x] One row per planet: recovered (direct or alias) or missed, with the first applicable reason
  from a fixed ladder: fewer than two transits in valid cadences; period outside the searched
  range; expected SNR below threshold; transit depth removed by detrending (measured retention <
  0.5); outranked by a stronger signal in the same light curve (found when that signal is masked);
  unexplained.
- [ ] Cross-check against the map: the sum of map probabilities at each planet's (P, Rp) must agree
  with the recovered count within its Poisson-binomial 95% interval. **Failed** 2026-12-23: 464
  recovered, 651 +/- 13 predicted. Judged by expected SNR the two agree (529 against 539 +/- 8).
- Done when: zero "unexplained" rows remain, or each one is investigated and documented; the map
  calibration check passes; `transiteye audit-known-planets` regenerates the table.
- Verification: the table and the calibration check in PROGRESS; tests for every ladder rung on
  constructed light curves.

### Phase 4 — Physical characterisation with MCMC

Goal: posteriors for each candidate, with a convergence check that cannot be skipped.

- [x] Add `emcee` and a batman likelihood: T0, P, Rp/R*, b, ρ*, Kipping q1 and q2, a jitter term;
  supersampled over the product's exposure; detrended flux with known events masked (Phase 1).
- [x] Compute the integrated autocorrelation time τ for every parameter; require chain length
  ≥ 50 τ_max after burn-in (burn-in = 5 τ_max) and a stable τ estimate, otherwise extend the chain
  up to a cap and then flag the fit "unconverged".
- [ ] Optional: a celerite2 GP noise model for variable hosts, selected by a pre-declared
  variability statistic, compared with the biweight path on injections. Not done in this form. A
  celerite2 noise model is used in every fit since 2026-12-24, on the detrended flux.
- Done when: (a) on injections the 68% and 95% credible intervals cover the truth at nominal rates
  (Wilson intervals include 0.68 and 0.95) for P, T0, Rp/R*, b and ρ*; (b) on recovered known
  planets, pulls against archive values have median |pull| < 1 and no unconverged fit is reported as
  converged.
- Comparison protocol for (b), fixed 2026-12-23 before any fit was compared: 60 planets drawn by
  hash (seed 20261223) from those the audit recovered at their own period and whose NASA Exoplanet
  Archive default parameter set gives Rp/R* and P with errors; the tool's chain unchanged; pull =
  difference over the quadrature sum of the facing errors; T0 only where the archive states
  BJD-TDB. Passes if the median |pull| is below 1 for each of P, T0, Rp/R*, b and rho*.
  Unconverged or misfitting fits are left out of the medians and listed
  (`transiteye compare-parameters`).
- Outcome 2026-12-23: (b) FAILED on T0 (median |pull| 1.03, limit 1); the other four parameters
  passed (PROGRESS). One accepted fit was grazing (Kepler-1590 b, radius ratio 37 times too large).
- Repeat, fixed 2026-12-23 before any of its fits existed; noise model replaced on 2026-12-24,
  still before any. The first correction (log-likelihood divided by F^2, the time-averaging excess)
  failed the coverage test below: 68% intervals covered the truth 78-96% of the time. The noise is
  now a Gaussian process, white noise plus a damped random walk, fitted to the out-of-transit flux.
  Grazing solutions are withheld like unconverged ones.
  - Coverage first, by the unchanged rule of (a): Wilson intervals of the HPD coverage include 0.68
    and 0.95 for P, T0, Rp/R*, b and rho*, with exponential correlated noise at 0.4 of the white
    amplitude (200 trials) and with white noise (100). A third set with smoothly filtered noise,
    which the model does not describe, is reported without a gate (100). If this fails, the
    comparison is not run and (b) stays recorded as failed.
  - Then the comparison on 60 *other* planets (the first 60 excluded, seed 20261224), with the same
    selection rule, pull definition and limit. If it fails, (b) is recorded as not met.
- Outcome 2026-12-25: the coverage rule **failed** (17 of 20 checks; misses of 0.002 to 0.013), so the
  comparison was not repeated and (b) stays failed.
- Coverage retest, fixed 2026-12-25 before any of its trials exist and started the same day when the
  user asked for it. The first rule made no allowance for 20 checks at once: a calibrated method
  would fail it about 64% of the time if the checks were independent. The same 20 checks are
  repeated with intervals of joint error rate 5% (Bonferroni, z = 3.02) on new simulated planets:
  trials 1000-1299 with exponential noise at 0.4 of the white amplitude, trials 2000-2299 with white
  noise (`scripts/mcmc_coverage.py --checks 20`). The method is unchanged. With 300 trials a pass
  means that coverage is within about 0.08 of 0.68 and 0.04 of 0.95, not that it is exact. It is run
  once and its result stands. If it passes, the comparison on 60 other planets follows as fixed
  above. The first failure is quoted with it in either case.
- Outcome 2026-12-26: the coverage retest **passed** (20 of 20 checks) and the comparison on 60 other
  planets **passed** (median |pull| 0.47 to 0.74), so (a) and (b) are met (PROGRESS).
- Verification: simulation-based coverage test (small version in CI); known-planet comparison
  table in PROGRESS.

### Phase 5 — Comparisons and the end-to-end tool

Goal: one command from a TIC to a vetted, characterised, inspectable candidate report.

- [x] `transiteye detect TIC <id>`: fetch verified products, blind search, vetting (odd/even,
  secondary, centroid, density), MCMC fit, and a self-contained HTML report with the vetting plots
  and the completeness at the candidate's period and radius. The report states that candidates are
  not confirmed planets.
- [x] Transit Least Squares as an optional search back end, compared with BLS on the identical
  Phase 2 injections (same seeds and hosts): a second map and a per-cell difference with paired
  binomial tests.
- [x] Vetting reliability (added 2026-12-23 after map v3 measured false detections on 46% of its
  stars; reported without a gate, since no criterion was set in advance). `transiteye
  measure-vetting` applies the unchanged vetting thresholds to inverted light curves (every
  detection is false) and to 300 recovered injections (every match is a planet), so rejection and
  its cost are always quoted together. The first run on the v3 stars is the baseline of the
  current rules. Any change to the rules is designed on the v2 stars only, frozen here, and then
  run once on the v3 stars. Inverted light curves represent variability and systematics, not
  real eclipses that mimic planets.
  Baseline (PROGRESS) 2026-12-23. Rule changes under design on the v2 stars: the odd/even test with
  a local baseline and control-window errors (`odd_even_method`), moving a candidate to twice its
  period when every second event is absent (`resolve_half_period`), and fitting density and radius
  below SNR 10 (`density_diagnostic_min_snr`). The final choice is frozen here before the v3 run.
  Frozen 2026-12-24, before any v3 star was vetted with them: (1) `odd_even_method =
  "local_control"`; (2) `resolve_half_period = true`; (3) `density_diagnostic_min_snr = 7`; (4) a
  candidate whose correlated-noise SNR is below 5 is "not fully vetted", never a candidate. All
  other thresholds are unchanged. On the v2 stars, where they were chosen, they keep 261 of 298
  planets (253 before) and leave 20 of 298 stars with a passing false alarm (36 before; 1 before
  and 3 after at SNR 20 and above). One run on the v3 stars follows, with the same hosts and
  injections as the baseline (245 of 296 kept, 25 of 294 stars passing), and is reported whatever
  it shows. The rules replace the old ones if both numbers are no worse than the baseline;
  otherwise the old ones stay and the result is recorded. No further tuning.
  Outcome 2026-12-24: the condition is met (255 of 296 planets kept, false alarms passing on 17 of
  294 stars), so the new rules replace the old ones (PROGRESS).
- [ ] Release gate: all phase gates pass, full test suite and CI pass, `make`-style one-command
  regeneration of the map, audit and comparison documented in README.
- Done when: the end-to-end command runs on at least five known planets and five eclipsing binaries
  from the local archive and produces correct reports; the TLS comparison is recorded.
- Verification: an end-to-end smoke test on a fixture in CI; the ten-target run in PROGRESS.

## A real working project (Phase 1 approved 2026-12-26)

User request (2026-12-26): make TransitEye a real working project. Five phases were proposed: run
anywhere; completeness for the star at hand; false alarms and real impostors; many sectors together;
one product with a first survey. All five are approved, Phase 5 since 2026-12-29.
Classifier work stays frozen.

### Phase 1 — Make it run anywhere

1. Package completeness map v3 and use it by default. Withhold it when the search settings differ from
   those it was measured with.
2. Package one real light curve with a known planet, so that the tool and its example run without a
   download. This sample and the map are the only data files allowed in Git.
3. Explain missing desktop packages and an unreachable archive in plain words, without a traceback.
4. Add the MIT licence file.
5. Install the built package on Linux, Windows and macOS in CI, then search the sample from the command
   line and in the desktop.

**Gate:** on a clean computer, a person new to the project gets a report for a known planet, with a
completeness figure, using the README alone. If Windows or macOS fails, state Linux only and carry on.

### Phase 2 — Read a silence (approved 2026-12-27)

A non-detection is a measurement only if the sensitivity at that star is known. Replace the map's
average over stars by a calculation for the star at hand (`transiteye.evaluation.sensitivity`):

    P(found | P, Rp, star) = < f( S(P, Rp, b, t0; star) ) >  over b and t0,
    S = depth x sqrt(covered transits) / sigma(T14).

`f` is the recovery curve of map v3 (nondecreasing, 14 bins). `S` is zero below two covered transits.
Beyond the longest searched period P_max a planet can be found at P/2 or P/3, where `S` falls by the
square root of that factor. `b` is uniform in [0, 0.9] as in the injections; `t0` is uniform in phase.

Development used only spent data. Correlated noise rather than white noise in `S`, and the treatment of
periods beyond P_max, were chosen on the injections of maps v3 and v2. Nothing was changed after the
first comparison with real planets (commit 1f7c4aa). On map v2's injections, into other stars than the
curve's, 2,366 +/- 23 were predicted and 2,365 found; on the audited planets with catalogue radii, 530.4 +/- 9.7 predicted and 538 found (noisiest
third 32.6 +/- 2.5 and 33). Not every subgroup agreed: 3 of 18 overlapping checks were outside 95%,
including the noisiest third of the v2 injections (481 +/- 10 predicted, 458 found).

**Confirming test, frozen before any of its light curves is searched for it:**

- Sample: every NASA-archive planet host in the `selection` and `calibration` partitions of the
  development manifest (421 stars), one light curve each (lowest sector), as in the audit. No audit or
  map has used them. They did serve to select and calibrate the classifiers, which this does not use.
- Inputs of the prediction: catalogue period and radius (`pl_rade`, archive table of 2026-12-27,
  SHA-256 `d1e35c52…`), the TIC radius and log g, and the light curve's noise and time stamps. The
  predictions are written and hashed before the search runs. Planets without these inputs are left
  out and counted. The curve is `recovery_curve.json`, SHA-256 `23264e6c…`.
- Found: the audit's rule (period within 1% or an accepted alias, and epoch).
- **Pass:** the number found lies within the 95% range (1.96 SD: binomial plus the curve's finite
  trials) both for all planets and for the third with the largest R*^2 x noise.
- Known weakness: few planets are expected in the noisiest third, so that part can detect only a
  large error. Other groups, and what the average-star map predicts for the same planets, are
  reported without a rule.
- One run. **If it fails:** record it, withhold the chart from the report, and state completeness only
  where the map has similar stars. No second rule.
- **Passed 2026-12-27** (PROGRESS): 494 planets, 29 found, 29.2 +/- 3.1 predicted; noisiest third 1 found,
  0.7 +/- 0.9 predicted. The second part is as weak as feared.

### Phase 3 — Trust a candidate (approved 2026-12-27)

An inverted light curve can stand for noise but not for an eclipse. Measure vetting on real impostors,
then reduce the strong false alarms on variable stars (SNR 10 and above, 11 of 294 stars of map v3).

1. **Sample** (`scripts/build_impostor_sample.py`, one light curve per star, period 0.3 to 13 d):
   catalogued eclipsing binaries; TESS objects of interest that follow-up rejected (FP, FA), on stars not
   used before; and known planets that the audit's blind search found. Each star is fixed in a `design` or a `confirm`
   half before any of them is vetted. Binaries: design from `train`, confirm from `selection` and
   `calibration`. Their light curves trained classifiers, which this does not use; no vetting rule has
   been chosen on them.
2. **Measure** the rules as they stand on the design half (`transiteye measure-impostors`), and save the
   light curves the tests see. For the inverted light curves, the stars of maps v2 and v3 are design stars:
   both have been used to choose or confirm rules.
3. **Design** new tests on the design stars only. A candidate must be more than one swing of the star's own
   variation.
4. **Freeze** the new rules and the pass rule here, then make one confirming run on the confirm half and on
   the inverted light curves of new random stars (`scripts/build_confirm_sample.py`).
5. **If it fails:** keep the present rules, and mark every candidate on a variable star for checking by eye.

**Design result (design stars only, `scripts/check_vetting_rules.py`).** The rules of 2026-12-24 passed 20 of
391 binaries and 121 of 413 rejected objects that the search found, kept 195 of 239 planets, and passed a strong
false alarm on 22 of 592 inverted stars. Three changes, in `transiteye.execution.detect`:

- *Not one swing among many:* the depth over the spread of box depths at every other phase of the same period
  must be at least 4.5, else "not fully vetted". The 195 planets start at 5.1.
- *Too long for the star:* density z must be above -2 (it was -3); the upper limit stays at 3.
- *No stellar radius:* "not fully vetted", because the size test cannot run.

On the design stars these leave strong false alarms on 5 stars, 190 planets, 5 binaries and 76 rejected objects. An idea
that was dropped: failing every secondary too deep for a planet, which would have lost 17 of the 195 planets.

**Frozen 2026-12-27, before any confirm star is vetted:**

- Stars: `confirm_sample.json`, SHA-256 `417dbae7...`: 261 planets, 400 binaries, 488 rejected objects, and 500 new
  random stars turned upside down (sectors 20, 37, 49, 63, 80).
- Each candidate gets both verdicts from the same measurements (`compare_rules`).
- **Pass:** the stars with a strong false alarm (SNR 10 or above) that passes are at least halved, **and** at
  most 5% of the planets that the old rules keep are lost. This replaces the rule first proposed here, "no fewer planets
  kept": the new rules can only remove candidates, and on the design stars they cost 2.6%, so it could hardly pass.
- Reported without a rule: binaries and rejected objects that pass, by both sets of rules. Most of the gain there comes from
  the missing radius, not from recognising an eclipse.
- One run. If it fails, step 5 applies and no third set of rules is tried on these stars.
- **Passed 2026-12-27** (PROGRESS): strong false alarms on 6 stars instead of 13 (6 was the most allowed), and
  202 planets kept instead of 210. These stars are now spent.

### Phase 4 — Search several sectors together (approved 2026-12-27)

`detect` searches each sector alone, so a planet needs its events inside one sector. Events in different
sectors add up: SNR grows as the square root of the number of events, and orbits longer than half a
sector come into reach.

1. **Search** (`transiteye.detection.multisector`). Each sector is detrended alone, binned to ten minutes and
   weighted by its own scatter. The period grid is even in f^(1/3) (Ofir 2014), because a drift of T/3
   over the baseline is as fine as needed at every period. Periods 0.5 to 100 d. The
   statistic is the SNR left when the strongest event is dropped, with at least three observed events that
   agree in depth. Two events are not enough: a first trial paired unrelated dips on most stars. Each
   sector's noise includes the star's correlated noise over three hours.
   A period is dropped when more than a tenth of its events are missing; one spoilt event is allowed.
2. **Allowed periods.** Gaps leave several periods possible. The result lists all of them: every other
   peak of the periodogram built on the same dips, and the multiples beyond the searched range. The
   reported period is a convention, and vetting that depends on the period must say so.
3. **Vet the joint candidate** with the present tests on all sectors. The centroid test must be made per
   sector and then combined, because the camera's orientation changes and shifts in pixels would cancel.
   Before the star-density test, sectors and transits that come early or late are lined up where the
   data show it, and what timing is left is modelled as blur, at most a hundredth of the period.
4. **Report** one joint section next to the sections of the single sectors, which stay as they are.
5. **Design** thresholds on spent stars only (maps v1 to v3, audit, Phases 2 and 3), with their inverted
   light curves for false alarms. The joint SNR has its own scale: more periods are tried, and the noise is
   measured on bins, so its threshold is set to give the false-alarm rate of the search of one sector.
   The design run (`scripts/build_multisector_sample.py`, `transiteye measure-joint`) takes up to 120
   stars per arm: audited hosts with a planet of expected SNR 4 to 12 in one sector, and inverted random
   stars, each with two to six sectors. Both searches go through the vetting of `detect`. Stars are
   divided into a design and a confirming half by a hash of the name; the confirming half stays closed.
   Its stars were seen before by the search of one sector and by vetting, but not by the joint search.
6. **Frozen for the confirming run (2026-12-28), before any star of that half was fetched or searched.**
   - Code: the commit that adds this text. The search and the vetting do not change before the result.
   - Stars: `scripts/build_multisector_sample.py --half confirm` with its default options and the inputs of
     the design half. Run: `transiteye measure-joint --half confirm`, once.
   - Reading: signals that pass vetting; joint SNR at least 6.5, single sectors at least 7.
   - Pass, all three: (a) the joint search finds more listed planets than single sectors, with a one-sided
     exact paired test below 0.05; (b) it raises an alarm on no more inverted stars; (c) the true period is
     among the allowed ones for at least 95% of the planets it finds.
   - Failed stars are reported and count for neither search. More than 5% failed means no verdict until the
     cause is known. The other thresholds are reported and decide nothing.
   After a pass, `detect --joint` takes 6.5 as its threshold (7 now), and completeness is measured by number
   of sectors.
   **Result (2026-12-29): failed.** (a) 60 against 52 planets, p = 0.076; (b) and (c) met. See PROGRESS.
7. **If it fails:** (this applies) keep the search of single sectors, and report signals that repeat between sectors at
   the same period.
8. **Second attempt, with a different question (requested by the user 2026-12-29).** The first test asked the
   joint search to replace the search of single sectors. On all 427 stars searched so far, now spent, it finds
   planets that single sectors miss, and misses some that they find. So both are used
   (`transiteye.detection.combine`). A signal that passes vetting counts when it has
   - an SNR of at least 7 without its strongest event, in all sectors together; or
   - an SNR of at least 8 in one sector; or
   - an SNR of at least 7 in each of two sectors, at the same period within 1%.

   On the spent stars this gives 131 planets of 319 against 106 for single sectors at SNR 7 (29 gained, 4
   lost), and alarms on 11 of 220 inverted stars against 20. The rule was chosen on these stars, so the
   numbers are optimistic. A joint threshold of 6.5 gives 140 planets and 14 alarms; 7 was kept for its fewer
   alarms and because it is the threshold of the rest of the tool.
9. **Frozen for the second confirming run (2026-12-29), before any of its stars was fetched or searched.**
   - Code: the commit that adds this text. Search, vetting and combination do not change before the result.
   - Stars: `scripts/build_multisector_sample.py --toi --half confirm --stars 150`, at most six sectors each,
     with both samples of the first test given as used. The planet arm is stars with TESS planets or planet
     candidates (dispositions PC, CP and KP only) outside the audit, one of them with an expected SNR of 4 to
     12 in one sector. The stars of the audit in that range are used up. Many of these candidates are not
     confirmed, so this measures whether catalogued signals are found again; the TESS team often used several
     sectors to find them, which may favour a search of several sectors. The inverted arm is random stars of
     the vetting runs never used by the joint search and without catalogued candidates. Every star of the
     sample is searched before any result is read.
   - Run: `transiteye measure-joint --half confirm`, once. The block `combined` of its summary is the result.
   - Pass, all three: (a) the combined verdict finds more catalogued planets than single sectors at SNR 7,
     with a one-sided exact paired test below 0.05; (b) it raises an alarm on no more inverted stars; (c) the
     true period is the reported one or among the allowed ones for at least 90% of the planets it finds. The
     first test asked for 95% of the joint search alone. Single sectors list one period only, and the spent
     stars give 125 of 131 (95%), so 95% would fail by chance about half the time.
   - Failed stars are reported and count for neither side. More than 5% failed means no verdict until the
     cause is known.
   - This is the second confirming test of a search over several sectors. Both results are quoted together.
     If it fails too, no third attempt is made on this design.
   - After a pass, `detect --joint` is no longer called experimental. Completeness by number of sectors is not
     measured by this run.
   **Result (2026-12-30): passed, all three parts.** (a) 96 against 66 of 166 catalogued planets, p = 9e-10;
   (b) alarms on 10 against 22 of 150 inverted stars; (c) 96 of 96. No star failed. The first test, of the joint
   search alone, failed: 60 against 52 of 172 planets, p = 0.076. See PROGRESS.

### Phase 5 — One product and a first survey (approved 2026-12-29)

1. **One answer.** Analyze in the desktop runs `transiteye detect` and shows its report: the verdict with its
   reasons, error bars, the chance of finding such a planet, and what else could have been found. A star can be
   searched by TIC number. Batch jobs use the same threshold but give no verdict yet.
2. **Version 1.0.** Changelog, version number, citation file, and a built package checked on a clean machine.
   Nothing is published without the user's explicit yes.
3. **One survey** of a fixed list of stars with no known planets or candidates. The list, the settings and what
   counts as a result are written here before the first star is opened. The result is a table of candidates,
   each looked at by eye, and of the planets that can be ruled out. No candidate is called a planet.

**The survey, fixed 2026-12-29 before any of its light curves is searched** (`scripts/survey.py`):

- Stars: 500 stars of 0.1 to 0.6 solar radii and 2,500 to 4,300 K, no fainter than TESS magnitude 12.5, with
  at least 80% of the light in the aperture their own and two-minute data from three sectors or more. A small
  star makes a small planet's dip deep. The first 500 that qualify, in the random order of seed `survey-v1`.
  Values come from the header of each star's last file.
- Left out: every star in the TESS table of objects of interest of 2026-12-27 (SHA-256 `8c3e237f…`), every host
  in the archive table of confirmed planets, and every star of the audit, the impostor test and both Phase 4
  tests. The list and its SHA-256 are recorded in PROGRESS before the search starts.
- Search: `transiteye detect --joint` with its defaults, on up to six sectors spread over all that exist, once.
  As in the Phase 4 tests, the search pass leaves out error estimates (one bootstrap refit, no posterior). They
  do not decide what is found. A star with a signal that counts then gets the full report.
- What counts: if the second Phase 4 test passes, the "signals that count for this star" of the report. If it
  fails, only signals of a single sector with an SNR of 7 or more that vetting calls candidates; signals of all
  sectors together are then listed apart and labelled experimental.
- Each signal that counts is looked at by eye by the user, and checked against current lists of candidates and
  eclipsing binaries, the star's rotation, neighbours in the aperture, and other stars' dips at the same time.
  It ends as "worth following up", "explained" with the reason, or "undecided". None is called a planet.
- These checks were fixed 2027-01-01, before any signal was read (`scripts/survey_review.py`, which refuses to run
  until all 500 stars have their line). Each only adds a note, and none removes a signal:
  - rotation: a sine at the signal's period, or half or twice it (within 5%), takes a tenth or more of the
    variance in a sector;
  - other stars: at the time of a dip, two or more other survey stars of that sector, and a tenth of those with
    data, dip by three times their own scatter;
  - neighbours: a star within 42 arcseconds (two pixels) that would make the dip if it were eclipsed completely;
  - lists: current TESS objects of interest, community candidates and eclipsing binaries (sectors 1 to
    26 only), with or without the same period.
- Expected false alarms are quoted beside the count, from the inverted stars of the second Phase 4 test. Those
  are ordinary stars. Small stars flare more, so the true number may differ.
- For each star, the table gives the smallest planet its best single sector would have shown nine times in ten,
  at 1, 3 and 10 days, if it transits. Several sectors can only do better, so this is a cautious limit.
- No rate of planets is derived: leaving out stars with known candidates makes the sample poorer in planets.
- Failed stars are listed. No setting is changed afterwards, and no star is searched again with other settings.

**Gate:** the desktop and the command line give the same answer on the same file; the survey is complete,
with every failed star listed.

## Working-product remediation (approved 2026-11-01)

## TIC/KIC lookup extension (approved 2026-11-17)

- [ ] Add qualified TIC/TESS and KIC/Kepler archive discovery, frozen product manifests,
  resumable verified acquisition, and mission-specific FITS ingestion; provide CLI lookup and
  leave current result bundles readable. Use manifest v2 for provider provenance, retaining v1
  read compatibility. Verify archive failures, exact identity, units, quality,
  and time references with mocked and FITS-fixture tests before live smoke checks. Include
  TESS-SPOC products from the HLSP collection and require explicit, consistent FITS TIME units.
  Persist
  per-product verified SHA-256 acquisition receipts outside the discovery manifest and check
  them on resume and inspection; repeated fetches must preserve the frozen manifest identity.
- [ ] Combine all supported observations per target with complete input provenance, overlap
  accounting, observation-specific depths and exposures, bounded resumable search, and explicit
  incomplete outcomes. Freeze numerical acceptance tests before scientific claims. The current
  partial slice provides provider/cadence provenance, overlap and analysis masks with reasons, a
  standalone per-observation preparation with raw-row mapping and common BJD origin, a
  shared-timing/per-observation-depth fitter, and an explicit BLS trial budget. Preparation rejects
  unresolved overlap, but search and joint fitting are not yet integrated into one combined service.
- [ ] Add a typed, editable processing pipeline and desktop controls with original data retained;
  compare experimental Fourier/wavelet branches against the baseline using injection recovery.
- [ ] Run an isolated TESS candidate-level random-forest/PyTorch/Keras comparison with exact
  source grouping and model compatibility metadata. 2026-12-12: the multi-view CNN and the
  hybrid forest (measured scalars + CNN log-odds) were compared with the tuned single-window
  CNN on the 778 development held-out stars under a frozen protocol (PROGRESS, "Multi-view
  CNN and hybrid forest"); the improvement is consistent but not significant with 52 transits.
  Next: host parameters from Gaia for stars without TIC values (removes a missingness
  shortcut), a fresh independent holdout, and integrating the duration fix into the detector. Kepler morphology stays unavailable until a
  separately frozen, event-supported cohort exists. Existing R4 release gates remain open.

The prior phase gates must be revalidated because the legacy evaluator has label-conditioned features
and non-independent recovery/coverage references. Historical artifacts remain unchanged and must not
be used for scientific claims. This new remediation sequence supersedes the ordering of the
post-release evaluation task below; the EB holdout stays sealed until a new protocol is frozen.

- [x] **R1 Scientific integrity guardrails:** disable the legacy locked evaluator; remove
  label-conditioned feature transformations and calibration augmentation from the supported pilot
  trainer; disable the unvalidated fixed-phase significance output; stop implicit synthetic model
  training and expose unavailable classification without blocking physical analysis. Document the
  behavioral compatibility changes and add regression tests for leakage and missing-model handling.
- [x] **R2 Shared scientific configuration and models:** make configuration, model identity, code,
  and input provenance explicit across single and batch workflows; verify model checksums and
  unify the feature path. Add exposure-aware fitting and candidate-level failure reporting.
  Emit additive provenance and component checksums in schema-v3 result bundles while retaining schema-v2 read compatibility;
  historical bundles and frozen evaluation artifacts are not rewritten.
  Record the selected flux product and apply the same flux preference in individual and batch runs.
  Apply and record shared quality, gap, BLS period/duration grid, detrending, screening and bootstrap
  settings through the same typed configuration; default values preserve the historical search policy.
  Record requested versus resolved device so `auto` and batch CPU spillover are auditable.
  Record candidate-specific bootstrap seeds alongside the seed strategy in v3 output.
  Preserve raw FITS exposure keywords; allow an explicit exposure duration and propagate it to both
  fitting models and bootstrap refits. Mark the historical two-minute fallback as an assumption.
  Use an exact boxcar average for the piecewise-linear trapezoid; retain instantaneous mode and
  independently verify the integral. The Batman approximation remains separately qualified.
  A candidate fit failure must be recorded in v3 results and displayed without dropping other
  candidates; no failed fit may be represented as a successful physical inference.
- [x] **R3 Durable batch and desktop workflows:** implement bounded scheduling, real timeouts,
  pause/resume/cancel/retry, accurate accounting, cache validation, responsive desktop controls,
  saved sessions, and consistent CLI/UI results. Desktop single-target and batch runs share the
  inspector period bounds and the backend's 6.0 detection-SNR default; saved jobs remain unchanged.
  The detached marker lifecycle fix passed clean-wheel headless and native checks; the user repeated
  the manual Linux workflow on the current build successfully.
- [x] **R3 integrity follow-up:** correct source vetting that can treat absent centroid/crowding or
  zero-signal pixel data as evidence of an on-target source. Preserve v3 nullable field compatibility,
  explicitly report insufficient evidence, do not fabricate a SAP/PDCSAP depth ratio, and verify
  legacy bundles are not rewritten.
- [ ] **R4 Independent validation and release:** freeze development benchmarks; perform real-data,
  injection, clean-install, headless Qt, and manual Linux verification; then run the exposure/noise
  inference study and generate an auditable report. A 100-target benchmark, external reproduction,
  and independent model evaluation are not complete until their artifacts and gates exist.
  - [x] **New experimental PyTorch sequence classifier (approved 2026-11-10):** freeze a
    source-grouped candidate-sequence protocol and train a fresh tabular baseline on the same
    development sources before fitting a neural model. Then train a deterministic PyTorch model
    from scratch using detected-candidate light-curve sequences. Do not load or fine-tune historical
    classifier weights. Use train for fitting, calibration for probability calibration, and selection
    only for a predeclared choice; keep every test partition unopened. Record fit/extraction failures,
    class supports, seeds, checksums, code/dependency versions, and label limitations. This is
    experimental and does not change default desktop behavior, class taxonomy, split manifests, or
    result schemas. Gate neural training on a successful reproducible baseline and frozen sequence
    specification. Catalog-proxy labels do not establish candidate-local ground truth, so this
    experiment cannot support an independent accuracy claim.
  - [x] **User-requested 50,000-target MAST corpus:** froze and downloaded 50,000 distinct Sector
    1–13 TESS SPOC light curves through the MAST Portal. Excluded every target already present in
    project manifests or workspace files, kept labels explicitly unset in the frozen product
    manifest, recorded per-product hashes and all failures, and stored data outside Git. This added
    an unlabeled input corpus only; no
    existing partition or classifier training protocol changes, and the corpus is not approved for
    supervised use. Acquisition report: 50,000 successful, zero failed; 50,000 distinct TICs; 95.77
    GB stored in the ignored workspace. All files passed FITS structure, TIC/sector, and light-curve
    column checks. The PRIMARY FITS CHECKSUM is valid, while LIGHTCURVE/APERTURE CHECKSUM values are
    invalid and DATASUM is absent; per-product statuses are retained in the report.
  - [x] **User-requested TOI label cross-reference:** joined exact TIC IDs to the current ExoFOP-TESS
    TOI table (8,175 rows, source CSV SHA-256 in the report) and required same-sector evidence.
    Matched 139 products to 157 TOI events. Assigned 111 `transit_like` catalog proxy labels where
    TESS and TFOPWG dispositions were both `PC`; retained 28 products with ambiguous/conflicting
    dispositions and 49,861 without a TOI match as unlabeled. No entries were converted to negatives.
    Wrote a separate 50,000-row Parquet label sidecar and all 157 event matches as JSONL. The frozen
    product manifest, model features, and data partitions are unchanged; proxies are not independent
    morphology truth.
  - [x] **User-requested confirmed-exoplanet TESS cohort:** snapshotted 6,464 confirmed planets from
    NASA Exoplanet Archive `pscomppars`; 6,157 records have TIC IDs representing 4,561 host TICs.
    MAST inventory matched 4,242 host TICs to 22,880 SPOC products; 319 TIC hosts have no available
    product. All 22,880 products downloaded with zero failures. A separate event-time overlay assigned
    16,989 `transit_like` catalog proxies across 3,290 TICs when a confirmed transiting planet's
    frozen transit window overlapped the product interval. The other 5,891 products remain unlabeled
    (no confirmed transiting planet, incomplete ephemeris, or event outside interval). Preserve
    planet-to-host relationships and group all products by host. Host confirmation alone is not a
    morphology label; the proxy is not flux-shape adjudication. Original manifest remains unchanged.
  - [x] **User-requested EB catalog labels:** created a separate sidecar for all 32,057 MAST SPOC
    products. Exact TIC joins, explicit sector evidence, FITS TIC/sector checks, and primary-eclipse
    timing against product intervals yielded 10,595 `eclipse_like` catalog proxies. The remaining
    21,462 stay unlabeled with reasons; the known-EB table without sector data supplies context only.
    All 32,057 catalog-match audit records and source-group IDs are retained. The frozen product
    manifest, model features, and partitions are unchanged. The labels do not confirm curve morphology
    or source localization. Sidecar and report are in the external workspace; generator is
    `scripts/label_mast_eclipsing_binary_catalogs.py`.
  - [x] **Transit-like proxies for the EB cohort:** exact-joined all 32,057 products to the frozen
    ExoFOP-TESS TOI snapshot and applied the existing same-sector disposition policy. Found 248
    `transit_like` TOI proxy products. Of these, 105 also carry an EB catalog proxy; those remain
    product-level conflicts in the combined sidecar. The unambiguous combined overlay has 10,490
    `eclipse_like` and 143 `transit_like` products; 21,424 products remain unlabeled. Event records,
    raw dispositions, snapshot hash, and cross-catalog overlaps are retained. Candidate-level
    morphology still requires matching detected signals to event ephemerides.
  - [x] **Labeled-data candidate-sequence experiment (approved 2026-11-14):** clean and combine only
    unambiguous transit-like and eclipse-like sidecars from the confirmed-planet, EB/TOI, and
    50,000-target cohorts. Deduplicate products, resolve TIC-level class conflicts, exclude identities
    assigned outside TRAIN in prior frozen splits, then freeze deterministic source-grouped
    train/calibration/selection/unopened-holdout assignments before reading FITS data. Apply the blind
    candidate search and require detected ephemerides to match a catalog event; unmatched detections
    remain counted but unlabeled. Establish a tabular baseline on the exact same matched development
    candidates, then train a separate binary PyTorch sequence CNN from scratch. Do not infer negatives
    from unlabeled products, train the unsupported variability/artifact classes, tune on the holdout,
    or integrate the experiment into the desktop. Completed 2026-11-14: froze 23,084 products
    across 6,886 TIC groups, then blind-searched 6,255 development groups; 3,940 matched event
    candidates and 2,315 did not. Trained on 3,162 sequences, calibrated on 392, and selected on 386.
    CNN selection macro-F1 was 0.9254 versus 0.8158 for the same-candidate random-forest baseline.
    After model lock, opened the 631-source holdout once for inference-only final evaluation. Blind
    matching yielded 364 candidates (355 eclipse-like, 9 transit-like); 267 sources had no matched
    candidate. Holdout macro-F1 was 0.7429 for the CNN and 0.6135 for the random-forest baseline;
    balanced accuracy was 0.7693 and 0.8410 respectively. The transit-like support of nine is too
    small for a reliable class-specific conclusion. The holdout is now spent and must not be reused
    for tuning. Labels remain catalog proxies, not independent visual morphology adjudication.
  Correct the recorded deep-eclipse fit failure by extending the normalized trapezoid depth bound
  to 1.0 and rejecting impossible initial depths explicitly. This changes features in new analyses,
  but does not change class definitions, splits, or the existing result schema; old bundles remain
  readable and historical model scores do not validate the new feature path.
  Reject optimizer results that did not converge, reporting trapezoid failures through existing
  candidate errors and leaving failed optional physical refinements unavailable. Existing bundle
  fields and schema remain unchanged, while new fit/feature outcomes may differ.
  Flag candidates that include the unvalidated five-sample physical model using the existing
  candidate flag list, consistently in JSON and Parquet; prior bundles remain unchanged.
  Distinguish an attempted but failed physical refinement from a deliberately skipped one using
  the existing candidate flags and missing-reason map; do not fabricate a detailed cause.

  Development-only requested experiment: train an isolated three-class estimator on the new
  catalog collections with source-group separation, held-out-group exclusion, candidate matching
  and complete failure accounting. Existing four-class application contracts remain unchanged;
  the experiment is not a deployable classifier or independent evaluation. Retraining may add the
  additional v2 source collections under the same source-group and reserved-partition safeguards.
  The user-requested 2026-11-02 expansion freezes 20 new catalog-proxy sources per supported
  class (14 train and 6 test) before downloading or opening the new test observations. It excludes
  prior known source identities, keeps all failed detections, locks the model before the test, and
  reports conditional classification metrics separately from extraction and matching failures.
  This remains a three-class research experiment, not a calibrated desktop model or R4 gate.
  For the next user-requested expansion, freeze a larger source-disjoint development cohort using
  the remaining catalog-backed sources, preserve previous test partitions, and record imbalance,
  all failures and model limitations. Reuse only previously designated training features.
  A further variability-focused expansion freezes new Gaia/TIC cross-matches and holds out source
  groups before downloading their light curves; its one-class test cannot establish multiclass
  accuracy. Earlier test sources remain excluded from training.

  Desktop demo follow-up: explicitly launching the sample selects the historical v1 model only
  after verifying the frozen model files. Display the choice and limitations; leave normal analysis
  opt-in and preserve the existing result contract and independent-validation requirements.

  R4 completion requires all of the following evidence, with failures and missing results counted:
  - [ ] Validate physical-model integration across a declared grid and optimizer behavior; measure
    period, depth, duration, and interval coverage against independent known truth.
  - [ ] Run and document a frozen injection-recovery study and null controls, separate from
    real-data evaluation, with recovery, parameter errors, and uncertainty coverage.
    The development real-substrate pilot's exposure-status provenance was corrected to the existing
    unverified-fallback value and rerun; earlier artifacts are preserved for audit.
  - [ ] Audit catalog-derived labels and freeze source-separated selection and evaluation before
    opening a fresh independent holdout; previously opened test sources are not a fresh holdout.
    Development audit found automatically assigned review strings, false-positive/depth eclipse
    proxies and ATL target-list variability proxies; none establishes source-local morphology.
    Preserve historical manifests and disable legacy synthetic cohort builders and the historical
    evaluation entry point rather than regenerating unsupported labels or reopening old tests.
  - [ ] Develop and validate a search-wide significance calculation against appropriate null data;
    keep the existing unavailable value until validation succeeds.
  - [x] Freeze and run a 100-target development benchmark in the external workspace, recording
    settings, runtime, memory, completion, failures, and interruption recovery.
    Correct the legacy coordinator-only memory and total-target throughput before using it; retain
    old report field names while documenting the new sampled process-tree and fresh-work semantics.
    Historical benchmark artifacts are unchanged and do not establish current throughput or memory.
  - [ ] Verify clean installation, headless and manual Linux workflows, and reproduction in another
    person or environment; publish reproducibility inputs, versions, configurations and limitations.
  - [ ] Produce a scientific report with methods, evidence, failure cases and limitations. Historical
    evaluation outputs are not evidence for the current pipeline.

R1 is a prerequisite for R2–R4. Historical releases and model artifacts remain available for audit,
but the invalid legacy evaluation command and fixed-phase public significance helper must fail
explicitly rather than generate unsupported results.

## Build preferences

- **Mode:** Autonomous implementation in reviewable vertical slices.
- **Verification:** Automated checks at every slice and a mandatory phase gate.
- **Git cadence:** One coherent commit per completed vertical slice when commits are requested.
- **Platform:** Linux with CUDA GPU acceleration (`cupy-cuda13x` / Numba CUDA for detrending, BLS, Lomb-Scargle, bootstrap, and noise-surrogate searches) plus deterministic CPU fallback and numerical parity tests.
- **Data scope:** Archived SPOC/TESS-SPOC light curves with targeted target-pixel vetting.
- **Scientific policy:** Favor defensible baselines; add complexity only after measured failure.

## Phase 1 — Contracts, ingestion, and curated data foundation

**Goal:** Establish trustworthy inputs, typed outputs, dataset provenance, and leakage-safe partitions.

- [x] **1.1 Establish packages, tooling, and configuration**
  - Build: Add constrained runtime/dev groups, backend package boundaries, structured logging, typed
    configuration, and CLI entry point.
  - Acceptance: A clean clone syncs, imports, lints, tests, and exposes CLI help.
  - Verify: `uv sync --locked && uv run ruff check . && uv run pytest && uv run python -m transiteye --help`

- [x] **1.2 Define domain and result contracts**
  - Build: Immutable typed records for light curves, provenance, masks, configurations, candidates,
    classification/source assessments, uncertainties, progress, and complete analysis results.
  - Acceptance: Units, missing-value reasons, versions, no-signal, insufficient-data, and failure
    states serialize and round-trip without Qt imports.
  - Verify: Contract/schema unit and compatibility tests.

- [x] **1.3 Implement FITS ingestion and validation**
  - Build: SPOC/TESS-SPOC adapters for time, PDCSAP/SAP, flux errors, cadence, quality, centroids,
    crowding metadata, and FITS provenance.
  - Acceptance: Reference fixtures preserve time standard, units, cadence, flags, arrays, and source
    metadata; malformed and unsupported inputs fail clearly.
  - Verify: Fixture-based FITS tests and manual CLI inspection of representative products.

- [x] **1.4 Implement MAST discovery and immutable manifests**
  - Build: Product discovery, bounded downloads, checksums, retry/resume, caching, and offline replay.
  - Acceptance: A frozen pilot manifest reproduces the same inventory; interrupted downloads resume;
    unavailable products are accounted for.
  - Verify: Mocked network tests plus online pilot acquisition recorded by manifest checksum.

- [x] **1.5 Create label policy, pilot cohort, and locked split manifest**
  - Build: Curate a high-confidence cohort of ~60–80 TIC sources (~15–20 per class across
    `transit_like`, `eclipse_like`, `stellar_variability`, and documented `other_artifact`, plus ~8
    `sector_shift` and ~4 explicit `ambiguous=True` audit targets) with verifiable public HTTP(S)
    evidence URLs (NASA Exoplanet Archive, Villanova TESS EB Catalog, AAVSO VSX, and documented
    TFOP/SPOC artifact notes). Create source-grouped 60/10/10/20 `train`/`calibration`/`selection`/`test`
    partitions plus `sector_shift` in `manifests/pilot_labels.v1.json`, `manifests/pilot_splits.v1.json`,
    and frozen MAST product inventory `manifests/pilot_products.v1.json`.
  - Acceptance: Every label has provenance; conflicts and uncertainty are explicit; no astrophysical
    source or derivative crosses partitions; the test set remains sealed.
  - Verify: `uv run transiteye audit-cohort --labels manifests/pilot_labels.v1.json --splits manifests/pilot_splits.v1.json`
    plus automated label/leakage audit tests in `tests/test_datasets.py`.

**Phase gate:** Frozen pilot inputs and labels are auditable, schemas are versioned, and leakage tests
pass. No model training may begin before this gate. (PASSED 2026-10-24)

## Phase 2 — Preprocessing, detection, and characterization baseline

**Goal:** Produce scientifically interpretable candidates and parameter estimates without learned
classification.

- [x] **2.1 Build quality assessment and dual light-curve representations**
  - Build: `src/transiteye/preprocessing/quality.py` and `src/transiteye/preprocessing/representation.py`
    with documented TESS `QUALITY` bitmask filtering (default SPOC conservative mask `0x0BEE` / bits
    `1,2,3,4,6,8,10,11,12`), NaN/non-positive flux/error exclusion, per-cadence exclusion reason bitmask,
    gap/orbit segmentation (`gap_threshold_hours = 6.0`), per-segment median normalization, and robust
    scatter/CDPP diagnostics, producing an immutable `PreparedLightCurve` with minimally processed arrays.
  - Acceptance: No interpolation crosses gaps; negative excursions remain; every removed point has a
    recorded reason.
  - Verify: Synthetic edge cases and known FITS fixtures in `tests/test_preprocessing.py`.

- [x] **2.2 Implement duration-aware detrending**
  - Build: `src/transiteye/preprocessing/detrend.py` and `src/transiteye/execution/compute.py`
    (`ComputeBackend` abstraction for `cuda` / `cpu` / `auto` via `cupy-cuda13x` and `wotan`) implementing
    Tukey biweight time-window filtering in a two-pass strategy: pass 1 uses a configurable baseline window
    (`0.75–1.0 d`) per gap-bounded segment for initial search; pass 2 masks candidate in-transit cadences
    (`1.5 * duration` buffer) and recomputes the trend using a duration-scaled window
    `max(3 * duration, 0.5 d)`. Retain both minimally processed and detrended representations, the trend
    curve, and the transit mask.
  - Acceptance: Injection tests quantify recovery and parameter bias across durations, variability,
    cadence, and gaps; GPU and CPU paths agree within `rtol=1e-5, atol=1e-7`; defaults are frozen from
    development data only.
  - Verify: Signal-preservation test matrix and CPU/GPU parity tests in `tests/test_detrending.py`.

- [x] **2.3 Implement blind BLS and variability searches**
  - Build: `src/transiteye/detection/bls.py`, `src/transiteye/detection/variability.py`, and
    `src/transiteye/detection/peaks.py` with CUDA-accelerated batched Box Least Squares and Lomb-Scargle
    kernels (`cupy-cuda13x`) backed by `astropy.timeseries.BoxLeastSquares` and `LombScargle` CPU reference
    implementations (uncertainty-weighted, durations `max(0.5 h, 2 cadences)` to `12 h`, periods `0.3 d` to
    `0.5 * baseline`). Include local fine-grid peak refinement, `[P/2, P, 2P]` alias testing, odd/even depth
    comparison, secondary eclipse phase scan, minimum 2-event enforcement (`WEAK_TWO_EVENT` flag when
    `N_events == 2`), and iterative in-transit masking for up to 3 distinct dip candidates.
  - Acceptance: Known and injected signals recover within defined tolerances; GPU and CPU periodograms
    match within floating-point tolerance; sparse/short light curves return explicit states
    (`INSUFFICIENT_DATA`, `NO_SIGNIFICANT_SIGNAL`); maximum candidate count (`<= 3`) is enforced.
  - Verify: Detection unit tests (`tests/test_detection.py`), CPU/GPU parity checks, injection recovery,
    and blind pilot run.

- [x] **2.4 Refine candidates and estimate parameters**
  - Build: `src/transiteye/characterization/fitting.py` with bounded `scipy.optimize.least_squares`
    exposure-integrated symmetrical trapezoid fits `(T0, P, duration, depth, ingress_fraction, baseline)`,
    optional `batman-package` quadratic limb-darkened refinement for transit-like candidates (`SNR >= 7.0`),
    alternate-period `(P/2, P, 2P)` BIC/$\chi^2_\nu$ comparison, and explicit reporting of both measured
    depth and `CROWDSAP` dilution-corrected depth (`depth_ppm / CROWDSAP`).
  - Acceptance: Results report epoch/time standard, period, depth, duration, event count, phase
    coverage, fit diagnostics, aliases, and measured versus dilution-corrected depth distinctly.
  - Verify: Simulation bias/error tests and regression fixtures in `tests/test_characterization.py`.

- [x] **2.5 Estimate SNR, significance, and uncertainty**
  - Build: `src/transiteye/characterization/uncertainty.py` and `src/transiteye/reporting/bundles.py`:
    (1) `detection_snr` with Pont et al. (2006) duration-binned red-noise correction $\sigma_{\text{red}}(\tau)$,
    (2) `parameter_intervals` (68% and 95%) via GPU-batched / CPU-fallback seeded phase-folded residual
    block-bootstrap (`N = 200`),
    (3) `search_significance` via GPU-batched / CPU-fallback seeded block-permuted / Fourier
    phase-scrambled noise surrogates (`N = 200`, resolution $1/(N+1)$) on shortlisted candidates (`<= 3`),
    and (4) structured result bundle writer (`result.json`, `arrays.npz`, `candidates.parquet`) plus CLI
    subcommand `transiteye analyze-fits --device {auto,cuda,cpu}`.
  - Acceptance: The three score types are separately named; 68%/95% intervals and finite-surrogate
    resolution are exposed; failed and multimodal fits remain visible; GPU and CPU surrogate/bootstrap
    runs are deterministic from recorded seeds.
  - Verify: Coverage experiments, null tests, and deterministic seed reproduction in `tests/test_uncertainty.py`.

**Phase gate:** The CLI (`transiteye analyze-fits`) analyzes local FITS end to end, produces versioned
result bundle directories (`result.json`, `arrays.npz`, `candidates.parquet`), and meets frozen
development thresholds for recovery, false alerts, parameter error, and interval coverage.

## Phase 3 — Features, multiclass classification, and source vetting

**Goal:** Classify candidate morphology with calibrated confidence and assess likely contamination.

- [x] **3.1 Implement the audited feature registry**
  - Build: `src/transiteye/features/registry.py` and `src/transiteye/features/extractors.py` defining ~24
    audited features across 6 families: Morphology (`v_shape_ratio`, `duration_to_period_ratio`,
    `boxiness_index`, `asymmetry_score`, `batman_vs_trapezoid_delta_bic`), Consistency (`odd_even_depth_sigma`,
    `per_transit_depth_mad_ratio`, `phase_coverage_fraction`, `in_transit_duty_cycle`, `observed_event_count`),
    Eclipse (`max_secondary_snr`, `secondary_to_primary_depth_ratio`, `secondary_phase_offset_from_half`,
    `ellipsoidal_amplitude_ratio`), Variability (`ls_max_power`, `ls_to_bls_period_harmonic_distance`,
    `out_of_transit_rms_to_depth_ratio`, `autocorrelation_at_period`), Noise/Quality (`red_noise_beta_factor`,
    `detection_snr`, `in_transit_flagged_fraction`, `gap_proximity_fraction`), and Source Evidence
    (`centroid_shift_sigma`, `sap_to_pdcsap_depth_ratio`, `crowdsap_value`).
  - Acceptance: Features contain no prohibited label/identity/split data and remain stable across
    serialization and batch execution.
  - Verify: Automated leakage audit (`tests/test_features.py`), invariance tests, schema snapshot, and
    feature-distribution review.

- [x] **3.2 Create controlled synthetic augmentation and recovery datasets**
  - Build: `src/transiteye/datasets/injection.py` injecting exposure-integrated planetary transits,
    grazing/blended eclipsing binaries, and rotational/pulsational sinusoids strictly into `train`-partition
    quiet/variable real light-curve substrates with deterministic seeds (`seed = hash(source_group_id, variant_idx)`).
  - Acceptance: No `calibration`, `selection`, or `test` substrate or source appears in augmentation;
    synthetic examples carry `is_synthetic = True` and `parent_source_group_id` and never enter real-data
    headline metrics.
  - Verify: Lineage checks and stratified recovery summaries in `tests/test_injection.py`.

- [x] **3.3 Train and select the morphology classifier**
  - Build: `src/transiteye/classification/train.py` and `src/transiteye/classification/models.py`
    comparing multinomial `LogisticRegression`, class-weighted `RandomForestClassifier`, and
    `HistGradientBoostingClassifier` using ` StratifiedGroupKFold` grouped by `source_group_id` on `train`
    (comparing real-only vs. real + synthetic training augmentation as a logged ablation). Select by
    macro-F1, then `transit_like` recall and simplicity.
  - Acceptance: One reproducible model bundle directory (`model_metadata.json` with feature schema,
    imputation medians, training manifest ID, code/config versions, and SHA-256 hash + verified estimator
    artifact) records all training and CV evidence.
  - Verify: Grouped CV report, confusion matrices, class metrics, and reproducible model hash in
    `tests/test_classification.py`.

- [x] **3.4 Calibrate confidence and add abstention**
  - Build: `src/transiteye/classification/calibration.py` fitting regularized/shared-slope Platt
    (`sigmoid`) probability calibration on the held-out `calibration` partition and selecting abstention
    thresholds ($\tau_{\text{conf}}, \tau_{\text{margin}}$ and OOD feature guardrails) on the `selection`
    partition to emit `abstained = True, predicted_class = None`.
  - Acceptance: Reliability curves, multiclass Brier score, log loss, ECE, and accuracy-versus-coverage
    support the chosen policy; confidence is explicitly labeled as classifier confidence.
  - Verify: Calibration curves, abstention unit/integration tests, and partition-use audit.

- [x] **3.5 Implement independent source vetting**
  - Build: `src/transiteye/vetting/source.py` and `src/transiteye/io/tpf.py` implementing a two-tier
    source vetting pipeline:
    - **Tier 1 (always run from `_lc.fits`):** In- vs out-of-transit `MOM_CENTR1`/`MOM_CENTR2` centroid
      shift significance ($\sigma_{\Delta c}$), `SAP_FLUX` vs `PDCSAP_FLUX` depth consistency, and
      `CROWDSAP` / `FLFRCSAP` crowding assessment.
    - **Tier 2 (run when companion `_tp.fits` is provided or fetched for shortlisted candidates):**
      In- vs out-of-transit difference-image flux centroid offset and concentric aperture depth growth test.
  - Acceptance: Return `TARGET_CONSISTENT`, `BLEND_SUSPECTED`, or `UNRESOLVED` independently of
    morphology; missing pixel evidence in a crowded field (`CROWDSAP < 0.85`) yields `UNRESOLVED`
    rather than a definitive blend guess.
  - Verify: Known on/off-target cases, synthetic centroid shifts, and evidence-display review in
    `tests/test_vetting.py`.

**Phase gate:** Grouped real-data validation supports the deployed classes, calibration, abstention,
and source-assessment claims. The locked test set remains unopened.

## Phase 4 — Sector execution and PyQt desktop product

**Goal:** Scale the validated backend and expose it through a polished, responsive desktop workflow.

- [x] **4.1 Build persistent sector execution**
  - Build: `src/transiteye/execution/store.py`, `src/transiteye/execution/runner.py`, and
    `src/transiteye/execution/service.py` with SQLite WAL job state (`jobs`, `target_tasks`, `cache_entries`),
    bounded `ProcessPoolExecutor(max_tasks_per_child=25)` with VRAM-bounded GPU worker scheduling
    (`gpu_memory_limit_mb` and semaphore-gated CUDA streams with automatic CPU worker spillover),
    single-coordinator SQLite writes, SHA-256 `(input_sha256, config_sha256, model_sha256, schema_version)`
    cache lookup, cancellation, resume/retry, and fast-screen (skips `batman`/surrogates when pass-1 SNR
    `< screen_snr_threshold`) versus detailed analysis tiers. Expose CLI `transiteye run-batch` and
    `transiteye job-status`.
  - Acceptance: Each target is independently restartable; results are deterministic; concurrency, host RAM,
    and GPU VRAM remain bounded; every skipped/failed target is counted.
  - Verify: Interruption/restart integration tests and increasing-load CPU/GPU benchmarks in
    `tests/test_execution.py`.

- [x] **4.2 Freeze and run a sector benchmark**
  - Build: Freeze a deterministic 100–250 target single-sector slice manifest
    (`manifests/sector_benchmark.v1.json`) alongside support for full-sector local directories, and execute
    it to record throughput, runtime, peak RSS memory, disk footprint, cache hit rates, unavailable inputs,
    and failures in `.transiteye-workspace/benchmarks/`.
  - Acceptance: The full manifest reaches a terminal state with reproducible output inventory and no
    silent losses.
  - Verify: Manifest reconciliation and clean rerun/cache-hit checks.

- [x] **4.3 Establish the separate desktop package and process bridge**
  - Build: `desktop/transiteye_desktop/` PyQt6 Widgets application package, presenter/controller boundary,
    supervised `QProcess` backend runner invoking `python -m transiteye ... --progress-jsonl`, typed
    newline-delimited JSON (`JSONL`) progress event parser, workspace result bundle loader (`result.json`,
    `arrays.npz`, `candidates.parquet`), session persistence, and error recovery.
  - Acceptance: No Qt imports exist in `src/transiteye/`; the UI remains responsive during analysis and
    can cancel/reconnect; CLI and desktop resolve identical result bundles.
  - Verify: Architecture import test (`tests/test_architecture.py`), headless `pytest-qt` process tests,
    and CLI/UI bundle equivalence test.

- [x] **4.4 Implement the interactive scientific workflow**
  - Build: PyQt6 + PyQtGraph workspace panels: FITS/manifest opener, linked delivered versus detrended
    light-curve plots with quality-mask and trend overlays, BLS and Lomb-Scargle periodogram views,
    candidate table and selector (`<= 3` candidates + aliases), phase-folded transit view with
    trapezoid/`batman` model and residual subplot, calibrated class probability bar chart with abstention
    banner, source-vetting evidence panel (`MOM_CENTR` shifts, `CROWDSAP`, difference image when TPF
    present), and parameter/SNR/significance/uncertainty cards (including explicit measured vs
    dilution-corrected depth).
  - Acceptance: Candidate selection synchronizes all views; displayed units/definitions are clear;
    display-only min-max/LTTB downsampling does not alter underlying numerical arrays.
  - Verify: `pytest-qt` UI behavior tests (`tests/desktop/test_workflow.py`) and manual review on
    representative signal classes and failures.

- [x] **4.5 Complete batch controls, exports, and visual polish**
  - Build: Sector batch queue monitor with progress/cancel/resume/retry controls, saved `.teye.json`
    workspace sessions, CSV/Parquet/JSON/NPZ bundle exports, `src/transiteye/reporting/figures.py`
    Matplotlib publication-grade PNG/PDF/SVG summary vetting sheets, high-contrast scientific theme,
    keyboard shortcuts, and desktop entry point (`transiteye-desktop`).
  - Acceptance: A new Linux user can install, analyze one FITS file, run a batch, reopen a session, and
    export a complete result without the UI freezing.
  - Verify: Headless UI suite, packaged-app smoke test, accessibility review, and export round trips.

- [x] **4.6 Redesign the desktop layout (requested 2026-12-25)**
  - Build: one theme module; a menu bar and target header in place of the toolbar; an evidence-ordered
    Target tab; display of the eclipse, density, centroid and exposure values already in the bundle.
  - Acceptance: no backend, schema, criterion or default changes; every earlier workflow still works.
    One backend exception, recorded in `PROGRESS.md`: the bundle writer now saves the final flags and
    aliases to `candidates.parquet`, because the older list hid warnings from the desktop.
  - Verify: headless UI suite, architecture test, and the manual Linux smoke test on a real display.

**Phase gate:** The sector benchmark passes, the packaged Linux desktop completes the full workflow,
and desktop results match the backend CLI.

## Phase 5 — Locked evaluation, scientific report, and release

**Goal:** Establish final evidence, document limitations, and produce a reproducible release.

**Removed 2026-12-26 (user request):** the task 5.2 evaluator and its command, and the task 5.3 report,
figures and LaTeX source. Their scores are invalid. The frozen `evaluation_locked.v1.toml` stays as the
record of the protocol; everything else is in Git history at commit `0ff4787`.

- [x] **5.1 Freeze the final evaluation protocol**
  - Build: `src/transiteye/evaluation/protocol.py` and `configs/evaluation_locked.v1.toml` freezing
    ephemeris matching rules ($|\Delta P / P| \le 0.01$ or exact $1/2\times, 2\times$ harmonic overlap plus
    in-transit cadence overlap $\ge 0.5$), metrics (macro-F1, per-class precision/recall/F1, ECE, Brier,
    period/depth/duration relative error, interval coverage), source-grouped bootstrap (`N = 1000`),
    robustness strata (SNR, crowding, cadence, sector length), ablations (pass-1 vs pass-2 detrending,
    real-only vs synthetic-augmented training, feature family drop-one), and report layout before reading
    locked `test` labels.
  - Acceptance: Protocol covers detection, classification, parameters, calibration, source assessment,
    end-to-end misses, shift, and runtime; no success metric can silently drop failures.
  - Verify: Independent protocol checklist and configuration SHA-256 checksum test in
    `tests/test_evaluation_protocol.py`.

- [x] **5.2 Run locked and robustness evaluations once**
  - Build: `src/transiteye/evaluation/runner.py` and CLI `transiteye run-locked-evaluation` executing a
    single sealed evaluation across the locked `test` partition, `sector_shift` cohort, synthetic
    injection-recovery matrix, and feature/detrending ablations with target-group 95% confidence intervals.
  - Acceptance: Outputs include support counts, failures, harmonics, abstentions, limitations, and
    distinct real/synthetic conclusions. No tuning follows test inspection.
  - Verify: Reproduction from frozen manifests and checksum reconciliation.

- [x] **5.3 Produce publication and user deliverables**
  - Build: `docs/model-card.md`, `docs/methodology.md`, `docs/data-and-label-statement.md`,
    `docs/result-schema.md`, `docs/user-guide.md`, reproducible Matplotlib figures/LaTeX tables in
    `docs/report/generated/`, and a two-column LaTeX scientific report (`docs/report/main.tex` compiled via
    `pdflatex` to `docs/report/transiteye_report.pdf`) of at most three pages including references.
  - Acceptance: Every headline statement traces to a frozen artifact macro; figures remain readable at
    final size; the report covers problem/data/method, evaluation/results, limitations/conclusion in
    $\le 3$ pages.
  - Verify: Automated provenance/macro check, `pdfinfo` / page-count assertion (`pages <= 3`), visual
    inspection, and documentation smoke test.

- [x] **5.4 Perform clean-room release acceptance**
  - Build: Produce the MIT backend wheel/sdist, GPLv3-compatible desktop distribution, `NOTICE` / license
    inventory, SHA-256 release manifest, `RELEASE_NOTES.md`, and `scripts/verify_clean_release.sh`.
  - Acceptance: From a clean environment, dependencies lock, tests pass, package imports, CLI works,
    desktop launches headlessly, reference analysis matches, exports open, and no large/generated data is
    tracked in Git.
  - Verify: Automated acceptance script plus manual Linux installation walkthrough.

**Phase gate:** All deliverables reproduce from documented inputs, scientific claims match the locked
evidence, the three-page limit passes, and the release workflow succeeds from a clean environment.

## Recommended MVP cut

The first usable MVP ends at **Phase 3** and consists of:

```text
SPOC/TESS-SPOC FITS
  → quality filtering and duration-aware robust detrending
  → BLS plus Lomb-Scargle
  → trapezoidal characterization and uncertainties
  → compact audited features
  → calibrated random forest with abstention
  → independent contamination assessment
  → versioned CLI result bundle
```

Build order is fixed: **contracts/data → preprocessing/detection → characterization/uncertainty →
features/classification/vetting → sector execution → desktop → locked evaluation/report/release**.

## Post-release real-catalog retraining (2026-10-31)

- [x] Acquired a separate TESS-EBs catalog tranche and combined its source groups with existing
  real-catalog development partitions for a morphology-model retraining run.
  - Rationale: the larger TOI expansion had too few usable eclipse-like sources for grouped model
    selection; the curated MAST TESS-EBs catalog provides direct eclipsing-binary evidence.
  - Compatibility: new manifests are versioned as `real_catalog_cohort.v3.*`; both original
    source-group assignments are preserved. Both test partitions remain assigned to `test` and were
    not read during training. The EB label describes catalogued system morphology, not source location.
  - Acceptance: checksummed products, source-grouped manifests, reproducible feature extraction,
    complete train/calibration/selection class support, and a saved model/training report.
  - Verification: grouped five-fold CV and calibration/selection on development partitions;
    independent evaluation remains pending and must use a newly frozen protocol.
- [ ] Freeze an independent evaluation protocol for `morphology_real_catalog_v3`, audit catalog
  label validity and source-local event matching, then perform one locked evaluation.

- [ ] Expand the training cohort to at least 2,001 unique event-matched transit-like TICs using real TESS light curves. Verify FITS identity and hashes, check prior partitions and conflicting catalog labels, and report input, failure and match counts separately.
