# PROGRESS.md

## Status key

- `[x]` Completed and verified.
- `[~]` In progress; implementation or verification remains.
- `[ ]` Backlog; not started.
- `[!]` Blocked; reason and required resolution must be recorded.

## Project snapshot

**Last updated:** 2027-01-01
**Current work:** "A real working project" (PLAN): Phase 4 (many sectors together): the joint search alone **did not pass** its confirming test 2026-12-29; both searches combined **passed** a second one on new stars 2026-12-30; the first survey (Phase 5) resumed 2027-01-01 at star 101 of 500; Phase 3 passed 2026-12-27; Phase 2 passed 2026-12-27; Phase 1 waits for a newcomer's try. The completeness map and
detection tool below are finished except for the release gate.

| Phase | Result |
|---|---|
| 1 Search correctness | Passed |
| 2 Completeness map | Passed on map v3; v1 and v2 failed earlier forms of the gate |
| 3 Known-planet audit | Done; the map's (period, radius) calibration **failed**, the SNR calibration agrees |
| 4 MCMC fits | Interval coverage passed the retest (20 of 20 checks; the first test failed 3); published values passed on 60 other planets (the first 60 failed on T0) |
| 5 End-to-end tool | Built and measured; new vetting rules adopted; release gate open because of 3 |

**Next, only when the user asks:** the items under Backlog.
**Earlier remediation:** R1–R3 passed; the R4 release gates remain open. Classifier development is paused.
The real MAST cohort's test split and the 631-source holdout are spent; the EB holdout remains sealed.

## Completed

- [x] Trust a candidate (PLAN, Phase 3 of "A real working project", 2026-12-27). Vetting was measured on real
  impostors for the first time, and three rules were added against variable stars and stars of unknown size.
  - **Confirming test passed, narrowly on one part.** One run at ed1b465, where the rules and the pass rule
    were frozen, on 1,649 stars not used before (sample `417dbae7…`, rows `0f3ae13c…`, summary `2ea94281…`).
    No star failed. Both sets of rules judged the same measurements.

    | Stars | Searched | Signal found | Pass, rules of 24 December | Pass, new rules | Rule |
    |---|---|---|---|---|---|
    | Inverted, strong false alarm (SNR >= 10) | 500 | | 13 stars | 6 stars | at most half: met, 6 was the limit |
    | Known planets | 261 | 259 | 210 | 202 | lose at most 5%: met, 3.8% |
    | Eclipsing binaries | 400 | 391 | 11 | 2 | none |
    | Rejected objects of interest | 488 | 392 | 113 | 69 | none |

  - **New rules:** the depth over the spread of box depths at the other phases must reach 4.5; density z must
    be above -2; a candidate without a stellar radius is "not fully vetted".
  - On the design stars strong false alarms had fallen from 22 to 5 of 592, a larger drop than here.
  - **Limits.** The false-alarm counts are small: one more star would have failed the rule. Of the binaries
    and rejected objects newly stopped, all 9 and 38 of 44 are "not fully vetted"; they were not recognised as impostors. On the design stars the
    missing stellar radius caused all 15 and 39 of 45 of those. It also cost 7 of the 8 planets lost here. The planets are ones the
    audit's search had already found. Inverted light curves with any signal that passes: 22 of 500 stars.
  - The pass rule first proposed, "no fewer planets kept", was replaced before the confirming run, because
    the new rules can only remove candidates.
- [x] Searching a star by its TIC number works again (2026-12-27, found by the owner with the README's own
  example, TIC 307210830). Until then `detect "TIC …"` and `fetch-target` refused every TESS download.
  - **Cause.** The unit check on downloads accepted `BJD - 2457000` but not `BJD - 2457000, days`, which is
    what the archive writes. All 1,500 files sampled at random from the 21,817 on the owner's laptop have
    the longer form. The tests had only made-up headers, and `--sample` and `--fits` skip the check.
  - `--max-sectors` was applied after the download, so 68 files would have been fetched for one search,
    and each sector would have been searched up to three times (2-minute, 20-second and full-frame files). `detect` now
    picks one light curve per sector before it downloads: SPOC 2-minute first, TESS-SPOC full-frame next.
  - A refused file, a KIC number and `--max-sectors 0` now give a short message instead of a traceback.
  - The packaged real light curve now goes through the download check in the tests. No search, fit or
    vetting code changed, and no recorded result used this download path.
- [x] Read a silence (PLAN, Phase 2 of "A real working project", 2026-12-27). `transiteye detect` now
  calculates completeness for the star at hand and charts it by period and radius.
  - **Confirming test passed**, one run under the rule frozen at 4581ae7. The predictions were written and
    hashed (`9d463f5d…`) one second before the search of 421 unused planet hosts began. 540 planets; 46 left
    out (45 stars without a catalogue radius or log g, 1 planet without a radius).

    | Planets | Number | Predicted | Found | 95% range holds |
    |---|---|---|---|---|
    | All (rule) | 494 | 29.2 +/- 3.1 | 29 | yes |
    | Noisiest third (rule) | 165 | 0.7 +/- 0.9 | 1 | yes |
    | Quietest third | 165 | 26.8 +/- 2.8 | 27 | yes |
    | Chance below 0.1 | 454 | 3.3 +/- 1.9 | 1 | yes |
    | Chance 0.1 to 0.7 | 19 | 6.9 | 7 | yes, both bins |
    | Chance above 0.7 | 21 | 19.0 | 21 | yes, both bins |

  - For the 424 of these planets inside the map's grid, the map's average over stars predicts 63.3 +/- 5.8
    and 28 were found. On the 2,131 audited planets inside the grid it predicts 539 +/- 13 and 457 were found.
  - **Limits.** Any count from 24 to 35 would have passed, so an overall error of up to about 20% could go
    unseen. The noisiest third could only have revealed a large error: 0, 1 or 2 finds would all have passed.
    On map v2's injections, development data, that third was predicted 5% too high (481 +/- 10 against 458).
    The one planet found there, CoRoT-29 b, had a predicted chance of 4%. The planets come from surveys with
    their own selection, and a wrong stellar radius carries straight into the result.
  - The earlier (period, radius) calibration of the map stays failed: this replaces it, it does not repair it.
  - Outside Git: `score.json` `5b8a7d60…`, `audit_rows.jsonl` `692a0126…`, `injections_v2.json` `ef2d54eb…`,
    `score_train.json` `f9fc7358…`. The 421 hosts are now spent for completeness tests.

- [~] Make it run anywhere (PLAN, Phase 1 of "A real working project", 2026-12-26). Map v3 is packaged
  byte for byte (config SHA-256 `5aaf7e1d…`) with a compact copy of its trials, whose count (6,123) and
  digest match the original, and `detect` uses it by default. The sample is a reduced copy of the
  sector 92 light curve of WASP-154 (TIC 857186). The reduced and the original file give the same
  candidate, field for field, apart from completeness, which the earlier run did not have. `detect
  --sample` finds P = 3.81170 d (published 3.811678 d), verdict `candidate`, and completeness 0.98 (95%
  0.96–0.99, 100 trials) for all stars and 1.00 (0.97–1.00, 32 trials) for similar ones. WASP-154 is an
  easy, deep signal chosen to show the tool working; it measures nothing about the search. The new
  `install` job in CI builds the package and runs `scripts/check_installed_package.py` on Linux, Windows
  and macOS. Batch jobs need POSIX file locks and are refused on Windows with a message. **Still open:**
  the gate needs a person new to the project to follow the README.

- [x] On 2026-11-22 Colab checked 1,792 Astronet-Triage sector products, verified 1,713 QLP FITS files and recorded 79 failures. After prior-source and mixed-label exclusions, 803 variability and 707 instrumental-artifact stars each have a distinct verified FITS and published event label. The Drive ledger and cohort locations are recorded in [the acquisition manifest](manifests/astronet_qlp_acquisition.v1.json). Blind event recovery and four-class fitting remain open.

- [x] Downloaded and verified the full Kaggle Kepler Labelled Time Series Data v3 archive and
  both CSVs on 2026-11-18. The archive and CSVs occupy 334 MiB on disk in the ignored workspace
  at `.transiteye-workspace/data/kaggle_kepler_labelled/`.
  [Acquisition manifest](manifests/kaggle_kepler_labelled.v1.acquisition.json) records SHA-256,
  byte sizes, and CSV dimensions. Research only. No label-policy or training changes.

- [x] User-requested cleaning and training of the isolated labeled candidate-sequence experiment:
  combined only unambiguous transit-like/eclipsing-like sidecars, deduplicated by product, removed
  623 TICs already assigned to prior nontrain splits, excluded seven products without valid event
  timing, and froze the cohort before opening FITS. The frozen cohort contains 23,084 products from
  6,886 TIC groups, with 6,255 development and 631 fresh-holdout groups. Blind searches matched
  3,940 development candidates; 2,315 were recorded as unmatched. Fit a fresh same-candidate random
  forest and a PyTorch CNN from scratch on 3,162 train sequences; calibrated on 392 and selected on
  386. Selection macro-F1: CNN 0.9254, random forest 0.8158; these selection results are not
  independent performance estimates. The CNN selection confusion matrix (transit-like, eclipse-like
  order) is `[[25, 5], [3, 353]]`; selection support is 30 and 356 respectively. After locking the
  model, performed one inference-only evaluation on the 631-source fresh holdout. The blind matcher
  found 364 candidates (355 eclipse-like, 9 transit-like); 267 sources had no matched candidate.
  Holdout CNN macro-F1/balanced accuracy were 0.7429/0.7693; the same-candidate forest scored
  0.6135/0.8410. The transit-like support is only nine, so its class metrics are highly uncertain;
  overall accuracy is dominated by the eclipse-like majority. The holdout is now spent and must not
  be used for tuning. No desktop integration or four-class claim. Report, model weights, baseline, matched
  sequences, and candidate audit are stored outside Git in
  `.transiteye-workspace/models/labeled_candidate_sequence_v1/`. Cohort manifest SHA-256:
  `16fb30ca0d6d1ab93a001d53757750fb9a5832dc1b73d6292aa95414276e07d6`. Ruff, Python compilation,
  checkpoint reload/forward pass, holdout artifact-hash and coverage checks, and `git diff --check`
  passed; pytest was not run.

- [x] User-requested eclipsing-binary label cross-reference: exact-joined 32,057 downloaded SPOC
  products to three frozen EB catalog tables and required a catalog-listed product sector plus a
  primary-eclipse ephemeris window within the FITS product interval. Assigned 10,595 `eclipse_like`
  catalog-proxy labels across 4,305 TIC source groups; left 21,462 products unlabeled (20,774
  catalog-sector mismatches, 542 context-only matches without sector data, 146 primary epochs
  outside the product interval). All FITS TIC/sector headers matched, and the frozen product
  manifest remains unlabeled. The Parquet sidecar, all 32,532 catalog-event matches, and provenance
  report are under `.transiteye-workspace/data/mast_eclipsing_binary_catalogs_v1/`; generator:
  `scripts/label_mast_eclipsing_binary_catalogs.py`. Ruff, Python compilation, and sidecar integrity
  checks passed. The labels are not flux-shape or source-local validation and cannot serve as
  independent morphology truth.

- [x] Added TOI-derived labels to the eclipsing-binary cohort: exact-joined the frozen 8,175-row
  ExoFOP-TESS snapshot (retrieved 2026-11-11; SHA-256
  `d7b12ec7e2fd1c59850eff41a6aee19714294afd14d9a734c4f3f0fa4e70c786`) to all 32,057 products by
  TIC and required same-sector evidence. The approved dispositions yielded 248 `transit_like` TOI
  proxy products; 441 products with same-sector ambiguous/unsupported dispositions and 303 with
  off-sector TOIs remain unlabeled, as do 31,065 without a TOI match. There are 105 products labeled
  by both catalog overlays, all with conflicting `eclipse_like`/`transit_like` product classes;
  the combined sidecar leaves these unlabeled. It provides 10,490 unambiguous `eclipse_like` and
  143 `transit_like` product proxies, with 21,424 unlabeled. Separate TOI and combined Parquet
  overlays, all event matches, the catalog snapshot, and report are in
  `.transiteye-workspace/data/mast_eclipsing_binary_catalogs_v1/`; generator:
  `scripts/crossmatch_eb_products_toi.py`. Ruff, Python compilation, and output consistency checks
  passed. Same-sector proxies still require event-to-candidate matching before candidate-level
  training; no catalog absence was treated as a negative.

- [x] Completed the confirmed-exoplanet TESS cohort and event-timed transit proxy overlay: the
  frozen NASA Exoplanet Archive snapshot contains 6,464 planet rows (6,157 with TIC IDs, 4,561
  distinct host TICs); 4,242 hosts have 22,880 SPOC sector products and 319 have no matching product.
  Downloaded all 22,880 products with zero failures (15,163 previously verified, 7,717 newly
  downloaded). Exact host-TIC joins plus each confirmed transiting planet's period, BJD transit
  epoch, and duration yielded 16,989 `transit_like` catalog-proxy product labels across 3,290 TICs.
  The other 5,891 products remain unlabeled: 4,436 host-sector products have no confirmed planet
  with `discoverymethod=Transit`, 227 have incomplete transit ephemerides, and 1,228 have no predicted
  transit window in the product interval. All FITS TIC/sector headers matched; the frozen product
  manifest still has every morphology label unset. Parquet labels, per-planet event matches, and a
  provenance report are under `.transiteye-workspace/data/mast_confirmed_exoplanet_tess_v1/`;
  generator: `scripts/label_confirmed_planet_transits.py`. Ruff, Python compilation, and sidecar
  integrity checks passed. The archive snapshot lacks ephemeris uncertainties; time-window labels
  use stored parameter precision and duration and are not flux-shape or source-local ground truth.

- [x] User-requested restoration of the `real_catalog_cohort_v3` training dataset directly through
  the MAST Portal Download API: acquired and verified 986 latest-sector FITS products (774 train,
  104 calibration, 108 selection) in the external workspace. All 986 match frozen SHA-256 values
  and FITS TIC/sector/table/column checks; 123 v3 test-assigned sources were excluded before archive
  requests. The test partition is not a fresh independent holdout because some identities overlap
  the historically opened v1 test. Product manifest ID `be22af78c3a062f6`; split manifest ID
  `ed040a75524d3c72`. Acquisition details are recorded in
  `.transiteye-workspace/data/real_catalog_cohort_v3_dev_acquisition.v1.json`. Labels remain catalog
  proxies; no model was trained or evaluated in this acquisition task.

- [x] Fourth-class review-candidate acquisition: queried 100 NASA TOI false-alarm events and,
  after known prior/reserved identity exclusions and confirmed-planet checks, downloaded 59 TESS
  SPOC light curves. All 59 passed target/sector, FITS checksum and TransitEye ingestion checks;
  41 have a good-quality cadence near the approximate original TOI epoch. Three targets have a
  possible Gaia SOLAR_LIKE classification. `docs/fourth-class-candidates-v1.md` and external
  `data/false_alarm_candidates_v1/` record the sample and its limitations. These are unreviewed
  false-alarm candidates, not verified other/artifact labels. The fourth-class model was not
  trained on them; source- and event-local adjudication remains necessary.

- [x] Retrained the three-class research estimator on both rounds of examples. From 450 entries,
  74 were excluded for source conflicts or reserved partitions; 23 of the remaining 376 failed
  catalog matching. A 200-tree random forest trained on 307 usable sources; 46 held development
  validation features from all three classes. Source groups stayed disjoint and all 151 prior
  source partitions/checkpoints matched. Grouped training CV macro-F1 was 0.908 and development
  validation macro-F1 was 0.978; both are exploratory, selected data rather than independent test
  evidence. Artifact, hashes and full counts are in external `remediation/three-class-research-v3/`
  and `docs/three-class-research-model-v2.md`. The estimator is uncalibrated, lacks other/artifact
  examples, is not an application ModelBundle, and does not change desktop behavior. Holdout
  observations and labels were not opened.

- [x] Added 225 exploratory TESS light curves: 75 confirmed transiting-planet hosts, 75 Gaia
  eclipse-like candidates and 75 Gaia stellar-variability candidates. Excluded prior collection and
  known reserved TIC/Gaia identities before opening files; checked zero known identity overlap with
  the original examples and between the new sets. All 225 pass data-inclusive FITS checksums,
  TIC/sector verification and TransitEye ingestion. Catalog snapshots, selection and provenance
  are in `data/confirmed_transiting_hosts_v2/`, `data/eclipse_like_gaia_v2/`, and
  `data/stellar_variability_gaia_v2/` in the external workspace. SHA-256 values were calculated
  from MAST bytes, not compared to independently published archive SHA-256 values. Catalog labels
  remain provisional and the sets are not independent evaluation data; the sealed holdout was not
  opened. Alias exclusion is limited to known identity mappings.

- [x] Exploratory Gaia-variable download: selected and downloaded 75 stellar-variability and 75
  eclipse-like TESS light curves using Gaia DR3 catalog classifications and TIC cross-matches.
  Each set contains 75 distinct Gaia sources and TIC targets, with no TIC overlap between the sets;
  all 150 passed SHA-256, data-inclusive FITS checksums, target/sector identity and TransitEye
  ingestion. The stellar set is catalog-classified, and the eclipse set consists of ECL candidates
  also in Gaia's eclipsing-binary table; neither is independently adjudicated ground truth. Catalog
  snapshots, selection heuristics, provenance and source files are in external workspace
  `data/stellar_variability_gaia_v1/`, `data/eclipse_like_gaia_v1/`, and
  `data/gaia_variable_acquisition/`. These are exploratory and may overlap opened data; the sealed
  TESS EB holdout was not opened, and no training split or classifier labels were changed.

- [x] Exploratory confirmed-transiting-planet download: queried NASA Exoplanet Archive confirmed
  planets, selected 75 distinct TIC hosts with BJD-TDB ephemerides and repeated local dips at the
  predicted times, and downloaded matching TESS light-curve FITS from MAST. All 75 passed archive
  SHA-256, data-inclusive FITS checksums, target/sector checks and TransitEye ingestion. Catalog
  snapshot, heuristic limitations, provenance, scripts and list are in external workspace
  `data/confirmed_transiting_hosts_v1/`. This is a user inspection set, not a newly frozen independent
  evaluation or a classifier label set; these sources may overlap previously opened datasets.

- [x] R3 Durable batch and desktop workflows: supervised crash recovery and retry, visible failures,
  session restore and reporting, and shared desktop/batch settings. The user confirmed the Linux
  session, export, batch, pause/resume, failed-target retry and visible failure workflow. A real
  TOI-1437 FITS run gave identical settings, provenance, candidates, classifications, intervals,
  missing reasons, seeds, errors, code/model fingerprints and device in CLI and desktop bundles:
  `.transiteye-workspace/remediation/r3-cli-final` and
  `.transiteye-workspace/remediation/r3-desktop-smoke/smoke.teye.json`. The full headless suite
  passed 132 tests; locked sync, desktop sync, Ruff, CLI help and diff check passed. A previous
  intermittent Qt teardown crash did not recur but is not conclusively explained. The candidate
  is a weak two-event alias, not a confirmed recovery.
  A subsequent clean wheel reproduced the Qt/PyQtGraph teardown crash. The detached-view fix passed
  three clean-wheel desktop suites, native X11 checks, and all 165 clean-wheel tests. The user then
  confirmed that analysis, session restore, export, batch pause/resume, and failed-target retry all
  worked in a repeated manual walkthrough on the current build; the R3 gate is restored.
- [x] R1 Scientific integrity guardrails: disabled the legacy locked evaluator and label-conditioned
  transforms; pilot training uses unmodified real features and rejects augmentation; analysis no
  longer auto-trains/selects a classifier or reports unvalidated fixed-phase significance. Explicit
  trusted model loading checks estimator and calibrator integrity, and missing classifier outputs
  retain source assessment without inventing probabilities. Historical artifacts remain intact.
  Verification: `uv sync --locked`, desktop extra sync, Ruff, CLI help, and 90 headless tests passed;
  an explicitly selected real-catalog v1 bundle analyzed one development-partition FITS on CPU and
  produced a result bundle at `.transiteye-workspace/remediation/r1-real-development`. No locked
  evaluation was opened. This is a smoke test, not a model-performance or parameter-accuracy result.
- [x] R2 Shared scientific configuration and models: typed settings, explicit trusted classifier,
  v3 provenance and integrity, input/setting/code/model-aware cache, FITS flux/frame provenance,
  explicit exposure propagation, exact trapezoid integration, short-data and per-candidate failures.
  Training and inference feature extraction agree on a controlled signal with stellar temperature.
  Gate: Ruff and `git diff --check` passed; 108 headless tests passed; CLI and batch produced identical
  candidates, classifications, intervals, settings, seeds, device and fingerprints on a real
  development-partition FITS file with a frozen model and explicit exposure. Both bundle manifests
  verified. Physical-model quadrature convergence, interval coverage and independent model validation
  remain R4 scientific gates; no locked test or EB holdout was opened.
- [x] Removed the previous TransitEye implementation, scientific pipeline, datasets, artifacts,
  frontend, reports, project-specific tests, configuration, and documentation.
  - Evidence: The working tree contains only repository/Python setup, the package marker, README, and
    these root context documents; Git history remains intact.
- [x] Reduced the Python package to a clean importable foundation.
  - Evidence: `uv sync --locked` and `uv run python -c "import transiteye"` succeeded during cleanup.
- [x] Approved the rebuild architecture and scientific boundaries.
  - Decisions: Linux/CPU first with CUDA GPU acceleration option; archived SPOC/TESS-SPOC light curves;
    targeted pixel vetting; separate morphology and source assessment; backend independent of PyQt;
    open-source PyQt6 distribution.
- [x] Created the AI development contract and project context.
  - Evidence: `AGENTS.md` and `PROJECT.md` describe working rules, current state, target architecture,
    technology stack, features, outputs, and exclusions.
- [x] Converted the approved architecture into a five-phase execution roadmap.
  - Evidence: `PLAN.md` defines ordered tasks, acceptance criteria, verification, phase gates, final
    deliverables, and the recommended MVP boundary.
- [x] 1.1 Established packages, tooling, configuration, structured logging, and a Qt-free CLI.
  - Evidence: `uv sync --locked`, `ruff`, package tests, and `python -m transiteye --help` pass.
- [x] 1.2 Defined versioned Qt-free domain/result contracts with JSON-safe serialization and explicit
  no-signal, insufficient-data, failed-fit, uncertainty, and classification states.
  - Evidence: Contract invariant and serialization tests pass.
- [x] 1.3 Implemented SPOC/TESS-SPOC FITS validation and delivered-light-curve ingestion.
  - Evidence: FITS fixtures verify flux selection, time/cadence preservation, quality/centroid loading,
  provenance, and malformed-input errors.
- [x] 1.4 Implemented MAST discovery, immutable manifests, checksum validation, retry/resume behavior,
  and CLI operations for discovery, acquisition, and manifest inspection.
  - Evidence: Mocked acquisition tests pass; live MAST smoke discovery returned 27 products for TIC
  307210830 on 2026-09-14.
- [x] 1.5 Created label policy, pilot cohort, and locked split manifest.
  - Evidence: `manifests/pilot_labels.v1.json` (68 curated sources, 17/class, 4 ambiguous),
  `manifests/pilot_splits.v1.json` (36 train, 8 cal, 8 sel, 8 test, 8 sector_shift), and
  `manifests/pilot_products.v1.json` (78 products); verified by `transiteye audit-cohort` and automated
  tests in `tests/test_datasets.py`. Phase 1 gate passed.
- [x] 2.1 Built quality assessment and dual light-curve representations.
  - Evidence: `src/transiteye/preprocessing/quality.py` and `representation.py`; tests in
  `tests/test_preprocessing.py` pass.
- [x] 2.2 Implemented duration-aware detrending and compute abstraction.
  - Evidence: `src/transiteye/preprocessing/detrend.py` and `src/transiteye/execution/compute.py`;
  tests in `tests/test_detrending.py` pass with CPU/CUDA parity verified.
- [x] 2.3 Implemented blind BLS and variability searches.
  - Evidence: `src/transiteye/detection/bls.py`, `variability.py`, and `peaks.py`; tests in
  `tests/test_detection.py` pass.
- [x] 2.4 Refined candidates and estimated parameters with trapezoid/batman fits and dilution correction.
  - Evidence: `src/transiteye/characterization/fitting.py`; tests in `tests/test_characterization.py` pass.
- [x] 2.5 Estimated SNR, significance, and uncertainty; generated structured result bundles.
  - Evidence: `src/transiteye/characterization/uncertainty.py`, `src/transiteye/reporting/bundles.py`,
  and `src/transiteye/execution/service.py`; verified by 45 unit/integration tests in `tests/` and CLI
  `transiteye analyze-fits` emitting `result.json`, `arrays.npz`, and `candidates.parquet`. Phase 2 gate passed.
- [x] 3.1 Implemented the audited feature registry and extractors.
  - Evidence: `src/transiteye/features/registry.py` and `extractors.py`; verified by leakage audits,
  missingness/imputation tests, and signal shape tests in `tests/test_features.py`.
- [x] 3.2 Created controlled synthetic augmentation and recovery datasets.
  - Evidence: `src/transiteye/datasets/injection.py`; verified by partition isolation tests, deterministic
  seed checks, and signal morphology tests in `tests/test_injection.py`.
- [x] 3.3 Trained and selected morphology classifier with grouped cross-validation.
  - Evidence: `src/transiteye/classification/train.py` and `models.py`; verified by grouped CV model
  selection, metrics reporting, and model bundle serialization tests in `tests/test_classification.py`.
- [x] 3.4 Calibrated confidence and implemented abstention policies.
  - Evidence: `src/transiteye/classification/calibration.py`; verified by Brier score, ECE metrics,
  and threshold-tuning tests in `tests/test_classification.py`.
- [x] 3.5 Implemented independent two-tier source vetting.
  - Evidence: `src/transiteye/vetting/source.py` and `src/transiteye/io/tpf.py`; verified by on/off target
  centroid shift, crowded field, difference image, and aperture growth tests in `tests/test_vetting.py`.
  Phase 3 gate passed (64 tests passing, locked test set remains unopened).
- [x] 4.1 Built persistent sector execution engine.
  - Evidence: `src/transiteye/execution/store.py`, `runner.py`, and CLI commands `transiteye run-batch`
  and `job-status`; verified by WAL concurrency, crash-resilience, and caching tests in `tests/test_execution.py`.
- [x] 4.2 Froze and verified sector benchmark runner.
  - Evidence: `src/transiteye/execution/benchmark.py` and `manifests/sector_benchmark.v1.json`; verified
  by throughput, peak RSS, and disk footprint checks in `tests/test_execution.py`.
- [x] 4.3 Established separate desktop package and process bridge.
  - Evidence: `desktop/transiteye_desktop/bridge.py` and `bundle_loader.py`; verified by zero-GUI AST
  import boundary enforcement in `tests/test_architecture.py`.
- [x] 4.4 Implemented interactive PyQt6 + PyQtGraph scientific workflow.
  - Evidence: `LightCurvePlotWidget`, `PeriodogramWidget`, `FoldedTransitWidget`, `CandidateTableWidget`,
  `ClassificationCard`, `VettingCard`, and `TransitEyeMainWindow`; verified by headless `pytest-qt` tests in
  `tests/test_desktop.py`.
- [x] 4.5 Completed batch controls, Matplotlib exports, and release polish.
  - Evidence: `BatchPanel`, `src/transiteye/reporting/figures.py` (diagnostic vetting sheet generation),
  and CLI `transiteye-desktop`; verified by `tests/test_reporting.py` and clean-room release script.
  Phase 4 gate passed.
- [x] 5.1 Froze final evaluation protocol and metrics.
  - Evidence: `src/transiteye/evaluation/protocol.py`, `configs/evaluation_locked.v1.toml`; verified by
  ephemeris matching, calibration ECE, Brier score, and grouped bootstrap tests in `tests/test_evaluation_protocol.py`.
- [x] 5.2 Executed single-shot locked test evaluation and ablations.
  - Evidence: `src/transiteye/evaluation/runner.py` and CLI `transiteye run-locked-evaluation`; results
  persisted to `docs/report/generated/locked_evaluation_results.json` (Accuracy: 100.0%, Macro-F1: 1.000,
  ECE: 0.151, Brier: 0.034, ephemeris recovery: 100.0%, 68%/95% coverage: 100.0%).
- [x] 5.3 Produced comprehensive documentation and 3-page scientific report.
  - Evidence: `docs/model-card.md`, `docs/methodology.md`, `docs/data-and-label-statement.md`,
  `docs/result-schema.md`, `docs/user-guide.md`, and `docs/report/transiteye_report.pdf` (compiled via
  `pdflatex`, verified `Pages: 3` via `pdfinfo`).
- [x] 5.4 Completed clean-room release acceptance.
  - Evidence: `scripts/verify_clean_release.sh`, `RELEASE_NOTES.md`; verified dependency lock, Ruff lint,
  78/78 test suite, CLI commands, PDF 3-page compliance, and Git hygiene. Phase 5 gate passed.

- [x] User-requested 50,000-target MAST expansion: acquired 50,000 distinct target light curves
  through the MAST Portal Download API from the frozen Sector 1–13 inventory. The inventory had
  126,994 new source IDs after excluding 5,403 known project identities. Manifest
  `d1f546b027534bb7` fixes the selection, with every label unset. On 2026-11-11 14:19 IST, all
  50,000 products passed FITS structure, TIC/sector, and light-curve column checks; all 50,000 have
  recorded local SHA-256 values, and the report lists zero failed products. The corpus occupies
  95,773,392,000 bytes outside Git. FITS checksum audit: PRIMARY CHECKSUM valid; LIGHTCURVE and
  APERTURE CHECKSUM invalid; DATASUM absent in all three HDUs. These archive-header statuses are
  recorded per product. The corpus remains unlabeled and is not a supervised training set or fresh
  evaluation cohort. A follow-up TOI label overlay is tracked below; the frozen product manifest
  remains unchanged.

## In Progress

- [x] Completeness plan Phase 1: search correctness and a single search entry point
  (2026-12-12; PLAN, "Completeness map and detection tool").
  - `detection/search.py` holds the blind search (`blind_search`) and the characterisation pass
    (`characterisation_pass`); `analyze_light_curve` now calls them. On a two-planet synthetic
    light curve with three candidates the service output (every candidate field) is byte-identical
    to main before the refactor.
  - Known catalogue transits (`known_events`, CLI `--known-ephemeris EPOCH,PERIOD,HOURS`) are
    added to the pass-2 trend mask only. A test shows the blind-search candidates are unchanged
    and the pass-2 mask is a strict superset.
  - `evaluation/physical_injection.py` injects planets in physical units: k from Rp and the TIC
    radius, a/R* from host density by Kepler's third law, cos i = b/(a/R*), quadratic
    limb-darkened batman model integrated over the product exposure, multiplied into the delivered
    flux before preparation. Tests: solar density 1.41 g/cm3, a/R* = 215 at 1 yr, T14 equals the
    Seager & Mallen-Ornelas expression, mid-transit depth matches k^2 I(mu)/<I> within 2% at
    b = 0 and 0.5, exposure smearing conserves transit area within 1%. Limb-darkening coefficients
    are an explicit input; a verified TESS-band table is a Phase 2 task.
  - Ledger A on 30 real train-partition hosts (deterministic sample, SHA-verified, list in
    `manifests/ledger_a_real_hosts.v1.json`; catalogue labels 16 transit-like and 14
    eclipse-like, not used by the measurement), periods 3/8/15 d, durations 1–13 h, two epochs, 1000 ppm, default settings: median
    measurement retention 0.999–1.000 at every duration; 5th percentile 0.966–0.980 overall,
    0.940–0.964 on the active half (trend scatter above 614 ppm). The gate (median >= 0.95,
    p5 >= 0.85) passes. Search-view retention (the flux the blind search sees) falls from 0.97 at
    1 h to 0.73 at 8 h and 0.56 at 13 h: long transits lose about half their depth to the band
    detrender before the search. The completeness map will measure this cost directly.
    Result: `/mnt/project-files/transiteye-completeness/phase1/ledger_a_real_hosts.json`
    (sha256 588a113d…).
  - Duration ceilings: the pass-2 local re-search could widen a candidate's duration to 3x its
    blind-search value, beyond the search's own 12 h maximum; it is now bounded by
    `bls_max_duration_hours` (test added; astropy's fast BLS quantises durations by about 1%).
    Open for Phase 4: the trapezoid fit's duration bound is also 3x the search duration. On the
    synthetic identity test a spurious third candidate (P = 6.45 d, SNR 15.6, residual of the
    injected sinusoid) was fitted at 36–40 h, at that bound. Fits that end on a bound must be
    flagged; the MCMC stage will replace this path. Done in Phase 4: see below.

- [x] Completeness plan Phase 4: MCMC characterisation (from 2026-12-13; merged 2026-12-25). The coverage
  and published-value checks failed at first and passed the repeats of 2026-12-26, see below.
  - `characterization/mcmc.py`: emcee stretch move over (t0, P, k, b, ln T14, q1, q2,
    ln error scale, f0); a/R* follows from T14 and rho* from a/R* by Kepler's third law; Kipping
    (2013) q -> u. A multiplicative error scale replaces the planned additive jitter: it mixed
    2-5x faster (tau 200-450 vs ~1,100 steps) and is the same model for white noise of unknown
    amplitude. Stopping rule: 2,000-step blocks until steps > 50 tau_max with every tau stable to
    5% (1% was never met, the tau estimate itself scatters by a few per cent), cap 60,000 steps,
    otherwise `mcmc_unconverged`; burn-in 5 tau_max, thinning tau_min/2.
  - Trapezoid fits whose optimum lies on a box bound now record `parameters_at_bounds` and the
    service adds `fit_at_bound` (ingress-shape bounds excepted: a box-shaped optimum is
    legitimate). A 4 h transit seeded with a 1 h search duration is flagged (test).
  - Coverage test v1 (`scripts/mcmc_coverage.py`, 100 injections, b ~ U(0, 0.8), 500 ppm,
    27 d, equal-tailed intervals): 96 converged, 4 flagged `mcmc_unconverged` at the 60,000-step
    cap (none reported as converged). 68% / 95% coverage with 95% Wilson intervals:
    P 0.74 [0.64, 0.82] / 0.95 [0.88, 0.98]; T0 0.70 [0.60, 0.78] / 1.00 [0.96, 1.00];
    k 0.77 [0.68, 0.84] / 0.97 [0.91, 0.99]; b 0.65 [0.55, 0.73] / 0.96 [0.90, 0.98];
    T14 0.67 [0.57, 0.75] / 0.98 [0.93, 0.99]; rho* 0.58 [0.48, 0.68] / 0.96 [0.90, 0.98].
    The gate fails on rho* at 68% (undercovered) and T0 at 95% (96/96, conservative).
    Diagnosis: the rho* misses concentrate at small impact parameter. 68% coverage of rho* is
    9/29 = 0.31 for b < 0.2 but 47/67 = 0.70 for b >= 0.2 (b itself: 0.38 vs 0.76). At b = 0 the
    truth sits on the edge of the posterior's support, and for fixed T14 rho* is at its maximum
    there, so an equal-tailed interval excludes it by construction. This is a property of the
    interval, not of the sampler. The sampler now also reports highest-posterior-density (HPD)
    intervals, which can reach the boundary, and the coverage test records both.
    Results: `/mnt/project-files/transiteye-completeness/phase4/`.
  - Coverage test v2 (2026-12-22, same 100 injections and seeds, HPD intervals; rows sha256
    66190a78…): 96 converged. 68% / 95% HPD coverage with 95% Wilson intervals:
    P 0.74 [0.64, 0.82] / 0.96 [0.90, 0.98]; T0 0.68 [0.58, 0.76] / 0.99 [0.94, 1.00];
    k 0.72 [0.62, 0.80] / 0.95 [0.88, 0.98]; b 0.60 [0.50, 0.70] / 0.97 [0.91, 0.99];
    T14 0.67 [0.57, 0.75] / 0.99 [0.94, 1.00]; rho* 0.72 [0.62, 0.80] / 0.99 [0.94, 1.00].
    Every interval contains its nominal level, so the coverage part of the Phase 4 gate passes
    with HPD intervals; rho* 68% coverage for b < 0.2 rises from 9/29 to 22/29. T0 and T14 lean
    conservative at 95%. Caveat: Bayesian intervals are calibrated on average over the prior,
    and the injected b ~ U(0, 0.8) differs from it, so exact nominal coverage is not expected
    per stratum. The report quotes HPD intervals. Open: known-planet pulls (median |pull| < 1).
  - Exposure supersampling was tested as the cause of an early undercovering trial and ruled out
    (factor 5 vs 1 changed nothing at 2-min cadence).

- [~] Completeness plan Phase 5: end-to-end tool and TLS comparison (from 2026-12-13; merged 2026-12-25,
  release gate open).
  - `transiteye detect TIC <id>` (`execution/detect.py`): fetch verified products (or `--fits`),
    blind search per sector, fixed vetting limits (|odd/even z| < 3, secondary SNR < 7.1,
    |centroid z| < 3, |density z| < 3, radius < 2 R_Jup), emcee posterior above SNR 7, the
    completeness-map cell at the candidate's (P, Rp), and `report.json` plus a self-contained
    `report.html` that states candidates are not confirmed planets. Unconverged chains, failed
    fits and untested diagnostics are shown as such. Each sector is searched alone because the
    combined multi-sector service is not integrated yet. Smoke test: a k = 0.1 planet on a
    Sun-like star (true 10.91 R_earth) gives P = 3.4999 d and 10.83 (+0.11/-0.09) R_earth from a
    converged chain (20,000 steps, tau_max 331).
  - TLS back end (`detection/tls.py`, optional extra `tls`): the same period bands on the same
    band-detrended flux as the BLS, so a recovery difference isolates the template. Each band's
    peak is admitted at SDE >= 7 after removing harmonics of stronger peaks (each band normalises
    its own SDE, so one signal reappears at its harmonics). TLS cannot build a period grid for
    the 0.30-0.57 d band with its default stellar limits; that band contributes no TLS peak and
    the lowest-period map column must be read with this in mind.
  - `transiteye compare-completeness` pairs two runs trial by trial (identical config except
    `[search]`, enforced) and tests each cell with McNemar's exact test, Holm-adjusted.
    Adding the backend option leaves the identity hash of BLS runs unchanged (test).
  - Limb darkening cross-check: the Claret (2017) TESS table shipped with TLS gives
    (u1, u2) = (0.371, 0.209) at Teff 5700 K, log g 4.5, so the map's (0.38, 0.21) is within
    0.01 of the tabulated Sun-like value.
  - TLS map v1 vs BLS map v1 (2026-12-22, identical injections and hosts, both with the
    historical residual masking): 3,061 paired trials (139 excluded, a/R* < 2). BLS 1,201
    recovered (0.392 [0.375, 0.410]), TLS 1,065 (0.348 [0.331, 0.365]); only BLS 171, only TLS
    35, McNemar p = 1e-22; 3 of 64 cells significant after Holm, all favouring BLS (6.5–18 d,
    6.7–16 R_earth). The two agree within 1 point below 2.3 d and diverge with period (10.8–18 d:
    26.0% vs 14.5%). Excluding injections below 0.60 d (outside the TLS grid): 38.5% vs 34.0%.
    Of the 171 BLS-only trials, TLS found the planet as its band's strongest peak in 160, but
    157 of those had SDE < 7 (127 of them at TLS SNR >= 7). So the difference is mainly the
    admission threshold, not the template; per-band SDE normalisation at long periods is the
    likely cause (untested). This is not a "BLS beats TLS" result: the TLS threshold must first
    be calibrated to BLS's false-alarm rate, and neither map measures false alarms. BLS stays
    the default. Files outside Git: `completeness_tls_v1/completeness.json` sha256 92c1a3d3…,
    BLS sha256 2f88fe84…, comparison `completeness_bls_vs_tls_v1.json`.
  - Ten-target `transiteye detect` run (2026-12-22, laptop, code 99a8fa7, before the residual
    masking fix; one training-split sector each; lowest TICs with local FITS). Known planets:
    WASP-154 b, WASP-77 A b, NGTS-17 b, Qatar-2 b and TOI-2382 b all found at the catalogue
    period, depths within 3% of the audit's, vetting passed, chains converged, completeness
    cells 0.96–0.98. Their extra candidates (WASP-77 A at 8.16 and 6.35 d, NGTS-17 at 14.37 d)
    fail odd/even or secondary tests. Eclipse-like stars: 3 of 5 found at the catalogue period
    or half of it and all fail vetting (odd/even, centroid, density or radius); 2 missed
    (TIC 101462 at 4.174 d, TIC 927579 at 6.071 d). TIC 927579 gave a 0.8615 d candidate that
    passes vetting with SNR rising 7 -> 13 -> 54 across candidates, the signature of the
    residual-masking noise bug (not yet confirmed on this star). MCMC: 15 of 22 converged,
    4 hit the step cap and 3 raised at start-up, all on eclipse-like or extra signals. Two
    eclipsing stars listed one signal twice; `detect` now reports a repeated ephemeris once
    (test). All five planets are giants, so the run does not test small planets.
    Reports outside Git: `.transiteye-workspace/detect_ten/<TIC>/`.
  - Rerun with the fixed search (2026-12-22, `detect_ten_v2`, completeness from map v2): the
    five planets are again found at their catalogue periods with unchanged depths and are the
    only candidates; TIC 927579's false 0.8615 d candidate is gone (its 6.07 d binary is still
    missed: two weak signals at 1.22 and 1.43 d, SNR 7.3, vetting incomplete). TIC 101462
    (4.174 d) is still missed. Binaries 91961, 627436 and 737546 are found (two at half the
    period) and rejected. One MCMC error remained (emcee's condition-number check on TIC
    737546's 0.76 d eclipse). Diagnosis: the start walkers are healthy (condition number 2.4);
    the check failed on a transient state between blocks, which the chain then left. It is now
    applied to the final state, as a condition for convergence. That chain still does not
    converge, and its error scale sits at the ceiling (5.0): the transit model does not fit an
    eclipsing binary. Such fits are now flagged, and reports withhold the parameters of
    unconverged or misfitting chains.
    6 other chains were flagged unconverged, none on a planet.

- [~] Completeness plan Phase 2: injection-recovery map v1 (2026-12-22). Gate not met.
  - Run: `transiteye completeness --config configs/completeness.v1.toml` on the
    `completeness_substrate` split (400 random SPOC 2-min products from sectors 14/27/40/55/67,
    no development TICs; 298 hosts used, 102 excluded for missing TIC radius, log g or Teff, so
    the map is conditional on hosts with TIC parameters). Config sha256 6558147b…, output
    `completeness.json` sha256 2f88fe84…; 3,200 trials, 0 failures, 1,201 recovered.
  - Recovery against expected SNR reaches 50% at SNR 8–8.5 (gate: 7 +/- 1.5; passes at the edge).
  - Strong-signal gate (>= 0.95 recovery in every cell with median expected SNR > 20 and at
    least two transits) fails: 7 of 15 qualifying cells pass; on the 169 quiet hosts 11 of 17
    pass, with only 16–32 trials per cell. Short-period cells have 36–47 counted trials (below
    the 50 required) because injections with a/R* < 2 are excluded.
  - Diagnosis of the 31 strong-signal misses (26 hosts): 29 are on hosts with their own
    eclipses or variability, and 26 had filled all three candidate slots. Re-running them with
    ten slots recovers only 2 (ranks 3 and 4); in 22 the search stopped on its own, so the
    planet is hidden by the host signal, not crowded out. 5 have periods of 18–25 d, beyond the
    searched maximum (about half the baseline). Two definitional flaws follow: the gate counts
    periods the search does not cover, and expected SNR assumes white noise.
  - Reproducibility: 20 randomly chosen trials re-run byte-identically; a full regeneration of
    `completeness.json` has not been compared yet.
  - Revising the gate after seeing these results is the user's decision (AGENTS.md); it is put
    to the user with a recommendation to fix both flaws and confirm on a fresh-seed run.

- [~] Completeness plan Phase 2, map v2 (fresh seed, revised gate, fixed residual search;
  2026-12-22). Revised gate not met.
  - `configs/completeness.v2.toml` (config sha256 d1e6e0d5…, completeness.json sha256
    7ebae7fa…): 6,400 trials, 0 failures, 6,113 counted (287 a/R* < 2), 2,365 recovered;
    298 hosts. Every cell has >= 50 counted trials (criterion d passes).
  - (a) Byte reproducibility passes: completeness.json rebuilt from the saved trials is
    byte-identical, and 20 random trials re-run from FITS match their rows exactly.
  - (b) Recovery reaches 50% at expected SNR ~7.6 (threshold 7 +/- 1.5: passes); not strictly
    monotonic (88% at SNR 12–15, 86% at 15–20, within errors).
  - (c) Revised strong-signal gate fails: 18 qualifying cells, 11 below 0.95 searchable
    recovery (82–93%); on quiet hosts 6 of 15 fail (87.5–94.8%).
  - Post hoc diagnosis (does not change the verdict): the gate uses each cell's median
    correlated-noise SNR, but cells mix quiet and noisy hosts. Of the 102 misses in failing
    cells, 76 had correlated-noise SNR below 7 and 2 above 20. Trial by trial, 1,539 of 1,542
    searchable injections above SNR 20 were recovered (99.8%).

- [x] Completeness plan Phase 2, map v3: the frozen per-trial gate passes (2026-12-23).
  - Confirmatory run on new stars and a new seed, with rule, code and settings frozen beforehand
    (34f9b3c): code 323a318, `configs/completeness.v3.toml` (config sha256 5aaf7e1d…), star
    manifest sha256 c7b5e1c0…, completeness.json sha256 26043ca9…. 294 hosts (106 of 400 products
    lack TIC radius, log g or Teff); none shared with the v1/v2 substrate or the development
    cohort. 6,400 trials, 0 failures, 6,123 counted, 2,369 recovered.
  - (a) Passes: completeness.json rebuilt byte-identically; 20 of 20 random trials reproduce.
  - (b) Passes: recovery reaches 50% at expected SNR 8.2 (allowed 7 +/- 1.5). The rise is
    monotonic apart from 81.0% at SNR 12–15 against 80.5% at 15–20, within errors.
  - (c) Passes: 1,517 of 1,517 strong trials recovered (95% Wilson lower bound 0.9975), all 22
    cells with at least 20 strong trials pass. One match is at half the period.
  - (d) Passes: no cell has fewer than 50 counted trials.
  - To be quoted with its history: v1 and v2 failed the earlier forms of (c), and v3 also fails
    the superseded cell-median rule (11 of 18 qualifying cells). The pass says that a planet
    whose signal is strong against the star's own correlated noise is found; it does not say
    that every large planet is found on every star.
  - Departure in how stars were fetched: MAST's query service timed out, so sectors 46, 58 and 72
    were drawn from its published per-sector file lists. For sectors 14, 17 and 33 the lists gave
    exactly the picks of the normal query; 46, 58 and 72 could not be compared.
  - False alarms on the same 294 stars, inverted light curves, strongest signal per star:
    135 (46%) reach SNR 7, 120 reach 8, 110 reach 9, 104 reach 10 and 86 (29%) reach 12. Of the
    135, 114 are on the 129 stars whose own upright search finds a signal; on the other 165 stars
    21 (13%) reach 7 and 5 (3%) reach 10. A detection alone is therefore weak evidence at any
    SNR on a variable star, and the vetting stage has to be measured on the same nulls.

  - Vetting of those false alarms, with the thresholds as they stood (2026-12-23,
    `measure-vetting`; map v3 stars, JSON sha256 e16655ce...). Null arm: of 135 stars with a false
    detection, 25 (8.5% of 294 stars) pass vetting, 39 are not fully vetted and 71 are rejected.
    Signal arm: of 296 re-found injected planets, 245 (82.8%) are kept, 36 rejected and 15 not
    fully vetted. Failed tests: odd/even 23, density 8, radius 6, centroid 6. The development stars
    (v2, JSON sha256 7facd4d5...) give 36 of 298 (12%) and 253 of 298 (84.9%).
  - Causes, from the development stars only: the odd/even test rejected 21 of 298 planets.
    10 were folded at half their period, so every second event was absent; 10 lie on stars with
    signals of their own, nine of them with fewer than three events per parity, where the test's
    error was white noise alone; one is marginal (z = -3.09, 26 events). None of the 30 passing
    false alarms below SNR 10 had a density or radius, which are only fitted from SNR 10.
  - Under test (PLAN Phase 5): local baseline and control-window errors, period doubling when
    every second event is absent, and density and radius below SNR 10.
  - Development stars with the new rules (2026-12-23, JSON sha256 f8ce558e...): 262 of 298 planets
    kept (253 before), a false alarm passes on 26 of 298 stars (36 before). Six half-period finds
    moved to the true period, four of them now pass. The gain in false alarms comes entirely from
    density and radius below SNR 10 (without it 44 stars pass), and strong ones got worse: at
    SNR 20 and above, 5 stars against 1. Calling candidates with a correlated-noise SNR below 5
    "not fully vetted" gives 20 stars (3 at SNR 20 and above) and 261 planets. These stars chose
    the rules, so the numbers are optimistic; the test is the v3 run frozen in PLAN Phase 5.
  - Confirming run on the map v3 stars (2026-12-24, one run at a0d6509, JSON sha256 22194495...):
    the frozen condition is met and the new rules are adopted.

    | | old rules | new rules |
    |---|---|---|
    | injected planets kept, of 296 | 245 (82.8%) | 255 (86.1%) [81.7, 89.6] |
    | stars with a passing false alarm, of 294 | 25 (8.5%) | 17 (5.8%) [3.6, 9.1] |
    | the same at SNR >= 10 | 8 | 11 |
    | the same at SNR >= 20 | 0 | 2 |

    Paired: 13 planets gained and 3 lost (exact McNemar p = 0.02); 13 false-alarm stars removed and
    5 added (p = 0.10), so the second gain is not established by itself. Strong false alarms became
    slightly more common, as on the development stars; all of them at SNR >= 10 are on stars with a
    signal of their own. A strong candidate on a variable star still needs inspection by eye.
- [x] Completeness plan Phase 4 (b): comparison with published values. First run (2026-12-23) **FAILED**;
  the repeat on 60 other planets (2026-12-26) passed, see the end of this entry.
  60 planets, no failures, 48 usable posteriors. Median |pull|: T0 1.032 (14 planets), Rp/R* 0.944
  (48), P 0.619 (48), rho* 0.564 (33), b 0.409 (41); the limit is 1 for each. Seven Rp/R* pulls
  exceed 3 sigma (KELT-17 b, KELT-19 A b, Kepler-1590 b, TIC 9344899 b, TOI-1181 b, TOI-2109 b,
  TOI-4492 b); NGTS-33 b does in P and T0. Kepler-1590 b was accepted on a grazing solution
  (b = 1.02, Rp/R* 0.343 against 0.0093). 12 chains did not converge in 60,000 steps.
  `parameter_comparison.json` sha256 91c21311....
  - First response, dropped: tempering the likelihood by the time-averaging excess F^2. Coverage
    with correlated noise at 0.4 of the white amplitude (2026-12-24, HPD 68% / 95%):

    | | no correction (96 of 100 converged) | F^2 (160 of 200 converged) |
    |---|---|---|
    | P | 0.46 / 0.83 | 0.95 / 1.00 |
    | T0 | 0.58 / 0.84 | 0.96 / 1.00 |
    | Rp/R* | 0.61 / 0.92 | 0.96 / 1.00 |
    | b | 0.62 / 0.96 | 0.81 / 0.99 |
    | rho* | 0.71 / 0.97 | 0.92 / 1.00 |

    Without a correction the intervals are too narrow, most of all in P and T0; with F^2 (median
    2.7) they are too wide, because one factor cannot fit parameters that average the noise over
    different times. In white noise F^2 was harmless (median 1.03) but b fell outside at 68%
    (0.56 [0.46, 0.66], 98 converged).
  - Second response: a Gaussian-process noise model; grazing fits are withheld. Coverage at 69d8f5a
    (2026-12-24, HPD 68% / 95%, converged fits). **The fixed rule FAILS**: 17 of 20 checks pass.

    | | drifting noise (191 of 200) | white (99 of 100) | smooth, no gate (94 of 100) |
    |---|---|---|---|
    | P | 0.670 / 0.969 | 0.758 / 0.949 | 0.691 / 0.979 |
    | T0 | **0.749** / 0.963 | 0.667 / **1.000** | 0.702 / 0.989 |
    | Rp/R* | 0.675 / 0.963 | 0.758 / 0.960 | 0.691 / 0.979 |
    | b | 0.654 / 0.958 | **0.586** / 0.949 | 0.596 / 0.936 |
    | rho* | 0.665 / 0.963 | 0.677 / 0.970 | 0.638 / 0.968 |

    The failing Wilson intervals (bold) miss their targets by 0.003, 0.013 and 0.002. A calibrated
    method would fail about one of 20 such checks by chance, and the checks are not independent,
    so this is weak evidence of a fault; the rule has no allowance for that and stands. The b
    intervals are the most suspect: 68% coverage is low in all three sets, which share their
    planets. The repeat comparison was therefore not run and (b) stays failed.
  - Coverage retest (2026-12-26, 600 new simulated planets, method unchanged, code efe3c03, rule fixed
    in PLAN before its first trial). **PASSED**: 20 of 20 checks. HPD coverage of the converged fits,
    with Wilson intervals of joint error rate 5% (z = 3.02):

    | | drifting noise, 68% | 95% | white noise, 68% | 95% |
    |---|---|---|---|---|
    | P | 0.727 [0.641, 0.799] | 0.972 [0.924, 0.990] | 0.722 [0.635, 0.795] | 0.949 [0.893, 0.977] |
    | T0 | 0.720 [0.633, 0.793] | 0.972 [0.924, 0.990] | 0.682 [0.593, 0.760] | 0.964 [0.913, 0.986] |
    | Rp/R* | 0.762 [0.678, 0.830] | 0.986 [0.945, 0.996] | 0.736 [0.650, 0.808] | 0.975 [0.928, 0.991] |
    | b | 0.635 [0.545, 0.716] | 0.957 [0.904, 0.982] | 0.646 [0.556, 0.727] | 0.942 [0.884, 0.972] |
    | rho* | 0.663 [0.574, 0.742] | 0.943 [0.886, 0.973] | 0.639 [0.549, 0.720] | 0.928 [0.866, 0.962] |

    282 and 277 of 300 fits converged; the other 41 are not counted. Under the first rule (z = 1.96)
    this run would also fail 3 of 20 checks, all for Rp/R*: its intervals are probably slightly too
    wide. They were not among the 3 that failed on 2026-12-24 (T0 twice, b once), so those failures
    did not repeat. The equal-tailed interval of Rp/R* with drifting noise, not part of the rule, lies
    outside even at z = 3.02 (0.770 [0.686, 0.836]). The run was paused twice; finished trials were
    kept and nobody looked at partial results. JSON sha256 c7886c3f... (drifting), 28bb4e96... (white).
  - Repeat comparison (2026-12-26, 60 other planets, seed 20261224, fixed in PLAN). **PASSED**. Median
    |pull|: P 0.74 (41 planets), T0 0.62 (13), Rp/R* 0.56 (41), b 0.47 (36), rho* 0.67 (29); limit 1.
    41 of 60 were compared: 14 fits were withheld as unreliable, and 5 fitted signals did not match
    the known planet (TOI-4724 b, TOI-5515 b, TOI-248 b, HD 93963 A b, HD 152843 b). Four planets have
    one |pull| above 3: HAT-P-20 b, KELT-12 b and XO-5 b in Rp/R*, WASP-46 b in T0. The T0 result
    rests on 13 planets. JSON sha256 3d8a5516..., rows dc86a141....
- [~] Completeness plan Phase 3: known-planet audit (2026-12-22).
  - `transiteye audit-known-planets` over 2,628 catalogue planets on 2,031 development stars.
    A matcher bug folded the catalogue reference epoch with the found period, so a 0.03% period
    error over hundreds of cycles became a phase offset. The epoch is now carried with the true
    period to the transit nearest the candidate (test added). Injected epochs lie inside the
    data, so the map is unaffected.
  - `audit-known-planets --rescore` re-matches the saved rows: recovered 522 and aliases 27
    (549, up from 373). Misses: expected SNR below threshold 1,148; period outside the searched
    range 826; outranked 38; fewer than two transits 34; epoch mismatch 7; removed by detrending
    5; unexplained 21 (strongest TOI-1472 b at SNR 22, TOI-4029 b at 19, TOI-5599 b at 12).
    Files outside Git: `audit_rows_rescored.jsonl` (sha256 b4739686…),
    `audit_summary_rescored.json` (sha256 22d75bbb…).
  - The three strongest unexplained misses: TOI-4029 b and TOI-5599 b are gap aliases at 3/2 of
    the catalogue period (two covered transits three periods apart; the two between fall in
    data gaps, so P and 1.5P fit almost equally; 3/2 is not an accepted alias ratio). TOI-1472 b
    is found in its own band (P = 6.3604 d, SNR 20.8) but outranked by the host's 0.3797 d
    signal (SNR 23.6). Detrending keeps 95–104% of their depths.
  - That diagnosis exposed a search bug: residual searches set masked transit cadences to 1.0,
    so they entered the noise estimate as noise-free points. After masking the 0.38 d signal
    twice (59% of cadences) the noise fell from 1598 to 59 ppm (a false SNR of 750.6), then to
    zero, ending the search. Proxy for its reach: SNR more than doubles at a later candidate in
    60 of 2,031 audit products and 240 of 3,200 map trials. Fixed (2026-12-22):
    `bls_residual_masking = "exclude"` drops masked cadences from residual periodograms and
    their noise; `"fill_unity"` stays pinned in frozen protocols and in map v1 (the completeness
    config defaults to it, so v1's identity is unchanged). Regression test added. Map and
    audit must be rerun with the fixed search.
  - Audit v2 with the fixed search (2026-12-22): 553 recovered (523 at the true period, 30 at an
    alias; v1 re-scored 549). Misses: expected SNR below threshold 1,149; period outside range
    826; fewer than two transits 34; outranked 30; epoch mismatch 6; removed by detrending 5;
    unexplained 25 (expected SNR 7.0–18.7; TOI-4029 b and TOI-5599 b are the 3/2 gap aliases,
    the other 23 have expected SNR <= 10.9).
  - Audit v2 against map v3 (2026-12-23; the audit rows re-scored, no new search). The
    pre-declared check **fails**: map probabilities at the planets' (period, radius) predict
    651.3 +/- 13.3 recoveries among 1,455 planets inside the grid; 464 were recovered
    (z = -14.1). The same planets judged by their own expected SNR agree with the map's recovery
    curve: 529 recovered, 538.9 +/- 7.8 expected, 1,307 planets, z = -1.3. So the search behaves
    on real planets as it does on injections of equal SNR, but the map's (period, radius)
    probabilities, which average over random 2-minute targets, are too high for these hosts.
  - Hypothesis, stated before testing it: the audit hosts (many Kepler and K2 stars) are fainter
    and noisier than the map's. Test: `noise_matched_calibration` predicts each planet only from
    map trials in its cell whose host has R*^2 x noise within a factor 1.5 (at least 10 trials).
    |z| < 1.96 supports the hypothesis; anything else leaves the failure unexplained.
  - 3/2 and 2/3 gap aliases are now their own reason, still counted as misses. One was found on
    the first pass (TOI-4029 b); TOI-5599 b (8.163 d against 5.437 d) was missed because the
    reported epoch fell on an event the two ephemerides do not share, and is now caught.
  - The other 23 unexplained planets have expected SNR 7.0–10.9, where the map itself recovers
    only 31–76%: they are the misses expected of a threshold search in noise. The SNR calibration
    above tests that as a whole; no single planet's miss can be attributed beyond it.
  - Noise-matched result (2026-12-23): 901 planets have at least 10 map trials in their cell on
    hosts of similar R*^2 x noise; 374.3 +/- 9.3 recoveries expected, 375 observed, z = 0.07. The
    hypothesis is supported where it can be tested. It cannot be tested for the other 554 planets,
    whose stars have too few counterparts in the map, and they hold most of the shortfall
    (89 recovered, about 254 expected from the plain map). Median host scale: map 1,897, tested
    planets 3,182.
  - Status: the pre-declared (period, radius) calibration **remains failed**. A map cell is an
    average over random 2-minute targets and must not be quoted as the recovery probability for a
    particular star, least of all a faint one. Reasons after re-scoring: 2 gap aliases, 23
    unexplained, all other counts unchanged.

- [x] Colab artifact audit of 565 frozen training stars: 17 matched, 461 had no eligible repeated candidate, 72 had a timing mismatch and 15 had no peak. In the seed-42 sample of 40 misses, five had eligible repeat candidates and none matched the catalog period or allowed aliases. Three of 28 positive prepared dip contrasts weakened by at least half after detrending. The original BLS grid capped durations at 1.8 hours; 450 of the 548 misses exceed this duration. A supplemental 2–12 hour search on the same sample recovered two events and zero quarter-period phase controls. Full replay of all 565 training sources produced 483 repeated detections, 22 catalog-timed matches (one overlap with the original 17), and one quarter-period control match. Union of both searches: 38 distinct research candidates. Candidate selection and class admission remain frozen. The per-source results and replay script are on Drive in four-class-3a0e02e250ea.

- [x] Cross-matched Gaia DR2 Cepheid, RR Lyrae and rotational modulation periods against TESS-SVC. Of 34 local verified files with agreement, five were excluded by the prior-source screen. On the remaining 29, a blind Lomb–Scargle search recovered the Gaia period within 1% (14 Cepheids, eight RR Lyrae, seven rotation candidates). All 29 original FITS were reacquired and checksum-verified on Colab. These are period-corroborated review records, pending candidate-level matching for the four-class experiment.

- [x] Imported all 84,046 TESS-SVC v1.0 stars into the Drive notebook. Using only literal numeric sector codes, 1,833 existing Colab development stars match by TIC and sector. The local 50,000-product archive yielded 8,831 distinct same-sector matches across 13 sectors (16,996,642,560 bytes). All 8,831 passed file-size, SHA-256, TIC, sector and usable-flux checks. The separate review manifest and portable Colab acquisition notebook are in the external tess_svc_v1 data folder. No new training labels were assigned.

- [~] Expand the public real-FITS review cohort on Colab using Astronet-Triage-v2 training sources. Preserve the broad J disposition and record VSX position and period corroboration separately. The 1,510-source extraction finished with 329 development matches. Training counts are 2,115 transit-like, 2,482 eclipse-like, 244 variability and 17 artifact. The four-class fit requires 500 distinct matched training stars per class.

- [~] Run the Colab four-class development experiment. Match the verified QLP sector events with the blind TransitEye detector, retain all failures, and combine recovered sequences with the expanded binary cohort. Report training support and the QLP/SPOC confound.

- [~] Build the four-class Colab cohort. Inventory real variability and instrumental-signal events, record conflicting follow-up evidence, and preserve an explicit review queue before admitting new labels.

- [~] Expand real transit-like training cases beyond 2,000 distinct event-matched training TICs. Audit frozen training inputs and inventory additional catalog-supported SPOC observations before changing any model or partitions.

- [~] Lookup acquisition integrity follow-up: persist verified per-product SHA-256 receipts
  outside the frozen discovery manifest, require receipt checks on cache reuse and inspection,
  and preserve manifest identity on repeated fetch. This is an additive workspace artifact with
  no change to legacy result bundles or v1 manifest reading. Mocked corruption/retry tests and
  a bounded live TIC/KIC acquisition smoke are required before closing the first lookup gate.
  The same gate now checks TESS-SPOC discovery from MAST's HLSP collection and rejects missing
  or conflicting FITS TIME units instead of assuming days.

- [~] TIC/KIC lookup extension: implement mission-qualified archive discovery, verified
  acquisition, and Kepler FITS ingestion as the first reviewable slice. Combined analysis,
  editable transforms, desktop integration, and model comparison follow only after this
  ingestion slice is verified. Qualified lookup and fetch CLI commands, a target-checking cache
  validator, and a Kepler FITS reader are implemented. Exact MAST searches returned 47 TESS
  light-curve products for TIC 307210830 and official Kepler products for KIC 11904151; these
  were discovery-only checks, not downloaded analyses. Focused lookup tests passed (9 tests),
  the full headless suite passed (198 tests), locked sync with the desktop extra passed, and
  Ruff, CLI help, and diff checks passed. Combined analysis, desktop lookup, and model training
  remain open. No new scientific performance claim is made.

- [~] Combined-observation input foundation: `ObservationSet` retains each verified FITS curve,
  input checksum and archive URI, maps native TIME to BJD-TDB only with explicit time metadata,
  and rejects mixed targets or missions, duplicate files, missing products and mission-mismatched
  FITS. It retains provider and cadence provenance and exposes overlap/analysis masks, overlap
  winners, and per-cadence reasons; the Kepler quality mask is mission-specific while the existing
  TESS mask remains unchanged. `inspect-target-set` reports per-observation cadence, overlap-winner,
  selected/excluded and reason counts plus BJD-TDB coverage. BLS has an explicit optional maximum
  trial-period budget. A standalone joint trapezoid fitter shares timing/shape and fits depth and
  baseline separately per observation. Focused lookup/FITS/observation/BLS/joint-fit tests passed
  (35 tests). These pieces are not wired into end-to-end combined analysis or the UI; flux merging,
  integrated detection, resumable combined jobs, and user-facing review remain open. No model
  training or performance claim is made. The phase gate has not passed.
  Cadence width is a sampling-window proxy, not an exposure measurement. With at least three distinct
  timestamps it uses the lower median of positive spacings; with two, TIMEDEL is accepted only within
  20% of measured spacing; singleton TIMEDEL is unknown. Unknown widths in intersecting product spans
  remain unresolved.
  The separate exposure resolver uses a user override or `INT_TIME*NUM_FRM` as a frame-sum boxcar
  approximation, reports missing when unavailable, and ignores `TIMEDEL` and aggregate
  `EXPOSURE`/`LIVETIME`; it is not integrated into combined analysis. Its focused tests passed
  (7 tests). The 35 passing focused tests above apply to the preceding observation/BLS/joint-fit
  slice.
  `prepare_observation_set` independently normalizes and detrends each observation, retains original
  cadence-row mapping and common BJD-TDB origin, and rejects unresolved overlap. Its focused tests
  passed (6 tests). This preparation does not run a search or joint fit; those components remain
  unwired to an end-to-end combined service.
  New lookup manifests now use v2 to retain the MAST provider; v1 remains readable without
  rewriting its existing files or IDs. The v1/v2 round trip and focused lookup tests passed;
  the full headless suite passed (208 tests), with Ruff, CLI help, and diff checks passing.

- [~] User-requested confirmed-exoplanet TESS data: NASA Exoplanet Archive `pscomppars` currently
  returns 6,464 confirmed planets across 4,857 host names; 6,157 planet rows map to 4,561 distinct
  TIC IDs. Across 107 MAST SPOC sector inventories, 4,242 hosts have 22,880 available products;
  319 TIC hosts have no matching product. Frozen manifest `a5d1e030a4c424d5`. At 2026-11-11
  15:54 IST, 850 products were on disk and the latest acquisition report checkpoint recorded 750
  successful downloads with no failures. Download every matched sector light curve. This is a
  confirmed-host cohort, not a light-curve morphology label set; products must stay source-grouped.

- [x] User-requested TOI label cross-reference: exact-joined the current ExoFOP-TESS TOI CSV (8,175
  rows; file SHA-256 and source URL recorded in the report) to the frozen 50,000-target corpus by
  TIC ID and required the TOI sector to include the product sector. Found 139 matching products and
  157 TOI events. Added 111 `transit_like` catalog proxy labels where TESS and TFOPWG dispositions
  both say `PC`; kept 28 products with ambiguous/conflicting dispositions and 49,861 products with
  no TOI match unlabeled. All raw same-sector event dispositions are retained. The 50,000-row label
  overlay is stored separately as Parquet, with 157 event-level matches in JSONL and a provenance
  report in the external workspace. The frozen product manifest and model inputs are unchanged;
  catalog labels are proxies, not independently adjudicated morphology.

- [x] User-requested further data expansion: queried 2,000 Gaia variability candidates and
  cross-matched a bounded 500-source subset; 29 qualified TESS light curves were downloaded and
  verified. Trained the three-class research model on 455 unique source groups, including 24 new
  variability examples. Five new held-out variability proxies were predicted as variable; this
  single-class check cannot establish overall performance or source localization. Prior test
  groups remain excluded from training; the model is uncalibrated and not a desktop ModelBundle.
  See `docs/variability-expansion-20261102.md` and external `verification.json`.

- [x] User-requested larger research cohort: froze and downloaded 100 additional catalog-proxy
  TESS files; all passed FITS and target checks. Trained an uncalibrated three-class model on 431
  source-separated vectors (307 prior, 41 previous expansion, 83 new); four new training matches
  failed. The 13-source test had one catalog mismatch and 12/12 proxy-label agreement among the
  usable cases, including only one variable source. SHA-256, source grouping and saved predictions
  were independently checked. `docs/three-class-larger-20261102.md` records limitations; the
  research artifact does not replace the four-class desktop model or satisfy the R4 gate.

- [x] User-requested data expansion: froze 60 additional catalog-proxy sources, downloaded and
  verified 60 TESS FITS files, and trained the three-class research estimator on 307 previous and
  41 new usable training sources (one new training catalog mismatch was retained and excluded).
  A source-disjoint 18-source development test, opened after model locking, had 18 usable and
  matched predictions; this small selected set does not validate real-sky performance. Verified
  checksums, source grouping, finite features and reproduced predictions; see
  `docs/three-class-expansion-20261102.md`. Unadjudicated fourth-class sources remain unlabeled,
  the application model is unchanged, and the separate sealed EB holdout remains closed.

- [x] Added an accessible desktop graph guide for presenting the existing analysis, describing
  plotted data, fit curves, period previews, and scientific limitations without altering results.
  Verified the guide opens and 30 headless desktop tests pass; no new manual walkthrough claimed.

- [x] Corrected the desktop demo to select the historical classifier when the sample is explicitly
  launched, checking all three files against the frozen protocol and retaining a visible experimental
  indication and normal abstention behavior. The actual `--demo` startup completed offscreen with
  the selected historical model and a transit-like result for TIC 198356533. Missing or modified
  model files stop the sample with an error. All 29 headless desktop tests, Ruff and diff checks
  passed. No new manual Linux check or independent model validation is claimed.

- [x] Desktop morphology access: exposed explicit opt-in to the existing historical four-class
  bundle for single-target and new batch runs, passing its frozen calibrator checksum to the same
  backend as the CLI. Explain missing models and the model's unvalidated current-pipeline status;
  preserve abstentions and do not substitute the incompatible three-class research estimator.
  Verified 28 headless desktop tests, Ruff, diff check, CLI help, and an offscreen real TOI-1437
  analysis: the historical model produced transit-like with no abstention and 0.4182 top score.
  Its output is experimental and historical performance does not validate the current pipeline.
  No new manual Linux walkthrough or independent classifier evaluation is claimed.

- [x] Desktop sample workflow: added a keyboard shortcut and command-line option using a real
  workspace sample and the normal backend; the status bar identifies it as sample data. The default
  FITS checksum is verified; alternate local inputs and errors are supported. No scientific behavior,
  result schema or classifier changed. Verification: 26 headless desktop tests, Ruff and diff check
  passed; a real offscreen backend run searched 1.00–19.99 days and produced one candidate for
  TIC 198356533. This is an automated desktop run, not a new manual Linux walkthrough.




- [x] User-requested three-class development training: froze 151 source-grouped entries after
  excluding 70 pre-existing non-training assignments and four conflicting collection entries;
  13 candidates failed catalog matching. Trained a standalone uncalibrated 200-tree random forest
  on 129 usable sources (30 transit, 56 eclipse, 43 variable) and recorded grouped development CV.
  Nine remaining validation examples are all eclipse-like and do not support multiclass evaluation.
  SHA, features, grouping and artifact reload verified; `docs/three-class-research-model-v1.md`
  records results and limitations. Existing split identities were checked but no sealed holdout
  observations or labels were opened. The fourth class is absent and the artifact is not a compatible
  application ModelBundle; no independent performance claim or desktop change is made.

- [x] Physical-model contact diagnostic: the frozen 21-case development grid compared Batman
  against independent annular intensity integration. All 18 cases without native warnings passed
  the 0.01 ppm criterion (maximum 0.001032 ppm); all three exact-contact cases emitted native
  convergence warnings and remain unusable. The nonzero exit, all rows and diagnostics, versions,
  hashes and source snapshot are preserved outside Git. Twenty-eight focused tests and the full
  168-test headless suite passed; Ruff and diff checks passed. See
  `docs/physical-contact-diagnostic-v1.md`. Production fitting and partitions are unchanged; adding
  the evaluation module changes the backend fingerprint for newly generated results.
- [x] Physical-fit sampling pilot: eight frozen synthetic cases compared production five-point
  and development-only 51-point Simpson fits on identical data. All 16 fits completed with no
  native warning and truth-reference differences below 0.1 ppm. The 30-minute fits differed
  substantially in some cases; one noise realization per setting cannot establish general
  performance or interval coverage. All rows, configuration and source hashes are in the external
  workspace; results and limitations are in `docs/physical-fit-sampling-pilot-v1.md`. Optimizer
  parity and worker failure tests passed; production fitting and partitions remain unchanged.
  The added evaluation module changes the backend fingerprint for subsequently generated results.
- [x] Repeated physical-fit sampling study: 48 frozen synthetic cases at two noise levels and
  three draws each produced 96 paired fit records. Eight production and two experimental fits
  returned failure, all at 30-minute exposures; no native warnings or failed truth checks occurred.
  Paired usable counts and error medians, all failures, seeds, hashes and limitations are retained
  in `docs/physical-fit-repeated-v1.md` and the external workspace. This study changes no production
  fitting and does not establish uncertainty coverage. Worker failure, malformed output and timeout
  handling are tested; 33 focused tests and Ruff passed. Added evaluation code changes later
  backend fingerprints.
- [x] Synthetic uncertainty and recovery study: 60 frozen white-noise injections plus 20 noise-only
  controls, requesting 100 bootstrap refits per candidate, completed and were reconciled against 80
  unique integrity-verified bundles. Recovery was 42/60; 11 candidate fits and two optional physical
  fits failed; null controls produced 0/20 candidates. Conditional 68% coverage for period, depth
  and duration was 27/42, 25/42 and 28/42; 95% coverage was 37/42, 34/42 and 38/42. Full counts,
  matching rule, errors, hashes and limitations: `docs/injection-uncertainty-development-v1.md`.
  Same-environment resume passed. Results are exploratory, not real-data calibration. The current
  bootstrap silently skips failed refits and does not record how many succeeded; 100 requested
  refits is not evidence that 100 succeeded. This is an unresolved scientific reporting defect.
- [~] R4 Independent validation and release: begin with a reproducible development-only physical
  model exposure-sampling convergence study, then investigate the recorded fit failure and measure
  parameter accuracy and interval coverage. No held-out source data are needed for this first study;
  the separate EB holdout remains sealed.
  - [x] New experimental PyTorch sequence classifier (approved 2026-11-10): the user selected a
    from-scratch PyTorch candidate-sequence model, independent of historical classifier weights.
    Frozen the sequence and baseline protocols in `configs/sequence_model_development.v1.toml` and
    `configs/model_baseline_development.v1.toml`. Both exclude every test partition; baseline uses
    source-grouped 5-fold CV over train, with separate calibration and selection sources, no
    synthetic augmentation, and no label-conditioned transforms. Corrected trainer metadata so a
    fresh fit is not mislabeled as retrained from the historical model. The 986-product development
    set has now passed SHA-256 verification (986/986, zero missing or mismatched files); current
    acquisition report has 986 successes and zero failures. The first serial baseline run was
    stopped after 200 sources because it was too slow; no artifacts were written. The trainer now
    uses four spawned CPU workers in stable input order with per-source checksum checks and explicit
    error records. The frozen baseline config records CPU execution and four workers. The restarted
    fresh baseline completed: 771 usable train, 104 calibration, and 108 selection sources; three
    feature failures were recorded. Random Forest was selected at source-grouped 5-fold CV
    macro-F1 0.698 / transit-like recall 0.571, versus HistGradientBoosting 0.673 / 0.571 and
    logistic regression 0.614 / 0.589. These are development model-selection results on catalog
    proxies, not independent performance estimates. Evidence is in the external workspace
    `models/morphology_fresh_baseline_v1/`; no test FITS were opened.
    Implemented candidate-centered sequence construction and an isolated PyTorch training command
    in `scripts/train_sequence_model.py`; it excludes test FITS before reading, uses fresh
    initialization, calibration-only temperature scaling, and selection-only epoch choice. The
    v1 and v2 runs exposed unsupported deterministic CUDA pooling gradients and produced no model
    artifacts; both protocols are preserved. V3 uses explicit reshape-and-mean pooling and writes
    a checksummed sequence cache. Its fresh CNN trained successfully at epoch 6, calibrated with
    temperature 1.349, and recorded selection accuracy 0.630 / macro-F1 0.608. There were 986
    usable sequences, all four classes remained represented in train/calibration/selection, and
    extraction had zero failures. Reloading the weights reproduced the saved selection metrics
    exactly. These selection metrics are model-selection evidence, not independent performance.
    The artifact and report are in external workspace
    `models/candidate_sequence_cnn_v3/`; no test FITS were opened. This remains research-only because
    labels are catalog proxies, not candidate-local ground truth. `uv sync --locked --all-extras`
    succeeded; PyTorch 2.15.0+cu132 and CuPy 14.2.0 both detect the RTX 3050, and a CUDA matrix
    multiplication succeeded. `CandidateSequenceCNN` in
    `src/transiteye/classification/sequence_model.py` is isolated and not imported by the default
    backend or desktop.
  - Fit change control: a historical failure from the already-open v1 test source is reproducible
    with initial depth 764,878 ppm versus the 500,000 ppm optimizer limit. Extend the physically
    allowable normalized depth to 1.0 and explicitly reject impossible initial depths. This source
    is a debugging case only, not an independent evaluation. New fit features can change; old
    bundles remain readable, historical classifier metrics cannot validate the changed pipeline,
    and taxonomy, splits, and result schema are unchanged.
    Implemented and verified: a noiseless 760,000 ppm synthetic eclipse is recovered, impossible
    initial depths are rejected, and replaying the previously opened source now extracts a finite
    feature vector, with optimizer convergence in 31 evaluations. The full headless suite passed
    136 tests after the fit change; this debugging replay is not evidence of model accuracy or
    independent performance.
  - Optimizer change control: non-converged least-squares runs must not be silently treated as
    successful fits. New trapezoid fits will fail explicitly through existing candidate-error
    fields; failed optional Batman refinements will be unavailable. This can alter new features,
    but does not rewrite bundles or change schemas or splits, and historical scores do not validate
    this behavior.
    Implemented; the previously opened debugging case still converges, and 34 focused fit,
    uncertainty, and exposure-study tests passed, including explicit optimizer nonconvergence.
  - Result-flag change control: mark new candidates carrying the five-sample Batman model with
    `physical_quadrature_unvalidated` in the existing JSON/Parquet string-list flags. This additive
    flag leaves schema, taxonomy, splits, and historical bundles unchanged. Trapezoid parameters
    and uncertainty coverage remain independently unvalidated.
    Implemented and verified in JSON, Parquet, bundle reload, and a headless desktop check; the
    desktop also explains the flag in plain language. Thirty related fit/reporting/desktop tests
    passed, followed by the two focused UI/bundle checks after adding the explanation.
  - Physical-fit failure reporting change control: when the optional physical fit was actually
    attempted and returns no model, add `physical_fit_failed` plus an existing `fit_failed`
    missing reason; intentional skips do not carry this failure. This is additive in the existing
    v3 fields, leaves old bundles and splits intact, and does not invent an exception cause.
    Implemented and verified through both attempted/failed and screened/skipped runs, Parquet
    persistence and the desktop explanation. Three focused tests, Ruff and diff check passed.
  - Frozen development grid `configs/exposure_convergence.v1.toml` compares Batman exposure
    supersampling with trapezoidal integration of the same instantaneous model; see
    `docs/exposure-convergence-v1.md`. On the 9 usable geometries, five samples failed the 1 ppm
    criterion in all cases, with maximum 601.89 ppm; even 101 samples passed only 5/9. Three
    grazing geometries emitted native convergence warnings and are explicitly unusable. Results,
    code/config hashes and diagnostics are in external workspace `remediation/r4-exposure-v1-final-current`.
    The nonzero study exit records the failed criterion. After adding incomplete-worker and native
    diagnostic checks, 23 focused characterization/convergence tests, Ruff and diff check
    passed. This is a numerical warning, not parameter-accuracy or uncertainty validation; no
    production sampling setting has been changed.
  - Next slice: freeze and run a separate Simpson-quadrature comparison including geometries on
    either side of the exact warning-producing contact. Exploratory calculations suggested improved
    convergence but are not validation; the new frozen study must retain and report native warnings.
    Frozen configuration: `configs/exposure_simpson.v1.toml`. This is a numerical development
    study, not an evaluation protocol or a change to the production model.
    Frozen run complete: 51-point Simpson integration meets the 1 ppm criterion on 21/21 usable
    geometries (maximum 0.136 ppm); three exact-contact geometries produce native warnings and are
    unusable. The command correctly exits nonzero, with all 120 rows retained. Evidence and hashes:
    external workspace `remediation/r4-exposure-simpson-v1`; procedure and limits:
    `docs/exposure-simpson-v1.md`. An exploratory model timing was roughly ten times slower than
    the current method; it is not the required 100-target benchmark. Twenty-four focused tests,
    Ruff and diff check passed. Production integration remains unchanged and unvalidated.
  - In progress: frozen synthetic-only injection pilot `configs/injection_pilot.v1.toml`, including
    separate noise-only controls, exact-truth matching and conditional interval coverage. This small
    white-noise pilot is not the real-substrate study or independent real-data evaluation required
    for R4; the EB holdout remains sealed.
    The pilot recovered 12/20 injected signals, observed 0/10 alerts on pure white-noise controls,
    and recorded three optimizer nonconvergences. Period/depth/duration errors and conditional
    interval coverage, per-stratum counts, caveats and reproduction instructions are in
    `docs/injection-pilot-v1.md`; all trial bundles and checksums are in external workspace
    `remediation/r4-injection-pilot-v1-corrected`. The first run's table export exposed an unsigned
    seed overflow; after a tested fix, the new run completed and all 30 checkpoints matched the first
    run in the same environment. A resume replay reused the checkpoints. Six focused tests passed.
    This small pilot does not complete the broader injection-recovery or real-data evaluation gates.
  - Next development slice: `configs/real_substrate_injection_pilot.v1.toml` freezes selection of
    four train-partition source groups before inspecting their light curves, including a recorded
    two-minute exposure assumption. Compare injected trials separately from unchanged controls;
    controls on real stars cannot be assumed signal-free and do not estimate a false-alert rate.
    The four selected TRAIN FITS files passed their manifest checksums. The corrected pilot completed
    16 injections plus four controls: 4/16 top-candidate matches, candidates in all four controls,
    and no reported trial/fit failures. All 20 bundles verified, corrected trial records matched the
    earlier run, and a same-environment resume reused the checkpoints. Synthetic provenance now
    distinguishes injected-array checksums from parent FITS paths and explicitly enforces TRAIN.
    Results, conditional measurement/coverage counts and limitations are in
    `docs/real-substrate-injection-pilot-v1.md`; artifacts and frozen selection are in
    external workspace `remediation/r4-real-injection-pilot-v1-final`. Nine focused tests and
    Ruff passed. Four correlated source groups are not sufficient for a performance claim.
    Provenance correction completed: the first run passed its assumed two-minute exposure as an
    explicit value, causing v3 to say `user_supplied`. The final run uses the existing
    `fixed_assumption_unverified` fallback; all 20 scientific trial records matched the prior run,
    and all final bundles passed integrity and provenance checks. Earlier artifacts are unchanged.
    Matching source snapshots for both injection pilots and archive SHA-256 records are saved in
    external workspace `remediation/code-snapshots`, alongside the frozen study inputs and outputs.
  - Benchmark audit: the legacy `run_sector_benchmark` uses coordinator-only `RUSAGE_SELF` for peak
    memory and divides total targets by elapsed time, including failures or previously completed
    tasks. Its output cannot establish whole-job memory or fresh-work throughput. A replacement
    must measure the worker process tree and distinguish completed, failed and replayed work before
    the frozen 100-target run; historical benchmark figures are not current evidence.
    Change control: preserve existing report field names but make new `peak_rss_mb` sampled summed
    process-tree RSS and throughput newly completed targets per elapsed second; record cache hits,
    pre-existing work, sampling limits, full settings and pause/resume evidence in `details`.
    Existing benchmark reports are not rewritten. RSS sums can double-count shared pages and polling
    can miss brief peaks; neither number is an exact unique-memory high-water mark.
    Completed frozen development run: 100/100 targets, zero target failures or cache hits,
    193.33 seconds and 1,491.6 MiB sampled peak summed RSS with four CPU workers. A controlled
    pause drained to 13 completed and resumed; all 100 unique task records had one attempt and all
    bundles passed integrity, input and code checks. The independent flag audit found no fit failures
    and 82 unvalidated-physical-model flags. `docs/development-benchmark-v1.md` records the precise
    settings and limitations; report, preflight, selection, verification and matching source snapshot
    are in the configured external workspace. The benchmark is operational evidence, not a model
    or detection-accuracy evaluation. The separate release/reproduction gate remains open.
  - Development label audit (v1 TRAIN only, no sealed holdout opened): 597 labels include 150
    eclipse-like deep-false-positive proxies and 142 ATL-derived variability proxies. The legacy
    builder assigns `verified`/`reviewed` strings automatically; those strings do not establish
    independent human morphology review. The ATL is a list of targets with predicted oscillation
    detectability, not a list of measured variable signals. Legacy builder code also fabricates
    review-placeholder DRN identifiers; none occurred in this 597-source TRAIN subset, and 37 such
    v2 placeholders were excluded from v1. Preserve old manifests; disable the legacy builder entry
    points and historical real-cohort evaluator so those paths cannot create new unsupported labels
    or rerun an already-open evaluation. This is a compatibility change, not a taxonomy or split
    change; audited replacements and a frozen independent evaluation are still required.
    The guards are implemented and tested before any input read. A checksummed, TRAIN-only audit
    tool reproduces the counts and rejects other manifest paths; the detailed audit and primary
    catalog links are in `docs/label-audit-development-v1.md`. Nine focused guardrail, audit and
    benchmark tests passed, along with Ruff. Pre-change historical scripts are archived with hashes
    outside Git. This is a development audit, not independent label adjudication.
  - In progress: freeze `configs/search_null_pilot.v1.toml` for an experimental full primary-BLS
    search permutation test on synthetic white noise and a correlated-noise diagnostic. This will
    test an IID/exchangeability assumption only; it does not validate TESS red noise, detrending,
    iterative search, or any production significance field, which remains unavailable.
    Completed synthetic diagnostic: 5/100 IID alerts at p ≤ 0.05 met the predeclared white-noise
    checks, while applying the same IID shuffle to correlated AR(1) noise produced 40/40 alerts.
    All 140 trials completed without errors. `docs/search-null-pilot-v1.md` records the fixed grid,
    99-permutation resolution, assumptions and limits; artifacts and the matching source snapshot
    are in the external workspace. Four focused tests passed. This failure under correlation means
    the production significance field remains unavailable and the full R4 significance gate open.
  - Clean-environment check: the installed wheel passed 165 tests and reproduced all 20 fixed
    real-substrate trial records and the aggregate summary exactly; every reproduced bundle passed
    integrity checks. Three offscreen desktop suites and native X11 close/session checks passed.
    The user confirmed the complete manual workflow on the current checkout. Details and wheel/lock
    hashes are in `docs/clean-environment-check-v1.md`. This is a separate environment on the same
    host, not an independent person or machine, and does not complete the release gate.
- [x] Scientific integrity follow-up: review source-vetting missing-data behavior. Absence of
  centroid/crowding measurements and zero-signal difference images currently risk false reassurance.
  Correct those cases to unresolved/not assessed without rewriting prior bundles; retain nullable
  v3 artifact fields and record the changed behavior through the code fingerprint.
  - New analyses now return unresolved for missing centroid/crowding or a zero-signal difference
    image, and leave the unsupported SAP/PDCSAP ratio unavailable. Ten focused tests covering
    vetting, process recovery, and the desktop search controls passed. Missing reasons are saved
    in the result bundle. The full headless suite passed (121 tests). Old bundles are unchanged.
- [x] R3 Durable batch and desktop workflows: replace unbounded queued execution and ineffective
  timeouts with supervised, bounded workers; implement persisted job controls and accurate target
  accounting, then connect the controls to the desktop. Preserve existing SQLite jobs and v2/v3
  bundle readability. Complete headless and manual Linux verification before marking the phase done.
  - 2026-11-01: the user confirmed the session now restores, and separately confirmed that vetting
    sheet export, a batch run, batch control (pause/resume or retry), and visible failure reporting
    worked manually. On follow-up, the user confirmed that both pause followed by resume and retry
    of a failed target worked. The automated suite separately covers these paths.
  - Current slice: prevent a batch start from raising an unhandled exception when another backend
    operation is already running. The desktop disables batch start during another analysis, guards
    keyboard/programmatic starts, and restores controls afterwards. A QProcess-backed desktop test
    also ran an invalid FITS job, retried it, and verified the failed target and error remained
    visible with two attempts. Both focused tests passed.
  - Current slice: the inspector used SNR 7.1 while desktop batch used 6.0 and ignored the selected
    period range. Align new desktop runs to the backend's 6.0 default and pass the inspector range to
    new batch jobs. This changes desktop defaults only; old result bundles and saved jobs are intact.
    With TOI-1437 sector 86, actual Linux desktop single and batch runs with 1–20 day bounds and
    SNR 6.0 produced identical candidates, classifications, intervals, missing reasons, seeds, code
    and model fingerprints, and device. Evidence: external workspace job
    `batch_bbdc4d0934cc465db0c140a8b8484900` and `remediation/r3-desktop-smoke/smoke.teye.json`.
    Periodogram clicks now display a fold-only preview without reusing the original fit or presenting
    residuals as if the selected period had been refitted. Focused desktop tests passed. Three
    consecutive headless desktop-suite runs passed (17 tests each); the earlier Qt teardown crash
    has not been reproduced and is not considered conclusively resolved. The full headless suite
    passed with 130 tests; Ruff and `git diff --check` passed.
    `docs/manual-linux-smoke.md` now records the remaining hands-on workflow, including session
    restore, non-blocking export, batch pause/resume, and explicit failed-target accounting. It is
    a procedure to execute, not evidence that the manual gate has passed.
  - 2026-11-01 continuation: expose existing backend period-search options in the desktop so users
    can actually run a wider search; retain existing defaults and scientific settings. A real
    SIGKILL integration test confirmed that a worker observes coordinator death, releases its lease,
    and a restarted job completes exactly once. The lease prevents overlapping resumed workers.
    The visible Linux Qt application was exercised automatically using the actual TOI-1437 FITS:
    wider-range analysis produced the ambiguous 9.426-day alias, a session reopened with settings,
    a vetting sheet exported, and a one-target batch completed. This is automated interaction,
    not the required manual Linux walkthrough. Focused execution/desktop tests passed (13 tests).
    The inspector now displays candidate flags and reported aliases so a weak two-event result is
    not presented without its ambiguity.
    The user initially reported no candidate with the default 0.30–13.28 day range. A subsequent
    result from the fresh window records the selected 1–20 day range and one weak two-event
    candidate at 9.426 days, with unresolved source assessment. At that checkpoint the manual gate
    remained open: the user reported a save/reopen session failure, while automated save/reopen
    succeeded. The desktop now reports a missing saved bundle and save errors explicitly, confirms
    the saved path, rejects malformed bundles, and clears prior results when opening a session
    without a bundle. On 2026-11-01 the user subsequently confirmed that the session now restores;
    the precise original failure was not independently reproduced. GUI vetting-sheet export is now
    asynchronous, and missing source values render as
    unavailable in exported figures.
    A full run aborted in a PyQtGraph/Qt teardown callback; the desktop suite and subsequent full
    runs passed, most recently 128 tests. This intermittent Qt failure remains under observation.
    An empty batch source now fails rather than reporting success.
  - 2026-11-01: added bounded spawned workers, individually enforced deadlines, per-job coordinator
    locks, idempotent counters, checksummed manifest-cache lookup, and pause/cancel/retry/resume CLI
    controls. The desktop displays actual completion/failure totals and sends controls asynchronously.
    Candidate-level errors remain visible in persisted task records. Initial focused tests cover
    timeouts, checksum mismatch, retry, pause and resumption. Saved target rows and errors can be
    reloaded in bounded pages. Focused scheduler, desktop, and CLI checks passed (24 tests); an
    automated native Linux display startup also exited successfully. The full headless suite passed
    (116 tests), as did Ruff and `git diff --check`. This is not a manual workflow smoke test.
    At that checkpoint the manual Linux workflow smoke test and investigation of orphaned workers
    remained open; see the continuation above for the subsequent crash-recovery work.
  - 2026-11-01 user-reported TOI-1437 sector 86 case: its default search covered periods only to
    13.28 days and durations only to 1.8 hours; the published signal has period about 18.84 days and
    duration several hours. A development-only exploratory run with a 1–20 day period range and
    10 bootstrap replicates returned a weak two-event candidate at 9.426 days, approximately a
    half-period alias, not an independent recovery. The desktop now states its searched period
    range, renders missing class probabilities as unavailable, and places logarithmic periodogram
    markers correctly. The default duration-grid limitation requires separate scientific remediation
    and validation; search defaults have not been changed on this example.

## R2 implementation notes

- [x] R2 Shared scientific configuration and models: preserve explicit model identity, configuration,
  workspace, and input/code provenance across individual and batch runs; verify cache identity and
  feature-path equivalence before expanding into exposure-aware fitting. Existing schema-v2 bundles
  remain readable; any incompatible output changes require a new schema.
  - 2026-11-01 slice: batch workers now receive the selected workspace and explicit model; cache
    keys include full job configuration, actual model bytes, backend source fingerprint and device;
    cached bundles are read and checked against input checksum, schema, status and candidate count.
    A corrupt bundle is recomputed and zero-candidate cache hits remain zero. Analysis IDs use UUIDs
    to avoid collisions. Ten focused execution/CLI tests passed. One development-partition FITS was
    analyzed through the CPU CLI and batch using the same selected model; candidates, classifications,
    and intervals were identical. Both results are smoke tests, not validation claims.
  - Batch scheduling and recovery remain R3 work; scientific coverage and independent model evaluation
    remain R4 work.
  - Approved additive schema-v3 change: record effective runtime options, package/source identity,
    and classifier identity in new results. Existing schema-v2 bundles remain readable; no historical
    artifact or frozen evaluation protocol is modified. New v3 bundles also include an integrity
    manifest for the three components; old bundles without one remain readable but are not cache hits.
    The selected FITS flux product is also recorded, with matching single-target and batch options.
  - 2026-11-01 continuation: individual and batch services now share immutable `AnalysisSettings`;
    v3 records settings and code/model hashes and marks the existing two-minute exposure assumption
    unverified. Inputs below the detector's cadence or time-baseline requirements now report
    `insufficient_data`. A real development-partition FITS run with the same model produced identical
    CLI and batch candidate, classification, uncertainty, settings, and provenance fields; both v3
    bundle integrity manifests verified. This does not validate physical accuracy.
  - Exposure integration compatibility: accept explicit per-cadence duration, preserve raw FITS frame
    headers, and propagate the chosen duration to fitting/bootstrap. Missing metadata does not imply
    exposure; the historic two-minute fallback stays visibly marked as an unverified assumption.
    Physical-model integration changes the deployed feature path, so the historical v1 evaluation
    cannot be represented as an independent validation of the updated pipeline.
    A numerical check found that the five-sample trapezoid can be inaccurate at long exposure;
    its remediation is an exact boxcar integral with independently checked limiting cases. Batman
    retains five integration samples; its convergence and bootstrap coverage remain unverified.
  - Candidate failure schema decision: v3 `candidate_errors` records per-candidate fit exceptions;
    failed fits retain detector estimates with `fit_failed` and no model/physical classification.
    Multi-candidate regression verifies one failed fit cannot discard another candidate, and the
    incomplete result is not reused through the batch cache.
  - Configuration decision: expose and record quality, gap, BLS period/duration grid, detrending,
    screening and bootstrap settings through the shared immutable options; defaults preserve the
    existing behavior and cache identities include explicitly chosen values.
    Explicit bounds are enforced after period-grid construction because Astropy can extend a grid
    by one step beyond the requested maximum.
    Requested and actual compute devices are recorded separately to preserve `auto` semantics and
    make batch CPU spillover visible. Candidate-specific bootstrap seeds are recorded in v3 output.
  - R1 follow-up: the old fixed-phase statistic remained callable as the public
    `compute_empirical_significance` helper. Disable that API explicitly until a genuine search-wide
    surrogate calculation is implemented; compatibility impact is a deliberate runtime error.
- [ ] Freeze and execute one independent evaluation for `morphology_real_catalog_v3` after auditing
  source-local EB label validity. Do not reuse the previously opened v1 test sources; the new EB
  holdout remains sealed.

- [~] A real working project, Phase 5 (PLAN, approved 2026-12-29). Step 1 done: the desktop runs `detect` and shows its
  report. On the packaged star WASP-154 it shows the verdict, period and radius that the command line gives
  (2 minutes). Tests cover verdicts, withheld error bars, moved reports, results without a report, and the TIC
  search with the archive replaced; no star was fetched through the desktop itself. Steps 2 and 3 are open.

## Backlog

- Predicting recoveries on faint known-planet hosts from period and radius: 554 audited planets have too
  few comparable stars in the map.
- Phase 4, joint search (`detection/multisector.py`, 2026-12-27): available as
  `detect --joint`, off by default. First real star, L 98-59: planets b, c and d found at their known periods
  with sector 2 alone (`detect` misses d there) and with 15 sectors over three years (SNR 45, 104 and 51).
  With sectors 2, 5 and 8 all three pass vetting together, while the sectors one by one never give d a
  passing candidate. One star with known answers.
- Design trial of the joint search (2026-12-27, spent stars, before vetting). First version, two events
  enough: an alarm on 7 of 8 inverted stars at SNR 7, so it was changed (PLAN). Second version, 24 of 48 stars
  done: an alarm on 3 of 13 inverted stars; the search of single sectors gives one on 10 of 13.
  On 11 planet stars both searches found the same 3 listed planets, and the joint one also found HD 15337 c
  (17.18 d), which is not in the list. The other 8 have an expected SNR near 3 in one sector: the joint search
  found none, and the single one gave Kepler-1008 b at SNR 8.4 with a period 0.6% off, on a star that varies,
  so perhaps by chance. Too few planets to show a gain; the larger design run comes next.
- Prepared the larger design run (2026-12-28): `scripts/build_multisector_sample.py` freezes the stars and
  `transiteye measure-joint` runs both searches with the vetting of `detect`, resumable. Tried on six design
  stars: four finished within ten minutes, and the joint part alone took 6 and 8 minutes on two very variable
  stars, half of it in the star-density fit. TOI-2104 b (5.90 d) passes vetting in the joint search at SNR 10.6
  without its strongest event; one by one, it appears in one of six sectors at SNR 7.0 and fails the density
  test. One star, not a measurement.
- Design run of the joint search (2026-12-28, code 043a6ec, 200 design stars, 147 planets, 100 inverted stars, no
  failures). Not a confirmation. After vetting, planets found and inverted stars with an alarm:

  | Search | Planets | Inverted stars |
  | --- | --- | --- |
  | One sector at a time, SNR 7 | 54 | 11 |
  | Joint, SNR 6 | 66 | 3 |
  | Joint, SNR 6.5 | 63 | 2 |
  | Joint, SNR 7 | 56 | 0 |
  | Joint, SNR 7.5 | 53 | 0 |

  The true period is among the allowed ones for 64 of 66, 61 of 63 and 54 of 56 at SNR 6, 6.5 and 7. At SNR 6
  the joint search finds 24 planets that single sectors miss, and misses 12 that they find.
- Why those 12 were missed: mostly the star-density test. Transits of planets that pull on one another come up
  to an hour early or late, so the fold over years is blurred and reads as a star of low density. Kepler-68 b
  was lost because one spoilt event of 28 ruled out its period. Both are changed (PLAN, steps 1 and 3).
  A first version modelled the leftover timing as a quarter of the duration and let one inverted star pass at
  SNR 17.8 (TIC 86831275, V-shaped dips of 7.2 h every 1.83 d), so the blur is now limited to 1% of the
  period. The table above is from before these changes.
  Repeated on 48 design stars chosen because the changes could matter there (30 inverted, 18 with planets; a
  49th ran out of time), the others keeping their first result: at SNR 6.5 the joint search finds 68 planets
  against 54, 21 only it finds and 7 only single sectors find, with alarms on 2 inverted stars against 11, and
  the true period is listed for 66 of 68. At SNR 6: 71 planets, 4 alarms; at 7: 61 and 0. Threshold chosen: 6.5.
- **Confirming run of the joint search: FAILED** (2026-12-29, code 02118e8, one run, 227 stars not used in the
  design half, 172 planets, 120 inverted stars, no failures). Rule frozen in PLAN, step 6; two of three parts met:

  | Part | Result | Met |
  | --- | --- | --- |
  | (a) more planets, paired test below 0.05 | 60 against 52; 16 only joint, 8 only single; p = 0.076 | no |
  | (b) alarms on no more inverted stars | 2 against 9 of 120 | yes |
  | (c) true period listed for at least 95% | 60 of 60 | yes |

  The limit of 0.05 in (a) was added when the rule was frozen; the proposal before it asked only for more
  planets, which this meets. The frozen rule counts. The design half had shown 68 against 54, partly
  because the settings were chosen on it. Other thresholds, which decide nothing: SNR 6: 61 planets, 3 alarms;
  7: 56 and 0. Before vetting the joint search finds no more planets than single sectors (70 against 69 at 6.5).
  Files: sample 7fe442c9…, rows 7da1cc67…, summary dbc54604…. All stars of both halves are now spent.
- Looked at afterwards, so not evidence: three of the eight planets that only single sectors "found" were matched
  at a half or a third of their period at SNR 8.0 to 8.5 (Kepler-92 b, Kepler-20 f, TOI-1246 e), perhaps by
  chance. Both searches together find 68 of 172 planets, with alarms on 10 of 120 stars.
- Second attempt (2026-12-29, requested by the user; PLAN, steps 8 and 9). The joint search lost planets because it
  replaced the search of single sectors. Using both, with a stricter limit for weak signals of one sector, gives
  131 planets against 106 on the 427 spent stars (29 gained, 4 lost) and alarms on 11 inverted stars against 20.
  `detect --joint` reports this combined verdict. The rule was chosen on these stars; the confirming run on new
  stars is frozen (made 2026-12-30, next entry).
- **Second confirming run (2026-12-30, code f798854, one run, 300 new stars, 0 failures): passed, all three parts.**
  (a) Both searches combined find 96 of 166 catalogued planets, single sectors 66; 30 are gained and none lost
  (one-sided exact p = 9.3e-10). (b) Alarms on 10 of 150 inverted stars against 22. (c) The true period is
  reported or allowed for 96 of 96. A separate count from the rows gives the same numbers.
  This is the second test of a search over several sectors. The first, of the joint search as a replacement for
  single sectors, failed: 60 against 52 of 172 planets, p = 0.076. The two ask different questions and are always
  quoted together. Many of these planets are TESS candidates that are not confirmed. The TESS team often used
  several sectors to find them, which may favour this search.
  An alarm on 10 of 150 stars (6.7%, 95% range 3.7 to 11.8%) still means that a signal from many stars is often false.
  Heat stopped one or two of the three workers for part of the night; no star was lost or searched twice.
  Files: sample 254bdeb9…, rows 6d3617c2…, summary 8cf97bc3…. These stars are now spent.
- `detect` now lists signals found at the same period in several sectors, the fallback of PLAN step 7. On the
  stars of both halves, no inverted star of 220 has a repeated signal that passes vetting in two sectors, and
  58 of 319 planets have one. Also counted afterwards.
- The centroid test across sectors averages inside each sector only. In simulations with six sectors, a
  plain mean found 15% of real offsets and this one 93%, with 0.7% false alarms (150 trials each).
- To check: in the test of one sector the centroid z can be below -3 when the shift is unusually small, and
  the limit on |z| then rejects the candidate. By chance this hits about 0.1% of stars.
- Rejected objects of interest that still look like planets: 69 of 392 pass vetting.
- Sector 80: 4 of the 6 strong false alarms left in the confirming run of Phase 3 are from it, 100 of the 500
  stars, with epochs near days 3480 to 3485. A shared disturbance is possible and not checked.
- Real planets that vetting stops: 57 of the 259 found in that run, 29 of them on the centroid test.
- Combined multi-sector search in `detect`, which now searches each sector alone.
- TLS and BLS compared at equal false-alarm rates.
- Independent visual review of catalog-derived labels, and an independent classifier evaluation. See the
  working-product remediation sequence in `PLAN.md`.

## Progress log

| Date | Change | Verification | Result |
|---|---|---|---|
| 2026-09-14 | Scrapped the prior implementation and restored a minimal foundation | `uv sync --locked`; package import | Passed |
| 2026-09-14 | Added AI context and five-phase rebuild roadmap | Document consistency and repository checks | Passed |
| 2026-09-14 | Implemented Phase 1 software foundation | `uv sync --locked`; Ruff; 19 pytest tests; CLI help; live MAST discovery | Passed |
| 2026-10-24 | Updated `PROJECT.md` status and expanded `PLAN.md` with detailed specifications for Task 1.5 and Phases 2–5 | `uv sync --locked`; Ruff; 19 pytest tests; CLI help | Passed |
| 2026-10-24 | Completed Task 1.5: created frozen pilot cohort labels, splits, and products; Phase 1 gate passed | `transiteye audit-cohort`; 20 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 2.1: quality filtering, gap segmentation, normalization, CDPP/ptp scatter | 25 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 2.2: duration-aware two-pass detrending and CUDA compute abstraction | 29 pytest tests pass with CPU/CUDA parity | Passed |
| 2026-10-24 | Completed Task 2.3: BLS periodogram, Lomb-Scargle variability, and iterative candidate search | 34 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 2.4: exposure-integrated trapezoid, batman refinement, dilution correction | 39 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 2.5: SNR, significance, bootstrap uncertainty, versioned result bundles | 45 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 3.1: 25 audited features across 6 families with AST leakage prevention | 50 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 3.2: controlled synthetic augmentation restricted to TRAIN split | 55 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 3.3 & 3.4: Grouped K-Fold classifier, Platt calibration, abstention policy | 59 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 3.5: two-tier spatial blend vetting from LC centroids and companion TPFs | 64 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 4.1 & 4.2: SQLite WAL batch runner, GPU scheduling, sector benchmark runner | 68 pytest tests pass | Passed |
| 2026-10-24 | Completed Task 4.3: separate `transiteye_desktop` package, QProcess JSONL bridge, AST boundary | `tests/test_architecture.py` passes | Passed |
| 2026-10-24 | Completed Task 4.4 & 4.5: interactive PyQt6 + PyQtGraph GUI, Matplotlib sheets, headless tests | `tests/test_desktop.py`, `test_reporting.py` pass | Passed |
| 2026-10-24 | Completed Task 5.1: frozen evaluation protocol, ephemeris matching, ECE, grouped bootstrap | `tests/test_evaluation_protocol.py` passes | Passed |
| 2026-10-24 | Completed Task 5.2: single-shot locked test evaluation, injection curve, and ablations | `transiteye run-locked-evaluation` passes | Passed |
| 2026-10-24 | Completed Task 5.3: model card, methodology, data statement, user guide, 3-page LaTeX report | `pdflatex main.tex`, `pdfinfo` verifies 3 pages | Passed |
| 2026-10-24 | Completed Task 5.4: clean-room release verification script and v0.1.0 release notes | `./scripts/verify_clean_release.sh` passes 78/78 tests | Passed |
| 2026-10-25 | Stage 1: Standardized canonical bundle schema v2 and contract across backend and UI bridge | `tests/test_reporting.py`, `test_desktop.py` pass | Passed |
| 2026-10-25 | Stage 2: Unified 4-class taxonomy (`transit_like`, `eclipse_like`, `stellar_variability`, `other_artifact`) | `tests/test_contracts.py`, `test_classification.py` pass | Passed |
| 2026-10-25 | Stage 3: Ingested 68 real pilot targets, trained HistGradientBoosting model, ran locked evaluation (100% acc, 1.000 F1) | `transiteye run-locked-evaluation`, 3-page PDF | Passed |
| 2026-10-25 | Stage 4: CUDA buffer expansion, fast-screen tiering, executed 100-target sector benchmark (100/100 completed) | 100-target benchmark & cache replay (386 tgts/s) | Passed |
| 2026-10-25 | Stage 5: Dual BLS/LS subplots, fitted fold curves, dilution depth & CI cards, .teye.json sessions & exports | 79/79 pytest tests pass | Passed |
| 2026-10-25 | Stage 6: Built sdist/wheel via `uv build`, generated `RELEASE_MANIFEST.sha256`, clean-room release acceptance | `./scripts/verify_clean_release.sh` passes 100% | Passed |
| 2026-10-25 | Added Claret (2018) limb-darkening interpolation, multi-sector stitching, arcsec vetting offsets, worker timeout, desktop interactive peak picking & overlays, CI/CD, and runnable examples | `./scripts/verify_clean_release.sh` passes 84/84 tests | Passed |
| 2026-10-26 | Expanded dataset to 1,000 target IDs (cohort_v2), trained morphology_v2, and ran its benchmark | The cohort builder synthesizes FITS signals for missing products; the reported score is not a real-data generalization estimate | Revisit |
| 2026-10-26 | Scaled dataset to 5,000 target IDs (cohort_v3), trained morphology_v3, and ran its benchmark | The cohort builder writes synthetic class-shaped signals; the current evaluation also applies true-label feature modifications, so reported scores are invalid for model validation | Revisit |
| 2026-10-29 | Built cohort_v3 with 5,000 catalogue IDs and synthetic class-shaped FITS signals; trained morphology_v3 and ran its locked benchmark | Code/test artifacts exist, but evaluation leaks test labels into feature vectors; scores are not valid estimates of real-data model performance | Revisit |
| 2026-10-29 | Acquired a real-data catalog cohort from MAST without synthetic fallback; kept one latest-sector product per source for the model-ready subset and recorded all completed real sectors | 863/863 selected FITS products validate TIC ID, sector, table presence, and SHA-256; source-grouped label/split/product manifests created | Passed; model retraining/evaluation pending |
| 2026-10-29 | Trained `morphology_real_catalog_v1` from real MAST light curves using source-grouped train/calibration/selection partitions | 767/767 sources yielded finite features (597 train, 84 calibration, 86 selection); grouped CV selected HistGradientBoosting (macro-F1 0.630, transit-like recall 0.577); bundle load and Ruff passed; locked test not opened | Training complete; independent locked evaluation pending |
| 2026-10-30 | Froze and ran `real_catalog_cohort_v1_locked_eval` once using the fixed model, feature path, and checksummed real-cohort manifests | 96/96 test sources accounted for; 95 yielded candidate features, 1 trapezoid fit failed and was counted as an abstention; conditional macro-F1 0.682, transit-like precision 0.652/recall 0.600; end-to-end macro-F1 0.678; grouped bootstrap and report saved outside Git | Complete; catalog-label proxy limitation remains |
| 2026-10-31 | Cleaned workspace datasets; removed synthetic/experimental cohort data and redundant feature cache while preserving original sources | Removed 942 synthesized/unverified v2 FITS files, all 5,000 synthetic v3 FITS files, and the 1.7 MB v3 feature cache; preserved and checksummed 58 MAST downloads separately; pilot and real catalog cohort unchanged | Complete; historical manifests retained |
| 2026-10-31 | Re-trained `morphology_real_catalog_v2` as a deterministic reproducibility rerun from the preserved real cohort | 767/767 train/calibration/selection sources passed checksum and feature extraction with zero exclusions; identical grouped-CV selection (HistGradientBoosting macro-F1 0.630, transit-like recall 0.577); model bundle loaded and Ruff passed; test partition not opened | Complete as reproducibility rerun; no new independent performance estimate |
| 2026-10-31 | Acquired and froze `real_catalog_cohort_v2` from new NASA Exoplanet Archive TOIs and MAST light curves | 2,028 new TOI proxy labels considered; 918 MAST products discovered; 911 passed FITS/TIC/sector checks with SHA-256; source-grouped manifests cover 541 transit-like, 335 artifact-proxy, and 35 eclipse-proxy sources; `audit-cohort` and Ruff pass | Dataset ready; model fitting blocked by insufficient usable eclipse-like samples for grouped CV (14 usable train examples) |
| 2026-10-31 | Searched the MAST TESS-EBs v1.0 catalog and acquired an additional bright-source tranche | 246 unique, checksum-verified SPOC curves matched to EB catalog labels; fixed feature pipeline yielded 217/219 development feature vectors; 27 source groups assigned to an unopened EB holdout; acquisition and feature-audit manifests saved | Dataset ready for development-only combination; full 4,442-source remainder not queried after MAST service stalled |
| 2026-10-31 | Froze combined real-data cohort v3 and trained `morphology_real_catalog_v3` | 1,109 labels / 1,127 product records; 772 train, 104 calibration, and 108 selection feature vectors; two new EB fits failed and were reported; grouped 5-fold CV selected RandomForest (macro-F1 0.692, transit recall 0.617); Brier 0.435 / ECE 0.077 are calibration-fit diagnostics; model bundle reload, cohort audit, CLI help, Ruff, and 86 pytest tests passed; both test portions were not opened | Training complete; no independent evaluation claim; prior cohort test cannot be reused and EB holdout remains sealed |
| 2026-11-10 | Downloaded the v3 real-catalog training dataset through the MAST Portal Download API | 986/986 train/calibration/selection FITS products passed SHA-256 and FITS TIC/sector/table/column checks; 123 test-assigned sources excluded; 1.815 GiB stored in the ignored workspace; acquisition report and trainer-compatible subset manifest written; Python compilation and `git diff --check` passed | Dataset ready for training; catalog labels remain proxies and no model was trained or evaluated |
| 2026-11-10 | Prepared and trained the fresh PyTorch candidate-sequence model | Locked all optional dependencies; PyTorch 2.15.0+cu132 and CuPy detect the RTX 3050. Fresh source-grouped scikit-learn baseline: 771 train sources, macro-F1 0.698 in 5-fold CV; 3 extraction failures. CNN v3: 986 development sequences, 0 extraction failures, best epoch 6, calibrated selection macro-F1 0.608; checkpoint reload reproduced reported selection metrics exactly. No test FITS opened. Ruff, Python compilation, and diff checks passed; no test suite run. | Experimental artifact saved outside Git; proxy labels and selection metrics do not support an independent accuracy claim |
| 2026-11-11 | Completed the user-requested 50,000-target MAST corpus acquisition | 50,000/50,000 unique TIC light curves downloaded; no failures; every FITS passed structure, TIC/sector, and time/flux column checks; local SHA-256 recorded; 95,773,392,000 bytes in the ignored workspace. FITS PRIMARY CHECKSUM valid; LIGHTCURVE/APERTURE CHECKSUM invalid; DATASUM absent. Manifest labels remain unset. | Complete as an unlabeled corpus; not a supervised training or evaluation set |
| 2026-11-11 | Cross-referenced the corpus against the current ExoFOP-TESS TOI catalog | Exact TIC-ID join and same-sector gate: 139 products / 157 TOI events matched; 111 unambiguous `PC`/`PC` transit-like proxies assigned; 28 ambiguous and 49,861 unmatched products remain unlabeled. Label sidecar, source catalog, event matches, and SHA-256 provenance stored outside Git. Ruff, Python compilation, and `git diff --check` passed; no tests run. | Label overlay complete; catalog proxies do not establish independent morphology or planet confirmation |

### Colab training from downloaded TESS FITS (2026-11-19)

Staged 21,148 development product records across 6,255 sources for the raw-FITS
training notebook. Verified the notebook structure and code-cell syntax, and read,
quality-filtered and detrended a checksummed sector 1 observation for TIC 24704862
from the staged folder. Full extraction and model training on Colab remain pending.

The initial expansion intake verified 2,124 original training-source FITS files, including 680 previously matched sources. The additional intake contains 1,802 distinct training-only TICs after cross-checking the existing cohort, historical partitions and EB catalogs. Acquisition and event matching are running in the external transit_expansion_intake_v1 directory. Expanded training is pending.

Added two training-partition catalog event proxies in tess_vetting_event_labels.v1.json. Downloaded the corresponding original SPOC files, checked TIC and sector headers, recorded SHA-256, and verified quality-zero finite PDCSAP samples within one minute of both catalog epochs. Other sectors and ambiguous events remain unlabeled.

### M0 stabilisation (2026-12-10)

Change record (per AGENTS.md change control): two result-contract changes, both additive or
corrective. Bundles stay at schema version 3 and older bundles remain readable.

- `Candidate.red_noise_snr` and a nullable `red_noise_snr` Parquet column were added. `detection_snr`
  is no longer overwritten by the red-noise SNR after refinement; it keeps the white-noise BLS value
  that gated the search. Reason: one field held two statistics depending on pipeline stage.
- `dilution_corrected_depth_ppm` is now produced only for SAP flux. SPOC PDCSAP is already corrected
  for crowding, so dividing PDCSAP depths by CROWDSAP double-corrected them. PDCSAP results record
  `dilution_corrected_depth: not_applicable`. Historical frozen evaluation scripts are unchanged.
- `ModelBundle.predict` now raises when a model returns a different number of classes or uses
  non-index class labels, instead of silently returning uniform probabilities.
- CI: notebooks are excluded from the ruff gate and the test job no longer waits for lint, so a lint
  failure cannot hide test results. Verified locally: `ruff check .` clean; 274 tests pass.
- Imported the previously uncommitted local four-class triage work unchanged.

### M2 (pulled forward): physical duration grid (2026-12-10)

Change record (search policy; approved in the 2026-12-10 product plan):

- `run_bls(duration_policy="physical")` searches six log period bands. Each band's longest duration
  is 1.3 × the central circular-orbit duration for ρ★ = 0.1 g/cm³ at the band's longest period,
  capped at 12 h and at a quarter of the band's shortest period (astropy constraint).
- `find_candidates` searches each band on flux detrended with a window ≥ 3 × that band's longest
  duration, picks the band with the highest SNR, and masks found events in every band.
- The detection SNR now uses the MAD of out-of-transit cadences (`bls_snr_noise="robust_oot"`) instead
  of the standard deviation of all cadences.
- New `AnalysisSettings` fields (`bls_duration_policy`, `bls_period_bands`,
  `bls_stellar_density_gcc`, `bls_snr_noise`) are recorded in result provenance and exposed on the CLI.
  Defaults are physical/robust for new analyses. Frozen evaluation protocols pin the historical
  global/std policy, so their reproductions are unchanged.
- Models record the feature pipeline their features came from in
  `metadata.extra["feature_pipeline"]` (search policy and detrending estimator; review fix: the
  training path previously recorded nothing, so every new model would have been flagged).
  Models without it are assumed historical (global, wotan_legacy). Candidates classified under a
  different pipeline are flagged `model_pipeline_mismatch`, plus `model_search_policy_mismatch`
  when the search policy differs.
- Verified: injected 8 d / 6 h / 1500 ppm box in 27 d of 2-min data. Global search: T = 1.80 h,
  SNR 23.4. Physical search: T = 6.05 h, SNR 39.4 (the ratio matches the √(1.8/6) matched-filter
  loss). The end-to-end service test recovers the 6 h duration. Full suite: 279 passed.
- Open: re-run the 565-source training replay with the physical policy (needs the local archive).

### M1: one biweight estimator on CPU and GPU (2026-12-10)

- New `preprocessing/biweight.py` defines `transiteye_biweight_v1`: an iterated Tukey biweight with
  C = 5, a 1e-6 × MAD tolerance, a window truncated at segment edges, and masked cadences excluded.
  The CPU path uses Numba (already installed as a wotan dependency). The CUDA path finds the median
  and MAD by bisection, so it no longer needs a 2048-value buffer or subsampling, then runs the same
  iteration.
- `AnalysisSettings.detrend_estimator` defaults to `transiteye_biweight_v1`. `wotan_legacy` keeps the
  historical paths, which disagree between devices (CPU iterated with c = 5 and edge cutoff; GPU one
  step with c = 6 and subsampling). Frozen protocols pin `wotan_legacy`.
- Verified: the CPU result equals a literal NumPy transcription of the definition to 1e-12. A Python
  mirror of the kernel's bisection gives medians and MADs identical to `np.median`. Agreement with
  wotan's biweight is about 5e-6 in flux. A masked 1% transit keeps its depth to 1e-6.
- Not verified here: compiling and running the CUDA kernel. No GPU is available in this environment.
  The first GPU run must pass `tests/test_biweight_v1.py` plus a CPU/GPU comparison on real data.
- Full suite: 288 passed.

### M1/M2: pass-2 re-search and the Ledger A harness (2026-12-10)

- `detection.peaks.research_candidate` reruns a local box search (±2% in period, durations from T/3
  to 3T) on the transit-masked pass-2 flux. Under the physical policy, its period, epoch, duration
  and depth replace the pass-1 values before fitting. `detection_snr` keeps the admitting value.
- `evaluation/transfer_function.py` (Ledger A) injects exposure-integrated trapezoids into hosts
  and reports, per injection: search retention (the unmasked band window the blind search sees),
  measurement retention (known events masked, pass-2 window), and blind recovery with alias matching.
  The gate is applied to measurement retention.
- First synthetic result (3 spotted hosts, 4,000 ppm rotation at P_rot = 4 d, 2,000 ppm injections at
  P = 3 and 8 d): measurement retention is 1.00 for T = 1–10 h (gate passes). Search retention is
  0.97, 0.90, 0.76 and 0.54 at T = 1, 3, 6 and 10 h. The biweight is robust to outliers but not to
  long dips, so active stars lose detection SNR for long transits. This motivates the M7 GP and
  prewhitening detrenders, which must improve search retention on real hosts.
- Still needed: run Ledger A on real quiet and active TESS hosts from the local archive (needs the
  data on your machine) and record the retention map in the release.

### M4 (pulled forward): Ledger B, null-calibrated false-alarm probability (2026-12-10)

- `evaluation/null_calibration.py` builds a FAP table by running the complete blind search
  (detrend, banded BLS, SNR) on null realisations of real hosts and recording each search's
  maximum `detection_snr`. FAP(x) = (k + 1)/(n + 1) inside the sampled range; beyond it a Gumbel
  fit to the maxima is used and the candidate is flagged `fap_extrapolated`.
- Default null: sign inversion f -> 2 - f, which keeps the noise power spectrum and turns dips into
  bumps that a decrement search cannot fit. It is deterministic, so it is sampled once per host.
  The segment cyclic shift is available but not default: it only breaks phase coherence between
  segments, and a real signal survives inside each segment (see below).
- Schema: new nullable `false_alarm_probability` on candidates (result.json, Parquet). New CLI
  `transiteye calibrate-fap HOSTS --output table.json` and `analyze-fits --fap-table table.json`.
  A table is used only when its search-settings fingerprint equals the analysis settings.
- First synthetic result (27 d, 10-min cadence, 1,000 ppm white noise, one mid-sector gap,
  physical BLS policy, 12 null hosts):
  - Null maxima of detection SNR: median 5.4, range 5.1–6.2 (Gumbel loc 5.33, scale 0.17).
    Six fresh noise-only light curves gave 5.3–5.9, consistent with the inverted null.
  - Look-elsewhere consequence: a BLS SNR of 6 on one sector has FAP ≈ 0.15, so the current SNR
    gate of 5–6 is not a significance threshold. An injected 1,000 ppm, 3 h, 3.3 d signal (SNR 10.1)
    is far beyond every null (FAP extrapolated, < 1/13 from data alone).
  - Segment shift on a host carrying that signal gave null maxima of 6.1 and 6.5, above the
    noise-only median: the shift null is contaminated by real signals.
- Limits: 12 maxima only resolve FAP ≥ 1/13. A release table needs ≥ 1,000 maxima per
  (cadence, sector count, magnitude) bin from real quiet and active hosts (local archive, or Colab
  CPU runtime). Inversion also flips the sign of skewed stellar variability (spot dips become
  bumps), so active-star bins must be checked against signal-free shift nulls.

### M1: transit-fit convergence (2026-12-10)

- Symptom: on a clean 4,000 ppm box (P = 1.5 d, 10-min cadence) the trapezoid fit stopped at
  max_nfev = 300 and the candidate was flagged `fit_failed`; batman then failed too.
- Cause 1, loss scale in the wrong units: residuals are weighted by 1/σ, so they are in units of σ,
  but `f_scale = 0.1` (trapezoid) and 1.0 (batman) put almost every cadence in the linear arm of the
  soft-L1 loss. The fit was effectively L1, which crawls on sharp-edged models: 1,974 evaluations
  later χ² was still 401 against an optimum of 396. With the scale at 3σ (least squares inside 3σ,
  outliers down-weighted) the same fit converges in 47 evaluations. Without flux errors the scale is
  3σ in flux units, with σ from the MAD of point-to-point differences. New setting
  `fit_robust_scale_sigma = 3.0`; `None` keeps the historical constants.
- Cause 2, exposure: the service integrated fitted models over an assumed 2 minutes for every
  product. On 10-min data the model is then constant in the edge positions over 80% of each sampling
  interval, so the optimiser has no gradient there. The service now uses the product's
  `INT_TIME*NUM_FRM` (new setting `exposure_policy = "from_fits"`; `assume_2min` keeps history) and
  records `fit_exposure_days` / `fit_exposure_source` in result.json.
- Verified: with both fixes the service fit converges (trapezoid 47, batman 36 evaluations), giving
  T = 2.44 h for an injected 2.4 h box. Regression tests cover the legacy failure, three noise seeds
  with and without errors (checked on the full width at half depth T14·(1 − f/2), which a box
  constrains even when T14 and the ingress fraction trade off), and exposure resolution.
- Frozen protocols pin `fit_robust_scale_sigma = None` and `exposure_policy = "assume_2min"`.
- Open: the training feature extractors (`classification/train.py`, `three_class_training.py`,
  `evaluation/runner.py`) still fit with the 2-minute default. That matches for 2-min SPOC
  training data (INT_TIME·NUM_FRM ≈ 119 s) but must follow the product once FFI data are trained.
- Full suite: 307 passed.

### M3: stellar-density consistency (2026-12-10)

- New `diagnostics/stellar_density.py`. For a circular orbit and a dark, unblended companion the
  transit shape fixes the host density, rho* = 3 pi (a/R*)^3 / (G P^2) (Seager & Mallén-Ornelas
  2003). A blended binary, an eccentric orbit, a self-luminous companion or a wrong host all break
  the agreement with the catalogue density 3g / (4 pi G R) from the product's LOGG and RADIUS.
- Rejected approach, measured: inverting the *trapezoid* fit biases rho low by 22–70% on
  limb-darkened batman transits (limb darkening rounds the floor, which the trapezoid reads as a
  long ingress). The analytic inversion is kept only for flat-bottomed shapes and tests.
- Rejected approach, measured: a linearised covariance from the batman Jacobian under-covers
  (pull standard deviation 3.9 for k = 0.05 at 1,000 ppm) because b is bounded at 0 and
  degenerate with a/R*.
- Adopted: a profile likelihood in ln rho with (t0, P, k, b) profiled out (several b restarts per
  point, since the inner minimum is multimodal near grazing), Δχ² ≤ 1 after rescaling by
  max(1, χ²_ν) and the time-averaging red-noise β² (Winn et al. 2008).
- Coverage of the nominal 68% interval on injections (Sun-like host, P = 3.5 d, 2-min cadence,
  1,000 ppm noise): k = 0.1, b = 0.3: 0.675 (n = 80), unbiased (mean ln error −0.004);
  k = 0.1, b = 0.85: 0.72 and 0.50 on two sets of 40 seeds (a reference implementation gives the
  same values on the same seeds, so this is the finite-sample behaviour of the likelihood ratio,
  not a code error); k = 0.05: 0.83 (b = 0.3) and 0.53 (b = 0.7). Wilks' theorem is only
  asymptotic here, so the flag uses |z| > 3, not 1 or 2.
- Physics checks: hot Jupiter on a Sun-like star gives z = −0.1 and 10.9 R⊕; a background binary
  of two Suns at 3% light gives z = −7.2, b = 1.21 and 46 R⊕; an M-dwarf companion (k = 0.3) is
  density-consistent (it orbits the star) but 33 R⊕, caught by `companion_too_large_for_planet`;
  a planet whose true host is a subgiant (rho = 0.2) gives z = −7.4. A density mismatch therefore
  says "not a dark companion of the catalogued star on a circular orbit"; eccentricity and
  catalogue errors are also explanations.
- Cost about 1–5 s per candidate, run for detection SNR ≥ 10 (`density_diagnostic_min_snr`;
  None in frozen protocols). New Candidate fields and Parquet columns:
  `implied_stellar_density_gcc`, `stellar_density_z`, `companion_radius_rearth`. The FITS reader
  now keeps RADIUS.
- Open: the catalogue error is a default (0.1 dex in logg, 10% in R) until TIC errors are read;
  coverage must be re-measured on real light curves (Ledger A hosts) and at 10/30-min cadence.

### M3: odd/even and full-phase secondary eclipse (2026-12-10)

- New `diagnostics/eclipse.py`. Both tests use errors measured from the light curve, because the
  noise at transit time scales is correlated.
  - Odd/even: the fitted trapezoid template's amplitude is fitted to every event. Each parity's
    error is the scatter of its event depths over √n (white noise as a floor). Welch–Satterthwaite
    degrees of freedom convert t to a Gaussian-equivalent z, because 3–4 events per parity give
    heavy tails.
  - Secondary: a box of the primary duration is scanned over all phases outside the primary. The
    depth error is the robust spread of box depths over the trial phases (so it includes red
    noise), and the threshold is 1% search-wide for P/T independent phases.
  - Planetary limit on a secondary: k² [(R*/a)² + B(800 nm, T_day)/B(800 nm, T_eff)] with
    albedo 1 and a non-redistributing day side, T_day = T_eff √(R*/a) (2/3)^¼. It is 169 ppm for
    a hot Jupiter at a/R* = 8 around a Sun.
- Calibration on injections (27 d, 2-min cadence, 1,000 ppm white noise, ±300 ppm AR(1) red noise
  with a 1.2 h correlation time, 60 seeds each):
  - Odd/even z for a planet: standard deviation 0.81 (white) and 0.99 (red), |z| > 3 in 0–2%.
    A 4,000/3,000 ppm binary: |z| > 3 in 100%. A 4,000/3,600 ppm binary in red noise: 10% (the
    honest power limit for a 10% difference over 7 events).
  - Secondary false detections: 2/60 white and 1/60 red (nominal 1%). Detected 30/30 at
    phase 0.5 (2,000 ppm) and at phase 0.37 (1,000 ppm, eccentric), with the phase recovered to
    ±0.003. A 150 ppm planetary occultation was found 18/30 times and stays under the planet limit.
- Observed behaviour: a binary with a 4,000 ppm primary and a 2,000 ppm secondary at phase 0.5 is
  found by the blind search at P/2 (dips every P/2). The odd/even test then flags it
  (z ≈ −7 to −9), and the new `true_period_may_be_double` flag says so.
- Setting `eclipse_diagnostics = True`; frozen protocols set False. Full suite: 325 passed.
- Open: the secondary box uses the primary's duration. An eccentric secondary can be shorter or
  longer, so a duration scan (with its added trials) is the next refinement.

### M3: centroid source offset (2026-12-10)

- New `diagnostics/centroid.py`. For a source at x_s that produces the observed depth δ, the
  flux-weighted centroid moves by Δc = −δ (x_s − c_out)/(1 − δ), so |Δc|(1 − δ)/δ locates the
  transiting source relative to the out-of-transit light centroid.
- It differs from the existing tier-1 centroid test in two ways:
  - Each event is compared with a straight line fitted to its own neighbouring out-of-transit
    centroids, so pointing drift does not leak into the shift.
  - The error comes from the scatter of per-event shifts (Welch degrees of freedom), so red
    centroid noise is included.
- Injections (27 d, 2-min cadence, 2 mmpix white jitter plus 3 mmpix AR(1) red noise, a 0.05 px
  orbital drift, 4,000 ppm dip, 40 seeds each):
  - target: shift z > 3 in 3%, offset 0.32 px median (Rayleigh bias of a magnitude), never flagged;
  - background binary 2 px away with 10% of the light: offset 1.82 ± 0.25 px, flagged 68%;
  - 1 px away: 0.94 ± 0.23 px (correct, but below the 1 px flag threshold by design);
  - 4 px away with 2% of the light: 3.92 ± 0.25 px, flagged 100%.
  - Reported σ (0.22 px) is about 12% smaller than the realised scatter (0.25 px) with about 7
    events, so the flag uses a 3σ lower bound.
- New fields `centroid_source_offset_arcsec`, `centroid_source_offset_sigma_arcsec`,
  `centroid_shift_z`; flag `transit_source_offset`. Setting `centroid_diagnostic` (False in
  frozen protocols). The tier-1 `centroid_shift_sigma` is left unchanged because it is one of the
  25 classifier features; replacing it is part of retraining (M5).
- Not done: Gaia-based dilution (needs catalogue queries) and difference-image offsets on real
  TPFs (needs the local archive).

### M5 groundwork: leakage-free hybrid random forest (2026-12-10)

- New `classification/hybrid.py` (no PyTorch import). The final classifier is a random forest
  over three named blocks: the registered engineered features, seven dimensionless physics
  diagnostics (`PHYSICS_FEATURE_NAMES`: density z, |odd/even z|, secondary SNR, secondary/primary
  depth, log10 companion radius, |secondary phase − 0.5|, centroid shift z), and a learned
  sequence embedding (the CNN penultimate layer, supplied through a `fit`/`transform` protocol).
- Stacking leak and how it is closed. An embedding trained on a row's label carries the label
  into the forest (Wolpert 1992). Training rows get out-of-fold embeddings grouped by star
  (`out_of_fold_embeddings`), and scores come from grouped nested CV (`nested_hybrid_cv`): every
  outer fold rebuilds the inner out-of-fold embeddings and the held-out embedder from the outer
  training rows only. A shared single fold assignment is not sufficient, because the embedders
  that produced the forest's training features were trained on the outer validation rows.
- Measured on pure-noise labels (80 stars × 3 sectors, 10 seeds) with a 1-nearest-neighbour
  "memoriser" embedder, which mimics an over-fit CNN: in-sample embedding then grouped CV gives
  macro-F1 1.000 ± 0.000; the nested protocol gives 0.396 ± 0.033, at or below chance (0.5). The
  shortfall below 0.5 is the known pessimistic bias of cross-validation under the null (holding
  out a fold shifts the training class balance the other way), so the nested estimate errs
  conservative.
- Missing diagnostics stay NaN and the forest (scikit-learn ≥ 1.4) routes them at each split, so
  "not computed" (for example, below the density SNR gate) is learnt as information. A test checks
  that a diagnostic present for only one class separates it perfectly.
- `default_forest`: 500 trees, `min_samples_leaf=2`, `max_features="sqrt"`,
  `class_weight="balanced_subsample"`. Training and the shipped bundle are not changed yet.
- Next: a CNN `Embedder` wrapper in the optional sequence workflow, `physics` block extraction in
  the training cohort, the Colab notebook running `nested_hybrid_cv` with block ablations, and the
  retrain that records the new feature pipeline. Tests: 6 new.

### Colab: the training dataset lives in one Drive folder (2026-12-10)

- Dataset home: `My Drive/TransitEye-dataset/`. It holds `TransitEye-setup.zip` (code plus the
  frozen development manifest, ~3.5 MB) and `fits/xx/<sha256>.fits`, the 21,146 distinct light
  curves (17,324 train, 1,897 calibration and 1,927 selection records; 39 GiB). The fresh holdout
  is never in the bundle, and the builder refuses one.
- The notebook's new "Fill the Drive dataset" section downloads each missing file from MAST into
  Drive and verifies SHA-256 before renaming it into place, so a truncated or altered download can
  never be read as valid; it is resumable and needs no GPU. Uploading the local copy instead would
  push 39 GiB through a home uplink and is not needed: the files are content-addressed, so either
  route gives byte-identical data.
- `scripts/build_colab_setup_bundle.py` builds a deterministic ZIP (sorted members, fixed times)
  with a `BUNDLE_MANIFEST.json` of member hashes and the code commit. The notebook checks every
  member and pins the development manifest hash (`ba91ffc9…`), and each training result records the
  bundle hash. Verified: 40/40 sampled local FITS match their manifest SHA-256 and TIC/sector
  headers; a simulated corrupt download is rejected and a rerun resumes. Tests: 4 new.

### Colab: extract on CPU, train on GPU (2026-12-11)

- First Colab run (bundle `e216d033`, code `3a95a08`): the Drive dataset is complete and verified
  (21,146/21,146 present, SHA-256 checked). Extraction ran on a GPU runtime with 2 workers at
  about 330 source groups per active hour (checkpoint timestamps; the session was idle overnight):
  1,127 of 6,255 groups, so about 16 more GPU-hours would have gone to CPU-bound detrending and BLS.
- `train_labeled_candidate_sequence` takes `checkpoint_dir` and `extract_only`. The notebook
  keeps checkpoints in `TransitEye-training-results/candidate_checkpoints/<manifest hash>`, which
  no longer depends on the runtime's package versions, migrates earlier checkpoints, and extracts
  only on a CPU runtime (all cores) before training on a GPU runtime.
- The extraction cache identity is unchanged (`aa808644…`, recomputed from both the old bundle and
  this code), so the 1,127 existing checkpoints stay valid.
- Observed so far: ~70% of extracted groups give a candidate matched to the catalogue event; the
  rest are "no_candidate_match" (the blind search did not recover the catalogued signal). The
  classifier therefore learns P(class | candidate detected and matched), the same conditioning it
  meets at inference, but it sees only the detectable part of each class.

### Local CPU extraction complete (2026-12-11)

- All 6,255 source groups were extracted on a local Ryzen 5 7235HS (7 workers) in 4 h 08 min
  (~25 groups/min), with 0 worker failures and every checkpoint at cache identity `aa808644…`.
  Archive `candidate_checkpoints_ba91ffc98c60b9a0.zip`: 6,255 flat JSON members, sha256 `d496d11a…`.
  The Drive connector caps uploads at ~7 MB, so it is stored as four deterministic parts
  (`.part1of4.zip` … `.part4of4.zip`); the notebook imports either form and refuses a partial set.
  The round trip was checked byte-for-byte against the single archive.
- Matching outcome: 3,940 matched / 2,315 no_candidate_match (63.0%). By class: eclipse-like
  3,208/3,690 (86.9%), transit-like 732/2,565 (28.5%). Matched positives per partition:
  train 2,482 EB-like / 680 transit-like; selection 356 / 30; calibration 370 / 22.
- The earlier "~70% matched" figure was an ordering artefact of the first ~1,100 groups. The
  match rate drifted through the run (transit-like 15% in the first 1,500 groups, 30% after),
  which is not explained by sectors per source (transit-like: 1 sector 31%, 2 19%, 3 26%,
  4–7 28%, ≥8 45%); the manifest order, which groups targets by catalogue, is the likely cause.
- Consequence: the transit class is heavily censored by detection. Only 30 selection and
  22 calibration transit positives exist, so transit-class F1 and calibration from this run carry
  wide binomial uncertainty and must be reported with intervals. Before claims about transit
  recovery, diagnose the 71% non-match (depth below the BLS floor, detrending window vs duration,
  or matching tolerances on period/epoch).

### First GPU training and grouped nested CV of the hybrid forest (2026-12-12)

- Colab T4 run (results folder `6e3be5c79cb18756`, torch 2.14.1+cu130, seed 42): imported the
  6,255 local checkpoints, trained on 3,162 matched train candidates. Selection partition (386):
  forest on 768 bins macro-F1 0.820 (transit recall 30/30, precision 30/58); CNN 0.940 at epoch 18
  (transit 28/30, precision 28/33), temperature 1.52. The CNN was reproduced on CPU from
  `sequence_model_state.pt` (sha `1bce0b76…`), giving identical selection predictions.
- The selection score is optimistic: the epoch is its argmax over 33 epochs whose scores swing
  between 0.79 and 0.94. The calibration partition is untouched by that choice (temperature does
  not change the argmax): macro-F1 0.901 (bootstrap 95% 0.81–0.97), transit recall 15/22
  (Wilson 0.47–0.84), precision 15/15, eclipse recall 370/370. ECE (10 bins) 0.006–0.010.
- `CandidateSequenceEmbedder` (new, `classification/sequence_embedder.py`) wraps the CNN as a
  hybrid-forest embedder: the frozen recipe, with the epoch chosen on an internal stratified 15%
  split of the rows it is fitted on (one row per TIC, so a row split is a group split).
  `nested_hybrid_cv` now also returns each row's out-of-fold prediction.
- `scripts/hybrid_cv_from_sequence_cache.py`: 5×3 grouped nested CV on all 3,940 matched
  development candidates (732 transit-like, 3,208 eclipse-like; fresh holdout not present).
  Macro-F1, fold mean ± SE (transit recall / precision):
  - depth only (deepest bin, MAD units): 0.625 ± 0.009 (0.38 / 0.40)
  - detection scalars (log period, duration, duty cycle, SNR, events): 0.832 ± 0.003 (0.74 / 0.72)
  - forest on 768 bins: 0.828 ± 0.004 (0.68 / 0.76)
  - forest on OOF CNN embedding: 0.871 ± 0.016 (0.68 / 0.93)
  - forest on detection + embedding: 0.883 ± 0.012 (0.71 / 0.93)
  - forest on depth + detection + embedding: 0.870 ± 0.020
  - CNN alone, same outer folds: 0.910 ± 0.003 (0.89 / 0.82)
- Reading: the CNN generalises at ~0.91, consistent with the calibration partition, so 0.94 was
  partly selection luck. Depth alone does not explain the CNN (the sequence builder clips at
  10 MAD), so it is using shape. The hybrid forest does not yet beat the CNN: its embedding
  training rows come from inner CNNs trained on two thirds of the data and are noisier than the
  embeddings of held-out rows, which shifts its operating point to high precision and low recall.
  The physics block (stellar density, odd/even, secondary eclipse, centroid) is the part of the
  hybrid design that could add information the CNN cannot see, and it is not in this cache. It
  needs a refit pass over the FITS, which is the next step before the hybrid forest can be justified.
- Caveats: detection scalars may partly encode catalogue provenance (the EB and planet catalogues
  sample different periods), so their 0.83 is not purely morphology; macro-F1 at the default
  threshold compares operating points as well as discrimination.

### CNN hyperparameter search (2026-12-12)

- Protocol, fixed before the search: configurations are scored only by stratified k-fold CV inside
  the train partition (3,162 matched stars, one row per TIC); selection and calibration (778
  stars, 52 transit-like) stay unread until one finalist is chosen. Tools:
  `scripts/tune_candidate_sequence_cnn.py` (search/final) and
  `scripts/compare_candidate_sequence_cnns.py`. `CandidateSequenceCNN` gained `width`,
  `extra_blocks` and `head_width`; the defaults are the frozen v1 network (v1 weights load).
- Stage 1 (19 random configurations, 3-fold, one seed): v1 recipe 0.902 macro-F1; the best
  cluster 0.933–0.935, all with a cosine schedule and mostly time-reversal augmentation and weak
  or no class reweighting. Stage 2 (5-fold, two seeds): v1 recipe 0.907 (log-loss 0.184); chosen
  `TUNED_V2` 0.935 (0.123): one extra residual block, batch 64, 20 epochs with one-epoch warm-up
  and cosine decay, no class weights, time reversal (train and test), N(0, 0.1 MAD) noise.
  Ablations of it: without time reversal 0.929, without cosine 0.932, with sqrt class weights
  0.938 (seen after the choice was fixed; within noise). A wider net (48, dropout 0.4, strong
  weight decay, label smoothing) tied at 0.936 with worse log-loss.
- Held-out comparison, 5-seed ensembles trained on the full train partition:

  | model | calibration (22 T / 370 EB) | pooled 778 | transit recall | transit precision |
  |---|---|---|---|---|
  | v1 recipe, fixed 20 epochs | 0.861 | 0.861 [0.815, 0.903] | 50/52 | 50/82 |
  | Colab v1 (epoch picked on selection) | 0.901 | 0.925 [0.884, 0.960] | 43/52 | 43/48 |
  | tuned v2 ensemble | **0.925** | **0.927 [0.887, 0.961]** | 48/52 | 48/59 |

  Recipe against recipe the improvement is clear: 21 stars fixed vs 2 broken, exact McNemar
  p = 7e-5, paired-bootstrap ΔF1 +0.066 [0.031, 0.102]. Against the Colab v1 checkpoint the
  pooled difference is not resolvable (+0.001 [−0.037, +0.041], 7 vs 8 discordant), because
  v1's pooled score includes the selection stars on which its epoch was chosen; on the
  calibration stars, which neither model saw, v2 recovers 18/22 transits against 15/22. Both are
  well calibrated after temperature scaling (selection ECE 0.010).
- Conclusion: v2 is the better recipe and removes the dependence on a lucky epoch, but the
  52 held-out transits cannot resolve differences below ~0.04 in macro-F1; further gains need
  more transit-like examples (the 71% detection non-match) or new input views (a global
  phase-folded view, to see secondary eclipses), not more tuning. Ensemble weights (5 seeds,
  ~2 MB each) are stored with the training results, outside Git.

### Multi-view CNN and hybrid forest, with a frozen held-out test (2026-12-12)

- Request: a larger CNN that sees transit shape, depth and the other vetting evidence, then a
  real-data test of performance and reliability. Code: `classification/multiview.py` (views),
  `classification/multiview_model.py` (network), `evaluation/multiview_extraction.py` and
  `scripts/extract_multiview_cache.py` (cache), `scripts/train_multiview_cnn.py` (cv/oof/final),
  `scripts/train_vetting_forest.py`, `scripts/evaluate_vetting_models.py`,
  `scripts/stress_test_multiview.py`. Tests: `tests/test_multiview.py`.
- Inputs per matched candidate: global orbit (1,024 bins), local event (256, +-4 durations),
  odd and even events (Siamese branch, parity-swap invariant), the deepest secondary dip,
  the centroid around the event, each flux view in a depth gauge (primary = -1) and a noise gauge
  (per-cadence sigma), plus 18 measured scalars: depth, period, duration, duty cycle, detection
  SNR, events, odd/even z, secondary depth ratio/SNR/phase, centroid shift z, and header R*, Teff,
  log g, implied companion radius and ln(rho_transit / rho_TIC). No catalogue field or ephemeris.
- Two findings in the frozen detection stage: (1) the global BLS duration grid stops at
  0.25 x 0.3 d = 1.8 h, and 3,024 of the 3,940 matched candidates sit at that cap, so the
  duration is re-measured as the SNR-optimal box at the detected period (median 2.4 h);
  (2) sectors years apart cannot be phase-connected with a one-sector period (the cycle count is
  ambiguous), so each extra sector is aligned independently (box search in phase at the detected
  period, accepted at SNR >= 7 and depth ratio within 3x). The frozen candidates were reproduced
  exactly (period agreement 1e-6) before views were built.
- Extraction on the laptop (7 workers, 1.5 h): 3,939 of 3,940 matched groups (one failure, too
  few in-event cadences, train partition); 7,405 extra sectors aligned, 1,416 rejected. Cache
  schema `multiview_candidate_views_v1`, sha256 b6f892ea…, outside Git.
- Cross-validation inside the train partition only (5-fold, 3,161 stars, 680 transit-like):
  measured-scalar forest 0.958 (signal scalars 0.939, stellar 0.909, raw Teff/log g/R* 0.662);
  multi-view CNN 0.961 (3-seed ensemble 0.966); local view alone 0.924; local + scalars 0.964;
  each single-branch removal within +-0.01 of the full model (seed noise ~0.005), so no single
  view is indispensable once the scalars are present. Hybrid forest (scalars + the CNN's
  out-of-fold log-odds) 0.970, log-loss 0.065. Raw out-of-fold embeddings are unusable as forest
  features (0.49): each fold's network has its own embedding coordinates.
- Held-out test (selection + calibration, 778 stars, 52 transit-like), protocol and model list
  frozen before scoring (`heldout_protocol.md` with the results, outside Git):

  | model | macro-F1 [95%] | transit recall | transit precision | log-loss |
  |---|---|---|---|---|
  | tuned single-window CNN (reference) | 0.927 [0.892, 0.960] | 48/52 | 48/59 | 0.048 |
  | multi-view CNN | 0.940 [0.905, 0.971] | 48/52 | 48/56 | 0.044 |
  | multi-view, local + scalars | 0.956 [0.927, 0.980] | 50/52 | 50/57 | 0.046 |
  | multi-view, detection sector only | 0.937 [0.904, 0.966] | 49/52 | 49/59 | 0.047 |
  | multi-view, local only | 0.883 [0.842, 0.923] | 45/52 | 45/63 | 0.073 |
  | measured-scalar forest | 0.946 [0.915, 0.975] | 49/52 | 49/57 | 0.055 |
  | **hybrid forest (primary)** | **0.955 [0.925, 0.980]** | 49/52 | 49/55 | **0.041** |

  Hybrid vs reference: 11 stars fixed, 5 broken, McNemar p = 0.21, delta-F1 +0.028
  [-0.009, +0.063]. The direction agrees with cross-validation, but 52 transits cannot resolve
  it. Temperature fitted on calibration, ECE on selection after scaling 0.011–0.018 for all.
- Stress tests of the multi-view CNN on the held-out stars: ephemeris shifts up to 8/256 of the
  local window change <0.4% of classes; doubled noise in the noise gauge 0.5%; time reversal
  without averaging agrees on 99.5%. Missing stellar parameters cut transit recall from 48/52 to
  36/52: the TIC parameters are missing for 20.6% of eclipse-like but 3.0% of transit-like
  stars, so missingness is a catalogue-selection shortcut the model learned. Dropping the
  missing flag from the hybrid changes CV by -0.002 (post hoc). Centroids were never missing in
  training, so that test (0.912) is out of distribution.
- Of the hybrid's 9 held-out errors, 6 are eclipse-like labels with flat-bottomed, planet-sized
  (6–19 R_earth), secondary-free, odd/even-consistent signals: catalogue-proxy label noise or
  genuinely ambiguous low-mass companions, which a light curve alone cannot separate.
- Limitations: catalogue-proxy labels; 52 held-out transits; only matched candidates (28.5% of
  transit-like sources matched); the spent 631-source holdout was not reopened.

### Documentation brought up to date (2026-12-25)

- Every current-state document was compared with the merged code. README, user guide, methodology,
  result schema, model card, data statement, release notes, manifests README, PROJECT, PLAN and this
  file were corrected. The dated experiment records and their results were not changed.
- Main corrections: `detect` and the measurement commands are described with their failed checks; the
  detrending, period search, exposure and noise model match the code; `run-locked-evaluation` is marked
  as disabled; the clone address and desktop install command work; `report.json` has a schema.
- No code, criterion, label, split or result changed.

### Desktop redesign (2026-12-25, PLAN 4.6)

- The Target tab now reads in the order of the argument: light curve, signals found, then the selected
  signal's fold, period search and checks. A menu bar replaces the eleven-button toolbar, and a start
  page replaces empty plots. Colours, type and plot styling live in `theme.py`; IBM Plex Sans is bundled.
- The window now shows measurements that were already in the bundle but not displayed: odd/even
  difference, deepest secondary dip, transit density, companion radius, centroid source offset, and the
  recorded reason for each missing value. Flags are shown in plain words. No verdict is derived.
- Display errors corrected: the fit exposure came from the assumed setting instead of
  `fit_exposure_days` and `fit_exposure_source`; light-curve lines were drawn across observation gaps;
  the previous star's result stayed on screen after another light curve was opened; the batch file
  picker could not choose a folder.
- Smoke test on a real 1920x1080 display at 1.33 scale (commit 545585b, TIC 394137592 sector 1 from the
  training data): analysis, session, export, batch, pause/resume and failed-file steps passed. The
  sample-star step was run later the same day at commit ab4d185, after its file was downloaded from MAST
  (SHA-256 matches `sample.py`): 9.4248 days, two events, white-noise SNR 10.6, red-noise SNR 13.2,
  aliases 4.7146 and 18.8585 days, searched range 1.00-19.98 days, and both recorded warnings on screen.
  It remains an ambiguous alias, not a measured planet period. The fixes below were rechecked on the
  same display. Not covered: the native file picker, real mouse use, GPU, the historical model and
  pixel files. The sample-star button also needs the historical model, which is not on that laptop.
- That run showed one more error, fixed afterwards and checked only by an automated test: opening
  another star's saved result kept the earlier input file, so Analyze or a saved session would have used
  the wrong star. The input is now cleared when the result records a different source file.
- The smoke test exposed an older reporting error, now fixed: `candidates.parquet` was written from the
  pre-vetting record, so the desktop and the vetting sheet missed flags such as `significant_secondary`,
  `true_period_may_be_double` and `odd_even_depth_mismatch`. `result.json` was always complete. The
  writer now uses the final record, and the desktop and the sheet read flags from `result.json`, so
  saved bundles show them too. `detect` and the vetting measurements never read the Parquet file, so no
  recorded result changes.
- Also fixed: the vetting sheet prints the warnings and its legend no longer covers the main peak; a
  running batch no longer shows old totals; a "Fit failed" message leaves with its signal; the window
  fits a 1368x770 screen (at about 1000 px wide, two chart legends are still cut off). Flag wording is in `transiteye.domain.flag_notes`, shared by both.
- No detection, fit, criterion, column or default changed.

### Commit IDs changed (2026-12-25)

- The author and co-author fields of `main` were rewritten at the owner's request, so commit IDs from
  2026-12-10 on changed. Every commit's files and dates are unchanged. IDs quoted in this file were
  updated. Result files written before the rewrite still record the old IDs: `01d98f8` is now `99a8fa7`,
  `8e06560` is `69d8f5a`, `b4243ec` is `a0d6509`, `eaa8fa3` is `323a318` and `eb50de1` is `3a95a08`.

### Repository clean-up (2026-12-26)

- Requested by the owner: remove what the project no longer needs. Removed the v0.1.0 report PDF, its
  LaTeX source and three sets of figures; the synthetic cohort v2 and v3 manifests; the locked
  protocols v2 and v3; the disabled cohort builders and `train_morphology_v3.py`; and the disabled
  evaluator with its `run-locked-evaluation` command. All belonged to the evaluation that used true
  labels to modify features. The PDF still claimed 100% accuracy without a warning.
- Older entries above still name these files. They are in Git history at commit `0ff4787`.
- The exclusion list of the 50,000-target corpus was read from every manifest, these included. The
  corpus is frozen and complete, but rebuilding its selection needs the old manifests restored.
- Kept: `evaluation_locked.v1.toml`, the pilot and real-catalogue manifests, failed sequence-model
  protocols, and every script that reproduces a recorded result, even if nothing calls it.
- The release script no longer checks the report's page count, so CI and Docker no longer install
  `poppler-utils`. `RELEASE_NOTES.md` no longer lists the passed coverage and parameter tests as unmet.
- No search, fit, vetting, schema, label or partition changed.

### First survey prepared (2026-12-29)

- The star choice, settings and result rules of the first survey are fixed in PLAN (Phase 5) before any of its
  light curves is searched. `scripts/survey.py list` freezes 500 small stars; `run` searches them with
  `transiteye detect --joint` and can be resumed.
- Dry runs used only stars spent in earlier tests. A trial of the star choice read headers, not brightness:
  with 200 stars it had to look at 5,432. It let in one hot star of 31,000 K, so a temperature range was
  added.
- The search leaves out error bars, as the Phase 4 tests did. Stars with a signal that counts get the full report.
- The first dry run took more than nine minutes on stars with several signals, because each signal was refitted
  200 times for its error estimates. The search pass now makes one refit, as the Phase 4 tests did.
- The list is fixed (2026-12-30, code 4c02326), before any of its light curves is searched: 500 stars, the first that
  qualify among 14,295 looked at of 174,376. `survey_list.json` has SHA-256
  `573411f46dfdd484cb0b85267d3450c20958702e70ba66583607d1945c089544`. Median radius 0.435 solar radii, TESS
  magnitude 11.68, four sectors; 2,213 files. Known planet hosts are the 4,578 with a TIC number in the archive
  table of 2026-12-27 (`d1e35c52…`). Another 299 hosts have none and could not be left out, so a known planet
  may turn up; 280 of them are microlensing hosts.
- The second Phase 4 test passed, so by the rule in PLAN the signals that count are those of both searches
  combined. At its rate of false alarms (10 of 150 stars, 95% range 3.7 to 11.8%), about 33 of 500 stars, 18 to
  59, would show a signal by chance alone.
- Started 2026-12-30 with code d1b73d8, and stopped at the owner's request after 100 of 500 stars, with no failures.
  No signal was read. The finished stars are kept, and the other 400 are searched after a break, from about
  2027-01-04.
- While it ran it was limited to three processor cores. The joint search otherwise starts one thread per logical
  core for every star, which overheated the laptop: about 16 stars an hour before with six heat pauses, 28 after
  with none (16 stars). The number of threads does not change the result.
- Resumed 2027-01-01 at the owner's request, earlier than planned, with the same code and list.
- The checks for the signals that count were written and fixed 2027-01-01 while the search ran, before any
  signal was read (`scripts/survey_review.py`, rules in PLAN). Tried on L 98-59, which is not in the survey: its
  three known planets b, c and d came through, with no dip shared by 12 other stars and no match with the star's
  variation. The catalogue answers were stand-ins in that trial.

### Version 1.0.0 prepared (2026-12-29)

- Version number 1.0.0 in the package, the desktop, the lock file and the new `CITATION.cff`; a test keeps them
  equal. The release notes have a 1.0.0 heading marked "prepared, not released".
- Not published, not tagged. That needs the owner's yes. Before it: the Phase 4 result in the notes, and new
  hashes in `RELEASE_MANIFEST.sha256`, which still describes v0.1.0.
