# TransitEye 1.0.0 (prepared, not released)

TransitEye searches a TESS light curve for transiting planets, checks each signal, and says which planets it could
have found around that star. It does not confirm planets.

Changes since v0.1.0:

- `transiteye detect`: search, vetting, transit fit and HTML report for one star.
- `transiteye completeness`: measured recovery by period and radius, with `compare-completeness`,
  `audit-known-planets`, `measure-vetting`, `compare-parameters` and `calibrate-fap`.
- Search: durations that scale with period, one detrending estimator on CPU and GPU, and a fix for
  inflated SNRs in later searches of the same light curve.
- Vetting: stellar density, companion radius, odd/even depth with a local baseline, secondary eclipse
  at any phase, centroid offset, half-period correction, and a minimum SNR against correlated noise.
- Vetting is stricter with variable stars and with stars of unknown size (2026-12-27), and was measured on
  real impostors for the first time. In one confirming test, strong false alarms fell from 13 to 6 of 500
  stars at a cost of 8 of 210 planets. Some signals called "candidate" before are now "not fully vetted".
- `transiteye detect --joint`: also searches all sectors together, up to periods of 100 days, lists every period
  that the gaps leave possible, and says which signals count for the star. On 300 new stars both searches
  together found 96 of 166 catalogued planets against 66 for single sectors, with false alarms on 10 stars
  against 22 of 150. An earlier test, of the joint search as a replacement for single sectors, failed
  (60 against 52 of 172 planets, p = 0.076). It is off by default because it takes longer.
- The desktop's Analyze now runs `transiteye detect` and shows its verdict, the error bars and the chance of
  finding such a planet. A star can be searched by TIC number. Desktop runs use an SNR threshold of 7 (6 before),
  and an analysis takes a few minutes instead of seconds; its signals are shown as soon as they are found.
- `detect` lists signals found at the same period in several sectors.
- `transiteye measure-impostors`: vetting on catalogued binaries, rejected candidates and known planets.
- Fits: product exposure instead of a fixed two minutes, and `emcee` posteriors with a
  Gaussian-process noise model.
- Checked: fitted 68% ranges passed all 20 coverage checks, and fits of 41 known planets agree with
  published values. Both passed on a second, separately fixed test after a narrow first failure.
- Not met: the map's period-radius values do not predict recoveries on fainter known-planet hosts.
  See `PROGRESS.md`.
- `transiteye detect` calculates which planets the search could have found around the star at hand and
  charts it. In its one confirming test, 29.2 +/- 3.1 finds were predicted and 29 were made.
- `transiteye detect --sample` searches a packaged TESS light curve of WASP-154, with no download. The
  final completeness map is packaged too and used by default.
- Fixed: `detect "TIC …"` and `fetch-target` refused every TESS file from the archive because of its time
  unit. `detect` now also downloads and searches only one light curve per sector.
- The desktop sample uses the same star and no longer needs the historical classifier.
- Installation is tested on Linux, Windows and macOS. Batch jobs need Linux or macOS.
- Added the MIT licence file that `NOTICE` refers to.
- Removed: the v0.1.0 report PDF, its figures, the synthetic cohorts and the disabled evaluator behind
  its invalid scores. They remain in Git history at commit `0ff4787`.

Results from earlier versions can differ from new ones. `RELEASE_MANIFEST.sha256` describes v0.1.0 only and
lists files that are no longer here.

# Historical release notice

The evaluation and performance claims in the historical notes below are invalidated by
label-conditioned feature transformations and non-independent recovery/coverage references.
See `README.md` and `docs/model-card.md` for the current remediation status and the separately
documented real-catalog proxy-label evaluation. This notice does not alter historical artifacts.

# TransitEye v0.1.0 Release Notes

TransitEye v0.1.0 is a complete, scientifically rigorous system for detecting, characterizing, classifying, and vetting signals in noisy TESS light curves.

## Key Features & Highlights
- **Decoupled Architecture**: 100% headless scientific core under `src/transiteye/` (verified via AST analysis to contain zero GUI dependencies) paired with a responsive PyQt6 / PyQtGraph desktop application under `desktop/transiteye_desktop/`.
- **Quality-Aware Two-Tier Detrending**: Iterative duration-aware Tukey biweight filtering with transit masking (Pass 2) to prevent transit distortion. Features hardware-accelerated CUDA execution with automatic CPU fallback.
- **Robust Period & Transit Modeling**: Box Least-Squares (BLS) frequency grid with harmonic alias tracking ($P/2, 2P$), Lomb-Scargle rotational variability analysis, Mandel \& Agol limb-darkened transit models via `batman` with Claret (2018) quadratic limb-darkening coefficient estimation based on stellar parameters ($T_{\rm eff}$, $\log g$), Pont red-noise SNR estimation, and moving-block bootstrap parameter confidence intervals.
- **Audited 25-Feature Matrix**: Extracted across six families (Morphology, Consistency, Eclipse Physics, Variability, Noise/Quality, Spatial Evidence). Audited against metadata leakage.
- **Calibrated Gradient-Boosted Classifier with Abstention**: Trained under Grouped Stratified 5-Fold CV on 72 training observations with candidate model selection (`HistGradientBoosting` selected over Random Forest and Logistic Regression); Platt-calibrated on a held-out calibration partition. Automatically abstains ($\tau_{\text{conf}} < 0.40$, $\tau_{\text{margin}} < 0.10$) on ambiguous signals.
- **Independent Two-Tier Blend Vetting**: Tier 1 astrometric centroid shifts ($\sigma_{\Delta c}$) from light curves; Tier 2 difference imaging and concentric aperture growth from companion Target Pixel Files (`_tp.fits`). Reports physical arcsecond offsets (`centroid_shift_arcsec`, `difference_image_offset_arcsec` with $21.0''/\text{px}$ TESS scale) and plots visual target crosshairs and centroid markers. Crowded fields ($CROWDSAP < 0.85$) default to `UNRESOLVED` rather than false blend guesses.
- **Multi-Sector Chronological Stitching**: `stitch_light_curves` seamlessly merges multiple TESS observation sectors for a single target, preserving timestamps, cadences, centroids, and metadata provenance.
- **High-Throughput Batch Resilience**: Bounded `ProcessPoolExecutor` with configurable per-target worker execution timeouts (`target_timeout_seconds`), CUDA stream scheduling, SQLite WAL cache hit indexing, and crash-resilient replay.
- **Interactive Desktop Workflow**: PyQt6 / PyQtGraph GUI featuring interactive periodogram click-to-pick period selection with real-time folded light-curve updates, fitted trapezoid/batman overlays, TPF/difference image overlays, candidate classification & vetting cards, session saving/loading (`.teye.json`), and diagnostic PDF vetting sheets.
- **Deployment & Developer Experience**:
  - Full GitHub Actions CI/CD workflow (`.github/workflows/ci.yml`) enforcing locked dependencies, Ruff linting, headless pytest suite, and clean release checks.
  - Production-ready `Dockerfile` with headless Qt and Python 3.11 environment.
  - Executable tutorials in `examples/`: `quickstart_tutorial.py` (single-target pipeline walkthrough) and `batch_pipeline_demo.py` (multi-worker batch pipeline with cache replay).
- **Scientific Deliverables**:
  - Full locked evaluation protocol executed on the sealed `test` split: accuracy 100.0%, macro-$F_1$ 1.000, ECE 0.151, Brier score 0.034, ephemeris recovery 100.0%.
  - Compiled two-column, 3-page scientific report (`docs/report/transiteye_report.pdf`).
  - Comprehensive documentation (`model-card.md`, `methodology.md`, `data-and-label-statement.md`, `result-schema.md`, `user-guide.md`).
  - 84 unit and integration tests passing headlessly with 100% clean-room verification.
