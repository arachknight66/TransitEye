# TransitEye

TransitEye is a reproducible, CUDA-accelerated (with deterministic CPU fallback) scientific system and PyQt6 desktop workstation for detecting, characterizing, classifying, and vetting signals in noisy TESS light curves.

**Scientific remediation in progress:** Earlier synthetic-cohort and legacy locked-evaluation
results are invalid because their evaluation used label-conditioned features and non-independent
references. The historical PDF and release claims must not be used as evidence of performance.
The real-catalog v1 evaluation is documented separately in the [model card](docs/model-card.md);
its labels are catalog-derived proxies. New results do not currently report empirical search
significance, and classification is unavailable unless an explicitly selected model is supplied.

## Key Capabilities

- **Quality-Aware Two-Pass Detrending**: Iterative duration-aware Tukey biweight filtering with in-transit masking (Pass 2) and CUDA GPU acceleration (`MAX_BUF = 2048`).
- **Blind Detection & Characterization**: Box Least-Squares (BLS), Lomb-Scargle variability analysis, trapezoid and `batman` fits, red-noise SNR, and moving-block bootstrap intervals. Exposure handling and interval coverage are under review.
- **Optional Morphology Classification**: An explicitly selected model provides four morphology classes with abstention; model performance and calibration depend on its training and validation data.
- **Independent Two-Tier Spatial Vetting**: Decoupled astrometric centroid shift analysis (`MOM_CENTR1/2`, `CROWDSAP`) and companion Target Pixel File (`_tp.fits`) difference-image + multi-aperture growth vetting.
- **Desktop Workstation & Batch Engine**: Responsive PyQt6 + PyQtGraph interface (`transiteye-desktop`) communicating with the headless backend via versioned result bundles (`result.json`, `arrays.npz`, `candidates.parquet`), `.teye.json` sessions, PNG/PDF/SVG vetting sheets, and SQLite WAL batch jobs.

## Quick Start

```bash
uv sync --locked --extra desktop
QT_QPA_PLATFORM=offscreen uv run --no-sync pytest
uv run --no-sync python -m transiteye --help
```

Analyze a local SPOC or TESS-SPOC light curve end to end:

```bash
uv run --no-sync transiteye analyze-fits path/to/lightcurve.fits --device auto
```

### Search a star for transiting planets

```bash
uv sync --locked
uv run --no-sync transiteye detect "TIC 307210830" --out results/tic307210830 \
  --completeness .transiteye-workspace/completeness_v3/completeness.json
```

`detect` fetches the target's SPOC 2-min sectors (or takes `--fits` files), runs the blind BLS
search on each sector, vets every candidate (odd/even depth, secondary eclipse, centroid offset,
stellar density, radius below 22.4 Earth radii), samples the transit posterior with emcee for
candidates above SNR 7 (median with 68% highest-posterior-density intervals; unconverged chains
are flagged), and looks up the injection-recovery completeness at the candidate's period and
radius, on map stars about as noisy as the target (the all-star average overstates the chance of
recovery on noisy stars; the report says when the map has no comparable stars). It writes `report.json` and a self-contained `report.html`. A candidate that passes every
test is a planet candidate, not a confirmed planet: confirmation needs independent follow-up.

### Regenerate the completeness map

The map is the measured probability that the search recovers a planet of a given period and
radius, from physical batman injections into real light curves of the `completeness_substrate`
split. One command regenerates it (resumable; same config and seed give the same trials):

```bash
uv run --no-sync transiteye completeness --config configs/completeness.v3.toml \
  --out .transiteye-workspace/completeness_v3 --workers 7
```

The substrate (400 SPOC 2-min products, none from the development cohort) is listed in the
config; build it once with `scripts/build_completeness_substrate.py`. The TLS map uses
`configs/completeness_tls.v1.toml` (needs `--extra tls`); compare the two trial by trial with
`transiteye compare-completeness RUN_A RUN_B` (McNemar per cell, Holm-adjusted). `transiteye
measure-vetting` runs the vetting on the same stars with inverted flux (every detection is false)
and on recovered injections, so what vetting rejects and what it costs are measured together. The known-planet
audit is `transiteye audit-known-planets`. The map's current gate status and limitations are in
`PROGRESS.md`.

Preview official archive products for a qualified ID, then freeze and fetch them into the
configured workspace:

```bash
uv run --no-sync transiteye lookup-target "TIC 307210830"
uv run --no-sync transiteye fetch-target "KIC 11904151" --config path/to/config.toml
```

Bare numeric IDs require `--catalog TIC` or `--catalog KIC`. Fetching verifies the FITS target
identity and retains a manifest alongside the files. Kepler FITS ingestion preserves native
quality flags and time references. Combined-observation analysis and Kepler classification remain
under development; `analyze-fits` still supports TESS only.
New lookup manifests use v2 to retain the archive provider; older manifests remain readable.
Use `transiteye inspect-target-set PATH/TO/manifest.json` to validate every fetched product and
inspect its BJD-TDB coverage. The report includes cadence counts, overlap winners, selected and
excluded counts, and selection-reason counts. The backend preserves provider/cadence provenance
and separate overlap and analysis masks; Kepler quality filtering uses its own mission-specific
mask. Cadence width is a sampling-window proxy, not exposure: with at least three distinct timestamps
it uses the lower median positive spacing; with two, TIMEDEL is accepted only within 20% of measured
spacing; singleton TIMEDEL is unknown. Intersecting spans with unknown widths remain unresolved.
Combined preparation independently normalizes/detrends each observation and retains raw-row indices
and the common BJD-TDB origin; it rejects unresolved overlap (6 focused tests pass). Standalone BLS
and joint fitting are not wired into this preparation or an end-to-end service. The separate exposure
resolver accepts a user override or uses `INT_TIME * NUM_FRM` as a frame-sum boxcar approximation; it
does not use `TIMEDEL` or aggregate `EXPOSURE`/`LIVETIME` as exposure (7 focused tests pass).
Single-file analysis behavior and result-bundle schemas are unchanged, and v1 lookup manifests
remain readable. This slice adds no model training or performance claim.

When the per-cadence exposure is independently known, pass `--exposure-seconds` to individual or
batch analysis. Otherwise the result explicitly flags the historical two-minute fit assumption.
The supplied duration is an effective boxcar approximation; it does not model separate frame readout
gaps. The historical v1 classifier was not independently evaluated with the corrected physical-model
integration. The trapezoid uses an exact boxcar integral; the physical model uses five sub-exposure
samples. Physical-model convergence and interval coverage remain to be verified before making
scientific accuracy claims.

The default period search stops at half the observed time baseline. Since 2026-12-10 the search
splits the period range into six logarithmic bands. Each band tests durations up to 1.3 times the
central transit duration of a circular orbit around a low-density (0.1 g/cm³) star at that band's
longest period, so the longest tested duration grows as P^(1/3), up to 12 hours. Each band is
searched on flux detrended with a window of at least three times its longest duration. The
historical single cap (one quarter of the minimum period, 1.8 hours by default) remains available
with `--bls-duration-policy global` and is still used by frozen evaluation protocols. A
no-candidate result cannot rule out signals outside the search limits.
The desktop's “Search periods” controls let you choose a different range before analysis; these
settings are saved with a desktop session and used by new desktop batch jobs. Desktop single-target
and batch runs use the backend's default SNR threshold of 6.0. A longer search may contain too few
events to distinguish the true period from aliases, and does not by itself confirm a planet.

Source vetting is a preliminary assessment, not confirmation of where a signal originates. New
results mark missing centroid/crowding data and a zero-signal difference image as unresolved; the
SAP/PDCSAP depth ratio is unavailable when both products were not independently measured. Older
bundles may contain default values and should be reanalyzed before relying on source assessments.

Run a batch in the configured workspace using
`uv run --no-sync transiteye run-batch path/to/fits --device cpu --workers 2 --config path/to/config.toml`.
The same explicit `--model-dir` and `--model-calibrator-sha256` options are available for batch
analysis. Manifest jobs read products acquired into the configured workspace; a declared SHA-256
is checked before analysis. Each job prints its ID. `job-status ID`, `pause-job ID`,
`cancel-job ID`, `retry-job ID`, and `resume-job ID` accept the same `--config` workspace option.
Pause drains active targets; cancel terminates them. Retry requeues failed targets on a stopped job;
run resume afterwards. A target timeout includes worker startup and defaults to 180 seconds, adjustable
with `run-batch --target-timeout-seconds`. The desktop also accepts a saved job ID for these controls
and loads saved target records in pages, including failures. `job-status ID --tasks` provides the
same records on the CLI, with `--limit` and `--offset` for pagination. Workers watch their coordinator
and a job cannot resume while an earlier worker still holds its lease. After an abrupt shutdown,
retry shortly if that lease is still held. See `PLAN.md` before using batch results for a scientific
benchmark.

To opt in to the locally available historical real-catalog v1 classifier, provide the bundle and
the calibrator checksum recorded by its frozen protocol:

```bash
uv run --no-sync transiteye analyze-fits path/to/lightcurve.fits --device cpu \
  --model-dir .transiteye-workspace/models/morphology_real_catalog_v1 \
  --model-calibrator-sha256 59338074204c8545bad72711a82e45713a29f811ecd78cb3a59194c0d4a5c9a7
```

Only load model bundles from sources you trust: serialized Python models can execute code. The
reference model is stored in the external workspace and is not included in a clean checkout.
In the desktop, select **Use historical morphology model (experimental)** before starting a
single-target analysis or a new batch. This explicitly selects that same local v1 bundle and its
recorded calibrator checksum; leaving it unchecked runs without classification. Resume uses the
saved batch settings. Re-run an existing result to obtain classification. The checkbox is not
saved in a desktop session and must be selected again for a new run. The historical model's
performance and calibration are not validated for the current pipeline, and an abstention remains
possible. A transit-like classification does not confirm a planet.

## Experimental PyTorch sequence model

The repository includes a separate, from-scratch candidate-sequence CNN experiment. Install all
optional dependencies with `uv sync --locked --all-extras`. Restore the frozen development products
with `python3 scripts/download_training_cohort.py --resume-portal --workers 16`. Run the fresh
baseline before the sequence model:

```bash
uv run --no-sync python scripts/train_real_cohort.py \
  --data-dir .transiteye-workspace/data/real_catalog_cohort_v3_dev \
  --products .transiteye-workspace/data/real_catalog_cohort_v3_dev_products.v1.json \
  --labels manifests/real_catalog_cohort.v3.labels.json \
  --splits manifests/real_catalog_cohort.v3.splits.json \
  --output-dir .transiteye-workspace/models/morphology_fresh_baseline_v1 \
  --model-id morphology_fresh_baseline_v1 --workers 4
uv run --no-sync python scripts/train_sequence_model.py \
  --output-dir .transiteye-workspace/models/candidate_sequence_cnn_v3 \
  --workers 4 --maximum-epochs 100 --batch-size 32 --device cuda
```

The frozen protocols are recorded in `configs/model_baseline_development.v1.toml` and
`configs/sequence_model_development.v3.toml`; their checksums are included in model reports.

This is a research artifact only. It is not loaded by single-target or batch analysis. Its training
labels are catalog-derived source-level proxies, not independently adjudicated candidate-level
morphology; its selection metrics do not establish independent accuracy. The test partition stays
sealed, and the model must not be presented as planetary confirmation.

### Newly labeled candidate-sequence experiment

To train in Google Colab from the downloaded TESS archive FITS files, open
[the full light-curve training notebook](notebooks/TransitEye_raw_TESS_FITS_training.ipynb).
Upload the prepared `.transiteye-workspace/colab/TransitEye-FITS` folder to My Drive.
Run `python scripts/prepare_colab_fits.py` to recreate the folder from the local labeled cohort.
The notebook verifies the original file hashes and rebuilds candidate sequences from the flux.

For training from an existing extraction cache, upload [the candidate training notebook](notebooks/TransitEye_candidate_training.ipynb)
and run its cells with `matched_candidate_sequences.npz` from the existing experiment directory.
It trains the forest and CNN on the frozen development partitions and exports both models and the
calibration report. For the downloaded Kaggle CSV, [the Kepler experiment](notebooks/Kepler_CSV_experiment.ipynb)
fits two exploratory forests using flux quantiles with and without Fourier features.

The separately approved 2026-11-14 experiment trains a binary candidate-morphology proxy model from
scratch. To rebuild its cleaned manifest and resume candidate extraction/training, run:

```bash
uv run --no-sync python scripts/prepare_labeled_sequence_cohort.py
uv run --no-sync python scripts/train_labeled_candidate_sequence.py \
  --workers 4 --maximum-epochs 100 --batch-size 32 --device cuda
```

Its configuration is `configs/labeled_candidate_sequence.v1.toml`; artifacts and per-source
checkpoints are written outside Git to
`.transiteye-workspace/models/labeled_candidate_sequence_v1/`. The training command does not open the
631-source fresh holdout. After model lock, its one-time final evaluation was run with:

```bash
uv run --no-sync python scripts/evaluate_labeled_candidate_sequence_holdout.py \
  --workers 4 --device cuda
```

The run matched 3,940 of 6,255 development sources. On the 386-source selection partition, CNN
macro-F1 was 0.9254 versus 0.8158 for the same-candidate random-forest baseline; these are model
selection scores. The final holdout evaluation matched 364 of 631 sources (355 eclipse-like and only
9 transit-like). CNN macro-F1/balanced accuracy were 0.7429/0.7693; the baseline scored
0.6135/0.8410. With only nine transit-like examples, per-class and aggregate scores have substantial
uncertainty, and ordinary accuracy is dominated by the eclipse-like majority. The holdout is now
spent and must not be reused for tuning. Catalog records remain imperfect proxy labels, and neither
output confirms an exoplanet.

Launch the interactive desktop application:

```bash
uv run --no-sync transiteye-desktop
```

The desktop's **Graph Guide** explains the light curves, periodograms, folded profile and
residuals, including the difference between previewing a period and fitting a candidate.

For a sample walkthrough, press `Ctrl+Shift+D` in the desktop or start it with
`uv run --no-sync transiteye-desktop --demo`. This analyzes the locally downloaded TIC 198356533
sector 86 FITS file in `.transiteye-workspace/data/real_catalog_cohort_v1/`, using a 1–20 day
search. The file is not included in a clean checkout. To use another local TESS light curve,
launch with `--demo --demo-file /path/to/light-curve.fits`; this uses the usual automatic search
range. The sample runs through the normal backend and retains its result and input provenance;
results and any ambiguity or analysis failure depend on the actual data. Starting the sample also
selects the historical experimental four-class model, with its selection visible in the desktop.
The model files must be present and match the frozen historical checksums; otherwise the demo
reports an error. Its performance and calibration on the current pipeline remain unvalidated.

Run clean-room release verification:

```bash
./scripts/verify_clean_release.sh
```

Large downloaded products and generated workspaces are stored in `.transiteye-workspace/` and ignored by Git. Read `AGENTS.md`, `PROJECT.md`, `PLAN.md`, and `PROGRESS.md` before extending the project.
