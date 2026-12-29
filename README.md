# TransitEye

TransitEye searches TESS light curves for transiting planets. It finds periodic dips without using
any catalogue information, tests each one against the common false alarms, fits a transit model, and
reports how likely the search was to find such a planet at all. It runs from the command line
(`transiteye`) or a PyQt6 desktop application, on a CPU or an NVIDIA GPU.

**A TransitEye candidate is not a confirmed planet.** Confirmation needs independent evidence, such
as radial velocities or high-resolution imaging.

## Install and search a star

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which also fetches the Python
version TransitEye needs (3.11), and [Git](https://git-scm.com/downloads). Then:

```bash
uv tool install --python 3.11 "transiteye[desktop] @ git+https://github.com/arachknight66/TransitEye"
transiteye detect --sample --out sample-report
```

If the terminal does not find `transiteye`, run `uv tool update-shell` and open a new terminal.

The second command searches a real TESS light curve that comes with TransitEye, so it needs no
download. It takes a few minutes. Open `sample-report/report.html` in a browser. You should see one
candidate with a period of 3.8117 days: the known planet WASP-154 b, whose published period is
3.811678 days. The report also charts which other planets
the search would have found around this star, and which it would have missed.

To search another star, use its TIC number. This downloads its light curves from the MAST archive:

```bash
transiteye detect "TIC 307210830" --out tic307210830-report
```

`--max-sectors 1` downloads and searches only the first one. `transiteye-desktop` opens the desktop app, which
runs the same tool: `Ctrl+Shift+D` analyzes the sample star, and `Ctrl+T` searches a star by its TIC number. If you don't want the desktop, leave out
`[desktop]`. Installation is tested on Linux, Windows and macOS (Apple silicon). Batch jobs do not run
on Windows.

## What has been measured

Numbers are from [PROGRESS.md](PROGRESS.md), which also records the runs that failed.

| Question | Result (December 2026) |
|---|---|
| Does the search find planets with a strong signal? | Yes: 1,517 of 1,517 injected planets with a signal-to-noise ratio (SNR) above 20 against the star's own correlated noise, on 294 stars kept for this test. Two earlier maps failed earlier forms of this test. |
| Where does the search reach 50% recovery? | At an expected SNR of about 8. |
| What does vetting keep and reject? | On 1,649 stars not used before, it kept 202 of 259 known planets that the search found. 2 of 391 eclipsing binaries passed, and 69 of 392 candidates that astronomers had rejected. On 500 upside-down light curves, where every signal is false, a strong one (SNR 10 and above) passed on 6 stars. |
| Does searching all sectors of a star help? | Yes, when added to the search of single sectors (`detect --joint`). On 300 stars not used before, both together found 96 of 166 catalogued planets and planet candidates, against 66 for single sectors, with a false alarm on 10 of 150 upside-down stars against 22. An earlier test, of the joint search as a replacement for single sectors, failed: 60 against 52 of 172 planets, a gain that chance could explain. |
| Can a map value be read as the chance for one particular star? | No. For 1,455 known planets the map predicted 651 recoveries and 464 were found. Compared at equal SNR, the two agree. The likely reason is that many of these stars are noisier than the map's, which holds for the 901 planets where it could be tested. Use the calculation in the next row instead. |
| Can the tool say what it would have found around one star? | Yes, on average. A calculation from the star's own noise, gaps and size was tested once on 494 known planets around stars not used before: 29.2 ± 3.1 finds predicted, 29 made. An overall error of up to about 20% could have gone unseen, and the noisiest stars are only weakly tested. |
| Are the fitted error bars reliable? | Approximately. In 600 simulated planets the 68% ranges held the true value 64–76% of the time, and all 20 checks passed under a rule fixed in advance. A first test failed 3 of 20 checks under a rule that made no allowance for 20 checks at once. The ranges for the planet-to-star radius ratio look slightly too wide. |
| Do fits agree with published values? | Yes, for the fits the tool accepts. Of 60 known planets, 41 were compared, and the median difference was 0.47 to 0.74 combined errors for each of five values (limit 1). For 14 the fit was withheld, and 5 did not match the known planet. A first comparison of 60 other planets failed narrowly on transit time, with an earlier noise model. |

So a candidate still needs checking: nearly one in five of the harder impostors looks like a planet to
the tool. The binaries that the newest rules stopped are now "not fully vetted", usually because the star's size
is unknown; the tool did not recognise them as binaries.

**Classifier results are separate and older.** The synthetic-cohort and legacy locked-evaluation
scores are invalid, because that evaluation used label-conditioned features and references that were
not independent. The v0.1.0 report, that evaluator and its synthetic cohorts
were removed on 2026-12-26 and remain only in Git history. The v0.1.0 release claims must not be used as evidence of
performance. The [model card](docs/model-card.md) describes the later real-catalogue evaluation,
whose labels are catalogue-derived proxies. The planet search does not use a classifier, and
analyses run without one unless you select a model.

## Key Capabilities

- **Planet search (`transiteye detect`)**: blind search, vetting, transit fit and a self-contained HTML report for one star.
- **Completeness map (`transiteye completeness`)**: injects simulated planets into real light curves and measures the recovered fraction by period and radius.
- **Detrending**: two-pass sliding Tukey biweight, the same estimator on CPU and GPU, with transits masked in the second pass.
- **Detection**: Box Least Squares (BLS) over period bands with physically scaled durations, or Transit Least Squares (TLS) as an option for the completeness map. On the same injections BLS recovered 39.2% and TLS 34.8% at their default thresholds, so BLS is the default. The two thresholds have not been matched for false alarms.
- **Vetting**: odd/even depths, secondary eclipse at any phase, centroid shift, stellar density, companion radius, and SNR against correlated noise.
- **Transit fits**: trapezoid and limb-darkened `batman` fits, plus `emcee` posteriors with a Gaussian-process noise model and a compulsory convergence check.
- **Source assessment**: centroid shifts from the light curve, and difference images and aperture growth when a Target Pixel File is supplied.
- **Optional morphology classification**: an explicitly selected model gives four classes with abstention.
- **Desktop and batch**: PyQt6 and PyQtGraph interface (`transiteye-desktop`), versioned result bundles, saved sessions, vetting sheets, and resumable batch jobs.

## Working on the code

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
  --max-sectors 1
```

`detect` fetches one light curve for each sector: the SPOC 2-minute one, or the TESS-SPOC full-frame
one where there is no other. It also takes `--fits` files. It searches each sector separately. It writes `report.json` and a self-contained `report.html`. For every signal:

1. **Period check.** If every second event is absent, the period is doubled and the signal flagged.
2. **Vetting.** The tests are odd/even depth and centroid shift (|z| below 3), secondary eclipse (SNR
   below 7.1), stellar density (|z| below 3) and companion radius (below 22.4 Earth radii). A
   signal that fails any of them is a `likely_false_positive`. If the odd/even or secondary test
   could not be computed, or the SNR against the star's correlated noise is below 5, the result is
   `insufficient_vetting`. Otherwise it is a `candidate`. A centroid, density or radius test that
   could not be computed is shown as such but does not block a candidate.
3. **Transit fit** above SNR 7. The report gives the median and the 68% highest-posterior-density
   interval. It withholds the values when the chain did not converge, the model does not fit, or
   the transit is grazing, and it states that the intervals are approximate.
4. **Completeness for this star**: a chart of the chance that the search would have found a planet, by
   period and radius, calculated from the star's own noise, gaps and size. An empty result then says
   which planets are unlikely to be there. It covers the search, not the vetting.
5. **Completeness from the map** at the signal's period and radius, for all map stars and for stars about as
   noisy as the target. The all-star average overstates the chance on noisy stars, and the report
   says when the map has no comparable stars. The map comes with TransitEye and is used by default.
   It is left out when you change the search settings, because it was measured with the defaults.
   `--completeness` uses a map of your own instead.

### Regenerate the completeness map

The map is the measured probability that the search recovers a planet of a given period and
radius, from physical batman injections into real light curves of the `completeness_substrate`
split. One command regenerates it (resumable; same config and seed give the same trials):

```bash
uv run --no-sync transiteye completeness --config configs/completeness.v3.toml \
  --out .transiteye-workspace/completeness_v3 --workers 7
```

The substrate (400 SPOC 2-min products, none from the development cohort) is listed in the
config; build it once with `scripts/build_completeness_substrate.py`.

The other measurements each have their own command (`--help` lists the options):

| Command | What it measures |
|---|---|
| `compare-completeness RUN_A RUN_B` | Two maps trial by trial, for example BLS against TLS (`configs/completeness_tls.v1.toml`, needs `uv sync --extra tls`) |
| `measure-vetting` | What vetting rejects on inverted light curves, where every detection is false, and what it keeps of recovered injections |
| `calibrate-fap` | How often noise alone produces a given SNR in a complete search; `analyze-fits --fap-table` uses the result |
| `audit-known-planets` | Whether each confirmed planet in a local archive is found, or why it is missed |
| `compare-parameters` | Fitted parameters against published values for a sample of recovered planets |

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
and the common BJD-TDB origin; it rejects unresolved overlap. A library module
(`transiteye.execution.combined`) runs one preliminary search and joint fit over several observations,
but no command or desktop view uses it, so `detect` searches each sector separately. The exposure
resolver accepts a user override or uses `INT_TIME * NUM_FRM` as a frame-sum boxcar approximation; it
does not use `TIMEDEL` or aggregate `EXPOSURE`/`LIVETIME` as exposure. Older v1 lookup manifests
remain readable.

Fitted models are integrated over the product's own exposure (`INT_TIME * NUM_FRM`). When that is
missing, a two-minute exposure is assumed; `fit_exposure_source` in the result says which was used.
To set it yourself, pass `--exposure-seconds` to individual or batch analysis.
The supplied duration is an effective boxcar approximation; it does not model separate frame readout
gaps. The historical v1 classifier was not independently evaluated with the corrected physical-model
integration. The trapezoid uses an exact boxcar integral; the physical model uses five sub-exposure
samples. The accuracy of that sampling and the coverage of the bootstrap intervals have not been
established; the coverage figures above are for the `detect` posteriors.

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
and batch runs use the SNR threshold of `detect`, 7.0. A longer search may contain too few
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

![The desktop's Target tab, showing the packaged light curve of WASP-154](docs/images/desktop-target-tab.png)

The **Target** tab shows the light curve, the signals found, and for the selected signal its folded
shape, the period search, the recorded warnings, the verdict with its checks, and the fitted values with
their error bars. They come from the same report as `transiteye detect`, which **File > Open full report** opens. The **Batch** tab runs many
light curves. **Help > Graph guide** (`F1`) explains the light curves, periodograms, folded profile and
residuals, including the difference between previewing a period and fitting a candidate.

To see it work, press `Ctrl+Shift+D` or start it with `uv run --no-sync transiteye-desktop --demo`. This
analyzes the packaged light curve of WASP-154. To use your own TESS file, add
`--demo-file /path/to/light-curve.fits`. The sample runs through the normal backend, without a
classifier.

Run clean-room release verification:

```bash
./scripts/verify_clean_release.sh
```

Large downloaded products and generated workspaces are stored in `.transiteye-workspace/` and ignored by Git. Read `AGENTS.md`, `PROJECT.md`, `PLAN.md`, and `PROGRESS.md` before extending the project.
