# TransitEye User & Operator Guide

## 1. Quickstart & Installation
TransitEye requires Python 3.11 and uses `uv` for reproducible environment management:

```bash
# Clone the repository
git clone https://github.com/arachknight66/TransitEye.git
cd TransitEye

# Install the locked dependencies, including the desktop
uv sync --locked --extra desktop

# Launch the interactive desktop interface
uv run --no-sync transiteye-desktop
```

## 2. Command-Line Workflows
The backend is completely headless and runs without GUI dependencies.

### Searching a star for planets

```bash
uv run --no-sync transiteye detect --sample --out results/sample
uv run --no-sync transiteye detect "TIC 307210830" --out results/tic307210830
```

Use `--fits path/to/lc.fits` (repeatable) for local TESS files and `--max-sectors N` to
download and search only the first N sectors. Each sector is searched once, from its SPOC 2-minute light
curve if there is one and from the TESS-SPOC full-frame one otherwise. `--sample` uses the packaged light curve of WASP-154 and needs no download. The packaged
completeness map is used unless you change the search settings; `--completeness` names another. Open `report.html` in the
output folder. Each signal has one of three results:

| Result | Meaning |
|---|---|
| `candidate` | Passed every test that could be computed. It is not a confirmed planet. |
| `insufficient_vetting` | The odd/even, secondary-eclipse or size test could not be computed, or the signal does not stand out from the star's own variation (SNR below 5 against correlated noise, or below 4.5 against the other phases of its period). |
| `likely_false_positive` | Failed at least one test. The report names it. |

Before trusting a `candidate`:

- Look at the light curve if the star varies. In tests on 500 upside-down light curves, where every signal
  is false, a strong one still passed on 6 stars.
- "Not fully vetted" can mean that the catalogue has no radius for the star. The companion could then be another
  star, so look the star up before going further.
- Check the flags. `period_doubled_every_second_event_absent` means the search found half the
  period and the tool corrected it. `single_event_period_unknown` means that only one event is
  left after the correction, so the period is a guess.
- Treat the fitted ranges as approximate. Fits that did not converge, do not match the data or are
  grazing are withheld.
- Read the completeness calculated for this star first, then the one for similar stars. The all-star
  average is the least relevant.
- When nothing is found, the chart shows which planets the search would probably have caught. It cannot
  speak for planets that do not transit.

### Finding and fetching archive light curves

```bash
uv run python -m transiteye lookup-target "TIC 307210830"
uv run python -m transiteye lookup-target "KIC 11904151"
uv run python -m transiteye fetch-target "KIC 11904151" --config path/to/config.toml
uv run python -m transiteye inspect-target-set path/to/fetched/manifest.json
```

Supply `--catalog TIC` or `--catalog KIC` for an unqualified number. The fetch command freezes
its discovered products in a manifest and verifies FITS target identity before accepting each
download. A failed download or mismatched file stops the fetch; rerun the same command after
correcting the archive problem. This workflow fetches data for review; `detect` fetches and
analyses TESS data in one step. Kepler analysis is not available yet.
`inspect-target-set` checks that every product is present and reports its archive URI, checksum,
provider, cadence estimate, and BJD-TDB coverage, together with cadence, overlap-winner,
selected/excluded, and per-reason counts. Cadence width is a sampling proxy where no exposure is
measured. The observation record retains separate overlap and analysis masks and reasons for
invalid values, quality flags, overlap exclusions, and unresolved overlap. TESS and Kepler use
different default quality masks. Cadence width does not establish exposure duration. With at least
three distinct timestamps, overlap width is the lower median positive spacing; with two, `TIMEDEL`
is used only if within 20% of observed spacing; singleton `TIMEDEL` is unknown. Intersecting spans
with an unknown width remain unresolved.

The backend also has an explicit BLS maximum trial-period budget and a standalone joint trapezoid
fit that shares event timing and shape while estimating depth independently for each observation.
The library module `transiteye.execution.combined` joins them, but no command or desktop view uses it;
`inspect-target-set` remains an inventory validator, not a signal analysis. Existing single-file
behavior and result-bundle schemas are unchanged, and v1 manifests remain readable.

A separate exposure resolver accepts a user-supplied duration or computes `INT_TIME * NUM_FRM` as
a frame-sum boxcar approximation. It reports exposure as missing when those header values are
unavailable, and does not use Kepler `TIMEDEL` or aggregate `EXPOSURE`/`LIVETIME` as an exposure
measurement. Single-target fits use it by default.

`prepare_observation_set` independently normalizes and detrends each observation, retains selected
rows' original cadence indices, and uses one common BJD-TDB origin for sorted numerical arrays. It
rejects unresolved overlap.

### Analyzing a Single TESS Target
```bash
uv run python -m transiteye analyze-fits path/to/tess_lc.fits \
    --tpf path/to/tess_tp.fits \
    --device auto \
    --max-candidates 3 \
    --snr-threshold 7.1
```

### Running Sector Batch Processing
Process an entire TESS sector (directory or manifest):
```bash
uv run python -m transiteye run-batch manifests/sector_benchmark.v1.json \
    --workers 4 \
    --device cuda \
    --max-candidates 3
```

### Checking Job Status
Query the SQLite WAL state database for ongoing or completed jobs:
```bash
uv run python -m transiteye job-status <job_id>
```

### Locked evaluation (removed)
`run-locked-evaluation` was removed on 2026-12-26. It used true labels to modify features, so its
results are invalid. A new evaluation needs a new protocol and unopened data.

## 3. Interactive Desktop Application
Launch the desktop UI with:
```bash
uv run transiteye-desktop
```

### Desktop Features
1. **Target tab**, read from top to bottom:
   - Light curve: measured flux with its slow trend, and the detrended flux with the predicted events of
     the selected signal. Both plots pan and zoom together. Lines break where there are no observations.
   - Signals found: one row per signal with its verdict, and the smallest planets that the search would find
     nine times in ten around this star. Columns that no signal fills are hidden.
   - Folded signal: observations, binned medians, the trapezoid and physical fits, and the residuals.
   - Period search: Box Least-Squares for repeating dips and Lomb-Scargle for smooth variability. Click a
     period to preview its fold; no new fit is made.
   - Before you trust this signal: the recorded warnings in plain words, and the possible aliases.
   - Verdict: planet candidate, probably not a planet, or not fully checked, with the reason, and the chance
     that the search finds such a planet around this star.
   - Checks: odd against even events, deepest secondary dip, transit density, companion radius, centroid,
     dilution, and the target pixel images when a pixel file was added. A value that is missing shows the
     recorded reason.
   - Error bars of the transit fit: median and 68% range, or the reason why they are withheld.

   Analyze runs `transiteye detect`, so the desktop and the command line give the same answer. The signals
   appear first; the verdict and error bars follow after a few minutes. A result made by a batch or by
   `analyze-fits` has no verdict. **Analysis > Search a star by TIC number** (`Ctrl+T`) downloads and searches
   every sector of a star, then all together; the list beside the star's name switches between sectors.
   - Shape classifier: class probabilities and abstention, when the experimental model was selected.
2. **Batch tab**:
   - Choose a folder, manifest or FITS file and start a batch. Pause, cancel, retry or resume a saved job.
   - Double-click a completed target, or press Enter on it, to open its result in the Target tab.
3. **File menu**: open the full report in the browser (`Ctrl+Shift+R`); open light curves, pixel files, saved results and sessions; export the vetting sheet
   (`Ctrl+E`) or the result files.

## 4. GPU Acceleration Configuration
TransitEye automatically detects NVIDIA GPUs with CUDA capability. To force CPU or GPU:
- CLI flag: `--device cuda` or `--device cpu`.
- Desktop dropdown: Select "cuda" or "cpu" beside the search periods.
- The system automatically caps VRAM usage and falls back to CPU if GPU memory is constrained.

## 5. Interpreting Machine Learning Outputs

### 5.1 Classification Schema in `result.json`
No model runs unless you select one. Without a model the record has no predicted class and
`abstained` is `true`. With one, each candidate has a record like this (example values):
```json
{
  "predicted_class": "transit_like",
  "probabilities": {
    "transit_like": 0.9412,
    "eclipse_like": 0.0381,
    "stellar_variability": 0.0124,
    "other_artifact": 0.0083
  },
  "source_assessment": "TARGET_CONSISTENT",
  "abstained": false,
  "model_version": "transiteye_morphology_v1"
}
```

### 5.2 Key Fields & Scientific Meaning
- **`predicted_class`**: One of `transit_like`, `eclipse_like`, `stellar_variability`, `other_artifact`, or `null` (if abstained).
- **`probabilities`**: Platt-scaled class probabilities summing to 1.0. Their calibration has not been validated for the current pipeline, so do not read 0.90 as "90% are correct", and never as the probability of a planet.
- **`source_assessment`**: Independent spatial vetting assessment (`TARGET_CONSISTENT`, `BLEND_SUSPECTED`, `UNRESOLVED`, or `NOT_ASSESSED`). Morphology and source location are completely decoupled.
- **`abstained`**: Boolean flag. Set to `true` when confidence is $< 0.40$, margin is $< 0.10$, or feature values fall out-of-distribution.

### 5.3 Programmatic Classification in Python
```python
from pathlib import Path
from transiteye.classification.models import ModelBundle

# Load a model bundle you trust (loading a pickled model can execute code)
bundle = ModelBundle.load(Path("path/to/model_bundle"))

# Classify an extracted feature dictionary
classification = bundle.predict(features)
print(f"Predicted class: {classification.predicted_class}")
print(f"Calibrated probabilities: {classification.probabilities}")
print(f"Abstained: {classification.abstained}")
```
