# TransitEye Result Bundle Schema Specification

Every target analysis produces a self-contained, versioned directory bundle (`.transiteye-workspace/results/<analysis_id>/`).

**Current version:** new bundles use schema v3. Versions 2 and 3 are both readable.

**Missing values:** Since schema v2, output uses `null` for uncomputed search significance and
for unavailable classifier probabilities/confidence in Parquet. The corresponding JSON classification
has an empty probability map, a null prediction and model version, and `abstained: true`, while
retaining independent source assessment. Missing-reason entries distinguish these states. Older v2
bundles remain readable, but their fixed-phase `search_significance` values are not validated as
search-wide significance. The coverage of the bootstrap intervals has not been established.

New schema-v3 bundles add `analysis_settings`, `code_version`, `code_sha256`, `model_id`, and
`model_sha256` to `result.json`. Model checksums are absent for in-memory models without a persisted
artifact; no-classifier runs record a null model. Existing v2 bundles remain readable.
`analysis_settings.device` records the requested device and `resolved_device` records the CPU or GPU
used for the run, including batch CPU spillover.
`fit_exposure_days` and `fit_exposure_source` (added 2026-12-10, nullable, absent in older bundles)
record the exposure over which fitted transit models were integrated: `INT_TIME*NUM_FRM` from the
product, `user_supplied`, `assumed_2min` (legacy policy), or `assumed_2min_missing_metadata`.
Candidates may carry three nullable stellar-density fields (added 2026-12-10, absent in older
bundles; also Parquet columns): `implied_stellar_density_gcc`, the host density implied by the
limb-darkened transit shape for a circular orbit and a dark companion; `stellar_density_z`,
ln(rho_obs / rho_catalogue) divided by its 1-sigma error (profile-likelihood half-width combined
with the catalogue logg/radius error); and `companion_radius_rearth`, k * R* (dilution-corrected for
SAP flux). They are computed for candidates with `detection_snr` >= `density_diagnostic_min_snr`
(7 by default since 2026-12-24, 10 before) when the product has LOGG and RADIUS. Related flags: `stellar_density_inconsistent` (|z| > 3),
`grazing_geometry` (b > 1 - k) and `companion_too_large_for_planet` (> 24.7 R_Earth = 2.2 R_Jup).
Eclipse diagnostics (added 2026-12-10, nullable, also Parquet columns): `odd_even_depth_z`, the
odd-minus-even template depth difference as a Gaussian-equivalent z (per-event errors with Welch
degrees of freedom; since 2026-12-24 `odd_even_method = "local_control"` gives each event its own
baseline and scales the errors to out-of-transit windows, and `"template"` is the earlier test); `secondary_depth_ppm`, `secondary_snr` and `secondary_phase` for the deepest
box dip at any phase outside the primary (SNR against the phase-to-phase spread of box depths).
Flags: `odd_even_depth_mismatch` and `true_period_may_be_double` (|z| > 3; distinct from the
search-stage `odd_even_mismatch`, a 40% relative difference without a significance test),
`significant_secondary` (1% search-wide false-alarm threshold over P/T independent phases),
`secondary_too_deep_for_planet` (depth − 3σ above an albedo-1 plus hottest-day-side planetary limit)
and `eccentric_secondary` (more than 1.5 T/P from phase 0.5).
Period correction (added 2026-12-24, `resolve_half_period = true`): when every second event is absent,
the candidate is moved to twice its period and flagged `period_doubled_every_second_event_absent`; the
period found by the search is kept in `aliases_days`. `single_event_period_unknown` is added when
fewer than two events remain. `fit_at_bound` marks a trapezoid fit that ended on a parameter limit.
Centroid diagnostic (added 2026-12-10, nullable, also Parquet columns):
`centroid_source_offset_arcsec` and `centroid_source_offset_sigma_arcsec`, the transiting source's
distance from the out-of-transit light centroid, |Δc| (1 − δ)/δ, from per-event centroid shifts
measured against a local linear baseline; and `centroid_shift_z`, the shift's Gaussian-equivalent
significance (per-event errors, two axes as χ² with 2 dof). Flag `transit_source_offset`: offset −
3σ > 1 pixel (21″). The tier-1 `centroid_shift_sigma` in source vetting is unchanged (sector-mean,
white-noise errors) because it is a classifier feature.
`candidate_seeds` maps successfully processed candidates to a deterministic seed; the seed is used
for bootstrap refits when that stage runs, and recorded even when fast screening skips it.
Schema-v3 bundles also contain `integrity.json`, recording SHA-256 checksums of the three data files.
This detects accidental corruption during cache replay; it does not authenticate untrusted bundles.
The provenance metadata records the actual selected FITS flux column as `selected_flux`.
`analysis_settings.trapezoid_exposure_days` is the user-supplied exposure or the two-minute fallback,
and its `exposure_status` is `user_supplied` or `fixed_assumption_unverified`. It is not necessarily
the exposure that was used: read `fit_exposure_days` and `fit_exposure_source` for that. Raw frame keywords remain in the input metadata; sampling `TIMEDEL` and total `EXPOSURE`
are not automatically interpreted as exposure per cadence.
In bundles written before 2026-12-25, the Parquet `flags` and `aliases_days` columns lack the entries added
by the vetting stages. `result.json` is complete in every bundle, so read those two fields from it.
`candidate_errors` records fitting failures by candidate ID. Candidates with a `fit_failed` flag
retain preliminary detector estimates, have no fitted model, and lack physical classification.
The `physical_quadrature_unvalidated` candidate flag indicates that an optional Batman curve was
computed using the five-sample exposure approximation, whose accuracy is not established. The flag
appears in both JSON and Parquet. It does not validate the separately fitted trapezoid parameters.
The `physical_fit_failed` flag and `candidate_id.physical_fit` missing reason identify an optional
physical fit that was attempted but did not produce a model. A skipped physical fit is not a failure;
the generic flag does not identify the underlying numerical exception.
In new results, unavailable source-vetting measurements are non-finite in the corresponding Parquet
columns and are recorded under `missing_reasons` in JSON. Missing centroid/crowding data and a
zero-signal difference image yield an unresolved assessment. The SAP/PDCSAP depth ratio is not
computed from a single flux product. Historical bundles retain their original source assessments.

## Bundle Directory Layout
```text
bundle/
├── result.json          # Target-level metadata, candidates summary, classifications, and 68%/95% intervals
├── integrity.json       # SHA-256 checksums of the other three files (schema v3)
├── arrays.npz           # Compressed numerical time-series, periodograms, fitted models, and TPF difference stamps
└── candidates.parquet   # Tabular dataframe of all detected transit candidates, probabilities, and vetting metrics
```

### 1. `result.json`
A shortened example with invented values. The v3 provenance fields and diagnostics described above are
left out.
```json
{
  "schema_version": "3",
  "analysis_id": "analysis_261136679_1729753821",
  "target_id": "261136679",
  "status": "complete",
  "configuration_version": "0.1.0",
  "provenance": {
    "target_id": "261136679",
    "sector": 1,
    "product_type": "tess_light_curve",
    "time_system": "TDB"
  },
  "candidates": [
    {
      "candidate_id": "cand_01",
      "period_days": 6.2679,
      "epoch_days": 1325.503,
      "duration_hours": 2.92,
      "depth_ppm": 298.5,
      "observed_event_count": 4,
      "detection_snr": 24.1,
      "red_noise_snr": 17.8,
      "false_alarm_probability": 0.004,
      "search_significance": null,
      "aliases_days": [3.13395, 12.5358],
      "flags": []
    }
  ],
  "classifications": {
    "cand_01": {
      "predicted_class": "transit_like",
      "abstained": false,
      "source_assessment": "target_consistent",
      "model_version": "morphology_random_forest_v1",
      "probabilities": {
        "transit_like": 0.942,
        "eclipse_like": 0.038,
        "stellar_variability": 0.012,
        "other_artifact": 0.008
      }
    }
  },
  "parameter_intervals": {
    "cand_01": {
      "period_days": {
        "68": {"lower": 6.2671, "upper": 6.2687, "coverage": 0.68, "missing_reason": null},
        "95": {"lower": 6.2662, "upper": 6.2696, "coverage": 0.95, "missing_reason": null}
      }
    }
  }
}
```

### 2. `arrays.npz`
Contains compressed NumPy arrays using canonical backend keys:
- `time_days`: float64 1D array of barycentric Julian dates (BJD - 2457000).
- `flux_raw`: float64 1D array of normalized delivered PDCSAP/SAP flux.
- `flux_detrended`: float64 1D array of detrended continuum-normalized flux.
- `trend_flux`: float64 1D array of estimated stellar variability model.
- `flux_error`: (Optional) float64 1D array of 1-sigma normalized flux uncertainties.
- `exclusion_flags`: int32 1D array of per-cadence quality exclusion bitmasks (`0` = valid).
- `bls_periods`: float64 1D array of trial periods searched in Box Least-Squares.
- `bls_powers`: float64 1D array of BLS periodogram powers.
- `ls_periods`: float64 1D array of trial periods searched in Lomb-Scargle.
- `ls_powers`: float64 1D array of Lomb-Scargle variability powers.
- `cand_XX_trapezoid_model`: float64 1D array of fitted exposure-integrated trapezoid flux for candidate `XX`.
- `cand_XX_batman_model`: (Optional) float64 1D array of fitted limb-darkened `batman` transit flux for candidate `XX`.
- `tpf_stamp` / `cand_XX_tpf_stamp`: (Optional) float64 2D array of mean out-of-transit target aperture pixels.
- `tpf_diff` / `cand_XX_tpf_diff`: (Optional) float64 2D array of difference image (`OOT - In-transit`) flux.

### 3. `candidates.parquet`
Apache Parquet columnar table containing all fitted parameters, dilution-corrected depth (populated only for SAP flux; PDCSAP is already crowding-corrected by SPOC), calibrated class probabilities (`prob_transit_like`, `prob_eclipse_like`, `prob_stellar_variability`, `prob_other_artifact`), two distinct signal-to-noise statistics (`detection_snr`: the white-noise BLS statistic that gated the search; `red_noise_snr`: the Pont et al. 2006 red-noise SNR of the refined fit, added 2026-12-10 as a nullable column, absent in older bundles), the search-wide `false_alarm_probability` (added 2026-12-10, nullable: the probability that the maximum `detection_snr` of a complete blind search on a noise-only null light curve reaches this candidate's `detection_snr`, read from a Ledger B table built by `transiteye calibrate-fap`; null when no table was supplied or the table's search-settings fingerprint does not match, and flagged `fap_extrapolated` when it comes from the Gumbel tail beyond the sampled null maxima), and spatial vetting diagnostics (`centroid_shift_sigma`, `crowdsap_value`, `sap_to_pdcsap_depth_ratio`, `difference_image_offset_pixels`, `aperture_depth_growth_ratio`) for each detected candidate.

## `detect` report (`report.json`)

`transiteye detect` writes one `report.json` (schema version 1) and one `report.html` per target. Each
sector also has its own result bundle, as described above. The plots appear only in the HTML.

| Field | Content |
|---|---|
| `disclaimer`, `interval_note` | The statements that candidates are not confirmed planets and that intervals are approximate |
| `analysis_settings`, `mcmc_settings` | Every option used |
| `completeness_config_sha256` | Identity of the completeness map, or null |
| `completeness_note` | Why no map was used, or null (added 2026-12-26; absent in older reports) |
| `sectors[]` | One entry per sector: target, `bundle_path`, `stellar_radius_rsun`, `noise_ppm`, `fit_exposure_days`, `sensitivity`, `candidates[]`, and `duplicates[]` when one signal was found twice |

Each entry of `candidates[]` contains:

| Field | Content |
|---|---|
| `candidate` | The candidate record from the result bundle |
| `vetting.status` | `candidate`, `insufficient_vetting` or `likely_false_positive` |
| `vetting.failed` | Names of the failed tests |
| `vetting.odd_even`, `.secondary`, `.centroid`, `.stellar_density`, `.radius` | `true` passed, `false` failed, `null` not computed |
| `vetting.above_red_noise` | Whether `red_noise_snr` is at least 5; `false` gives `insufficient_vetting`, and `null` means that it was not computed |
| `vetting.fit_at_bound`, `vetting.notes` | Whether the trapezoid fit ended on a limit, and the measured values |
| `mcmc` | `converged`, `steps`, `walkers`, `tau_max`, `acceptance_fraction`, `samples`, `flags`, `summary` (2.5, 16, 50, 84 and 97.5 percentiles) and `hpd` (low 68, high 68, low 95, high 95) |
| `mcmc_error` | Why there is no posterior, for example an SNR below the limit |
| `radius_rearth` | The radius used for vetting and completeness |
| `completeness_this_star` | Recovery probability calculated for this star at the signal's period and radius, or null (added 2026-12-27) |
| `completeness`, `completeness_similar_stars` | Recovery fraction for all map stars, and for stars about as noisy as the target |

`sensitivity` (added 2026-12-27) holds the chance that this search would have found a transiting planet
around this star: `recovery_probability` by `radius_rearth` (rows) and `period_days` (columns), null where
no planet was injected, and `smallest_radius_rearth` at a few periods. `note` says why it is missing.

`report.json` keeps the numbers of every chain. The HTML withholds them when `converged` is false or when
`flags` contains `model_misfit_error_scale_at_ceiling` or `grazing_or_degenerate_impact_parameter`;
other readers of the file should do the same.
