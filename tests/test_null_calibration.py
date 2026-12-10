"""Ledger B: null realisations, FAP tables and their use in the analysis service."""

import numpy as np
import pytest

from transiteye.domain.models import AnalysisSettings, LightCurve, Provenance
from transiteye.evaluation.null_calibration import (
    FapTable,
    blind_search_statistic,
    build_fap_table,
    make_null,
    settings_fingerprint,
)
from transiteye.preprocessing.representation import prepare_light_curve


def _light_curve(seed=0, depth=0.0, days=6.0):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, days, 10.0 / 1440.0)
    flux = 1 + rng.normal(0, 1e-3, time.size)
    phase = ((time - 0.7 + 0.75) % 1.5) - 0.75
    flux[np.abs(phase) < 0.05] -= depth
    provenance = Provenance(
        source_uri="synthetic", source_path=None, checksum_sha256=None,
        product_type="synthetic", target_id=f"n{seed}", sector=1,
        time_system="TDB", time_reference="BTJD",
    )
    return LightCurve(
        time_days=time, flux=flux, flux_error=np.full(time.size, 1e-3), quality=None,
        cadence_number=None, centroid_column=None, centroid_row=None,
        flux_kind="PDCSAP_FLUX", flux_unit=None, provenance=provenance,
    )


def test_inverted_null_turns_dips_into_bumps():
    prepared = prepare_light_curve(_light_curve(depth=0.01), reject_positive_outliers_sigma=None)
    null = make_null(prepared, "inverted", np.random.default_rng(0))
    assert prepared.flux_normalized.min() < 0.995
    assert null.flux_normalized.max() > 1.005
    np.testing.assert_allclose(null.flux_normalized - 1, 1 - prepared.flux_normalized)


def test_segment_shift_preserves_values_but_moves_them():
    prepared = prepare_light_curve(_light_curve(depth=0.01), reject_positive_outliers_sigma=None)
    null = make_null(prepared, "segment_shift", np.random.default_rng(1))
    assert sorted(null.flux_normalized) == pytest.approx(sorted(prepared.flux_normalized))
    assert not np.array_equal(null.flux_normalized, prepared.flux_normalized)


def test_fap_table_is_monotone_round_trips_and_flags_extrapolation(tmp_path):
    settings = AnalysisSettings(1, 6.0, 5.0, "cpu")
    hosts = [prepare_light_curve(_light_curve(seed)) for seed in range(6)]
    table = build_fap_table(
        "t", hosts, lambda p: float(np.std(p.flux_normalized) * 1e4), settings,
        kinds=("inverted", "segment_shift"), realisations_per_host=1,
    )
    low, _ = table.false_alarm_probability(min(table.null_maxima))
    high, extrapolated = table.false_alarm_probability(max(table.null_maxima) * 10)
    assert low > high and extrapolated
    path = tmp_path / "fap.json"
    table.save(path)
    assert FapTable.load(path) == table
    assert table.settings_fingerprint == settings_fingerprint(settings)


def test_real_signal_exceeds_every_null_of_its_own_noise():
    settings = AnalysisSettings(1, 6.0, 5.0, "cpu", bls_max_period_days=2.5)
    statistic = blind_search_statistic(settings)
    host = prepare_light_curve(_light_curve(seed=3, depth=4e-3))
    signal = statistic(host)
    rng = np.random.default_rng(0)
    nulls = [statistic(make_null(host, "inverted", rng)) for _ in range(2)]
    assert signal > 3 * max(nulls)


def test_too_few_nulls_rejected():
    settings = AnalysisSettings(1, 6.0, 5.0, "cpu")
    with pytest.raises(ValueError):
        build_fap_table("t", [prepare_light_curve(_light_curve())], lambda p: 1.0, settings)


def test_service_reports_fap_only_for_matching_settings(tmp_path):
    from transiteye.execution.service import analyze_light_curve

    settings = AnalysisSettings(1, 6.0, 5.0, "cpu", bls_max_period_days=2.5,
                                bootstrap_replicates=10)
    table = FapTable(
        label="t", statistic="detection_snr", null_maxima=tuple(np.linspace(3, 8, 20)),
        gumbel_loc=5.0, gumbel_scale=1.0, settings_fingerprint=settings_fingerprint(settings),
    )
    light_curve = _light_curve(seed=3, depth=4e-3)
    result, _ = analyze_light_curve(light_curve, analysis_settings=settings, fap_table=table,
                                    output_dir=tmp_path / "a")
    fap = result.candidates[0].false_alarm_probability
    assert fap is not None and 0 < fap <= 1 / 21  # reported even if the fit fails
    assert "fap_extrapolated" in result.candidates[0].flags

    other = AnalysisSettings(1, 6.0, 5.0, "cpu", bls_max_period_days=2.4, bootstrap_replicates=10)
    result, _ = analyze_light_curve(light_curve, analysis_settings=other, fap_table=table,
                                    output_dir=tmp_path / "b")
    assert result.candidates[0].false_alarm_probability is None


def test_deterministic_inverted_null_is_not_duplicated():
    settings = AnalysisSettings(1, 6.0, 5.0, "cpu")
    hosts = [prepare_light_curve(_light_curve(seed)) for seed in range(4)]
    calls = []

    def statistic(prepared):
        calls.append(1)
        return float(len(calls))

    with pytest.raises(ValueError, match="At least 10"):
        build_fap_table("t", hosts, statistic, settings, realisations_per_host=5)
    assert len(calls) == 4
