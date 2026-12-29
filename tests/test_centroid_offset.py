"""Centroid source offset: drift-robust per-event shifts locate the transiting source."""

import math

import numpy as np
import pytest
from scipy.signal import lfilter

from transiteye.characterization.fitting import evaluate_trapezoid
from transiteye.diagnostics.centroid import centroid_source_offset

TIME = np.arange(0.0, 27.0, 2.0 / 1440.0)
PERIOD, EPOCH, DURATION, DEPTH = 3.5, 1.0, 0.12, 4e-3


def _scene(seed, source=(0.0, 0.0), source_light=0.0):
    """Aperture flux and flux-weighted centroids with jitter, red noise and an orbital drift.

    The target sits at the origin. With ``source_light`` > 0, an eclipsing source at ``source``
    carries that fraction of the aperture flux and produces the whole observed dip.
    """
    rng = np.random.default_rng(seed)
    dip = 1 - evaluate_trapezoid(TIME, EPOCH, PERIOD, DURATION, 1.0, 0.2, exposure_days=2 / 1440)
    if source_light:
        f_source = source_light * (1 - DEPTH / source_light * dip)
        f_target = np.full(TIME.size, 1 - source_light)
    else:
        f_source, f_target = np.zeros(TIME.size), 1 - DEPTH * dip
    total = f_source + f_target
    phi = math.exp(-(2 / 1440) / 0.1)

    def noise():
        red = lfilter([math.sqrt(1 - phi * phi)], [1, -phi], rng.normal(0, 1, TIME.size))
        return 2e-3 * rng.normal(0, 1, TIME.size) + 3e-3 * red

    drift = 0.05 * np.sin(2 * np.pi * TIME / 13.7)
    column = f_source * source[0] / total + noise() + drift
    row = f_source * source[1] / total + noise() - drift
    return total, column, row


def _offset(column, row):
    return centroid_source_offset(TIME, column, row, period_days=PERIOD, epoch_days=EPOCH,
                                  duration_days=DURATION, depth=0.9 * DEPTH)


def test_target_transit_is_not_offset():
    results = [_offset(*_scene(s)[1:]) for s in range(30)]
    assert np.mean([r.shift_z > 3 for r in results]) <= 0.1
    assert not any(r.source_offset_pixels - 3 * r.source_offset_sigma_pixels > 1 for r in results)


@pytest.mark.parametrize("source,light", [((2.0, 0.0), 0.1), ((0.0, -4.0), 0.02)])
def test_background_binary_is_located(source, light):
    offsets = [_offset(*_scene(s, source, light)[1:]).source_offset_pixels for s in range(20)]
    assert np.median(offsets) == pytest.approx(math.hypot(*source), rel=0.12)


def test_drift_alone_does_not_create_a_shift():
    # A sector-mean comparison would turn the orbital drift into a spurious offset.
    result = _offset(*_scene(0)[1:])
    assert abs(result.shift_column_pixels) < 5 * result.shift_column_sigma


def test_service_flags_offset_source(tmp_path):
    from transiteye.domain.models import AnalysisSettings, LightCurve, Provenance
    from transiteye.execution.service import analyze_light_curve

    flux, column, row = _scene(3, (4.0, 0.0), 0.02)
    flux = flux + np.random.default_rng(9).normal(0, 1e-3, TIME.size)
    provenance = Provenance(
        source_uri="synthetic", source_path=None, checksum_sha256=None, product_type="synthetic",
        target_id="blend", sector=1, time_system="TDB", time_reference="BTJD",
    )
    curve = LightCurve(
        time_days=TIME, flux=flux, flux_error=np.full(TIME.size, 1e-3), quality=None,
        cadence_number=None, centroid_column=100 + column, centroid_row=200 + row,
        flux_kind="PDCSAP_FLUX", flux_unit=None, provenance=provenance,
    )
    settings = AnalysisSettings(1, 6.0, 5.0, "cpu", bootstrap_replicates=10,
                                density_diagnostic_min_snr=None)
    result, _ = analyze_light_curve(curve, analysis_settings=settings, output_dir=tmp_path)
    candidate = result.candidates[0]
    assert candidate.period_days == pytest.approx(PERIOD, rel=1e-3)
    assert candidate.centroid_source_offset_arcsec == pytest.approx(84, rel=0.2)
    assert "transit_source_offset" in candidate.flags


def _turning_camera(seed, shift):
    """Six sectors; the same shift on the sky points in a new detector direction in each."""
    rng = np.random.default_rng(seed)
    time, column, row, starts = [], [], [], []
    for start in np.arange(6) * 27.0:
        t = np.arange(start, start + 26.0, 2.0 / 1440.0)
        inside = np.abs((t - 1.0 + 2.5) % 5.0 - 2.5) < 0.06
        angle = rng.uniform(0, 2 * np.pi)
        column.append(rng.normal(0, 2e-3, t.size) + shift * math.cos(angle) * inside)
        row.append(rng.normal(0, 2e-3, t.size) + shift * math.sin(angle) * inside)
        time.append(t)
        starts.append(float(start))
    return centroid_source_offset(
        np.concatenate(time), np.concatenate(column), np.concatenate(row), period_days=5.0,
        epoch_days=1.0, duration_days=0.12, depth=1e-3, sector_starts=starts)


def test_offset_survives_the_turn_of_the_camera_between_sectors():
    shifted = [_turning_camera(s, 4e-4) for s in range(12)]
    assert all(r.shift_z > 3 for r in shifted)
    assert np.median([r.source_offset_pixels for r in shifted]) == pytest.approx(0.4, rel=0.15)
    assert not any(_turning_camera(s, 0.0).shift_z > 3 for s in range(12))
