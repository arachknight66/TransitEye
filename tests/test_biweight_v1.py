"""The transiteye_biweight_v1 estimator: one definition, CPU result, and GPU algorithm parity."""

import numpy as np
import pytest

from transiteye.preprocessing.biweight import (
    BIWEIGHT_C,
    MAX_ITERATIONS,
    RELATIVE_TOLERANCE,
    biweight_trend_cpu,
)
from transiteye.preprocessing.detrend import detrend_biweight


def _reference_trend(time, flux, mask, window):
    """Literal NumPy transcription of the documented estimator."""
    trend = np.empty_like(flux)
    for i, t in enumerate(time):
        values = flux[(np.abs(time - t) <= 0.5 * window) & ~mask]
        if values.size == 0:
            trend[i] = flux[i]
            continue
        centre = median = np.median(values)
        mad = np.median(np.abs(values - median))
        if mad > 0:
            for _ in range(MAX_ITERATIONS):
                u = (values - centre) / (BIWEIGHT_C * mad)
                w = np.where(np.abs(u) < 1, (1 - u**2) ** 2, 0.0)
                step = np.sum(w * (values - centre)) / np.sum(w)
                centre += step
                if abs(step) < RELATIVE_TOLERANCE * mad:
                    break
        trend[i] = centre
    return trend


def _order_statistic_bisection(values, rank, lo, hi):
    """Python mirror of the CUDA kernel's buffer-free order statistic."""
    for _ in range(200):
        mid = lo + 0.5 * (hi - lo)
        if mid <= lo or mid >= hi:
            break
        if np.count_nonzero(values <= mid) >= rank:
            hi = mid
        else:
            lo = mid
    return values[values <= hi].max()


def _light_curve(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    time = np.sort(rng.uniform(0.0, 3.0, n))
    flux = 1 + 0.003 * np.sin(2 * np.pi * time / 1.3) + rng.normal(0, 1e-3, n)
    flux[rng.choice(n, 20, replace=False)] += 0.02  # outliers
    return time, flux


def test_cpu_matches_reference_definition_with_mask():
    time, flux = _light_curve()
    mask = (time > 1.0) & (time < 1.1)
    trend = biweight_trend_cpu(time, flux, ((0, time.size),), 0.5, mask)
    np.testing.assert_allclose(trend, _reference_trend(time, flux, mask, 0.5), rtol=0, atol=1e-12)


def test_segments_are_independent():
    time, flux = _light_curve()
    split = 700
    joined = biweight_trend_cpu(time, flux, ((0, split), (split, time.size)), 0.5)
    first = biweight_trend_cpu(time[:split], flux[:split], ((0, split),), 0.5)
    np.testing.assert_array_equal(joined[:split], first)


@pytest.mark.parametrize("count", [1, 2, 7, 8, 513])
def test_gpu_bisection_median_and_mad_are_exact(count):
    rng = np.random.default_rng(count)
    values = 1 + rng.normal(0, 1e-3, count)
    lo, hi = np.nextafter(values.min(), -np.inf), values.max()
    upper = _order_statistic_bisection(values, count // 2 + 1, lo, hi)
    median = upper if count % 2 else 0.5 * (
        _order_statistic_bisection(values, count // 2, lo, hi) + upper
    )
    assert median == np.median(values)
    deviations = np.abs(values - median)
    spread = max(values.max() - median, median - values.min())
    upper = _order_statistic_bisection(deviations, count // 2 + 1, -1.0, spread)
    mad = upper if count % 2 else 0.5 * (
        _order_statistic_bisection(deviations, count // 2, -1.0, spread) + upper
    )
    assert mad == np.median(deviations)


def test_detrend_preserves_masked_transit_depth():
    time = np.arange(0, 6, 2 / 1440)
    flux = np.ones_like(time)
    in_transit = np.abs(time - 3.0) < 0.1
    flux[in_transit] -= 0.01
    mask = np.abs(time - 3.0) < 0.15
    detrended, _ = detrend_biweight(
        time, flux, ((0, time.size),), window_days=0.75, mask=mask,
        device="cpu", estimator="transiteye_biweight_v1",
    )
    assert 1 - detrended[in_transit].mean() == pytest.approx(0.01, rel=1e-6)


def test_unknown_estimator_rejected():
    time, flux = _light_curve()
    with pytest.raises(ValueError):
        detrend_biweight(time, flux, ((0, time.size),), estimator="fft")
