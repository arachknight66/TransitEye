"""Multi-view candidate representation: duration measurement, sector alignment, views, model."""

import math

import numpy as np
import pytest

from transiteye.characterization.fitting import evaluate_trapezoid
from transiteye.classification.multiview import (
    SCALAR_NAMES,
    VIEW_SHAPES,
    FoldedSeries,
    align_sector,
    build_candidate_views,
    measure_box_duration,
)
from transiteye.evaluation.multiview_extraction import _stack

CADENCE = 2.0 / 1440.0
TIME = np.arange(0.0, 27.0, CADENCE)
PERIOD, EPOCH, DURATION = 3.5, 1.0, 0.125  # 3-hour transit


def _dip(time, epoch=EPOCH, duration=DURATION):
    return 1.0 - evaluate_trapezoid(time, epoch, PERIOD, duration, 1.0, 0.2, exposure_days=CADENCE)


def _eclipsing(seed, odd=6e-3, even=3e-3, secondary=2e-3, time=TIME, epoch=EPOCH, column_shift=0.0):
    rng = np.random.default_rng(seed)
    cycle = np.round((time - epoch) / PERIOD).astype(int)
    shape = _dip(time, epoch)
    flux = 1.0 - np.where(cycle % 2 == 1, odd, even) * shape
    flux -= secondary * _dip(time, epoch + 0.5 * PERIOD)
    flux += rng.normal(0.0, 1e-3, time.size)
    column = rng.normal(0.0, 1e-3, time.size) + column_shift * shape
    row = rng.normal(0.0, 1e-3, time.size)
    return FoldedSeries(time, flux, column, row)


def _planet(seed, time=TIME, epoch=EPOCH):
    return _eclipsing(seed, odd=4e-3, even=4e-3, secondary=0.0, time=time, epoch=epoch)


def test_box_duration_is_measured_beyond_the_search_cap():
    series = _planet(0)
    box = measure_box_duration(series.time_days, series.flux, PERIOD, EPOCH + 0.02)
    assert box is not None
    # The SNR-optimal box for a trapezoid with 20% ingress lies between T23 and T14.
    assert 0.6 * DURATION <= box.duration_days <= 1.05 * DURATION
    assert abs(box.epoch_days - EPOCH) < 0.25 * DURATION
    assert box.depth == pytest.approx(4e-3, rel=0.2)


def test_sector_alignment_finds_an_unknown_epoch_and_stacking_folds_with_one_ephemeris():
    later_time = TIME + 1000.0
    later_epoch = 1003.37  # an arbitrary event time: the cycle count across the gap is unknown
    first, second = _planet(1), _planet(2, time=later_time, epoch=later_epoch)
    event = align_sector(second.time_days, second.flux, PERIOD, DURATION)
    assert event is not None and event.snr > 20
    phase_error = (event.epoch_days - later_epoch + 0.5 * PERIOD) % PERIOD - 0.5 * PERIOD
    assert abs(phase_error) < 0.25 * DURATION
    shift = (event.epoch_days - EPOCH + 0.5 * PERIOD) % PERIOD - 0.5 * PERIOD
    stacked, parity = _stack([(first, 0.0), (second, shift)])
    assert parity.sum() == TIME.size and parity.size == 2 * TIME.size
    views = build_candidate_views(stacked, period_days=PERIOD, epoch_days=EPOCH, duration_hours=3.0,
                                  detection_snr=30.0, parity_mask=parity)
    centre = views.views["local"][0, 120:136]
    assert np.median(centre) == pytest.approx(-1.0, abs=0.15)
    assert views.depth == pytest.approx(4e-3, rel=0.15)


def test_views_have_fixed_shapes_and_capture_eclipsing_binary_signatures():
    views = build_candidate_views(_eclipsing(3, column_shift=0.02), period_days=PERIOD, epoch_days=EPOCH,
                                  duration_hours=3.0, detection_snr=50.0,
                                  stellar={"radius": "1.0", "teff": "5800", "logg": "4.44"})
    for name, shape in VIEW_SHAPES.items():
        assert views.views[name].shape == shape
        assert np.isfinite(views.views[name]).all()
    scalars = dict(zip(SCALAR_NAMES, views.scalars, strict=True))
    assert abs(scalars["odd_even_z"]) > math.asinh(3.0 / 3.0)
    assert scalars["secondary_phase"] == pytest.approx(0.5, abs=0.03)
    assert scalars["secondary_to_primary_depth"] > 0.2
    assert scalars["centroid_shift_z"] > math.asinh(5.0 / 3.0)
    assert scalars["stellar_missing"] == 0.0
    odd_even = views.views["odd_even"]
    assert odd_even[0, 60:68].mean() < odd_even[2, 60:68].mean() - 0.3  # odd eclipses deeper


def test_planet_views_are_symmetric_and_flag_missing_stellar_and_centroid_data():
    series = _planet(4)
    bare = FoldedSeries(series.time_days, series.flux)
    views = build_candidate_views(bare, period_days=PERIOD, epoch_days=EPOCH, duration_hours=3.0,
                                  detection_snr=30.0, stellar={"radius": "nan"})
    scalars = dict(zip(SCALAR_NAMES, views.scalars, strict=True))
    assert scalars["stellar_missing"] == 1.0 and scalars["centroid_missing"] == 1.0
    assert abs(scalars["odd_even_z"]) < math.asinh(3.0 / 3.0)
    assert not views.views["centroid"].any()
    local = views.views["local"][0]
    assert np.abs(local - local[::-1]).mean() < 0.1


def test_parity_mask_restricts_the_odd_even_comparison():
    series = _eclipsing(5)
    mask = np.zeros(series.time_days.size, dtype=bool)
    with pytest.raises(ValueError):
        build_candidate_views(series, period_days=PERIOD, epoch_days=EPOCH, duration_hours=3.0,
                              detection_snr=50.0, parity_mask=mask[:-1])
    mask[: series.time_days.size // 2] = True
    views = build_candidate_views(series, period_days=PERIOD, epoch_days=EPOCH, duration_hours=3.0,
                                  detection_snr=50.0, parity_mask=mask)
    assert views.views["odd_even"].shape == VIEW_SHAPES["odd_even"]


def test_multiview_model_respects_odd_even_symmetry_and_time_reversal():
    torch = pytest.importorskip("torch")
    from transiteye.classification.multiview_model import BRANCHES, MultiViewCNN, reverse_time

    torch.manual_seed(0)
    batch = {name: torch.randn(3, *shape) for name, shape in VIEW_SHAPES.items()}
    batch["scalars"] = torch.randn(3, len(SCALAR_NAMES))
    batch["scalars"][:, SCALAR_NAMES.index("secondary_phase")] = 0.3
    model = MultiViewCNN().eval()
    logits = model(batch)
    assert logits.shape == (3, 2)
    swapped = dict(batch)
    swapped["odd_even"] = batch["odd_even"][:, [2, 3, 0, 1]]
    assert torch.allclose(model(swapped), logits, atol=1e-5)
    reversed_batch = reverse_time(batch)
    assert torch.allclose(reversed_batch["scalars"][:, SCALAR_NAMES.index("secondary_phase")],
                          torch.full((3,), 0.7))
    assert torch.equal(reversed_batch["local"], batch["local"].flip(-1))
    for branch in BRANCHES:
        ablated = MultiViewCNN(branches=[name for name in BRANCHES if name != branch]).eval()
        assert ablated(batch).shape == (3, 2)
    signal_only = MultiViewCNN(stellar_scalars=False)
    assert signal_only.scalar_count < len(SCALAR_NAMES)
    with pytest.raises(ValueError):
        MultiViewCNN(branches=["nonexistent"])
