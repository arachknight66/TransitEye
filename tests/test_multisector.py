"""Joint search over sectors: signals, period ambiguity and lone dips, on simulated curves."""

import numpy as np
import pytest

from transiteye.detection.bls import circular_transit_duration_days
from transiteye.detection.multisector import (
    JointSearchSettings,
    _Events,
    bin_sectors,
    joint_search,
    period_grid,
)

SETTINGS = JointSearchSettings(min_period_days=2.0, max_period_days=60.0, max_signals=1)
NOISE = 5e-4


def _star(starts, period=None, epoch=0.0, depth=0.0, duration=0.15, noise=NOISE, dips=(), seed=1):
    rng = np.random.default_rng(seed)
    curves = []
    for start in starts:
        time = np.arange(start, start + 26.0, 10 / 1440)
        time = time[np.abs(time - start - 13.0) > 0.5]
        flux = 1.0 + rng.normal(0.0, noise, time.size)
        if period:
            flux -= depth * (np.abs((time - epoch + period / 2) % period - period / 2) < duration / 2)
        for centre, size in dips:
            flux -= size * (np.abs(time - centre) < duration / 2)
        curves.append((time, flux))
    return bin_sectors(curves, range(1, len(curves) + 1))


def test_grid_keeps_outer_events_inside_a_transit():
    baseline = 700.0
    periods = period_grid(baseline, 1.0, 50.0, density_gcc=5.0, oversample=3.0)
    assert periods[0] == pytest.approx(1.0) and periods[-1] == pytest.approx(50.0)
    drift = np.diff(periods) * baseline / periods[:-1]
    transit = np.array([circular_transit_duration_days(p, 5.0) for p in periods[:-1]])
    assert np.all(drift <= 1.05 * transit / 3.0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_events_in_different_sectors_add_up(seed):
    # Expected SNR 5.9 from the two events of one sector, too few for a signal, and about 10
    # from all three sectors.
    truth = {"period": 11.37, "epoch": 4.0, "depth": 4.5e-4, "seed": seed}
    single = joint_search(_star([0], **truth), SETTINGS)
    joint = joint_search(_star([0, 27, 200], **truth), SETTINGS)
    assert single.signals == ()
    (signal,) = joint.signals
    assert signal.period_days == pytest.approx(11.37, rel=1e-3)
    assert signal.sectors == (1, 2, 3)
    assert signal.depth == pytest.approx(4.5e-4, rel=0.35)
    assert any(p == pytest.approx(11.37, rel=1e-3) for p in signal.allowed_periods)


def test_events_across_gaps_list_every_allowed_period():
    # Events at days 10, 110 and 210; sectors of 26 days start at days 0, 100 and 200.
    data = _star([0, 100, 200], dips=((10.0, 4e-3), (110.0, 4e-3), (210.0, 4e-3)))
    (signal,) = joint_search(data, SETTINGS).signals
    expected = [100 / k for k in (6, 5, 4, 3, 2, 1)]
    assert signal.allowed_periods == pytest.approx(expected, rel=5e-3)
    assert signal.events == 3


def test_two_unrelated_dips_are_not_a_signal():
    data = _star([0, 100], dips=((10.0, 4e-3), (110.0, 4e-3)))
    assert joint_search(data, SETTINGS).signals == ()


def test_one_deep_dip_does_not_hide_a_planet():
    data = _star([0, 27, 200], period=11.37, epoch=4.0, depth=1.2e-3, dips=((208.0, 2e-2),))
    result = joint_search(data, SETTINGS)
    assert result.signals[0].period_days == pytest.approx(11.37, rel=1e-3)
    assert result.signals[0].depth == pytest.approx(1.2e-3, rel=0.2)


def test_deep_dip_on_top_of_a_transit_is_set_aside():
    # The transit at day 208.64 also carries a glitch 15 times deeper.
    data = _star([0, 27, 200], period=11.37, epoch=4.0, depth=1.2e-3, dips=((208.66, 2e-2),))
    result = joint_search(data, SETTINGS)
    assert [e.epoch_days for e in result.lone_events] == pytest.approx([208.66], abs=0.06)
    assert result.signals[0].depth == pytest.approx(1.2e-3, rel=0.2)


def test_white_noise_gives_no_signal():
    assert joint_search(_star([0, 27, 200], seed=5), SETTINGS).signals == ()


def test_noisy_sector_does_not_drown_a_quiet_one():
    quiet = _star([0, 27], period=6.1, epoch=2.0, depth=8e-4)
    noisy_curves = [(200 + np.arange(0, 26, 10 / 1440),
                     1 + np.random.default_rng(2).normal(0, 2e-2, 3744))]
    noisy = bin_sectors(noisy_curves, [3])
    assert noisy.weight.max() < 1e-2 * quiet.weight.max()


def test_empty_input_is_refused():
    with pytest.raises(ValueError, match="No sector"):
        bin_sectors([], [])


def test_one_spoilt_event_among_many_does_not_reject_a_period():
    dips, weights = np.full(28, 300e-6), np.full(28, 1.0 / (50e-6) ** 2)
    dips[21] = -260e-6
    spoilt = _Events(np.arange(28), dips * weights, weights)
    assert not spoilt.one_is_absent(2.5)
    halved = _Events(np.arange(28), np.where(np.arange(28) % 2, 0.0, 600e-6) * weights, weights)
    assert halved.one_is_absent(2.5)
