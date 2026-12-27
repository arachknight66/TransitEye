"""Box search of one star over several sectors at once, with every period the data allow.

Two transits per sector are not needed here: events in different sectors add up. Two problems do
not exist inside one sector and shape this module.

* Cost. A box of duration T folded over a baseline S loses its signal when the period is wrong by
  about T P / S. Astropy's grid takes the shortest duration for every period, which over years needs
  tens of millions of periods. For orbits around a star of one density the duty cycle T/P goes as
  f^(2/3), so a grid even in f^(1/3) is as fine as needed everywhere (Ofir 2014, A&A 561, A138).
* Gaps. Most of the baseline is unobserved, so several periods can explain the same events. The
  search therefore returns the whole set of allowed periods; the reported one is a convention.

The statistic is the box depth over its white-noise error with one error per sector, measured on
ten-minute bins. It is not a significance: correlated noise raises it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import NDArray

from transiteye.detection.bls import circular_transit_duration_days

Array = NDArray[np.float64]
LOWEST_DENSITY_GCC = 0.1  # sets the longest duration at each period, as in the one-sector search


@dataclass(frozen=True, slots=True)
class JointSearchSettings:
    """Fixed choices of the joint search. The thresholds are provisional until PLAN freezes them."""

    min_period_days: float = 0.5
    max_period_days: float = 100.0
    min_duration_hours: float = 0.5
    max_duration_hours: float = 12.0
    grid_density_gcc: float = 5.0  # a dense dwarf: its short transits need the finest grid
    oversample: float = 3.0
    bin_minutes: float = 10.0
    snr_threshold: float = 7.0
    # The events must still give this SNR once the strongest is dropped; otherwise the strongest is
    # a lone dip, which is set aside so that it cannot hide a repeating signal.
    minimum_snr_without_strongest: float = 4.0
    max_lone_events: int = 5
    max_signals: int = 3
    alias_delta_snr_squared: float = 16.0


@dataclass(frozen=True, slots=True)
class BinnedSectors:
    """Detrended flux of all sectors as dips below one, in bins that never span two sectors."""

    time_days: Array
    dip: Array
    weight: Array  # inverse variance of a bin
    sector: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Bands:
    """The same bins from fluxes detrended with different windows, shortest window first.

    ``limits[i]`` is the longest transit in days that version i leaves intact; the last version
    serves every longer one. A period uses the first version that is safe for its longest transit.
    """

    limits: tuple[float, ...]
    data: tuple[BinnedSectors, ...]

    def index(self, longest: Array) -> NDArray[np.int64]:
        chosen = np.searchsorted(np.asarray(self.limits) + 1e-9, longest)
        return np.asarray(np.minimum(chosen, len(self.data) - 1), dtype=np.int64)

    def at(self, period: float, settings: JointSearchSettings) -> BinnedSectors:
        return self.data[int(self.index(longest_duration_days(np.array([period]), settings))[0])]

    def without(self, hit: NDArray[np.bool_]) -> Bands:
        return Bands(self.limits, tuple(_without(d, hit) for d in self.data))


@dataclass(frozen=True, slots=True)
class LoneEvent:
    epoch_days: float
    duration_days: float
    snr: float


@dataclass(frozen=True, slots=True)
class JointSignal:
    """One repeating signal. ``allowed_periods`` holds every period the data cannot rule out."""

    period_days: float
    epoch_days: float
    duration_days: float
    depth: float
    snr: float
    snr_without_strongest: float
    events: int
    sectors: tuple[int, ...]
    allowed_periods: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class JointSearch:
    signals: tuple[JointSignal, ...]
    lone_events: tuple[LoneEvent, ...]
    periods: Array
    snr: Array  # periodogram of the first search


def bin_sectors(curves: Sequence[tuple[Array, Array]], sectors: Sequence[int],
                bin_minutes: float = 10.0) -> BinnedSectors:
    """Bin each sector's (time, detrended flux) and weight it by its own robust bin scatter."""
    width = bin_minutes / 1440.0
    times, dips, weights, labels = [], [], [], []
    for (time, flux), sector in zip(curves, sectors, strict=True):
        good = np.isfinite(time) & np.isfinite(flux)
        time, flux = np.asarray(time[good], float), np.asarray(flux[good], float)
        if time.size < 2:
            continue
        index = ((time - time.min()) / width).astype(np.int64)
        count = np.bincount(index)
        used = count > 0
        dip = 1.0 - np.bincount(index, flux)[used] / count[used]
        filled = count[used] / np.median(count[used])
        full = dip[filled >= 0.8]
        sigma = 1.4826 * float(np.median(np.abs(full - np.median(full))))
        if not sigma > 0:
            continue
        times.append(np.bincount(index, time)[used] / count[used])
        dips.append(dip - np.median(full))
        weights.append(np.minimum(filled, 1.0) / sigma**2)
        labels.append(np.full(dip.size, sector, dtype=np.int64))
    if not times:
        raise ValueError("No sector holds enough valid cadences for a joint search.")
    order = np.argsort(np.concatenate(times), kind="stable")
    return BinnedSectors(*(np.concatenate(part)[order] for part in (times, dips, weights, labels)))


def period_grid(baseline_days: float, min_period: float, max_period: float,
                density_gcc: float = 5.0, oversample: float = 3.0) -> Array:
    """Ascending periods, even in f^(1/3): neighbours drift by T/oversample over the baseline."""
    if not (0 < min_period < max_period and baseline_days > 0 and oversample > 0):
        raise ValueError("Need 0 < min_period < max_period, a baseline and an oversampling.")
    reference = 10.0
    duty = circular_transit_duration_days(reference, density_gcc) / reference
    step = duty * reference ** (2.0 / 3.0) / (3.0 * baseline_days * oversample)
    low, high = max_period ** (-1.0 / 3.0), min_period ** (-1.0 / 3.0)
    roots = np.linspace(high, low, max(2, math.ceil((high - low) / step) + 1))
    periods: Array = roots**-3.0
    return periods


@njit(cache=True, nogil=True)
def _fold(time: Array, dip: Array, weight: Array, periods: Array,  # pragma: no cover - numba
          longest: Array, shortest: float, bin_days: float,
          ) -> tuple[Array, Array, Array]:
    """Best box SNR, epoch and duration at every period, counting only boxes with two events."""
    total = weight.sum()
    dip = dip - (weight * dip).sum() / total
    snrs, epochs, widths = np.zeros(periods.size), np.zeros(periods.size), np.zeros(periods.size)
    most = int(periods.max() / bin_days) + 2
    s, w = np.zeros(2 * most + 1), np.zeros(2 * most + 1)
    first, last = np.zeros(most, np.int64), np.zeros(most, np.int64)
    origin = time[0]
    for k in range(periods.size):
        period = periods[k]
        n = max(int(period / bin_days), 4)
        size = period / n
        s[: 2 * n + 1] = 0.0
        w[: 2 * n + 1] = 0.0
        first[:n] = 1 << 60
        last[:n] = -1
        for i in range(time.size):
            cycles = (time[i] - origin) / period
            cycle = int(cycles)
            b = min(int((cycles - cycle) * n), n - 1)
            s[b + 1] += weight[i] * dip[i]
            w[b + 1] += weight[i]
            first[b] = min(first[b], cycle)
            last[b] = max(last[b], cycle)
        for b in range(n):
            s[n + b + 1], w[n + b + 1] = s[b + 1], w[b + 1]
        for b in range(2 * n):
            s[b + 1] += s[b]
            w[b + 1] += w[b]
        best, width = 0.0, max(int(round(shortest / size)), 1)
        limit = min(max(int(longest[k] / size + 0.5), width), n // 4)
        while width <= limit:
            for b in range(n):
                inside = w[b + width] - w[b]
                if inside <= 0.0 or inside >= total:
                    continue
                value = (s[b + width] - s[b]) / math.sqrt(inside * (1.0 - inside / total))
                if value <= best:
                    continue
                low, high = 1 << 60, -1
                for j in range(b, b + width):
                    # Past the end of the phase axis the same event has the next cycle number.
                    wrap = 1 if j >= n else 0
                    if last[j - wrap * n] >= 0:
                        low = min(low, first[j - wrap * n] - wrap)
                        high = max(high, last[j - wrap * n] - wrap)
                if high > low:
                    best = value
                    epochs[k] = origin + (b + 0.5 * width) * size
                    widths[k] = width * size
            width = max(width + 1, int(width * 1.3))
        snrs[k] = best
    return snrs, epochs, widths


@njit(cache=True, nogil=True)
def _refine(time: Array, dip: Array, weight: Array, periods: Array,  # pragma: no cover - numba
            epochs: Array, durations: Array) -> tuple[float, float, float, float]:
    """Best (SNR, period, epoch, duration) over a small grid, on unfolded bins."""
    total = weight.sum()
    mean = (weight * dip).sum() / total
    top = (-1.0, periods[0], epochs[0], durations[0])
    widest = 0.5 * durations.max()
    for period in periods:
        for epoch in epochs:
            s, w = np.zeros(durations.size), np.zeros(durations.size)
            for i in range(time.size):
                x = (time[i] - epoch) / period
                offset = abs(x - np.floor(x + 0.5)) * period
                if offset > widest:
                    continue
                for d in range(durations.size):
                    if offset <= 0.5 * durations[d]:
                        s[d] += weight[i] * (dip[i] - mean)
                        w[d] += weight[i]
            for d in range(durations.size):
                if 0.0 < w[d] < total:
                    value = s[d] / math.sqrt(w[d] * (1.0 - w[d] / total))
                    if value > top[0]:
                        top = (value, period, epoch, durations[d])
    return top


def longest_duration_days(periods: Array, settings: JointSearchSettings) -> Array:
    cap = settings.max_duration_hours / 24.0
    return np.array([min(cap, 0.25 * p, 1.3 * circular_transit_duration_days(p, LOWEST_DENSITY_GCC))
                     for p in periods])


def joint_periodogram(bands: Bands, periods: Array, settings: JointSearchSettings,
                      workers: int | None = None) -> tuple[Array, Array, Array]:
    """SNR, epoch and duration of the best box with at least two observed events, per period."""
    longest = longest_duration_days(periods, settings)
    # Threads share the arrays, and the compiled loop does not hold the interpreter lock.
    chosen = bands.index(longest)
    parts = [(bands.data[b], np.flatnonzero(chosen == b)[i:i + 4096])
             for b in range(len(bands.data)) for i in range(0, np.count_nonzero(chosen == b), 4096)]
    with ThreadPoolExecutor(max_workers=workers or os.cpu_count() or 1) as pool:
        done = list(pool.map(lambda part: _fold(
            part[0].time_days, part[0].dip, part[0].weight, periods[part[1]], longest[part[1]],
            settings.min_duration_hours / 24.0, settings.bin_minutes / 1440.0), parts))
    snrs, epochs, durations = (np.concatenate(values) for values in zip(*done, strict=True))
    return snrs, epochs, durations


def _event_sums(data: BinnedSectors, period: float, epoch: float, duration: float
                ) -> tuple[NDArray[np.int64], Array, Array]:
    """Cycle numbers with data inside the box, and each one's weighted dip and weight."""
    cycle = np.round((data.time_days - epoch) / period).astype(np.int64)
    inside = np.abs(data.time_days - epoch - cycle * period) <= 0.5 * duration
    cycles, index = np.unique(cycle[inside], return_inverse=True)
    weight = data.weight[inside]
    mean = float(np.average(data.dip, weights=data.weight))
    return (cycles, np.bincount(index, weight * (data.dip[inside] - mean), cycles.size),
            np.bincount(index, weight, cycles.size))


def box_depth(data: BinnedSectors, period: float, epoch: float, duration: float) -> float:
    _, dips, weights = _event_sums(data, period, epoch, duration)
    return float(dips.sum() / weights.sum()) if weights.size else 0.0


def refine_signal(data: BinnedSectors, period: float, epoch: float, duration: float,
             settings: JointSearchSettings) -> tuple[float, float, float, float]:
    """Sharpen a grid peak; the epoch moves to the middle of the data, where it is best known."""
    baseline = float(np.ptp(data.time_days))
    middle = 0.5 * float(data.time_days[0] + data.time_days[-1])
    epoch += round((middle - epoch) / period) * period
    shift = duration * period / baseline  # moves the outermost events by half a duration
    shortest = settings.min_duration_hours / 24.0
    longest = float(longest_duration_days(np.array([period]), settings)[0])
    snr = 0.0
    for scale in (1.0, 0.3, 0.1):
        spans = np.clip(duration * np.linspace(1 - 0.5 * scale, 1 + 0.5 * scale, 7),
                        shortest, max(longest, shortest))
        snr, period, epoch, duration = _refine(
            data.time_days, data.dip, data.weight,
            period + scale * shift * np.linspace(-1, 1, 15),
            epoch + scale * duration * np.linspace(-0.6, 0.6, 13), np.unique(spans))
    return snr, period, epoch, duration


def _without(data: BinnedSectors, hit: NDArray[np.bool_]) -> BinnedSectors:
    return BinnedSectors(data.time_days[~hit], data.dip[~hit], data.weight[~hit],
                         data.sector[~hit])


def _same_ephemeris(first: float, second: float, duration: float, baseline: float) -> bool:
    """Whether two periods keep the outermost events within half a duration of each other."""
    return abs(first - second) * baseline / min(first, second) <= 0.5 * duration


def allowed_periods(bands: Bands, best: tuple[float, float, float, float],
                    periods: Array, snrs: Array, epochs: Array, durations: Array,
                    settings: JointSearchSettings) -> tuple[float, ...]:
    """Every period whose best box explains the data nearly as well as the reported one.

    Inside the searched range these are the other peaks of the periodogram, so any ratio is
    covered (1/2, 2/3, 3/2, one cycle more over a long gap). Beyond the range they are multiples
    of the period that still pass through every observed event.
    """
    snr, period, epoch, duration = best
    baseline = float(np.ptp(bands.data[0].time_days))
    floor = math.sqrt(max(snr**2 - settings.alias_delta_snr_squared, 0.0))
    found = [period]
    peak = np.r_[True, snrs[1:] >= snrs[:-1]] & np.r_[snrs[:-1] >= snrs[1:], True]
    # A grid point can miss the top of its peak, so start lower and judge the refined value.
    for k in sorted(np.flatnonzero(peak & (snrs >= 0.85 * floor)), key=lambda i: -snrs[i]):
        if any(_same_ephemeris(periods[k], p, duration, baseline) for p in found):
            continue
        data = bands.at(periods[k], settings)
        value, other, start, length = refine_signal(data, periods[k], epochs[k], durations[k], settings)
        cycles, dips, weights = _event_sums(data, other, start, length)
        if value < floor or cycles.size < 2 or not _same_events(data, best, other, start, length):
            continue
        if not any(_same_ephemeris(other, p, duration, baseline) for p in found):
            found.append(other)
    cycles, _, _ = _event_sums(bands.at(period, settings), period, epoch, duration)
    common = math.gcd(*(int(c - cycles[0]) for c in cycles[1:])) if cycles.size > 1 else 1
    found += [period * common / k for k in range(1, common)
              if period * common / k > settings.max_period_days]
    return tuple(sorted(found))


def _same_events(data: BinnedSectors, best: tuple[float, float, float, float],
                 period: float, epoch: float, duration: float) -> bool:
    """Whether another ephemeris is built on the same dips, rather than on a different signal."""
    def inside(p: float, t0: float, d: float) -> NDArray[np.bool_]:
        x = (data.time_days - t0) / p
        return np.asarray(np.abs(x - np.round(x)) * p <= 0.5 * d)

    _, p, t0, d = best
    own, other = inside(p, t0, d), inside(period, epoch, duration)
    signal = data.weight * data.dip
    return float(signal[own & other].sum()) >= 0.5 * float(signal[other].sum())


def joint_search(data: BinnedSectors | Bands, settings: JointSearchSettings | None = None,
                 workers: int | None = None) -> JointSearch:
    """Find repeating signals over all sectors, strongest first."""
    settings = settings or JointSearchSettings()
    bands = data if isinstance(data, Bands) else Bands((math.inf,), (data,))
    baseline = float(np.ptp(bands.data[0].time_days))
    longest = min(settings.max_period_days, baseline)
    if longest <= settings.min_period_days:
        raise ValueError("The baseline is shorter than the shortest period.")
    periods = period_grid(baseline, settings.min_period_days, longest,
                          settings.grid_density_gcc, settings.oversample)
    signals: list[JointSignal] = []
    lone: list[LoneEvent] = []
    kept: Array | None = None
    while len(signals) < settings.max_signals:
        snrs, epochs, durations = joint_periodogram(bands, periods, settings, workers)
        kept = snrs if kept is None else kept
        k = int(np.argmax(snrs))
        if snrs[k] < 0.85 * settings.snr_threshold:
            break
        data = bands.at(periods[k], settings)
        best = refine_signal(data, periods[k], epochs[k], durations[k], settings)
        snr, period, epoch, duration = best
        if snr < settings.snr_threshold:
            break
        cycles, dips, weights = _event_sums(data, period, epoch, duration)
        single = dips / np.sqrt(weights)
        strongest = int(np.argmax(single))
        rest = np.arange(cycles.size) != strongest
        remaining = float(dips[rest].sum() / math.sqrt(weights[rest].sum())) if rest.any() else 0.0
        if remaining < settings.minimum_snr_without_strongest:
            if len(lone) == settings.max_lone_events:
                break
            centre = epoch + cycles[strongest] * period
            lone.append(LoneEvent(float(centre), duration, float(single[strongest])))
            bands = bands.without(np.abs(data.time_days - centre) <= 0.75 * duration)
            continue
        offset = (data.time_days - epoch) / period
        hit = np.abs(offset - np.round(offset)) * period <= 0.5 * duration
        signals.append(JointSignal(
            float(period), float(epoch), float(duration), float(dips.sum() / weights.sum()),
            float(snr), remaining, int(cycles.size),
            tuple(int(s) for s in np.unique(data.sector[hit])),
            allowed_periods(bands, best, periods, snrs, epochs, durations, settings)))
        bands = bands.without(np.abs(offset - np.round(offset)) * period <= 0.75 * duration)
    return JointSearch(tuple(signals), tuple(lone), periods, kept if kept is not None else periods * 0)
