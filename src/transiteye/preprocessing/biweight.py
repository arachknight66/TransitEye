"""One definition of the sliding Tukey biweight trend, implemented identically on CPU and GPU.

Estimator ``transiteye_biweight_v1``
------------------------------------
For each cadence ``i`` in a contiguous segment, take every unmasked cadence ``k`` of the same
segment with ``|t_k - t_i| <= W/2`` (the window is truncated, not mirrored, at segment edges).
Starting from the window median ``m`` and median absolute deviation ``MAD``, iterate the Tukey
biweight location

    u_k = (f_k - c) / (C * MAD),   w_k = (1 - u_k^2)^2 for |u_k| < 1 else 0,
    c  <- c + sum(w_k (f_k - c)) / sum(w_k)

with ``C = 5`` until the step is below ``1e-6 * MAD`` (at most 100 steps). ``MAD == 0`` returns
the median; a window with no unmasked cadence returns the cadence's own flux.

This targets the converged fixed point of wotan's ``biweight`` with its default ``cval=5`` and
``FTOL=1e-6`` (measured agreement ~1e-5 relative away from segment edges; wotan accelerates the
iteration and its window boundary convention can include or exclude one edge cadence). The CPU path is a Numba loop; the CUDA path finds the median and MAD by
bisection over the window values (no fixed buffer, so no subsampling of long windows) and then
runs the same iteration. Both return exact data-valued order statistics, so CPU and GPU agree to
floating-point rounding.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

ESTIMATOR_ID = "transiteye_biweight_v1"
BIWEIGHT_C = 5.0
RELATIVE_TOLERANCE = 1e-6
MAX_ITERATIONS = 100


@njit(cache=True)
def _biweight_location(values: NDArray[np.float64]) -> float:  # pragma: no cover - numba
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    if mad <= 0.0:
        return median
    scale = BIWEIGHT_C * mad
    tolerance = RELATIVE_TOLERANCE * mad
    centre = median
    for _ in range(MAX_ITERATIONS):
        numerator = 0.0
        denominator = 0.0
        for value in values:
            u = (value - centre) / scale
            if abs(u) < 1.0:
                weight = (1.0 - u * u) ** 2
                numerator += weight * (value - centre)
                denominator += weight
        if denominator <= 0.0:
            break
        step = numerator / denominator
        centre += step
        if abs(step) < tolerance:
            break
    return centre


@njit(cache=True)
def _segment_trend(
    time: NDArray[np.float64],
    flux: NDArray[np.float64],
    mask: NDArray[np.bool_],
    half_window: float,
) -> NDArray[np.float64]:  # pragma: no cover - numba
    n = time.size
    trend = np.empty(n)
    buffer = np.empty(n)
    start = 0
    end = 0
    for i in range(n):
        while time[start] < time[i] - half_window:
            start += 1
        while end + 1 < n and time[end + 1] <= time[i] + half_window:
            end += 1
        count = 0
        for k in range(start, end + 1):
            if not mask[k]:
                buffer[count] = flux[k]
                count += 1
        if count == 0:
            trend[i] = flux[i]
        else:
            trend[i] = _biweight_location(buffer[:count])
    return trend


def biweight_trend_cpu(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    segment_slices: tuple[tuple[int, int], ...],
    window_days: float,
    mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Evaluate ``transiteye_biweight_v1`` on the CPU, segment by segment."""
    _validate(time_days, flux, window_days, mask)
    time = np.ascontiguousarray(time_days, dtype=np.float64)
    values = np.ascontiguousarray(flux, dtype=np.float64)
    excluded = (
        np.zeros(time.size, dtype=np.bool_)
        if mask is None
        else np.ascontiguousarray(mask, dtype=np.bool_)
    )
    trend = np.array(values, copy=True)
    for start, end in segment_slices:
        if end - start >= 1:
            trend[start:end] = _segment_trend(
                time[start:end], values[start:end], excluded[start:end], 0.5 * window_days
            )
    return trend


_CUDA_SOURCE = r"""
__device__ double order_statistic(const double* f, const bool* mask, int start, int end,
                                  double centre, bool absolute, int rank, double lo, double hi) {
    // Smallest data value v (of f or |f - centre|) with #{x <= v} >= rank, by bisection.
    for (int it = 0; it < 200 && hi > lo; ++it) {
        double mid = lo + 0.5 * (hi - lo);
        if (mid <= lo || mid >= hi) break;
        int count = 0;
        for (int k = start; k <= end; ++k) {
            if (mask[k]) continue;
            double x = absolute ? fabs(f[k] - centre) : f[k];
            if (x <= mid) ++count;
        }
        if (count >= rank) hi = mid; else lo = mid;
    }
    double best = -1.0e308;
    for (int k = start; k <= end; ++k) {
        if (mask[k]) continue;
        double x = absolute ? fabs(f[k] - centre) : f[k];
        if (x <= hi && x > best) best = x;
    }
    return best;
}

__device__ double median_of(const double* f, const bool* mask, int start, int end, int count,
                            double centre, bool absolute, double lo, double hi) {
    double upper = order_statistic(f, mask, start, end, centre, absolute, count / 2 + 1, lo, hi);
    if (count % 2 == 1) return upper;
    double lower = order_statistic(f, mask, start, end, centre, absolute, count / 2, lo, hi);
    return 0.5 * (lower + upper);
}

extern "C" __global__
void biweight_v1(const double* __restrict__ t, const double* __restrict__ f,
                 const bool* __restrict__ mask, double* __restrict__ trend,
                 int n, double half_window, double c_tuning, double rel_tol, int max_iter) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int start = i;
    while (start > 0 && t[start - 1] >= t[i] - half_window) start--;
    int end = i;
    while (end < n - 1 && t[end + 1] <= t[i] + half_window) end++;

    int count = 0;
    double lo = 1.0e308, hi = -1.0e308;
    for (int k = start; k <= end; ++k) {
        if (mask[k]) continue;
        ++count;
        lo = fmin(lo, f[k]);
        hi = fmax(hi, f[k]);
    }
    if (count == 0) { trend[i] = f[i]; return; }
    double median = median_of(f, mask, start, end, count, 0.0, false,
                              nextafter(lo, -1.0e308), hi);
    double spread = fmax(hi - median, median - lo);
    double mad = median_of(f, mask, start, end, count, median, true, -1.0, spread);
    if (mad <= 0.0) { trend[i] = median; return; }
    double scale = c_tuning * mad;
    double tolerance = rel_tol * mad;
    double centre = median;
    for (int it = 0; it < max_iter; ++it) {
        double num = 0.0, den = 0.0;
        for (int k = start; k <= end; ++k) {
            if (mask[k]) continue;
            double u = (f[k] - centre) / scale;
            if (fabs(u) < 1.0) {
                double w = (1.0 - u * u) * (1.0 - u * u);
                num += w * (f[k] - centre);
                den += w;
            }
        }
        if (den <= 0.0) break;
        double step = num / den;
        centre += step;
        if (fabs(step) < tolerance) break;
    }
    trend[i] = centre;
}
"""

_CUDA_KERNEL = None


def _cuda_kernel():  # pragma: no cover - requires CUDA
    global _CUDA_KERNEL
    if _CUDA_KERNEL is None:
        import cupy as cp

        _CUDA_KERNEL = cp.RawModule(code=_CUDA_SOURCE).get_function("biweight_v1")
    return _CUDA_KERNEL


def biweight_trend_cuda(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    segment_slices: tuple[tuple[int, int], ...],
    window_days: float,
    mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:  # pragma: no cover - requires CUDA
    """Evaluate ``transiteye_biweight_v1`` with one CUDA thread per cadence."""
    import cupy as cp

    _validate(time_days, flux, window_days, mask)
    kernel = _cuda_kernel()
    excluded = np.zeros(len(time_days), dtype=np.bool_) if mask is None else np.asarray(mask)
    trend = np.array(flux, dtype=np.float64, copy=True)
    for start, end in segment_slices:
        length = end - start
        if length < 1:
            continue
        t_gpu = cp.asarray(time_days[start:end], dtype=cp.float64)
        f_gpu = cp.asarray(flux[start:end], dtype=cp.float64)
        m_gpu = cp.asarray(excluded[start:end], dtype=cp.bool_)
        out = cp.empty_like(f_gpu)
        block = 128
        kernel(
            ((length + block - 1) // block,), (block,),
            (t_gpu, f_gpu, m_gpu, out, np.int32(length), np.float64(0.5 * window_days),
             np.float64(BIWEIGHT_C), np.float64(RELATIVE_TOLERANCE), np.int32(MAX_ITERATIONS)),
        )
        trend[start:end] = cp.asnumpy(out)
    return trend


def _validate(
    time_days: NDArray[np.float64],
    flux: NDArray[np.float64],
    window_days: float,
    mask: NDArray[np.bool_] | None,
) -> None:
    if len(time_days) != len(flux):
        raise ValueError("time_days and flux must have equal length.")
    if mask is not None and len(mask) != len(flux):
        raise ValueError("mask must match flux length.")
    if not np.isfinite(window_days) or window_days <= 0:
        raise ValueError("window_days must be finite and positive.")
