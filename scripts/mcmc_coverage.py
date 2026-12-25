"""Simulation-based coverage test of the MCMC transit posterior (completeness plan, Phase 4).

Each trial draws a planet (P log-uniform 1-10 d, Rp log-uniform 2-12 Earth radii, b uniform
0-0.8) around a Sun-like star, injects it into white noise (500 ppm per 2-minute cadence, 27 d),
starts the sampler from search-like perturbed values, and records whether the truth lies inside the
68% and 95% equal-tailed and highest-posterior-density (HPD) credible intervals of P, T0, k, b,
T14 and rho*. For a calibrated
posterior the coverage fractions are consistent with 0.68 and 0.95 (Wilson intervals).
Trials are resumable (JSONL) and seeded per trial index.

    uv run python scripts/mcmc_coverage.py --out coverage.jsonl --trials 100 --workers 4
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import norm

from transiteye.characterization.mcmc import McmcSettings, sample_transit
from transiteye.evaluation.completeness import wilson_interval
from transiteye.evaluation.physical_injection import (
    Host,
    PlanetInjection,
    stellar_density_gcc,
    transit_model,
)

SUN = Host(1.0, stellar_density_gcc(1.0, mass_msun=1.0), (0.38, 0.21))
NOISE = 5e-4
EXPOSURE = 2.0 / 1440.0
GATED = ("period", "t0", "k", "b", "rho_star")  # PLAN, Phase 4 (a)
NAMES = ("period", "t0", "k", "b", "duration_hours", "rho_star")


def _red(rng: np.random.Generator, size: int, ratio: float, shape: str) -> np.ndarray:
    """Correlated noise of ``ratio`` x the white amplitude on a timescale of about an hour.

    "exponential" is the process the fit assumes. "smooth" is white noise under a Gaussian filter
    (sigma 0.8 h): no power at short lags, so the fitted model is wrong by construction.
    """
    if shape == "exponential":
        from scipy.signal import lfilter

        phi = math.exp(-EXPOSURE / 0.05)
        unit = lfilter([math.sqrt(1 - phi * phi)], [1, -phi], rng.normal(size=size))
    else:
        from scipy.ndimage import gaussian_filter1d

        unit = gaussian_filter1d(rng.normal(size=size), 0.8 / 24.0 / EXPOSURE)
        unit = unit / np.std(unit)
    return ratio * NOISE * unit


def trial(index: int, red: float = 0.0, correct: bool = True, shape: str = "exponential") -> dict:
    rng = np.random.default_rng([20261213, index])
    period = float(np.exp(rng.uniform(math.log(1.0), math.log(10.0))))
    radius = float(np.exp(rng.uniform(math.log(2.0), math.log(12.0))))
    b = float(rng.uniform(0.0, 0.8))
    epoch = float(rng.uniform(0.0, period))
    time = np.arange(0.0, 27.0, EXPOSURE)
    planet = PlanetInjection(period, epoch, radius, b)
    model, geometry = transit_model(time, planet, SUN, EXPOSURE)
    flux = model + rng.normal(0.0, NOISE, time.size)
    if red > 0:  # a separate stream, so white-noise trials are unchanged
        flux = flux + _red(np.random.default_rng([20261223, index]), time.size, red, shape)
    in_transit = model < 1
    snr = float(np.mean(1 - model[in_transit]) * math.sqrt(in_transit.sum()) / NOISE)
    result = sample_transit(
        time, flux, np.full(time.size, NOISE),
        period=period * (1 + rng.normal(0, 3e-4)), epoch=epoch + rng.normal(0, 0.005),
        duration_hours=geometry.duration_hours * rng.uniform(0.8, 1.2),
        depth=float(1 - model.min()), exposure_days=EXPOSURE,
        settings=McmcSettings(seed=index, max_steps=60000, red_noise=correct),
    )
    cycle = round((result.summary["t0"][2] - epoch) / period)
    truth = {"period": period, "t0": epoch + cycle * period, "k": geometry.radius_ratio, "b": b,
             "duration_hours": geometry.duration_hours, "rho_star": SUN.density_gcc}
    inside, inside_hpd = {}, {}
    for name in NAMES:
        q, h = result.summary[name], result.hpd[name]
        inside[name] = {"68": bool(q[1] <= truth[name] <= q[3]),
                        "95": bool(q[0] <= truth[name] <= q[4])}
        inside_hpd[name] = {"68": bool(h[0] <= truth[name] <= h[1]),
                            "95": bool(h[2] <= truth[name] <= h[3])}
    return {"index": index, "period": period, "radius_rearth": radius, "b": b, "snr": snr,
            "converged": result.converged, "steps": result.steps,
            "tau_max": max(result.tau.values()), "inside": inside, "inside_hpd": inside_hpd,
            "flags": list(result.flags), "noise": result.noise}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start", type=int, default=0,
                        help="first trial index (lets two machines split the trial range)")
    parser.add_argument("--red", type=float, default=0.0,
                        help="add correlated noise of this amplitude relative to the white noise")
    parser.add_argument("--red-shape", choices=("exponential", "smooth"), default="exponential")
    parser.add_argument("--no-correction", action="store_true",
                        help="sample with the uncorrected white-noise likelihood")
    parser.add_argument("--checks", type=int, default=1,
                        help="number of simultaneous checks in the pass rule; the Wilson intervals "
                             "then have a joint error rate of 5%% (Bonferroni)")
    args = parser.parse_args()
    z = float(norm.isf(0.025 / args.checks))
    done = set()
    if args.out.exists():
        done = {json.loads(line)["index"] for line in args.out.read_text().splitlines() if line}
    todo = [i for i in range(args.start, args.trials) if i not in done]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a") as stream:
        # Written as each trial finishes, so an interrupted run loses at most the running trials.
        for future in as_completed([
                pool.submit(trial, index, args.red, not args.no_correction, args.red_shape)
                for index in todo]):
            stream.write(json.dumps(future.result()) + "\n")
            stream.flush()
    rows = [json.loads(line) for line in args.out.read_text().splitlines() if line]
    converged = [r for r in rows if r["converged"]]
    report = {"trials": len(rows), "converged": len(converged)}
    for kind in ("inside", "inside_hpd"):
        rows_k = [r for r in converged if kind in r]
        n = len(rows_k)
        for name in NAMES:
            for level in ("68", "95"):
                k = sum(r[kind][name][level] for r in rows_k)
                report[f"{kind}.{name}_{level}"] = {"coverage": k / n if n else None,
                                                    "wilson": wilson_interval(k, n, z)}
    failed = [f"{name}_{level}" for name in GATED for level, target in (("68", 0.68), ("95", 0.95))
              if not (report[f"inside_hpd.{name}_{level}"]["wilson"][0] <= target
                      <= report[f"inside_hpd.{name}_{level}"]["wilson"][1])]
    report |= {"wilson_z": z, "failed_checks": failed, "passes": not failed}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
