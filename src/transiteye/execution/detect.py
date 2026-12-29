"""End-to-end detection tool: light curves -> blind search -> vetting -> MCMC -> HTML report.

``detect_target`` is what ``transiteye detect`` runs. Each sector is searched on its own. With
``DetectSettings.joint`` all sectors are also searched together (``detection.multisector``); that is
an option until its recovery and false alarms are measured (PLAN, Phase 4). Every candidate that survives the search is vetted with the diagnostics the service
already computes (odd/even depth, secondary eclipse, centroid offset, stellar density), its transit
posterior is sampled with emcee when its detection SNR clears ``mcmc_snr_threshold``, and its
period and radius are placed on an injection-recovery completeness map: the packaged map v3, or
another one when supplied. The packaged map is used only for the search settings it was measured with.

The report never calls a candidate a planet. Passing every vetting test is necessary, not
sufficient: blends, background eclipsing binaries and instrumental signals can pass all of them.
"""

from __future__ import annotations

import base64
import html
import io
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from transiteye.characterization.mcmc import (
    GRAZING_FLAG,
    MISFIT_FLAG,
    McmcResult,
    McmcSettings,
    sample_transit,
)
from transiteye.config import AppConfig
from transiteye.data import COMPLETENESS_PATH, settings_differing_from_map
from transiteye.detection.combine import JOINT_FLOOR, JOINT_SNR, TOLERANCE, combined_signals
from transiteye.domain.models import (
    AnalysisResult,
    AnalysisSettings,
    Candidate,
    LightCurve,
    as_jsonable,
)
from transiteye.execution.service import analyze_light_curve
from transiteye.reporting.bundles import read_result_bundle

logger = logging.getLogger(__name__)

REPORT_SCHEMA_VERSION = "1"
DISCLAIMER = (
    "A TransitEye candidate is a periodic dimming that survived a blind search and automated "
    "vetting. It is not a confirmed planet. Confirmation needs independent evidence such as "
    "radial velocities, multi-colour transits, high-resolution imaging, or statistical "
    "validation that models every astrophysical false-positive scenario."
)

INTERVAL_NOTE = (
    "The intervals are approximate. In simulations the 68% ranges held the true value 64-76% of "
    "the time. A first test failed narrowly; a second one, with 600 new planets and a rule that "
    "allows for 20 checks at once, passed."
)
SENSITIVITY_NOTE = (
    "Calculated for this light curve from the star's own noise, gaps, radius and density, and from "
    "the recovery of planets injected into other stars. It assumes a circular orbit that transits "
    "the star, not at its very edge, and it covers the search alone: vetting can still reject a "
    "planet that was found. A planet with a longer period than the search covers can still be found, "
    "but at a half or a third of its period. An error in the catalogue's stellar radius shifts every planet radius "
    "here by the same factor. Tested once on 494 known planets around 421 stars not used before: 29.2 "
    "+/- 3.1 finds were predicted and 29 were made. Few planets could be found around the noisiest of "
    "those stars, so the calculation is less well tested there."
)

# Vetting thresholds. Each is a Gaussian-equivalent z (or SNR) beyond which the statistic is
# inconsistent, at roughly the 3-sigma level, with a planet transiting the catalogue target.
ODD_EVEN_Z_LIMIT = 3.0
SECONDARY_SNR_LIMIT = 7.1  # same white-noise detection threshold that a primary would need
CENTROID_Z_LIMIT = 3.0
DENSITY_Z_LIMIT = 3.0
# A dip far too long for the star (negative z) is the mark of slow variability, so that side is
# stricter. Chosen on design stars only (PLAN, Phase 3).
DENSITY_Z_MINIMUM = -2.0
# Below this SNR against the star's own correlated noise a dip cannot be told from variability,
# so the candidate is reported as not fully vetted rather than rejected.
RED_NOISE_SNR_MINIMUM = 5.0
# The same for the dip against the spread of box depths at every other phase of its own period. A
# star that varies at the candidate's period has comparable dips all around the orbit.
PHASE_SNR_MINIMUM = 4.5
MAX_PLANET_RADIUS_REARTH = 22.4  # 2 R_Jupiter: larger companions are stellar


@dataclass(frozen=True, slots=True)
class DetectSettings:
    """Options of the end-to-end tool that are not analysis settings."""

    mcmc: McmcSettings = field(default_factory=McmcSettings)
    mcmc_snr_threshold: float = 7.0
    completeness_path: Path | None = COMPLETENESS_PATH  # None: report no completeness
    joint: bool = False  # also search all sectors together


@dataclass(frozen=True, slots=True)
class VettingVerdict:
    """Outcome of each vetting test: True passed, False failed, None not computed."""

    odd_even: bool | None
    secondary: bool | None
    centroid: bool | None
    stellar_density: bool | None
    radius: bool | None
    fit_at_bound: bool
    notes: tuple[str, ...]
    above_red_noise: bool | None = None
    above_phase_spread: bool | None = None
    period_ambiguous: bool = False

    @property
    def failed(self) -> tuple[str, ...]:
        names = ("odd_even", "secondary", "centroid", "stellar_density", "radius")
        return tuple(name for name in names if getattr(self, name) is False)

    @property
    def status(self) -> str:
        # These two tests hold only for the period they were made at, and another one is possible.
        period_only = self.period_ambiguous and set(self.failed) <= {"odd_even", "stellar_density"}
        if self.failed and period_only:
            return "insufficient_vetting"
        if self.failed:
            return "likely_false_positive"
        # Without a radius nothing separates a planet from a star that eclipses.
        if any(getattr(self, n) is None for n in ("odd_even", "secondary", "radius")):
            return "insufficient_vetting"
        if self.above_red_noise is False or self.above_phase_spread is False:
            return "insufficient_vetting"
        return "candidate"


def phase_snr(candidate: Candidate) -> float | None:
    """Depth over the phase-to-phase spread that the secondary search measured."""
    depth, snr = candidate.secondary_depth_ppm, candidate.secondary_snr
    if candidate.depth_ppm is None or not depth or not snr:
        return None
    value = candidate.depth_ppm * snr / depth
    return value if math.isfinite(value) else None


def vet_candidate(candidate: Candidate, radius_rearth: float | None) -> VettingVerdict:
    """Apply the fixed vetting thresholds to the service's diagnostics."""
    notes: list[str] = []

    def _limit(value: float | None, limit: float, label: str) -> bool | None:
        if value is None or not math.isfinite(value):
            notes.append(f"{label}: not computed")
            return None
        passed = abs(value) < limit
        notes.append(f"{label}: {value:+.2f} (limit {limit:g}) -> {'pass' if passed else 'FAIL'}")
        return passed

    odd_even = _limit(candidate.odd_even_depth_z, ODD_EVEN_Z_LIMIT, "odd/even depth z")
    secondary = _limit(candidate.secondary_snr, SECONDARY_SNR_LIMIT, "secondary eclipse SNR")
    centroid = _limit(candidate.centroid_shift_z, CENTROID_Z_LIMIT, "centroid shift z")
    density = _limit(candidate.stellar_density_z, DENSITY_Z_LIMIT, "stellar density z")
    if density and candidate.stellar_density_z <= DENSITY_Z_MINIMUM:
        density = False
        notes[-1] = (f"stellar density z: {candidate.stellar_density_z:+.2f} (minimum "
                     f"{DENSITY_Z_MINIMUM:g}) -> FAIL: the dip lasts too long for this star")
    radius_ok: bool | None = None
    if radius_rearth is not None and math.isfinite(radius_rearth):
        radius_ok = radius_rearth < MAX_PLANET_RADIUS_REARTH
        notes.append(f"companion radius {radius_rearth:.2f} R_earth "
                     f"(limit {MAX_PLANET_RADIUS_REARTH:g}) -> {'pass' if radius_ok else 'FAIL'}")
    else:
        notes.append("companion radius: not computed (no catalogue stellar radius)")
    at_bound = "fit_at_bound" in candidate.flags
    if at_bound:
        notes.append("trapezoid fit ended on a parameter bound: fitted values are bound-limited")
    above: bool | None = None
    red = candidate.red_noise_snr
    if red is not None and math.isfinite(red):
        above = red >= RED_NOISE_SNR_MINIMUM
        notes.append(f"SNR against correlated noise: {red:.2f} (minimum {RED_NOISE_SNR_MINIMUM:g})"
                     f" -> {'pass' if above else 'too low to tell from variability'}")
    distinct: bool | None = None
    spread = phase_snr(candidate)
    if spread is not None:
        distinct = spread >= PHASE_SNR_MINIMUM
        notes.append(f"dip against the other phases: {spread:.2f} (minimum {PHASE_SNR_MINIMUM:g})"
                     f" -> {'pass' if distinct else 'too low to tell from variability'}")
    ambiguous = "period_ambiguous" in candidate.flags
    if ambiguous:
        notes.append(f"period not unique: {len(candidate.aliases_days)} other periods fit the same "
                     "dips, and the tests were made at the reported one only")
    return VettingVerdict(odd_even, secondary, centroid, density, radius_ok, at_bound,
                          tuple(notes), above, distinct, ambiguous)


def completeness_at(summary: Mapping[str, Any] | None, period_days: float | None,
                    radius_rearth: float | None) -> dict[str, Any] | None:
    """Recovery fraction of the completeness-map cell holding (period, radius), if any."""
    if summary is None or period_days is None or radius_rearth is None:
        return None
    for cell in summary.get("cells", ()):
        p_lo, p_hi = cell["period_days"]
        r_lo, r_hi = cell["radius_rearth"]
        if p_lo <= period_days < p_hi and r_lo <= radius_rearth < r_hi:
            return {"fraction": cell["fraction"], "wilson68": cell["wilson68"],
                    "counted": cell["counted"], "period_days": [p_lo, p_hi],
                    "radius_rearth": [r_lo, r_hi]}
    return {"fraction": None, "note": "outside the completeness grid"}


MATCHED_NOISE_RATIO = 1.5
MATCHED_MIN_TRIALS = 10


def load_completeness(path: Path) -> dict[str, Any]:
    """The map summary and the per-trial records that ``matched_completeness`` needs.

    The records come from ``matched_trials.json`` (the packaged map) or from a run's own substrate
    and trials. Without either, only the all-star fraction can be given.
    """
    from transiteye.evaluation.completeness import _read_jsonl

    summary = json.loads(path.read_text(encoding="utf-8"))
    packaged = path.parent / "matched_trials.json"
    substrate, trials = path.parent / "substrate.json", path.parent / "trials"
    if packaged.is_file():
        summary["matched_trials"] = [
            (i, j, scale, bool(hit))
            for i, j, scale, hit in json.loads(packaged.read_text(encoding="utf-8"))["trials"]]
    elif substrate.is_file() and trials.is_dir():
        hosts = json.loads(substrate.read_text(encoding="utf-8"))["hosts"]
        scale = {h["host_id"]: h["radius_rsun"] ** 2 * h["noise_ppm"] for h in hosts}
        summary["matched_trials"] = [
            (t["period_bin"], t["radius_bin"], scale[t["host_id"]], bool(t["recovered"]))
            for t in _read_jsonl(sorted(trials.glob("*.jsonl")))
            if t.get("failure") is None and not t.get("excluded") and t["host_id"] in scale]
    return summary


def resolve_completeness(path: Path | None, settings: AnalysisSettings
                         ) -> tuple[dict[str, Any] | None, str | None]:
    """The map to quote, or the reason why none applies to this search."""
    if path is None:
        return None, "No completeness map was supplied."
    if path == COMPLETENESS_PATH:
        differing = settings_differing_from_map(settings)
        if differing:
            return None, ("The packaged completeness map was measured with other search settings "
                          f"({', '.join(differing)}).")
    return load_completeness(path), None


def matched_completeness(summary: Mapping[str, Any] | None, period_days: float | None,
                         radius_rearth: float | None, radius_rsun: float | None,
                         noise_ppm: float | None) -> dict[str, Any] | None:
    """Recovery fraction in the map cell from hosts about as noisy as this star.

    At fixed period and radius the signal-to-noise depends on the host through R*^2 x noise. The
    plain cell fraction averages over all map hosts and overstates the chance of recovery on a
    noisier star: known planets were recovered far less often than it predicts (PROGRESS,
    2026-12-23). None when the per-trial records or the star's radius or noise are unknown.
    """
    if (summary is None or "matched_trials" not in summary or not period_days
            or not radius_rearth or not radius_rsun or not noise_ppm):
        return None
    from transiteye.evaluation.completeness import Z_68, wilson_interval

    cell = next((c for c in summary["cells"]
                 if c["period_days"][0] <= period_days < c["period_days"][1]
                 and c["radius_rearth"][0] <= radius_rearth < c["radius_rearth"][1]), None)
    if cell is None:
        return None
    own, limit = radius_rsun**2 * noise_ppm, math.log(MATCHED_NOISE_RATIO)
    hits = [hit for i, j, scale, hit in summary["matched_trials"]
            if (i, j) == (cell["period_bin"], cell["radius_bin"])
            and abs(math.log(scale / own)) <= limit]
    enough = len(hits) >= MATCHED_MIN_TRIALS
    return {"counted": len(hits), "fraction": sum(hits) / len(hits) if enough else None,
            "wilson68": list(wilson_interval(sum(hits), len(hits), Z_68)) if enough else None}


SENSITIVITY_PERIODS_DAYS = tuple(float(p) for p in np.geomspace(0.5, 30.0, 25))
SENSITIVITY_RADII_REARTH = tuple(float(r) for r in np.geomspace(0.5, 16.0, 21))
SENSITIVITY_TABLE_PERIODS_DAYS = (1.0, 3.0, 5.0, 10.0)


def load_curve(path: Path | None, completeness: Mapping[str, Any] | None) -> Any | None:
    """The recovery curve measured with the map in use, or None when that map has none."""
    if path is None or completeness is None:
        return None
    curve = path.parent / "recovery_curve.json"
    if not curve.is_file():
        return None
    from transiteye.evaluation.sensitivity import load_recovery_curve

    return load_recovery_curve(curve)


def measure_star(light_curve: LightCurve, settings: AnalysisSettings, curve: Any | None
                 ) -> tuple[Any | None, str | None]:
    """The star's noise, gaps and size for the sensitivity calculation, or why it is missing."""
    if curve is None:
        return None, "No recovery curve applies to this search."
    from transiteye.evaluation.sensitivity import describe_star

    try:
        return describe_star(light_curve, settings), None
    except (ValueError, RuntimeError) as exc:
        return None, f"Not calculated: {exc}."


def star_sensitivity(star: Any | None, note: str | None, curve: Any | None) -> dict[str, Any]:
    """Which transiting planets this search would have found around this star, and how surely."""
    if star is None:
        return {"note": note}
    from transiteye.evaluation.sensitivity import recovery_grid, smallest_radius

    grid = recovery_grid(star, curve, SENSITIVITY_PERIODS_DAYS, SENSITIVITY_RADII_REARTH)
    table = recovery_grid(star, curve, SENSITIVITY_TABLE_PERIODS_DAYS, SENSITIVITY_RADII_REARTH)
    return {
        "note": None, "period_days": list(SENSITIVITY_PERIODS_DAYS),
        "radius_rearth": list(SENSITIVITY_RADII_REARTH),
        "recovery_probability": [[None if not math.isfinite(v) else round(float(v), 4)
                                  for v in row] for row in grid],
        "smallest_radius_rearth": {
            "period_days": list(SENSITIVITY_TABLE_PERIODS_DAYS),
            "found_half_the_time": smallest_radius(table, SENSITIVITY_RADII_REARTH, 0.5),
            "found_nine_times_in_ten": smallest_radius(table, SENSITIVITY_RADII_REARTH, 0.9)},
        "longest_searched_period_days": star.longest_period_days,
        "noise_scale": star.noise_scale,
    }


def sensitivity_figure(sensitivity: Mapping[str, Any]) -> str | None:
    """Recovery probability over period and radius, with the 50% and 90% lines named."""
    if sensitivity.get("note"):
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    periods, radii = sensitivity["period_days"], sensitivity["radius_rearth"]
    grid = np.array([[np.nan if v is None else v for v in row]
                     for row in sensitivity["recovery_probability"]])
    figure, axes = plt.subplots(figsize=(8, 4.6), layout="constrained")
    mesh = axes.contourf(periods, radii, grid, levels=np.linspace(0.0, 1.0, 11),
                         colors=plt.get_cmap("Blues")(np.linspace(0.03, 0.62, 10)))
    if np.nanmin(grid) < 0.5 < np.nanmax(grid):
        levels = [level for level in (0.5, 0.9) if level < np.nanmax(grid)]
        lines = axes.contour(periods, radii, grid, levels=levels, colors="#1d1d1f",
                             linewidths=2, linestyles=["-", "--"][:len(levels)])
        axes.clabel(lines, fmt=lambda level: f"found {level:.0%}", fontsize=9)
    axes.set_xscale("log")
    axes.set_yscale("log")
    for axis, ticks in ((axes.xaxis, (0.5, 1, 2, 5, 10, 20, 30)), (axes.yaxis, (0.5, 1, 2, 4, 8, 16))):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axes.set_xlabel("Orbital period [days]")
    axes.set_ylabel("Planet radius [Earth radii]")
    bar = figure.colorbar(mesh, ax=axes, ticks=[0, 0.25, 0.5, 0.75, 1])
    bar.set_label("Chance of being found")
    encoded = _png(figure)
    plt.close(figure)
    return encoded


def _metadata_float(light_curve: LightCurve, key: str) -> float | None:
    try:
        value = float(light_curve.metadata.get(key, "nan"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _png(figure: Any) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _fold(time: NDArray[np.float64], period: float, epoch: float) -> NDArray[np.float64]:
    return ((time - epoch + 0.5 * period) % period) - 0.5 * period


def _binned(x: NDArray[np.float64], y: NDArray[np.float64], edges: NDArray[np.float64]
            ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    index = np.digitize(x, edges) - 1
    centres, values = [], []
    for i in range(len(edges) - 1):
        chosen = y[index == i]
        if chosen.size >= 3:
            centres.append(0.5 * (edges[i] + edges[i + 1]))
            values.append(float(np.median(chosen)))
    return np.asarray(centres), np.asarray(values)


def vetting_figure(arrays: Mapping[str, NDArray[Any]], candidate: Candidate) -> str | None:
    """Odd and even transits overlaid, and the folded light curve around the secondary phase."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = np.asarray(arrays.get("time_days", ()), dtype=np.float64)
    flux = np.asarray(arrays.get("flux_detrended", ()), dtype=np.float64)
    period, epoch = candidate.period_days, candidate.epoch_days
    duration = (candidate.duration_hours or 0.0) / 24.0
    if time.size == 0 or not period or epoch is None or duration <= 0:
        return None
    good = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[good], flux[good]
    phase = _fold(time, period, epoch)
    cycle = np.round((time - epoch) / period).astype(np.int64)
    window = np.abs(phase) < 2.5 * duration
    edges = np.linspace(-2.5 * duration, 2.5 * duration, 61)
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6))
    for parity, colour, label in ((0, "tab:blue", "even"), (1, "tab:orange", "odd")):
        chosen = window & (cycle % 2 == parity)
        left.plot(24 * phase[chosen], flux[chosen], ".", ms=1.5, alpha=0.25, color=colour)
        x, y = _binned(phase[chosen], flux[chosen], edges)
        left.plot(24 * x, y, "-", color=colour, lw=1.8, label=f"{label} transits")
    z = candidate.odd_even_depth_z
    left.set_title("Odd vs even transits" + (f" (depth z = {z:+.2f})" if z is not None else ""))
    left.set_xlabel("Hours from mid-transit")
    left.set_ylabel("Detrended flux")
    left.legend(fontsize=8)
    centre = candidate.secondary_phase if candidate.secondary_phase is not None else 0.5
    phase2 = _fold(time, period, epoch + centre * period)
    window2 = np.abs(phase2) < 2.5 * duration
    right.plot(24 * phase2[window2], flux[window2], ".", ms=1.5, alpha=0.25, color="0.4")
    x, y = _binned(phase2[window2], flux[window2], edges)
    right.plot(24 * x, y, "-", color="tab:red", lw=1.8)
    snr = candidate.secondary_snr
    right.set_title(f"Around phase {centre:.3f} (secondary search)"
                    + (f", SNR = {snr:.1f}" if snr is not None else ""))
    right.set_xlabel("Hours from expected secondary")
    figure.tight_layout()
    encoded = _png(figure)
    plt.close(figure)
    return encoded


def usable_posterior(row: Mapping[str, Any]) -> bool:
    """Only a converged chain of a model that fits the data has meaningful intervals.

    A grazing solution is withheld too: there the light curve fixes neither the radius ratio nor
    the impact parameter, and the two grow together without limit.
    """
    return bool(row["converged"]) and not {MISFIT_FLAG, GRAZING_FLAG} & set(row["flags"])


def withheld_reason(row: Mapping[str, Any]) -> str | None:
    """Why the fitted values of a posterior are not shown, or None when they are."""
    if usable_posterior(row):
        return None
    if MISFIT_FLAG in row["flags"]:
        return "the transit model does not describe this light curve"
    if GRAZING_FLAG in row["flags"]:
        return "the transit may be grazing, which leaves its radius unconstrained"
    return "the chain did not converge"


def candidate_posterior(arrays: Mapping[str, NDArray[Any]], candidate: Candidate,
                        exposure_days: float, settings: McmcSettings,
                        radius_rsun: float | None) -> McmcResult:
    """Transit posterior of one reported candidate from its result bundle's arrays."""
    return sample_transit(
        arrays["time_days"], arrays["flux_detrended"], arrays.get("flux_error"),
        period=candidate.period_days or 0.0, epoch=candidate.epoch_days or 0.0,
        duration_hours=candidate.duration_hours or 0.0,
        depth=max(1e-6, (candidate.depth_ppm or 0.0) / 1e6),
        exposure_days=exposure_days, settings=settings, radius_rsun=radius_rsun,
    )


def _mcmc_row(result: McmcResult) -> dict[str, Any]:
    return {"converged": result.converged, "steps": result.steps, "walkers": result.walkers,
            "tau_max": max(result.tau.values()) if result.tau else None,
            "acceptance_fraction": result.acceptance_fraction, "samples": result.samples,
            "flags": list(result.flags),
            "summary": {k: list(v) for k, v in result.summary.items()},
            "hpd": {k: list(v) for k, v in result.hpd.items()}}


def duplicate_of(candidate: Any, earlier: Sequence[Any], tolerance: float = 0.01) -> str | None:
    """Id of an earlier candidate with the same ephemeris, if any.

    A deep eclipse wider than the residual-search mask can be found again at the same period
    and phase; it is the same signal, so it is reported once.
    """
    period, epoch = candidate.period_days, candidate.epoch_days
    if not period or epoch is None:
        return None
    for other in earlier:
        if not other.period_days or other.epoch_days is None:
            continue
        if abs(period / other.period_days - 1.0) > tolerance:
            continue
        half = 0.5 * max(candidate.duration_hours or 0.0, other.duration_hours or 0.0) / 24.0
        offset = (epoch - other.epoch_days + 0.5 * other.period_days) % other.period_days
        if abs(offset - 0.5 * other.period_days) <= half:
            return other.candidate_id
    return None


def analyse_sector(light_curve: LightCurve, *, config: AppConfig | None,
                   analysis_settings: AnalysisSettings, detect_settings: DetectSettings,
                   output_dir: Path, completeness: Mapping[str, Any] | None,
                   curve: Any | None = None,
                   analyse: Callable[..., tuple[AnalysisResult, Path]] = analyze_light_curve,
                   ) -> dict[str, Any]:
    """Search, vet and characterise one sector; returns the report section for it."""
    result, bundle_path = analyse(light_curve, config=config, analysis_settings=analysis_settings,
                                  output_dir=output_dir)
    bundle = read_result_bundle(bundle_path)
    arrays = bundle["arrays"]
    radius_rsun = _metadata_float(light_curve, "radius")
    exposure = result.fit_exposure_days or 2.0 / 1440.0
    section: dict[str, Any] = {
        "target_id": light_curve.provenance.target_id,
        "sector": light_curve.provenance.sector,
        "status": result.status.value,
        "bundle_path": str(bundle_path),
        "stellar_radius_rsun": radius_rsun,
        "fit_exposure_days": exposure,
        "candidates": [],
    }
    # Same definition as the map hosts': robust scatter of the detrended flux per cadence.
    flux = np.asarray(arrays.get("flux_detrended", ()), dtype=np.float64)
    flux = flux[np.isfinite(flux)]
    noise_ppm = (1.4826e6 * float(np.median(np.abs(flux - np.median(flux)))) if flux.size
                 else None)
    section["noise_ppm"] = noise_ppm
    star, star_note = measure_star(light_curve, analysis_settings, curve)
    section["sensitivity"] = star_sensitivity(star, star_note, curve)
    section["sensitivity_figure_png"] = sensitivity_figure(section["sensitivity"])
    for index, candidate in enumerate(result.candidates):
        entry: dict[str, Any] = {"candidate": as_jsonable(candidate), "mcmc": None,
                                 "mcmc_error": None}
        duplicate = duplicate_of(candidate, result.candidates[:index])
        if duplicate is not None:
            entry["duplicate_of"] = duplicate
            section.setdefault("duplicates", []).append(entry)
            continue
        radius = candidate.companion_radius_rearth
        snr = candidate.detection_snr or 0.0
        fit_failed = "fit_failed" in candidate.flags
        if snr >= detect_settings.mcmc_snr_threshold and not fit_failed:
            try:
                mcmc = candidate_posterior(arrays, candidate, exposure, detect_settings.mcmc,
                                           radius_rsun)
                entry["mcmc"] = _mcmc_row(mcmc)
                entry["mcmc_withheld"] = withheld_reason(entry["mcmc"])
                if usable_posterior(entry["mcmc"]) and "radius_rearth" in mcmc.summary:
                    radius = mcmc.summary["radius_rearth"][2]
            except Exception as exc:  # reported, never hidden
                logger.warning("MCMC failed for %s: %s", candidate.candidate_id, exc)
                entry["mcmc_error"] = f"{type(exc).__name__}: {exc}"
        elif fit_failed:
            entry["mcmc_error"] = "not run: trapezoid fit failed"
        else:
            entry["mcmc_error"] = (f"not run: detection SNR {snr:.2f} below "
                                   f"{detect_settings.mcmc_snr_threshold:g}")
        verdict = vet_candidate(candidate, radius)
        entry["radius_rearth"] = radius
        entry["vetting"] = {**asdict(verdict), "status": verdict.status,
                            "failed": list(verdict.failed)}
        entry["completeness_this_star"] = None
        if star is not None and candidate.period_days and radius:
            from transiteye.evaluation.sensitivity import recovery_probability

            entry["completeness_this_star"] = recovery_probability(
                star, curve, candidate.period_days, radius)
        entry["completeness"] = completeness_at(completeness, candidate.period_days, radius)
        entry["completeness_similar_stars"] = matched_completeness(
            completeness, candidate.period_days, radius, radius_rsun, noise_ppm)
        entry["figure_png"] = vetting_figure(arrays, candidate)
        section["candidates"].append(entry)
    section["missing_reasons"] = as_jsonable(result.missing_reasons)
    section["candidate_errors"] = as_jsonable(result.candidate_errors)
    return section


JOINT_NOTE = (
    "All sectors searched together. This search is meant to be read with the single sectors, not instead of "
    "them: as a replacement it failed its test (60 against 52 of 172 known planets, a gain that chance could "
    "explain). No completeness is given here."
)
COMBINED_NOTE = (
    "Signals that count for this star, from single sectors and from all sectors together: vetting calls "
    "them candidates, and they have an SNR of 7 without their strongest event in all sectors together, or "
    "8 in one sector, or 7 in each of two sectors at the same period. In a test on 300 new stars this found 96 "
    "of 166 catalogued planets, against 66 for single sectors. It also gave a false alarm on 10 of 150 stars "
    "whose light curves were turned upside down. They are not confirmed planets."
)
REPEAT_NOTE = (
    "The same period found in several sectors. In the light curves of 220 stars turned upside down, no false "
    "alarm was called a candidate at the same period in two sectors, against 58 of 319 known planets. This "
    "was counted after the fact. Steady variation of the star or an eclipsing binary repeats too."
)


def repeated_signals(sections: Sequence[Mapping[str, Any]], tolerance: float = 0.01
                     ) -> list[dict[str, Any]]:
    """Signals found at the same period in two sectors or more, strongest first."""
    found = [{"sector": section["sector"], "period_days": entry["candidate"]["period_days"],
              "snr": entry["candidate"]["detection_snr"] or 0.0, "status": entry["vetting"]["status"]}
             for section in sections for entry in section["candidates"]
             if entry["candidate"]["period_days"]]
    found.sort(key=lambda signal: -signal["snr"])
    groups: list[list[dict[str, Any]]] = []
    for signal in found:
        for group in groups:
            if abs(signal["period_days"] / group[0]["period_days"] - 1.0) <= tolerance:
                group.append(signal)
                break
        else:
            groups.append([signal])
    return [{"period_days": group[0]["period_days"],
             "sectors": sorted({s["sector"] for s in group}, key=lambda n: (n is None, n)),
             "sectors_as_candidate": sorted({s["sector"] for s in group if s["status"] == "candidate"},
                                            key=lambda n: (n is None, n)),
             "signals": group}
            for group in groups if len({s["sector"] for s in group}) > 1]


def joint_inputs(light_curves: Sequence[LightCurve]) -> tuple[list[LightCurve], list[int | None]]:
    """One curve per sector, all of one cadence, in time order; and the sectors left out.

    Fitted models are averaged over one exposure time, so cadences cannot be mixed. The cadence
    that covers most sectors is used.
    """
    groups: dict[int, dict[int, LightCurve]] = {}
    for curve in light_curves:
        time = curve.time_days[np.isfinite(curve.time_days)]
        if time.size < 200:
            continue
        cadence = round(float(np.median(np.diff(time))) * 86400.0 / 10.0)
        sector = curve.provenance.sector
        key = sector if sector is not None else -1 - round(float(time.min()))
        groups.setdefault(cadence, {}).setdefault(key, curve)
    if not groups:
        return [], [c.provenance.sector for c in light_curves]
    chosen = max(groups.values(), key=len)
    used = sorted(chosen.values(), key=lambda c: float(np.nanmin(c.time_days)))
    taken = {c.provenance.sector for c in used}
    left = sorted({c.provenance.sector for c in light_curves} - taken, key=lambda s: s or 0)
    return used, left


def star_signals(sections: Sequence[Mapping[str, Any]], joint: Mapping[str, Any]
                 ) -> list[dict[str, Any]]:
    """What counts for the star after both searches, one row per period, strongest first."""
    def signals(section: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [{"period_days": entry["candidate"]["period_days"], "sector": section.get("sector"),
                 "snr": entry.get("joint_snr", entry["candidate"]["detection_snr"]) or 0.0,
                 "status": entry["vetting"]["status"]}
                for entry in section["candidates"] if entry["candidate"]["period_days"]]

    counted = combined_signals([s for section in sections for s in signals(section)],
                               [s | {"sector": None} for s in signals(joint)])
    counted.sort(key=lambda s: -s["snr"])
    groups: list[list[dict[str, Any]]] = []
    for signal in counted:
        for group in groups:
            if abs(signal["period_days"] / group[0]["period_days"] - 1.0) <= TOLERANCE:
                group.append(signal)
                break
        else:
            groups.append([signal])
    return [{"period_days": group[0]["period_days"], "snr": group[0]["snr"],
             "reasons": list(dict.fromkeys(s["reason"] for s in group)),
             "sectors": sorted({s["sector"] for s in group if s["sector"] is not None})}
            for group in groups]


def analyse_joint(light_curves: Sequence[LightCurve], *, config: AppConfig | None,
                  analysis_settings: AnalysisSettings, detect_settings: DetectSettings,
                  output_dir: Path,
                  analyse: Callable[..., tuple[AnalysisResult, Path]] = analyze_light_curve,
                  ) -> dict[str, Any]:
    """Search all sectors together; returns a report section like that of one sector."""
    from transiteye.detection.multisector import JointSearchSettings
    from transiteye.detection.search import JointStage
    from transiteye.io.fits import stitch_light_curves

    used, left = joint_inputs(light_curves)
    if len(used) < 2:
        return {"note": "Not made: it needs two sectors of the same cadence.", "candidates": []}
    stitched = stitch_light_curves(used)
    sectors = [c.provenance.sector if c.provenance.sector is not None else i
               for i, c in enumerate(used)]
    stage = JointStage(stitched.metadata["sector_start_days"], sectors,
                       JointSearchSettings(snr_threshold=JOINT_FLOOR))
    # Bootstrap intervals over years take hours; the posterior gives the errors instead.
    section = analyse_sector(
        stitched, config=config, analysis_settings=replace(analysis_settings,
                                                           bootstrap_replicates=1),
        detect_settings=detect_settings, output_dir=output_dir, completeness=None, curve=None,
        analyse=partial(analyse, search_stage=stage))
    section.update(note=JOINT_NOTE, sectors=sectors, sectors_left_out=left,
                   lone_dips=[asdict(e) for e in stage.result.lone_events] if stage.result else [])
    section["sensitivity"] = {"note": JOINT_NOTE}
    for entry in section["candidates"] if stage.result else []:
        period = entry["candidate"]["period_days"]
        entry["joint_snr"] = min(stage.result.signals, key=lambda s: abs(s.period_days / period - 1.0)
                                 ).snr_without_strongest
    # The search runs a little deeper than the verdict, as it did when the rule was chosen.
    weak = [e for e in section["candidates"] if e.get("joint_snr", JOINT_SNR) < JOINT_SNR]
    section["candidates"] = [e for e in section["candidates"] if e not in weak]
    section["weaker_signals"] = [{"period_days": e["candidate"]["period_days"],
                                  "snr": e["joint_snr"]} for e in weak]
    return section


def detect_target(light_curves: Sequence[LightCurve], *, config: AppConfig | None,
                  analysis_settings: AnalysisSettings, detect_settings: DetectSettings,
                  output_dir: Path,
                  analyse: Callable[..., tuple[AnalysisResult, Path]] = analyze_light_curve,
                  ) -> dict[str, Any]:
    """Run the tool on every supplied sector and write report.json and report.html."""
    output_dir.mkdir(parents=True, exist_ok=True)
    completeness, completeness_note = resolve_completeness(
        detect_settings.completeness_path, analysis_settings)
    curve = load_curve(detect_settings.completeness_path, completeness)
    sections = []
    for index, light_curve in enumerate(light_curves):
        sector = light_curve.provenance.sector
        name = f"sector_{sector:03d}" if sector is not None else f"product_{index:02d}"
        logger.info("Light curve %d of %d (%s): searching, vetting and fitting. This can take "
                    "several minutes.", index + 1, len(light_curves), name)
        sections.append(analyse_sector(
            light_curve, config=config, analysis_settings=analysis_settings,
            detect_settings=detect_settings, output_dir=output_dir / name,
            completeness=completeness, curve=curve, analyse=analyse,
        ))
    joint = None
    if detect_settings.joint:
        logger.info("Searching all sectors together.")
        joint = analyse_joint(light_curves, config=config, analysis_settings=analysis_settings,
                              detect_settings=detect_settings, output_dir=output_dir / "joint",
                              analyse=analyse)
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "disclaimer": DISCLAIMER,
        "interval_note": INTERVAL_NOTE,
        "analysis_settings": as_jsonable(analysis_settings),
        "mcmc_settings": asdict(detect_settings.mcmc),
        "completeness_config_sha256": completeness.get("config_sha256") if completeness else None,
        "completeness_note": completeness_note,
        "sectors": sections,
        "repeated_signals": repeated_signals(sections),
        "joint": joint,
        "star_signals": star_signals(sections, joint) if joint else None,
    }
    figures_stripped = json.loads(json.dumps(report, default=str))
    for section in [*figures_stripped["sectors"], figures_stripped["joint"] or {"candidates": []}]:
        section.pop("sensitivity_figure_png", None)
        for entry in section["candidates"]:
            entry.pop("figure_png", None)
    (output_dir / "report.json").write_text(json.dumps(figures_stripped, indent=2, sort_keys=True)
                                            + "\n", encoding="utf-8")
    (output_dir / "report.html").write_text(render_html(report), encoding="utf-8")
    return figures_stripped


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}" if math.isfinite(value) else "—"
    return html.escape(str(value))


def _interval(q: Sequence[float] | None, hpd: Sequence[float] | None = None) -> str:
    """Median and 68% interval, rounded to two significant figures of the smaller error.

    With ``hpd`` (lo68, hi68, lo95, hi95) the 68% highest-posterior-density interval is used:
    it can reach a support boundary (b = 0), where an equal-tailed interval undercovers.
    """
    if not q:
        return "—"
    lo, hi = (hpd[0], hpd[1]) if hpd else (q[1], q[3])
    median, low, high = q[2], max(q[2] - lo, 0.0), max(hi - q[2], 0.0)
    error = min(e for e in (low, high) if e > 0) if max(low, high) > 0 else 0.0
    decimals = max(0, 1 - math.floor(math.log10(error))) if error > 0 else 4
    return f"{median:.{decimals}f} <small>−{low:.{decimals}f} / +{high:.{decimals}f}</small>"


def _sensitivity_html(section: Mapping[str, Any]) -> str:
    """The star's own completeness: a chart, the same numbers as a table, and what they assume."""
    data = section.get("sensitivity")
    if not data:
        return ""
    out = ["<h3>What this search could have found around this star</h3>"]
    if data.get("note"):
        return out[0] + f"<p class='na'>{html.escape(data['note'])}</p>"
    if section.get("sensitivity_figure_png"):
        out.append("<img alt='Chance of finding a planet by period and radius' "
                   f"src='data:image/png;base64,{section['sensitivity_figure_png']}'>")
    table = data["smallest_radius_rearth"]

    def cell(radius: float | None) -> str:
        if radius is None:
            return "none up to 16"
        return f"{radius:.1f}" if radius > SENSITIVITY_RADII_REARTH[0] else "0.5 or smaller"

    out.append("<table><tr><th>Orbital period</th><th>Smallest planet found half the time "
               "[R<sub>⊕</sub>]</th><th>Smallest planet found 9 times in 10 [R<sub>⊕</sub>]</th></tr>")
    for period, half, most in zip(table["period_days"], table["found_half_the_time"],
                                  table["found_nine_times_in_ten"], strict=True):
        out.append(f"<tr><td>{period:g} day{'' if period == 1 else 's'}</td><td>{cell(half)}</td><td>{cell(most)}</td></tr>")
    out.append(f"</table><p class='na'>{html.escape(SENSITIVITY_NOTE)}</p>")
    return "\n".join(out)


def _joint_html(section: Mapping[str, Any]) -> str:
    out = [f"<p class='na'>{html.escape(section['note'])}</p>"]
    left = [str(s) for s in section["sectors_left_out"] if s is not None]
    if left:
        out.append(f"<p>Left out, because the cadence differs or the data are too few: sectors "
                   f"{', '.join(left)}.</p>")
    if section.get("weaker_signals"):
        weak = ", ".join(f"{w['period_days']:.5g} d (SNR {w['snr']:.1f})"
                         for w in section["weaker_signals"])
        out.append(f"<p>Weaker signals, which do not count: {weak}.</p>")
    if section["lone_dips"]:
        dips = ", ".join(f"{d['epoch_days']:.2f} (SNR {d['snr']:.0f})" for d in section["lone_dips"])
        out.append(f"<p>Dips that do not repeat, set aside before the search went on, at BTJD "
                   f"{dips}. A planet with a longer period can cause one; so can the instrument.</p>")
    return "\n".join(out)


def _repeats_html(repeats: Sequence[Mapping[str, Any]]) -> str:
    if not repeats:
        return ""
    rows = "".join(
        f"<tr><td>{_fmt(r['period_days'], 7)}</td><td>{', '.join(map(_fmt, r['sectors']))}</td>"
        f"<td>{', '.join(map(_fmt, r['sectors_as_candidate'])) or 'none'}</td></tr>" for r in repeats)
    return ("<section><h2>Signals that repeat between sectors</h2><table><tr><th>Period [d]</th>"
            "<th>Found in sectors</th><th>Passed vetting in sectors</th></tr>"
            f"{rows}</table><p class='na'>{html.escape(REPEAT_NOTE)}</p></section>")


def _star_html(signals: Sequence[Mapping[str, Any]]) -> str:
    rows = "".join(
        f"<tr><td>{_fmt(s['period_days'], 7)}</td><td>{_fmt(s['snr'], 3)}</td>"
        f"<td>{html.escape(', '.join(s['reasons']))}</td>"
        f"<td>{', '.join(map(_fmt, s['sectors'])) or 'none'}</td></tr>" for s in signals)
    table = ("<table><tr><th>Period [d]</th><th>Largest SNR</th><th>Why it counts</th>"
             f"<th>Counts in single sectors</th></tr>{rows}</table>" if signals
             else "<p>No signal counts.</p>")
    return ("<section><h2>All sectors: what counts</h2>"
            f"{table}<p class='na'>{html.escape(COMBINED_NOTE)}</p></section>")


def render_html(report: Mapping[str, Any]) -> str:
    """A self-contained HTML page (figures inlined as base64 PNG)."""
    out = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
           "<title>TransitEye detection report</title><style>",
           "body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;"
           "color:#1d1d1f}table{border-collapse:collapse;margin:.6em 0}td,th{border:1px solid #ccc;"
           "padding:.25em .6em;text-align:left;font-size:.92em}th{background:#f2f2f2}"
           ".warn{background:#fff4d6;border-left:4px solid #e0a800;padding:.6em 1em}"
           ".fail{color:#b00020;font-weight:600}.pass{color:#11703a}.na{color:#777}"
           "img{max-width:100%}section{border-top:2px solid #ddd;margin-top:1.5em}</style></head><body>",
           "<h1>TransitEye detection report</h1>",
           f"<p class='warn'>{html.escape(report['disclaimer'])}</p>"]
    if report.get("star_signals") is not None:
        out.append(_star_html(report["star_signals"]))
    out.append(_repeats_html(report.get("repeated_signals", ())))
    joint = report.get("joint")
    if joint and "status" not in joint:
        out.append(f"<h2>All sectors together</h2><p class='na'>{html.escape(joint['note'])}</p>")
        joint = None
    for section in [*([joint] if joint else []), *report["sectors"]]:
        where = (f"sectors {', '.join(map(str, section['sectors']))} together"
                 if section is joint else f"sector {_fmt(section['sector'])}")
        out.append(f"<section><h2>Target {_fmt(section['target_id'])}, {where}"
                   f"</h2><p>Status: {_fmt(section['status'])}. "
                   f"Candidates: {len(section['candidates'])}. Catalogue stellar radius: "
                   f"{_fmt(section['stellar_radius_rsun'])} R<sub>☉</sub>.</p>")
        if not section["candidates"]:
            out.append("<p>No periodic signal cleared the detection threshold."
                       + ("" if section is joint else " The chart below shows which planets would "
                          "probably have been found.") + "</p>")
        out.append(_joint_html(section) if section is joint else _sensitivity_html(section))
        for entry in section.get("duplicates", ()):
            cand = entry["candidate"]
            out.append(f"<p class='na'>{_fmt(cand['candidate_id'])} repeats "
                       f"{_fmt(entry['duplicate_of'])} (same period and phase) and is not "
                       "reported separately.</p>")
        for entry in section["candidates"]:
            cand, vet = entry["candidate"], entry["vetting"]
            status = vet["status"].replace("_", " ")
            out.append(f"<h3>{_fmt(cand['candidate_id'])} — {html.escape(status)}</h3>")
            out.append("<table><tr><th>Search quantity</th><th>Value</th></tr>")
            for key, label in (("period_days", "Period [d]"), ("epoch_days", "Epoch [BTJD]"),
                               ("duration_hours", "Duration [h]"), ("depth_ppm", "Depth [ppm]"),
                               ("detection_snr", "Detection SNR (white noise)"),
                               ("red_noise_snr", "Red-noise SNR"),
                               ("false_alarm_probability", "Search-wide FAP"),
                               ("observed_event_count", "Transits observed")):
                out.append(f"<tr><td>{label}</td><td>{_fmt(cand.get(key), 7)}</td></tr>")
            out.append(f"<tr><td>Flags</td><td>{_fmt(', '.join(cand.get('flags') or []) or None)}"
                       "</td></tr></table>")
            if "period_ambiguous" in (cand.get("flags") or []):
                periods = sorted([cand["period_days"], *cand["aliases_days"]])
                shown = ", ".join(f"{p:.4f}" for p in periods[:12])
                more = f" and {len(periods) - 12} longer ones" if len(periods) > 12 else ""
                out.append(f"<p class='warn'>The gaps between the sectors leave {len(periods)} "
                           f"periods possible: {shown}{more} days. The period above is only one "
                           "of them.</p>")
            out.append("<h4>Vetting</h4><ul>")
            for note in vet["notes"]:
                css = "fail" if "FAIL" in note else ("na" if "not computed" in note else "pass")
                out.append(f"<li class='{css}'>{html.escape(note)}</li>")
            out.append("</ul>")
            if entry.get("figure_png"):
                out.append(f"<img alt='odd/even and secondary' src='data:image/png;base64,"
                           f"{entry['figure_png']}'>")
            mcmc = entry.get("mcmc")
            out.append("<h4>Transit posterior (emcee)</h4>")
            if mcmc:
                conv = "converged" if mcmc["converged"] else "NOT converged"
                out.append(f"<p>{conv}: {mcmc['steps']} steps × {mcmc['walkers']} walkers, "
                           f"max τ = {_fmt(mcmc['tau_max'])}, acceptance "
                           f"{_fmt(mcmc['acceptance_fraction'], 3)}, {mcmc['samples']} samples.</p>")
                if usable_posterior(mcmc):
                    out.append("<p>Median with 68% highest-posterior-density interval.</p>"
                               "<table><tr><th>Parameter</th><th>Posterior</th></tr>")
                    hpd = mcmc.get("hpd", {})
                    for key, values in mcmc["summary"].items():
                        cell = _interval(values, hpd.get(key))
                        out.append(f"<tr><td>{html.escape(key)}</td><td>{cell}</td></tr>")
                    out.append("</table>")
                    out.append(f"<p class='na'>{html.escape(INTERVAL_NOTE)}</p>")
                else:
                    out.append(f"<p class='na'>Parameters withheld: {withheld_reason(mcmc)}. The raw values are "
                               "in report.json.</p>")
            else:
                out.append(f"<p class='na'>{_fmt(entry.get('mcmc_error'))}</p>")
            comp = entry.get("completeness")
            out.append("<h4>Survey completeness at this period and radius</h4>")
            if entry.get("completeness_this_star") is not None:
                out.append("<p>Calculated for this star: the search would find "
                           f"{entry['completeness_this_star']:.0%} of such planets.</p>")
            if comp and comp.get("fraction") is not None:
                similar = entry.get("completeness_similar_stars")
                if similar and similar["fraction"] is not None:
                    low, high = similar["wilson68"]
                    out.append(f"<p>On map stars about as noisy as this one: "
                               f"{similar['fraction']:.2f} [{low:.2f}, {high:.2f}] (68% Wilson, "
                               f"n = {similar['counted']}).</p>")
                else:
                    out.append("<p class='na'>No estimate for this star: the map holds too few "
                               "stars of similar noise, or the star's radius is unknown. The "
                               "average below may not apply to it.</p>")
                low, high = comp["wilson68"]
                out.append(f"<p>Average over all map stars: injection-recovery fraction {comp['fraction']:.2f} "
                           f"[{low:.2f}, {high:.2f}] (68% Wilson, n = {comp['counted']}) in the cell "
                           f"P ∈ [{comp['period_days'][0]:.3g}, {comp['period_days'][1]:.3g}] d, "
                           f"R ∈ [{comp['radius_rearth'][0]:.3g}, {comp['radius_rearth'][1]:.3g}] "
                           "R<sub>⊕</sub>.</p>")
            elif comp:
                out.append(f"<p class='na'>{_fmt(comp.get('note'))}</p>")
            else:
                reason = (JOINT_NOTE if section is joint else report.get("completeness_note")
                          or "The companion radius is unknown.")
                out.append(f"<p class='na'>Not available. {html.escape(reason)}</p>")
        out.append("</section>")
    out.append("</body></html>")
    return "\n".join(out)
