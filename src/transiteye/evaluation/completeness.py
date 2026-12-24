"""Injection-recovery completeness: P(recovered | orbital period, planet radius).

Each trial draws a planet inside one (period, radius) cell, injects it in physical units into the
delivered flux of a real substrate light curve (before quality masking, normalisation and
detrending), and runs :func:`transiteye.detection.search.blind_search`, the search the tool runs.
A trial is *recovered* when a reported candidate matches the injected period within the relative
tolerance, directly or at an alias ratio, and lies within half a transit duration of an injected
transit epoch. The recovery fraction in each cell carries Wilson score intervals.

Two stages, both deterministic and resumable:

1. **Substrate.** A deterministic sample of train-partition products is read once. Each host
   keeps its TIC radius, log g and Teff (hosts without them are excluded and counted), its exposure,
   its robust per-cadence noise after pass-1 detrending, and its own blind-search candidates.
2. **Trials.** Every trial's random draws come from ``numpy.random.default_rng([seed, i, j, t])``,
   so a trial is reproducible on its own, and finished trials are skipped on resume.

Every trial also records the *expected* matched-filter SNR, ``mean in-transit depth x
sqrt(in-transit cadences) / sigma``, computed from the injected model and the host's own noise. If
the search behaves like a matched filter, recovery against expected SNR is a step near the
detection threshold, blurred by noise and by what detrending removes; that curve is the physics
check on the map.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from transiteye import __version__
from transiteye.detection.search import blind_search
from transiteye.domain.models import AnalysisSettings, LightCurve
from transiteye.evaluation.physical_injection import (
    Host,
    PlanetInjection,
    inject_planet,
    stellar_density_gcc,
    transit_epochs_in_data,
    transit_model,
)
from transiteye.io.exposure import resolve_exposure
from transiteye.io.fits import read_tess_light_curve
from transiteye.preprocessing.detrend import two_pass_detrend
from transiteye.preprocessing.representation import prepare_light_curve

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = "transiteye_completeness.v1"
DEFAULT_ALIASES: tuple[float, ...] = (1.0, 0.5, 2.0, 1.0 / 3.0, 3.0)
SUBSTRATE_SPLITS = ("train", "completeness_substrate")
# Orbits with a/R* below this are excluded as unphysical: the Roche limit of a planet of density
# rho_p is about 2.44 (rho*/rho_p)^(1/3) stellar radii, i.e. 1.6-2.5 R* for rocky to Jupiter-like
# planets around Sun-like stars. Excluded trials are counted, not hidden.
MIN_A_OVER_RSTAR = 2.0


# --------------------------------------------------------------------------------------------
# Configuration


@dataclass(frozen=True, slots=True)
class CompletenessConfig:
    """Frozen inputs of one completeness run; its hash identifies the run."""

    seed: int
    period_edges_days: tuple[float, ...]
    radius_edges_rearth: tuple[float, ...]
    trials_per_cell: int
    max_impact_parameter: float
    limb_darkening: tuple[float, float]
    manifest: str
    archive_root: str
    split: str
    substrate_size: int
    period_tolerance: float = 0.01
    aliases: tuple[float, ...] = DEFAULT_ALIASES
    settings: Mapping[str, Any] = field(default_factory=dict)
    # Search back end: "bls" (the tool's detector) or "tls" (Transit Least Squares on the same
    # band-detrended flux, admitted by its own SDE threshold). The BLS defaults are left out of
    # the identity hash so that BLS runs made before this option existed keep their identity.
    search_backend: str = "bls"
    tls_sde_threshold: float = 7.0

    def __post_init__(self) -> None:
        for name in ("period_edges_days", "radius_edges_rearth"):
            edges = np.asarray(getattr(self, name), dtype=float)
            if edges.size < 2 or np.any(edges <= 0) or np.any(np.diff(edges) <= 0):
                raise ValueError(f"{name} must be at least two increasing positive edges.")
        if self.trials_per_cell < 1 or self.substrate_size < 1:
            raise ValueError("trials_per_cell and substrate_size must be positive.")
        if not 0.0 <= self.max_impact_parameter < 1.0:
            raise ValueError("max_impact_parameter must lie in [0, 1).")
        if self.split not in SUBSTRATE_SPLITS:
            raise ValueError("Injection substrates must come from the train partition or the "
                             "frozen completeness substrate, never a held-out partition.")
        if self.search_backend not in ("bls", "tls"):
            raise ValueError("search_backend must be 'bls' or 'tls'.")

    @property
    def analysis_settings(self) -> AnalysisSettings:
        # Map v1 ran with the historical residual masking; a config that wants the corrected
        # search sets bls_residual_masking = "exclude" explicitly (and so has its own identity).
        values = {"max_candidates": 3, "snr_threshold": 7.0, "screen_snr_threshold": 5.0,
                  "device": "cpu", "bls_residual_masking": "fill_unity"}
        values.update(dict(self.settings))
        return AnalysisSettings(**values)

    def identity(self) -> str:
        """Hash of everything that changes results; input locations are excluded (the manifest
        is identified by its own SHA-256 in the outputs)."""
        data = _config_dict(self)
        data.pop("manifest")
        data.pop("archive_root")
        if data["search_backend"] == "bls":
            data.pop("search_backend")
            data.pop("tls_sde_threshold")
        payload = json.dumps(data, sort_keys=True, default=list)
        return hashlib.sha256(payload.encode()).hexdigest()


def _config_dict(config: CompletenessConfig) -> dict[str, Any]:
    data = asdict(config)
    data["settings"] = dict(config.settings)
    return data


def load_config(path: Path, *, manifest: Path | None = None,
                archive_root: Path | None = None) -> CompletenessConfig:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    grid, substrate, injection = raw["grid"], raw["substrate"], raw["injection"]
    periods = tuple(float(v) for v in np.geomspace(
        grid["period_min_days"], grid["period_max_days"], int(grid["period_bins"]) + 1))
    radii = tuple(float(v) for v in np.geomspace(
        grid["radius_min_rearth"], grid["radius_max_rearth"], int(grid["radius_bins"]) + 1))
    return CompletenessConfig(
        seed=int(raw["seed"]),
        period_edges_days=periods,
        radius_edges_rearth=radii,
        trials_per_cell=int(grid["trials_per_cell"]),
        max_impact_parameter=float(injection["max_impact_parameter"]),
        limb_darkening=(float(injection["limb_darkening"][0]),
                        float(injection["limb_darkening"][1])),
        manifest=str(manifest or substrate["manifest"]),
        archive_root=str(archive_root or substrate["archive_root"]),
        split=str(substrate.get("split", "train")),
        substrate_size=int(substrate["size"]),
        period_tolerance=float(raw.get("recovery", {}).get("period_tolerance", 0.01)),
        aliases=tuple(float(a) for a in raw.get("recovery", {}).get("aliases", DEFAULT_ALIASES)),
        settings=dict(raw.get("analysis", {})),
        search_backend=str(raw.get("search", {}).get("backend", "bls")),
        tls_sde_threshold=float(raw.get("search", {}).get("tls_sde_threshold", 7.0)),
    )


# --------------------------------------------------------------------------------------------
# Statistics


def wilson_interval(successes: int, trials: int, z: float) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (Wilson 1927)."""
    if trials <= 0:
        return (0.0, 1.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


Z_68 = 0.994457883209753  # two-sided 68.27%
Z_95 = 1.959963984540054


# --------------------------------------------------------------------------------------------
# Recovery


def match_candidate(
    candidates: Sequence[Mapping[str, Any]],
    period_days: float,
    epoch_days: float,
    duration_hours: float,
    *,
    tolerance: float = 0.01,
    aliases: Sequence[float] = DEFAULT_ALIASES,
) -> tuple[int | None, float | None]:
    """Index of the first candidate matching the injection, and the alias ratio it matched at.

    Period: ``|P_c / (a P) - 1| <= tolerance`` for an alias ratio ``a``. Epoch: the true
    ephemeris is first carried to the transit nearest the candidate's epoch with the true period;
    the offset, folded at the shorter of the two periods, must lie within half the injected (or
    reported, if longer) duration. Carrying the reference epoch with the true period matters
    when it lies far outside the data (catalogue epochs can be years old): folding at the found
    period would multiply its small error by hundreds of cycles.
    """
    for index, candidate in enumerate(candidates):
        found = candidate.get("period_days")
        epoch = candidate.get("epoch_days")
        if found is None or epoch is None or found <= 0:
            continue
        ratio = next((a for a in aliases if abs(found / (a * period_days) - 1.0) <= tolerance),
                     None)
        if ratio is None:
            continue
        fold = min(found, period_days)
        nearest = epoch_days + round((epoch - epoch_days) / period_days) * period_days
        offset = (epoch - nearest + 0.5 * fold) % fold - 0.5 * fold
        half_width = 0.5 * max(duration_hours, float(candidate.get("duration_hours") or 0.0))
        if abs(offset) * 24.0 <= half_width:
            return index, ratio
    return None, None


# --------------------------------------------------------------------------------------------
# Substrate


@dataclass(frozen=True, slots=True)
class SubstrateHost:
    host_id: str
    product_id: str
    relative_path: str
    sha256: str
    radius_rsun: float
    density_gcc: float
    teff_k: float
    exposure_days: float
    noise_ppm: float
    own_candidates: tuple[dict[str, float], ...]
    # Robust scatter of the pass-1 flux averaged in bins of each timescale (hours -> ppm).
    # White noise falls as 1/sqrt(n); correlated noise (spots, pulsation, residual trends)
    # falls more slowly, which a per-cadence sigma cannot see (Pont, Zucker & Queloz 2006).
    binned_noise_ppm: dict[str, float] = field(default_factory=dict)


def _hash_order(key: str, seed: int) -> str:
    return hashlib.sha256(f"completeness-substrate:{seed}:{key}".encode()).hexdigest()


def select_substrate_records(manifest: Mapping[str, Any], config: CompletenessConfig,
                             oversample: float = 2.0) -> list[dict[str, Any]]:
    """Deterministic candidates for the substrate: one product per train-partition source."""
    records = manifest.get("products") or manifest["records"]
    eligible = [r for r in records if r.get("split") == config.split]
    eligible.sort(key=lambda r: _hash_order(r["product_id"], config.seed))
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in eligible:
        if record["source_group_id"] in seen:
            continue
        seen.add(record["source_group_id"])
        chosen.append(record)
        if len(chosen) >= int(math.ceil(oversample * config.substrate_size)):
            break
    return chosen


def _metadata_float(light_curve: LightCurve, key: str) -> float | None:
    try:
        value = float(light_curve.metadata.get(key, "nan"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _candidate_rows(detection: Any) -> tuple[dict[str, float], ...]:
    return tuple(
        {"period_days": float(c.period_days or 0.0), "epoch_days": float(c.epoch_days or 0.0),
         "duration_hours": float(c.duration_hours or 0.0), "depth_ppm": float(c.depth_ppm or 0.0),
         "snr": float(c.detection_snr or 0.0)}
        for c in detection.candidates
    )


def _tls_candidate_rows(prepared: Any, config: CompletenessConfig) -> list[dict[str, float]]:
    """TLS on the flux the BLS would search (same pass 1 and band windows)."""
    from transiteye.detection.tls import admitted, tls_search

    settings = config.analysis_settings
    pass1 = two_pass_detrend(prepared, baseline_window_days=settings.baseline_window_days,
                             device="cpu", estimator=settings.detrend_estimator)
    peaks = tls_search(pass1, settings, band_detrender=lambda window: two_pass_detrend(
        prepared, baseline_window_days=window, device="cpu",
        estimator=settings.detrend_estimator).detrended_flux)
    return [{"period_days": p.period_days, "epoch_days": p.epoch_days,
             "duration_hours": p.duration_hours, "depth_ppm": p.depth_ppm, "snr": p.snr,
             "sde": p.sde}
            for p in admitted(peaks, settings.max_candidates, config.tls_sde_threshold)]


NOISE_TIMESCALES_HOURS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 13.0, 18.0, 24.0)


def binned_noise(time_days: np.ndarray, flux: np.ndarray,
                 timescales_hours: Sequence[float] = NOISE_TIMESCALES_HOURS) -> dict[str, float]:
    """Robust scatter (ppm) of the flux averaged in non-overlapping bins of each timescale.

    Bins holding fewer than half their expected cadences (gaps, edges) are dropped; a timescale
    with fewer than eight usable bins is omitted.
    """
    good = np.isfinite(time_days) & np.isfinite(flux)
    time, values = np.asarray(time_days)[good], np.asarray(flux)[good] - 1.0
    if time.size < 16:
        return {}
    cadence = float(np.median(np.diff(time)))
    out: dict[str, float] = {}
    for hours in timescales_hours:
        width = hours / 24.0
        index = np.floor((time - time[0]) / width).astype(np.int64)
        counts = np.bincount(index)
        sums = np.bincount(index, weights=values)
        usable = counts >= max(1.0, 0.5 * width / cadence)
        if np.count_nonzero(usable) < 8:
            continue
        out[f"{hours:g}"] = _robust_sigma(sums[usable] / counts[usable]) * 1e6
    return out


def noise_at(binned: Mapping[str, float], hours: float) -> float | None:
    """Binned scatter (ppm) at ``hours`` by log-log interpolation.

    Below the shortest tabulated timescale it is extrapolated as white noise (1/sqrt(t));
    beyond the longest it is unknown (None).
    """
    points = sorted((float(k), v) for k, v in binned.items() if v and v > 0)
    if not points or hours > points[-1][0]:
        return None
    if hours <= points[0][0]:
        return points[0][1] * math.sqrt(points[0][0] / hours)
    x = np.log([p[0] for p in points])
    y = np.log([p[1] for p in points])
    return float(np.exp(np.interp(math.log(hours), x, y)))


def _robust_sigma(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def _prepare(light_curve: LightCurve, settings: AnalysisSettings):
    return prepare_light_curve(
        light_curve, quality_mask=settings.quality_mask,
        gap_threshold_hours=settings.gap_threshold_hours,
        reject_positive_outliers_sigma=settings.reject_positive_outliers_sigma,
    )


def describe_host(record: Mapping[str, Any], config: CompletenessConfig) -> dict[str, Any]:
    """Read, verify and characterise one substrate host; failures are returned, not raised."""
    path = Path(config.archive_root) / record["relative_path"]
    base = {"host_id": record["source_group_id"], "product_id": record["product_id"]}
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return base | {"failure": f"unreadable: {exc}"}
    if digest != record["expected_sha256"]:
        return base | {"failure": "sha256 mismatch"}
    light_curve = read_tess_light_curve(path)
    radius = _metadata_float(light_curve, "radius")
    logg = _metadata_float(light_curve, "logg")
    teff = _metadata_float(light_curve, "teff")
    if radius is None or logg is None or teff is None or radius <= 0:
        return base | {"failure": "missing TIC radius, log g or Teff"}
    exposure = resolve_exposure(light_curve)
    if exposure.days is None:
        return base | {"failure": "missing exposure keywords"}
    settings = config.analysis_settings
    try:
        prepared = _prepare(light_curve, settings)
        search = blind_search(prepared, settings, device="cpu")
    except Exception as exc:  # recorded per host; the host is excluded from the substrate
        return base | {"failure": f"search: {type(exc).__name__}: {exc}"}
    noise = _robust_sigma(np.asarray(search.pass1.detrended_flux) - 1.0)
    return base | {
        "failure": None,
        "host": asdict(SubstrateHost(
            host_id=record["source_group_id"], product_id=record["product_id"],
            relative_path=record["relative_path"], sha256=digest, radius_rsun=radius,
            density_gcc=stellar_density_gcc(radius, logg_cgs=logg), teff_k=teff,
            exposure_days=float(exposure.days), noise_ppm=noise * 1e6,
            own_candidates=_candidate_rows(search.detection),
            binned_noise_ppm=binned_noise(np.asarray(prepared.time_days),
                                          np.asarray(search.pass1.detrended_flux)),
        )),
    }


# --------------------------------------------------------------------------------------------
# Trials


@dataclass(frozen=True, slots=True)
class TrialSpec:
    trial_id: str
    period_bin: int
    radius_bin: int
    index: int
    host_index: int
    period_days: float
    radius_rearth: float
    impact_parameter: float
    phase: float


def trial_specs(config: CompletenessConfig, host_count: int) -> list[TrialSpec]:
    """Every trial of the run; draws depend only on (seed, cell, trial index)."""
    specs: list[TrialSpec] = []
    pe = np.log(config.period_edges_days)
    re = np.log(config.radius_edges_rearth)
    for i in range(len(pe) - 1):
        for j in range(len(re) - 1):
            for t in range(config.trials_per_cell):
                rng = np.random.default_rng([config.seed, i, j, t])
                specs.append(TrialSpec(
                    trial_id=f"p{i:02d}_r{j:02d}_t{t:04d}", period_bin=i, radius_bin=j, index=t,
                    host_index=int(rng.integers(host_count)),
                    period_days=float(np.exp(rng.uniform(pe[i], pe[i + 1]))),
                    radius_rearth=float(np.exp(rng.uniform(re[j], re[j + 1]))),
                    impact_parameter=float(rng.uniform(0.0, config.max_impact_parameter)),
                    phase=float(rng.uniform(0.0, 1.0)),
                ))
    return specs


def run_trial(spec: TrialSpec, host: SubstrateHost, light_curve: LightCurve,
              config: CompletenessConfig) -> dict[str, Any]:
    """Inject, search and score one trial."""
    settings = config.analysis_settings
    finite = light_curve.time_days[np.isfinite(light_curve.time_days)]
    epoch = float(finite[0] + spec.phase * spec.period_days)
    planet = PlanetInjection(spec.period_days, epoch, spec.radius_rearth, spec.impact_parameter)
    star = Host(host.radius_rsun, host.density_gcc, config.limb_darkening)
    row: dict[str, Any] = asdict(spec) | {
        "host_id": host.host_id, "epoch_days": epoch, "failure": None,
        "recovered": False, "alias_ratio": None, "matched_rank": None, "candidates": [],
    }
    injected, _, geometry = inject_planet(light_curve, planet, star, host.exposure_days)
    row.update({"radius_ratio": geometry.radius_ratio, "a_over_rstar": geometry.a_over_rstar,
                "duration_hours": geometry.duration_hours, "transits": geometry.transits,
                "excluded": None})
    if geometry.a_over_rstar < MIN_A_OVER_RSTAR:
        return row | {"excluded": f"a/R* < {MIN_A_OVER_RSTAR} (inside the Roche limit)"}
    try:
        prepared = _prepare(injected, settings)
    except Exception as exc:
        return row | {"failure": f"prepare: {type(exc).__name__}: {exc}"}
    # Model on the prepared time stamps: expected SNR and the number of covered transits.
    model, _ = transit_model(prepared.time_days, planet, star, host.exposure_days)
    in_transit = model < 1.0
    sigma = host.noise_ppm * 1e-6
    depth = float(np.mean(1.0 - model[in_transit])) if np.any(in_transit) else 0.0
    row["mean_depth_ppm"] = depth * 1e6
    row["in_transit_cadences"] = int(np.count_nonzero(in_transit))
    row["expected_snr"] = (depth * math.sqrt(np.count_nonzero(in_transit)) / sigma
                           if sigma > 0 and np.any(in_transit) else 0.0)
    row["transits_in_data"] = transit_epochs_in_data(
        prepared.time_days, spec.period_days, epoch, max(geometry.duration_hours, 1e-3))
    # Correlated-noise expected SNR: depth over the scatter of transit-length averages,
    # times sqrt(covered transits). Equals expected_snr for white noise.
    sigma_t14 = noise_at(host.binned_noise_ppm, max(geometry.duration_hours, 1e-3))
    row["expected_snr_red"] = (
        depth * 1e6 * math.sqrt(row["transits_in_data"]) / sigma_t14
        if sigma_t14 and row["transits_in_data"] else None)
    time = np.asarray(prepared.time_days)
    baseline = float(np.nanmax(time) - np.nanmin(time))
    row["searched_max_period_days"] = (
        settings.bls_max_period_days if settings.bls_max_period_days is not None
        else max(settings.bls_min_period_days + 0.1, 0.5 * baseline))
    try:
        if config.search_backend == "tls":
            candidates = _tls_candidate_rows(prepared, config)
        else:
            search = blind_search(prepared, settings, device="cpu")
            candidates = list(_candidate_rows(search.detection))
    except Exception as exc:
        return row | {"failure": f"search: {type(exc).__name__}: {exc}"}
    rank, ratio = match_candidate(
        candidates, spec.period_days, epoch, geometry.duration_hours,
        tolerance=config.period_tolerance, aliases=config.aliases,
    )
    return row | {"candidates": candidates, "recovered": rank is not None,
                  "alias_ratio": ratio, "matched_rank": rank}


def _run_host_trials(payload: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any],
                                    str]) -> int:
    """Worker: run all trials of one host and append them to that host's checkpoint file."""
    host_dict, spec_dicts, config_dict, checkpoint = payload
    config = CompletenessConfig(**{
        **config_dict,
        "period_edges_days": tuple(config_dict["period_edges_days"]),
        "radius_edges_rearth": tuple(config_dict["radius_edges_rearth"]),
        "limb_darkening": tuple(config_dict["limb_darkening"]),
        "aliases": tuple(config_dict["aliases"]),
    })
    host = SubstrateHost(**{**host_dict, "own_candidates": tuple(host_dict["own_candidates"])})
    light_curve = read_tess_light_curve(Path(config.archive_root) / host.relative_path)
    path = Path(checkpoint)
    done = 0
    with path.open("a", encoding="utf-8") as stream:
        for spec_dict in spec_dicts:
            spec = TrialSpec(**spec_dict)
            try:
                row = run_trial(spec, host, light_curve, config)
            except Exception as exc:  # an unexpected failure is a recorded failed trial
                row = asdict(spec) | {"host_id": host.host_id, "recovered": False,
                                      "failure": f"trial: {type(exc).__name__}: {exc}",
                                      "candidates": []}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            done += 1
    return done


def _read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:  # a line cut by an interrupted write
                    continue
    return rows


# --------------------------------------------------------------------------------------------
# Summary


def _counted(trial: Mapping[str, Any]) -> bool:
    return trial.get("failure") is None and not trial.get("excluded")


def _stratum(trials: Sequence[Mapping[str, Any]], config: CompletenessConfig) -> dict[str, Any]:
    n_p = len(config.period_edges_days) - 1
    n_r = len(config.radius_edges_rearth) - 1
    cells = []
    for i in range(n_p):
        for j in range(n_r):
            group = [t for t in trials if t["period_bin"] == i and t["radius_bin"] == j]
            valid = [t for t in group if _counted(t)]
            k = sum(bool(t["recovered"]) for t in valid)
            n = len(valid)
            snr = [t["expected_snr"] for t in valid]
            cells.append({
                "period_bin": i, "radius_bin": j,
                "period_days": [config.period_edges_days[i], config.period_edges_days[i + 1]],
                "radius_rearth": [config.radius_edges_rearth[j], config.radius_edges_rearth[j + 1]],
                "trials": len(group), "counted": n,
                "failures": sum(t.get("failure") is not None for t in group),
                "excluded": sum(bool(t.get("excluded")) for t in group),
                "recovered": k,
                "alias_recovered": sum(bool(t["recovered"]) and t.get("alias_ratio") != 1.0
                                       for t in valid),
                "fraction": k / n if n else None,
                "wilson68": list(wilson_interval(k, n, Z_68)),
                "wilson95": list(wilson_interval(k, n, Z_95)),
                "median_expected_snr": float(np.median(snr)) if snr else None,
                "fraction_two_or_more_transits": (
                    sum(t.get("transits_in_data", 0) >= 2 for t in valid) / n if n else None),
                **_searchable(valid),
            })
    valid = [t for t in trials if _counted(t)]
    snr_edges = [0, 2, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 50, 100, 1e9]
    two = [t for t in valid if t.get("transits_in_data", 0) >= 2]
    curve = []
    for low, high in zip(snr_edges[:-1], snr_edges[1:], strict=True):
        group = [t for t in two if low <= t["expected_snr"] < high]
        k = sum(bool(t["recovered"]) for t in group)
        curve.append({"expected_snr": [low, high], "trials": len(group), "recovered": k,
                      "fraction": k / len(group) if group else None,
                      "wilson95": list(wilson_interval(k, len(group), Z_95))})
    return {"trials": len(trials), "counted": len(valid),
            "failures": sum(t.get("failure") is not None for t in trials),
            "excluded": sum(bool(t.get("excluded")) for t in trials),
            "recovered": sum(bool(t["recovered"]) for t in valid),
            "cells": cells, "recovery_vs_expected_snr": curve}


def _is_searchable(trial: Mapping[str, Any]) -> bool:
    longest = trial.get("searched_max_period_days")
    return (trial.get("transits_in_data", 0) >= 2 and longest is not None
            and trial["period_days"] <= longest)


def _searchable(valid: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Recovery over trials the search can in principle find: two or more covered transits and
    a period inside the searched range. Basis of the revised strong-signal gate (2026-12-22)."""
    group = [t for t in valid if _is_searchable(t)]
    if not group or any(t.get("expected_snr_red") is None for t in group):
        return {"searchable": len(group), "searchable_recovered": None,
                "searchable_fraction": None, "searchable_median_expected_snr_red": None}
    k = sum(bool(t["recovered"]) for t in group)
    return {"searchable": len(group), "searchable_recovered": k,
            "searchable_fraction": k / len(group),
            "searchable_wilson95": list(wilson_interval(k, len(group), Z_95)),
            "searchable_median_expected_snr_red": float(
                np.median([t["expected_snr_red"] for t in group]))}


def strong_signal_gate(summary: Mapping[str, Any], *, min_trials: int = 50,
                       snr: float = 20.0, recovery: float = 0.95) -> dict[str, Any]:
    """Revised Phase 2 gate (PLAN, 2026-12-22): every cell whose searchable trials have median
    correlated-noise expected SNR above ``snr`` and at least ``min_trials`` counted trials must
    recover at least ``recovery`` of its searchable trials."""
    qualifying = [c for c in summary["cells"]
                  if c.get("searchable_median_expected_snr_red") is not None
                  and c["searchable_median_expected_snr_red"] > snr
                  and c["counted"] >= min_trials]
    failing = [c for c in qualifying if c["searchable_fraction"] < recovery]
    return {"qualifying_cells": len(qualifying), "failing_cells": len(failing),
            "passes": bool(qualifying) and not failing,
            "failing": [{"period_days": c["period_days"], "radius_rearth": c["radius_rearth"],
                         "searchable": c["searchable"], "fraction": c["searchable_fraction"]}
                        for c in failing]}


def per_trial_strong_gate(trials: Sequence[Mapping[str, Any]], *, snr: float = 20.0,
                          recovery: float = 0.95, min_cell_trials: int = 20) -> dict[str, Any]:
    """Phase 2 criterion (c) as frozen on 2026-12-22 before map v3 (PLAN).

    A strong trial is searchable and has its *own* correlated-noise expected SNR above ``snr``.
    Passes when the pooled 95% Wilson lower bound is at least ``recovery`` and every cell with
    at least ``min_cell_trials`` strong trials recovers at least ``recovery`` of them.
    """
    searchable = [t for t in trials if _counted(t) and _is_searchable(t)]
    strong = [t for t in searchable if (t.get("expected_snr_red") or 0.0) > snr]
    by_cell: dict[tuple[int, int], list[bool]] = {}
    for t in strong:
        by_cell.setdefault((t["period_bin"], t["radius_bin"]), []).append(bool(t["recovered"]))
    tested = {key: hits for key, hits in by_cell.items() if len(hits) >= min_cell_trials}
    failing = [{"period_bin": key[0], "radius_bin": key[1], "strong": len(hits),
                "recovered": sum(hits)}
               for key, hits in sorted(tested.items()) if sum(hits) / len(hits) < recovery]
    k, n = sum(bool(t["recovered"]) for t in strong), len(strong)
    interval = list(wilson_interval(k, n, Z_95))
    return {"strong_trials": n, "recovered": k, "wilson95": interval,
            "searchable_without_noise_estimate": sum(
                t.get("expected_snr_red") is None for t in searchable),
            "cells_tested": len(tested), "failing_cells": failing,
            "missed_trial_ids": sorted(t["trial_id"] for t in strong if not t["recovered"]),
            "passes": bool(tested) and interval[0] >= recovery and not failing}


def summarise(trials: Sequence[Mapping[str, Any]], config: CompletenessConfig,
              quiet_hosts: Iterable[str] = ()) -> dict[str, Any]:
    """Per-cell recovery with Wilson intervals and the SNR physics check, for all hosts and for
    hosts whose own blind search returned no candidate ("quiet")."""
    quiet = set(quiet_hosts)
    overall = _stratum(trials, config)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "config_sha256": config.identity(),
        "snr_threshold": config.analysis_settings.snr_threshold,
        "min_a_over_rstar": MIN_A_OVER_RSTAR,
        **{k: overall[k] for k in ("trials", "counted", "failures", "excluded", "recovered")},
        "cells": overall["cells"],
        "recovery_vs_expected_snr": overall["recovery_vs_expected_snr"],
        "quiet_hosts": _stratum([t for t in trials if t.get("host_id") in quiet], config),
    }
    if any(t.get("expected_snr_red") is not None for t in trials):
        summary["strong_signal_gate"] = strong_signal_gate(summary)
        summary["strong_signal_gate_per_trial"] = per_trial_strong_gate(trials)
    return summary


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.10g}") if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v) for v in value]
    return value


def plot_map(summary: Mapping[str, Any], config: CompletenessConfig, path: Path,
             title: str = "Injection-recovery completeness (68% Wilson intervals)") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_p = len(config.period_edges_days) - 1
    n_r = len(config.radius_edges_rearth) - 1
    grid = np.full((n_r, n_p), np.nan)
    for cell in summary["cells"]:
        if cell["fraction"] is not None:
            grid[cell["radius_bin"], cell["period_bin"]] = cell["fraction"]
    figure, axis = plt.subplots(figsize=(8, 6.5), dpi=150)
    mesh = axis.pcolormesh(config.period_edges_days, config.radius_edges_rearth, grid,
                           vmin=0, vmax=1, cmap="viridis", shading="flat")
    for cell in summary["cells"]:
        if cell["fraction"] is None:
            continue
        x = math.sqrt(cell["period_days"][0] * cell["period_days"][1])
        y = math.sqrt(cell["radius_rearth"][0] * cell["radius_rearth"][1])
        low, high = cell["wilson68"]
        axis.text(x, y, f"{cell['fraction']:.2f}\n[{low:.2f},{high:.2f}]\nn={cell['counted']}",
                  ha="center", va="center", fontsize=6,
                  color="white" if cell["fraction"] < 0.6 else "black")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Orbital period [days]")
    axis.set_ylabel("Planet radius [Earth radii]")
    axis.set_title(title)
    figure.colorbar(mesh, ax=axis, label="Recovered fraction")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_snr_curve(summary: Mapping[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in summary["recovery_vs_expected_snr"] if r["trials"]]
    centres = [math.sqrt(max(r["expected_snr"][0], 0.5) * min(r["expected_snr"][1], 200))
               for r in rows]
    fraction = [r["fraction"] for r in rows]
    # Clip rounding residue (values are stored to 10 significant digits).
    low = [max(0.0, r["fraction"] - r["wilson95"][0]) for r in rows]
    high = [max(0.0, r["wilson95"][1] - r["fraction"]) for r in rows]
    figure, axis = plt.subplots(figsize=(7, 4.5), dpi=150)
    axis.errorbar(centres, fraction, yerr=[low, high], fmt="o-", capsize=3)
    axis.axvline(summary["snr_threshold"], color="grey", linestyle="--", label="detection threshold")
    axis.set_xscale("log")
    axis.set_xlabel("Expected matched-filter SNR")
    axis.set_ylabel("Recovered fraction (95% Wilson)")
    axis.set_title("Recovery versus expected SNR (two or more transits in data)")
    axis.set_ylim(-0.02, 1.02)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


# --------------------------------------------------------------------------------------------
# Orchestration


def run_completeness(config_path: Path, output_dir: Path, *, workers: int = 1,
                     max_trials: int | None = None, manifest: Path | None = None,
                     archive_root: Path | None = None) -> dict[str, Any]:
    """Build (or resume) the substrate and the trials, then write the map and its summary."""
    config = load_config(config_path, manifest=manifest, archive_root=archive_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    identity = config.identity()
    (output_dir / "config.json").write_text(
        json.dumps(_config_dict(config) | {"config_sha256": identity}, indent=1, default=list))

    substrate_path = output_dir / "substrate.json"
    manifest_path = Path(config.manifest)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if substrate_path.exists():
        substrate = json.loads(substrate_path.read_text())
        if substrate["config_sha256"] != identity:
            raise ValueError("The output directory holds a different configuration's run.")
    else:
        records = select_substrate_records(json.loads(manifest_path.read_text()), config)
        with ProcessPoolExecutor(max(1, workers)) as pool:
            described = list(pool.map(describe_host, records, [config] * len(records)))
        hosts = [d["host"] for d in described if d["failure"] is None][: config.substrate_size]
        substrate = {
            "config_sha256": identity, "manifest_sha256": manifest_sha,
            "hosts": hosts,
            "excluded": [{k: d[k] for k in ("host_id", "product_id", "failure")}
                         for d in described if d["failure"] is not None],
        }
        if len(hosts) < config.substrate_size:
            LOGGER.warning("Substrate has %d of %d requested hosts", len(hosts),
                           config.substrate_size)
        substrate_path.write_text(json.dumps(substrate, indent=1))
    hosts = substrate["hosts"]
    if not hosts:
        raise ValueError("No usable substrate hosts.")

    checkpoint_dir = output_dir / "trials"
    checkpoint_dir.mkdir(exist_ok=True)
    done = {row["trial_id"] for row in _read_jsonl(sorted(checkpoint_dir.glob("*.jsonl")))}
    specs = [s for s in trial_specs(config, len(hosts)) if s.trial_id not in done]
    if max_trials is not None:
        specs = specs[:max_trials]
    by_host: dict[int, list[dict[str, Any]]] = {}
    for spec in specs:
        by_host.setdefault(spec.host_index, []).append(asdict(spec))
    payloads = [
        (hosts[index], items, _config_dict(config),
         str(checkpoint_dir / f"{hosts[index]['host_id']}.jsonl"))
        for index, items in sorted(by_host.items())
    ]
    LOGGER.info("Running %d trials over %d hosts (%d already done)", len(specs), len(payloads),
                len(done))
    if payloads:
        with ProcessPoolExecutor(max(1, workers)) as pool:
            for finished in pool.map(_run_host_trials, payloads):
                LOGGER.info("host finished: %d trials", finished)

    trials = _read_jsonl(sorted(checkpoint_dir.glob("*.jsonl")))
    unique: dict[str, dict[str, Any]] = {}
    for row in trials:
        unique.setdefault(row["trial_id"], row)
    ordered = [unique[key] for key in sorted(unique)]
    quiet = {h["host_id"] for h in hosts if not h["own_candidates"]}
    summary = summarise(ordered, config, quiet) | {
        "manifest_sha256": substrate["manifest_sha256"], "code_version": __version__,
        "substrate_hosts": len(hosts), "substrate_excluded": len(substrate["excluded"]),
        "complete": len(ordered) == len(trial_specs(config, len(hosts))),
    }
    summary = _rounded(summary)
    (output_dir / "completeness.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    _write_trials_parquet(ordered, output_dir / "trials.parquet")
    plot_map(summary, config, output_dir / "completeness.png")
    plot_snr_curve(summary, output_dir / "recovery_vs_snr.png")
    if summary["quiet_hosts"]["counted"]:
        quiet_summary = summary["quiet_hosts"] | {"snr_threshold": summary["snr_threshold"]}
        plot_map(quiet_summary, config, output_dir / "completeness_quiet_hosts.png",
                 title="Completeness, hosts without their own detected signal")
        plot_snr_curve(quiet_summary, output_dir / "recovery_vs_snr_quiet_hosts.png")
    return summary


def _write_trials_parquet(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    flat = [dict(row) | {"candidates": json.dumps(row.get("candidates", []))} for row in rows]
    pq.write_table(pa.Table.from_pylist(flat), path)
