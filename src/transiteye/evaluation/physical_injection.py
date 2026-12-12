"""Inject transiting planets in physical units into delivered light curves, before any processing.

A completeness map is indexed by planet radius and orbital period, so the injected signal must be
generated from those quantities through the host star, not from an assumed depth and duration:

* ``k = Rp / R*`` from the planet radius (Earth radii) and the TIC stellar radius;
* ``a / R* = (G rho* P^2 / 3 pi)^(1/3)`` (Kepler's third law with ``Mp << M*``) from the host's
  mean density;
* ``cos i = b / (a / R*)`` for a circular orbit with impact parameter ``b``;
* a quadratic limb-darkened batman model, integrated over the product's exposure.

The resulting full duration follows Seager & Mallen-Ornelas (2003, eq. 3),
``T14 = (P / pi) arcsin[ sqrt((1 + k)^2 - b^2) / ((a / R*) sin i) ]``, and the depth at mid-transit is
``k^2`` times the limb-darkening factor ``I(mu) / <I>`` at ``mu = sqrt(1 - b^2)``, which
:func:`analytic_central_depth` evaluates for small planets.

The signal multiplies the delivered flux, so it passes through quality masking, normalisation,
detrending and the search exactly like a real transit: the filter's damage is part of what is
measured. Constants are the IAU 2015 nominal values (Resolution B3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import batman
import numpy as np
from numpy.typing import NDArray

from transiteye.domain.models import LightCurve

G_CGS = 6.67430e-8  # CODATA 2018, cm^3 g^-1 s^-2
R_SUN_CM = 6.957e10  # IAU 2015 nominal solar radius
R_EARTH_CM = 6.3781e8  # IAU 2015 nominal equatorial Earth radius
GM_SUN_CGS = 1.3271244e26  # IAU 2015 nominal solar mass parameter, cm^3 s^-2
SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True, slots=True)
class Host:
    """Stellar parameters needed to turn a planet radius and period into a transit."""

    radius_rsun: float
    density_gcc: float
    limb_darkening: tuple[float, float]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.radius_rsun) and self.radius_rsun > 0):
            raise ValueError("Host radius must be finite and positive.")
        if not (math.isfinite(self.density_gcc) and self.density_gcc > 0):
            raise ValueError("Host density must be finite and positive.")
        u1, u2 = self.limb_darkening
        # Physical quadratic law: positive intensity everywhere and decreasing toward the limb.
        if not (u1 + u2 < 1.0 and u1 >= 0.0 and u1 + 2.0 * u2 >= 0.0):
            raise ValueError("Quadratic limb-darkening coefficients are unphysical.")


@dataclass(frozen=True, slots=True)
class PlanetInjection:
    """One injected planet; ``epoch_days`` is in the light curve's own time system."""

    period_days: float
    epoch_days: float
    radius_rearth: float
    impact_parameter: float


@dataclass(frozen=True, slots=True)
class TransitGeometry:
    """Derived geometry of an injected transit."""

    radius_ratio: float
    a_over_rstar: float
    inclination_deg: float
    duration_hours: float
    transits: bool


def stellar_density_gcc(
    radius_rsun: float, *, mass_msun: float | None = None, logg_cgs: float | None = None
) -> float:
    """Mean stellar density from radius and either mass or surface gravity."""
    if not (math.isfinite(radius_rsun) and radius_rsun > 0):
        raise ValueError("Stellar radius must be finite and positive.")
    radius_cm = radius_rsun * R_SUN_CM
    if mass_msun is not None and math.isfinite(mass_msun) and mass_msun > 0:
        gm = mass_msun * GM_SUN_CGS
    elif logg_cgs is not None and math.isfinite(logg_cgs):
        gm = 10.0**logg_cgs * radius_cm**2
    else:
        raise ValueError("Stellar density needs a positive mass or a finite log g.")
    return 3.0 * gm / (4.0 * math.pi * G_CGS * radius_cm**3)


def a_over_rstar(period_days: float, density_gcc: float) -> float:
    """Scaled semi-major axis from Kepler's third law, neglecting the planet's mass."""
    period_s = period_days * SECONDS_PER_DAY
    return (G_CGS * density_gcc * period_s**2 / (3.0 * math.pi)) ** (1.0 / 3.0)


def transit_geometry(planet: PlanetInjection, host: Host) -> TransitGeometry:
    """Radius ratio, orbit and full transit duration for a circular orbit."""
    if planet.period_days <= 0 or planet.radius_rearth <= 0 or planet.impact_parameter < 0:
        raise ValueError("Period and radius must be positive and impact parameter nonnegative.")
    k = planet.radius_rearth * R_EARTH_CM / (host.radius_rsun * R_SUN_CM)
    a_rs = a_over_rstar(planet.period_days, host.density_gcc)
    b = planet.impact_parameter
    cos_i = b / a_rs
    if cos_i >= 1.0:
        return TransitGeometry(k, a_rs, 0.0, 0.0, False)
    inclination = math.degrees(math.acos(cos_i))
    chord = (1.0 + k) ** 2 - b**2
    if chord <= 0.0:
        return TransitGeometry(k, a_rs, inclination, 0.0, False)
    sin_i = math.sqrt(1.0 - cos_i**2)
    argument = min(1.0, math.sqrt(chord) / (a_rs * sin_i))
    duration_days = planet.period_days / math.pi * math.asin(argument)
    return TransitGeometry(k, a_rs, inclination, duration_days * 24.0, True)


def analytic_central_depth(radius_ratio: float, impact_parameter: float,
                           limb_darkening: tuple[float, float]) -> float:
    """Small-planet depth at mid-transit: ``k^2 I(mu) / <I>`` for the quadratic law."""
    u1, u2 = limb_darkening
    mu = math.sqrt(max(0.0, 1.0 - impact_parameter**2))
    intensity = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2
    mean_intensity = 1.0 - u1 / 3.0 - u2 / 6.0
    return radius_ratio**2 * intensity / mean_intensity


def supersample_factor(exposure_days: float) -> int:
    """Odd sub-sample count giving at most ~0.5 min per sub-exposure (minimum 5)."""
    minutes = exposure_days * 1440.0
    count = max(5, math.ceil(minutes / 0.5))
    return count if count % 2 == 1 else count + 1


def transit_model(
    time_days: NDArray[np.float64],
    planet: PlanetInjection,
    host: Host,
    exposure_days: float,
) -> tuple[NDArray[np.float64], TransitGeometry]:
    """Relative flux (1 out of transit) of the injected planet at each time stamp."""
    geometry = transit_geometry(planet, host)
    time = np.asarray(time_days, dtype=np.float64)
    if not geometry.transits:
        return np.ones_like(time), geometry
    params = batman.TransitParams()
    params.t0 = planet.epoch_days
    params.per = planet.period_days
    params.rp = geometry.radius_ratio
    params.a = geometry.a_over_rstar
    params.inc = geometry.inclination_deg
    params.ecc = 0.0
    params.w = 90.0
    params.u = list(host.limb_darkening)
    params.limb_dark = "quadratic"
    finite = np.isfinite(time)
    model = np.ones_like(time)
    if np.any(finite):
        evaluator = batman.TransitModel(
            params, time[finite], supersample_factor=supersample_factor(exposure_days),
            exp_time=exposure_days,
        )
        model[finite] = evaluator.light_curve(params)
    return model, geometry


def inject_planet(
    light_curve: LightCurve,
    planet: PlanetInjection,
    host: Host,
    exposure_days: float,
) -> tuple[LightCurve, NDArray[np.float64], TransitGeometry]:
    """Multiply a planet transit into the delivered flux; errors, flags and centroids are kept.

    Returns the injected light curve, the model, and the derived geometry. Non-finite fluxes stay
    non-finite, so quality and gap handling downstream is unchanged.
    """
    if not (math.isfinite(exposure_days) and exposure_days > 0):
        raise ValueError("Exposure must be finite and positive.")
    model, geometry = transit_model(light_curve.time_days, planet, host, exposure_days)
    flux = np.asarray(light_curve.flux, dtype=np.float64) * model
    metadata = dict(light_curve.metadata)
    metadata.update({
        "injected_period_days": repr(planet.period_days),
        "injected_epoch_days": repr(planet.epoch_days),
        "injected_radius_rearth": repr(planet.radius_rearth),
        "injected_impact_parameter": repr(planet.impact_parameter),
        "injected_duration_hours": repr(geometry.duration_hours),
    })
    return replace(light_curve, flux=flux, metadata=metadata), model, geometry


def transit_epochs_in_data(
    time_days: NDArray[np.float64], period_days: float, epoch_days: float, duration_hours: float,
    *, min_coverage: float = 0.5, cadence_days: float | None = None,
) -> int:
    """Number of transits with at least ``min_coverage`` of their expected cadences present."""
    time = np.asarray(time_days, dtype=np.float64)
    time = time[np.isfinite(time)]
    if time.size < 2 or period_days <= 0 or duration_hours <= 0:
        return 0
    cadence = cadence_days or float(np.median(np.diff(np.sort(time))))
    duration = duration_hours / 24.0
    expected = max(1.0, duration / cadence)
    cycles = np.round((time - epoch_days) / period_days)
    in_transit = np.abs(time - (epoch_days + cycles * period_days)) <= 0.5 * duration
    if not np.any(in_transit):
        return 0
    _, counts = np.unique(cycles[in_transit], return_counts=True)
    return int(np.count_nonzero(counts >= min_coverage * expected))
