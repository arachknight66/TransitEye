"""Physical-unit planet injection (completeness plan, Phase 1)."""

import math

import numpy as np
import pytest

from transiteye.domain.models import LightCurve, Provenance
from transiteye.evaluation.physical_injection import (
    Host,
    PlanetInjection,
    a_over_rstar,
    analytic_central_depth,
    inject_planet,
    stellar_density_gcc,
    supersample_factor,
    transit_epochs_in_data,
    transit_geometry,
    transit_model,
)

SUN = Host(radius_rsun=1.0, density_gcc=stellar_density_gcc(1.0, mass_msun=1.0),
           limb_darkening=(0.4, 0.25))


def _flat(days=27.0, cadence_min=2.0):
    time = np.arange(0.0, days, cadence_min / 1440.0)
    provenance = Provenance(
        source_uri="synthetic", source_path=None, checksum_sha256=None,
        product_type="synthetic", target_id="flat", sector=1,
        time_system="TDB", time_reference="BTJD",
    )
    return LightCurve(
        time_days=time, flux=np.full(time.size, 1000.0), flux_error=np.full(time.size, 1.0),
        quality=np.zeros(time.size, dtype=np.int64), cadence_number=None,
        centroid_column=None, centroid_row=None, flux_kind="PDCSAP_FLUX", flux_unit="e-/s",
        provenance=provenance,
    )


def test_solar_density_and_earth_orbit():
    assert stellar_density_gcc(1.0, mass_msun=1.0) == pytest.approx(1.41, abs=0.01)
    # log g = 4.438 is the nominal solar surface gravity.
    assert stellar_density_gcc(1.0, logg_cgs=4.438) == pytest.approx(1.41, rel=0.01)
    assert a_over_rstar(365.25, SUN.density_gcc) == pytest.approx(215.0, rel=0.01)


def test_hot_jupiter_duration_matches_seager_mallen_ornelas():
    planet = PlanetInjection(3.0, 1.0, 11.2, 0.0)
    geometry = transit_geometry(planet, SUN)
    k = geometry.radius_ratio
    expected = 3.0 / math.pi * math.asin((1 + k) / geometry.a_over_rstar) * 24
    assert geometry.duration_hours == pytest.approx(expected, rel=1e-9)
    assert 2.5 < geometry.duration_hours < 3.5  # a 3-day hot Jupiter transits for about 3 h


@pytest.mark.parametrize("b", [0.0, 0.5])
def test_injected_depth_and_duration_on_noiseless_substrate(b):
    planet = PlanetInjection(5.0, 2.3, 2.5, b)
    injected, model, geometry = inject_planet(_flat(), planet, SUN, 2.0 / 1440.0)
    depth = 1.0 - float(np.min(injected.flux / 1000.0))
    expected = analytic_central_depth(geometry.radius_ratio, b, SUN.limb_darkening)
    assert depth == pytest.approx(expected, rel=0.02)
    # Full duration: affected cadence centres span T14 plus one exposure (integration smears
    # each contact by half an exposure), less at most one cadence of sampling.
    time = injected.time_days
    first = (time > planet.epoch_days - 0.5) & (time < planet.epoch_days + 0.5) & (model < 1.0)
    span_hours = (time[first].max() - time[first].min()) * 24
    cadence_hours = 2.0 / 60.0
    assert geometry.duration_hours - cadence_hours <= span_hours
    assert span_hours <= geometry.duration_hours + cadence_hours
    assert injected.metadata["injected_radius_rearth"] == repr(2.5)
    np.testing.assert_array_equal(injected.flux_error, np.ones(time.size))


def test_non_transiting_geometry_injects_nothing():
    planet = PlanetInjection(2.0, 0.5, 1.0, 50.0)
    model, geometry = transit_model(_flat().time_days, planet, SUN, 2.0 / 1440.0)
    assert not geometry.transits
    assert np.all(model == 1.0)


def test_non_finite_flux_stays_non_finite():
    light_curve = _flat()
    flux = light_curve.flux.copy()
    flux[100:110] = np.nan
    from dataclasses import replace

    injected, _, _ = inject_planet(replace(light_curve, flux=flux),
                                   PlanetInjection(3.0, 0.1, 2.0, 0.2), SUN, 2.0 / 1440.0)
    assert np.all(np.isnan(injected.flux[100:110]))


def test_long_exposure_smears_ingress_but_conserves_transit_area():
    time = np.arange(0.0, 6.0, 1.0 / 1440.0)
    planet = PlanetInjection(3.0, 1.5, 3.0, 0.3)
    short, _ = transit_model(time, planet, SUN, 2.0 / 1440.0)
    long, _ = transit_model(time, planet, SUN, 30.0 / 1440.0)
    assert supersample_factor(30.0 / 1440.0) % 2 == 1
    assert np.sum(1 - long) == pytest.approx(np.sum(1 - short), rel=0.01)
    assert np.max(1 - long) < np.max(1 - short)


def test_unphysical_limb_darkening_is_rejected():
    with pytest.raises(ValueError):
        Host(1.0, 1.4, (1.2, 0.1))


def test_transit_count_respects_gaps():
    time = np.arange(0.0, 20.0, 2.0 / 1440.0)
    keep = ~((time > 9.0) & (time < 12.0))
    assert transit_epochs_in_data(time, 5.0, 1.0, 3.0) == 4
    assert transit_epochs_in_data(time[keep], 5.0, 1.0, 3.0) == 3
