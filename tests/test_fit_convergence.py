"""Regression: the trapezoid fit must converge on sharp-edged (box-like) transits.

The historical soft-L1 scale (0.1 applied to sigma-weighted residuals) made the loss effectively L1,
and the fit hit max_nfev on a clean 4,000 ppm box. With the scale at 3 sigma the same data converge
to the injected duration.
"""

import numpy as np
import pytest

from transiteye.characterization.fitting import _robust_f_scale, fit_trapezoid


def _box(seed=3, sigma=1e-3, depth=4e-3, period=1.5, half_width=0.05):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, 6.0, 10.0 / 1440.0)
    flux = 1 + rng.normal(0, sigma, time.size)
    phase = ((time - 0.7 + 0.5 * period) % period) - 0.5 * period
    flux[np.abs(phase) < half_width] -= depth
    return time, flux, np.full(time.size, sigma)


# Initial values are those the blind search handed to the fit in the failing service run.
INIT = dict(init_epoch=0.696875, init_period=1.5004007, init_duration_hours=2.25, init_depth_ppm=4051.5)


def test_legacy_scale_fails_on_a_clean_box():
    time, flux, err = _box()
    with pytest.raises(RuntimeError, match="did not converge"):
        fit_trapezoid(time, flux, err, **INIT, exposure_days=10 / 1440, robust_scale_sigma=None)


@pytest.mark.parametrize("seed", [3, 4, 5])
@pytest.mark.parametrize("with_errors", [True, False])
def test_three_sigma_scale_recovers_box_duration_and_depth(seed, with_errors):
    time, flux, err = _box(seed=seed)
    params, _, chi2_nu, _ = fit_trapezoid(
        time, flux, err if with_errors else None, **INIT, exposure_days=10 / 1440
    )
    # Injected box: 2.4 h, 4,000 ppm. At this SNR the total duration T14 and the ingress fraction f
    # are partly degenerate; the data constrain the full width at half depth, T14 (1 - f/2), which
    # is the box width. 10-minute cadence resolves it to about +-0.1 h.
    fwhm = params["duration_hours"] * (1 - 0.5 * params["ingress_fraction"])
    assert fwhm == pytest.approx(2.4, abs=0.12)
    assert params["depth_ppm"] == pytest.approx(4000, rel=0.06)
    if with_errors:
        assert chi2_nu == pytest.approx(1.0, abs=0.1)


def test_unweighted_scale_is_in_flux_units():
    rng = np.random.default_rng(0)
    flux = 1 + rng.normal(0, 2e-3, 20_000)
    assert _robust_f_scale(flux, None, 3.0, 0.1) == pytest.approx(6e-3, rel=0.03)
    assert _robust_f_scale(flux, np.ones_like(flux), 3.0, 0.1) == 3.0
    assert _robust_f_scale(flux, None, None, 0.1) == 0.1


def _curve(metadata):
    from transiteye.domain.models import LightCurve, Provenance

    time = np.arange(0.0, 1.0, 200.0 / 86400.0)
    provenance = Provenance(
        source_uri="synthetic", source_path=None, checksum_sha256=None, product_type="synthetic",
        target_id="x", sector=1, time_system="TDB", time_reference="BTJD", metadata=metadata,
    )
    return LightCurve(
        time_days=time, flux=np.ones_like(time), flux_error=None, quality=None,
        cadence_number=None, centroid_column=None, centroid_row=None,
        flux_kind="PDCSAP_FLUX", flux_unit=None, provenance=provenance,
    )


def test_fit_exposure_follows_product_metadata_unless_pinned():
    from transiteye.domain.models import AnalysisSettings
    from transiteye.execution.service import _fit_exposure

    ffi = _curve({"INT_TIME": "1.98", "NUM_FRM": "100"})  # 200-s FFI cadence
    days, source = _fit_exposure(ffi, AnalysisSettings(1, 6.0, 5.0, "cpu"))
    assert days == pytest.approx(198.0 / 86400.0) and source == "INT_TIME*NUM_FRM"
    legacy = AnalysisSettings(1, 6.0, 5.0, "cpu", exposure_policy="assume_2min")
    assert _fit_exposure(ffi, legacy) == (pytest.approx(2 / 1440), "assumed_2min")
    user = AnalysisSettings(1, 6.0, 5.0, "cpu", trapezoid_exposure_days=30 / 1440)
    assert _fit_exposure(ffi, user) == (pytest.approx(30 / 1440), "user_supplied")
    assert _fit_exposure(_curve({}), AnalysisSettings(1, 6.0, 5.0, "cpu"))[1] == (
        "assumed_2min_missing_metadata"
    )
