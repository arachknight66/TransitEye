"""Ledger A harness: depth retention of the detrender on injections of known shape."""

import numpy as np
import pytest

from transiteye.domain.models import AnalysisSettings, LightCurve, Provenance
from transiteye.evaluation.transfer_function import (
    injection_grid,
    run_transfer_study,
    summarise_retention,
)


def _host(seed: int, amplitude: float) -> tuple[str, LightCurve]:
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, 10.0, 6.0 / 1440.0)
    flux = 1 + amplitude * np.sin(2 * np.pi * time / 4.0) + rng.normal(0, 5e-4, time.size)
    provenance = Provenance(
        source_uri="synthetic", source_path=None, checksum_sha256=None,
        product_type="synthetic", target_id=f"h{seed}", sector=1,
        time_system="TDB", time_reference="BTJD",
    )
    return f"h{seed}", LightCurve(
        time_days=time, flux=flux, flux_error=np.full(time.size, 5e-4), quality=None,
        cadence_number=None, centroid_column=None, centroid_row=None,
        flux_kind="PDCSAP_FLUX", flux_unit=None, provenance=provenance,
    )


def test_grid_skips_unphysical_durations():
    grid = injection_grid([0.5, 4.0], [2.0, 4.0], [1000.0])
    assert all(i.duration_hours / 24 < 0.25 * i.period_days for i in grid)
    assert len(grid) == 3


def test_masked_measurement_keeps_depth_while_search_view_attenuates_long_events():
    settings = AnalysisSettings(1, 6.0, 5.0, "cpu")
    rows = run_transfer_study(
        [_host(0, 0.004)], injection_grid([3.0], [1.0, 8.0], [2000.0]), settings, search=False
    )
    summary = summarise_retention(rows)
    assert summary[1.0]["median_retention"] == pytest.approx(1.0, abs=0.01)
    assert summary[8.0]["median_retention"] == pytest.approx(1.0, abs=0.01)
    # Unmasked detrending absorbs part of a long transit on a spotted star.
    assert summary[8.0]["median_search_retention"] < summary[1.0]["median_search_retention"]
    assert all(r.failure is None for r in rows)
