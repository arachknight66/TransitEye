"""Vetting measured on inverted nulls and on recovered injections."""

import numpy as np
from test_completeness import _miniature

from transiteye.domain.models import AnalysisSettings
from transiteye.evaluation.completeness import _prepare, run_completeness
from transiteye.evaluation.null_calibration import make_null
from transiteye.evaluation.vetting_reliability import (
    inverted_light_curve,
    run_vetting_reliability,
    sample_recovered,
    summarise_vetting,
)
from transiteye.io.fits import read_tess_light_curve


def test_inversion_matches_the_calibrated_null_on_the_same_cadences(tmp_path):
    from dataclasses import replace

    _miniature(tmp_path)
    light_curve = read_tess_light_curve(tmp_path / "archive" / "host0.fits")
    flux = np.array(light_curve.flux, dtype=float)
    flux[200:210] *= 0.9  # an eclipse: must survive as a bump
    flux[500] *= 1.5  # a flare: rejected on the upright flux, so absent from the null
    light_curve = replace(light_curve, flux=flux)
    settings = AnalysisSettings(3, 7.0, 5.0, "cpu")
    upright = _prepare(light_curve, settings)
    null = _prepare(inverted_light_curve(light_curve, settings),
                    replace(settings, reject_positive_outliers_sigma=None))
    expected = make_null(upright, "inverted", np.random.default_rng(0))
    assert np.array_equal(null.time_days, upright.time_days)
    np.testing.assert_allclose(null.flux_normalized, expected.flux_normalized, atol=1e-12)
    assert null.flux_normalized.max() > 1.09


def _candidate(snr, status, failed=()):
    return {"snr": snr, "status": status, "failed": list(failed)}


def test_summary_counts_stars_and_injections():
    null = [
        ("quiet", False, []),
        ("rejected", True, [_candidate(30.0, "likely_false_positive", ["odd_even"])]),
        ("passes", True, [_candidate(8.5, "candidate"),
                          _candidate(40.0, "likely_false_positive", ["secondary"])]),
        ("unvetted", False, [_candidate(9.5, "insufficient_vetting")]),
    ]
    rows = [{"key": k, "arm": "null", "failure": None, "host_has_own_signal": own,
             "candidates": c} for k, own, c in null]
    rows += [
        {"key": "s1", "arm": "signal", "failure": None, "matched_rank": 0,
         "candidates": [_candidate(15.0, "candidate")]},
        {"key": "s2", "arm": "signal", "failure": None, "matched_rank": 1,
         "candidates": [_candidate(90.0, "candidate"),
                        _candidate(60.0, "likely_false_positive", ["centroid"])]},
        {"key": "s3", "arm": "signal", "failure": "ValueError: x", "candidates": []},
    ]
    summary = summarise_vetting(rows)
    at7, at10 = summary["null"]["all"]["7"], summary["null"]["all"]["10"]
    assert (at7["detected"]["count"], at7["pass_vetting"]["count"]) == (3, 1)
    assert (at7["not_fully_vetted"], at7["all_rejected"]) == (1, 1)
    # Above SNR 10 the star whose weak candidate passed only has its rejected one left.
    assert (at10["detected"]["count"], at10["pass_vetting"]["count"]) == (2, 0)
    assert summary["failures"] == 1 and summary["signal"]["refound"] == 2
    assert summary["signal"]["kept"]["count"] == 1
    assert summary["signal"]["failed_tests"] == {"centroid": 1}


def test_sample_is_deterministic_and_only_recovered():
    trials = [{"trial_id": f"t{i}", "recovered": i % 2 == 0, "failure": None} for i in range(20)]
    first = sample_recovered(trials, 5, 1)
    assert first == sample_recovered(trials[::-1], 5, 1)
    assert len(first) == 5 and all(t["recovered"] for t in first)


def test_run_on_a_miniature_map(tmp_path):
    config = _miniature(tmp_path)
    run_completeness(config, tmp_path / "map")
    summary = run_vetting_reliability(config, tmp_path / "map", tmp_path / "vet", injections=2)
    assert summary["failures"] == 0
    assert summary["null"]["stars"] == 2
    assert summary["null"]["all"]["7"]["detected"]["count"] == 0  # white noise, nothing to find
    assert summary["signal"]["injections"] == summary["signal"]["refound"] == 2
    before = (tmp_path / "vet" / "vetting_rows.jsonl").read_text()
    again = run_vetting_reliability(config, tmp_path / "map", tmp_path / "vet", injections=2)
    assert again == summary
    assert (tmp_path / "vet" / "vetting_rows.jsonl").read_text() == before
