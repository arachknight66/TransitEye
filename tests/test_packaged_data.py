"""The packaged map and sample star are the frozen ones, and are used only where they apply."""

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from transiteye.__main__ import main
from transiteye.data import (
    COMPLETENESS_PATH,
    COMPLETENESS_SHA256,
    sample_light_curve_path,
    settings_differing_from_map,
)
from transiteye.detection.peaks import find_candidates
from transiteye.domain.models import AnalysisSettings
from transiteye.execution.detect import (
    completeness_at,
    load_completeness,
    matched_completeness,
    resolve_completeness,
)
from transiteye.io.fits import read_tess_light_curve
from transiteye.preprocessing.detrend import two_pass_detrend
from transiteye.preprocessing.representation import prepare_light_curve

DETECT_DEFAULTS = AnalysisSettings(3, 7.0, 5.0, "auto")


def test_packaged_map_is_the_frozen_v3_run():
    assert hashlib.sha256(COMPLETENESS_PATH.read_bytes()).hexdigest() == COMPLETENESS_SHA256
    summary = load_completeness(COMPLETENESS_PATH)
    trials = summary["matched_trials"]
    assert len(trials) == summary["counted"] == 6123
    assert sum(hit for *_, hit in trials) == summary["recovered"] == 2369
    for cell in summary["cells"]:
        hits = [hit for i, j, _, hit in trials if (i, j) == (cell["period_bin"], cell["radius_bin"])]
        assert len(hits) == cell["counted"]
        assert sum(hits) / len(hits) == pytest.approx(cell["fraction"])


def test_packaged_map_answers_for_a_star_like_its_own():
    summary, note = resolve_completeness(COMPLETENESS_PATH, DETECT_DEFAULTS)
    assert note is None
    assert completeness_at(summary, 3.81, 10.8)["fraction"] is not None
    assert matched_completeness(summary, 3.81, 10.8, 0.82, 3850.0)["counted"] > 0


def test_packaged_map_is_withheld_for_another_search():
    assert settings_differing_from_map(DETECT_DEFAULTS) == ()
    # Options that do not decide what the search finds leave the map valid.
    assert settings_differing_from_map(replace(DETECT_DEFAULTS, bootstrap_replicates=10)) == ()
    summary, note = resolve_completeness(COMPLETENESS_PATH, replace(DETECT_DEFAULTS, snr_threshold=9.0))
    assert summary is None and "snr_threshold" in note
    assert resolve_completeness(None, DETECT_DEFAULTS)[0] is None


def test_blind_search_finds_the_known_planet_in_the_sample():
    light_curve = read_tess_light_curve(sample_light_curve_path())
    assert (light_curve.provenance.target_id, light_curve.provenance.sector) == ("857186", 92)
    assert light_curve.time_days.size == 19207
    assert np.isfinite(light_curve.flux).sum() > 15000
    detection = find_candidates(two_pass_detrend(prepare_light_curve(light_curve)),
                                max_candidates=1, snr_threshold=7.0)
    # WASP-154 b, NASA Exoplanet Archive: P = 3.811678 d.
    assert detection.candidates[0].period_days == pytest.approx(3.811678, rel=1e-3)


def test_detect_explains_bad_requests(tmp_path, capsys, monkeypatch):
    out = ["--out", str(tmp_path / "out")]
    assert main(["detect", *out]) == 2
    assert "--sample" in capsys.readouterr().err
    assert main(["detect", "TIC 1", "--sample", *out]) == 2
    assert main(["detect", "WASP-154", *out]) == 2
    assert "TIC or KIC" in capsys.readouterr().err

    def offline(target):
        raise ConnectionError("no route")

    monkeypatch.setattr("transiteye.__main__.discover_target", offline)
    assert main(["detect", "TIC 857186", *out]) == 1
    message = capsys.readouterr().err
    assert "no route" in message and "--sample" in message
