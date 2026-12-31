"""The checks that the survey's signals go through before the user looks at them."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


@pytest.fixture
def review(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("survey_review", SCRIPTS / "survey_review.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _candidate(period, epoch=1.0, status="candidate"):
    return {"vetting": {"status": status}, "candidate": {
        "period_days": period, "epoch_days": epoch, "duration_hours": 2.4, "depth_ppm": 5000.0,
        "companion_radius_rearth": 1.5, "detection_snr": 9.0}}


def _curve(seed, dips=(), depth=0.005):
    time = np.arange(0.0, 27.0, 1 / 720)
    flux = 1.0 + np.random.default_rng(seed).normal(0.0, 1e-3, time.size)
    for centre in dips:
        flux[np.abs(time - centre) < 0.05] -= depth
    return time, flux


class Curves:
    def __init__(self, curves):
        self.curves = curves
        self.by_sector = {1: {tic: tic for tic in curves}}

    def read(self, key):
        return self.curves[key]


@pytest.mark.parametrize("lines", [["1"], ["1", "1"], ["1", "2", "2"], ["1", "3"]])
def test_an_incomplete_survey_is_not_read(review, tmp_path, lines):
    (tmp_path / "survey_list.json").write_text(json.dumps({"stars": [{"star_id": "1"}, {"star_id": "2"}]}),
                                               encoding="utf-8")
    (tmp_path / "survey_rows.jsonl").write_text("".join(json.dumps({"star_id": t}) + "\n" for t in lines),
                                                encoding="utf-8")
    with pytest.raises(SystemExit, match="not complete"):
        review.read_survey(tmp_path)


def test_a_one_sector_period_is_not_carried_to_other_sectors(review):
    report = {"joint": {"sectors": [1, 9], "candidates": [_candidate(5.001, epoch=3.0)]}, "sectors": [
        {"sector": 1, "candidates": [_candidate(5.0), _candidate(5.0, status="likely_false_positive")]},
        {"sector": 9, "candidates": [_candidate(7.0)]}]}
    single = {"period_days": 5.0, "reasons": ["strong in one sector"], "sectors": [1]}
    assert [(e["sectors"], e["epoch_days"]) for e in review.ephemerides(report, single)] == [([1], 1.0)]
    together = single | {"reasons": ["all sectors together", "strong in one sector"]}
    assert [(e["sectors"], e["epoch_days"]) for e in review.ephemerides(report, together)] == [([1, 9], 3.0)]


def test_only_dips_that_other_stars_share_are_called_shared(review):
    curves = Curves({"1": _curve(0, (5.0, 15.0, 25.0)), **{
        str(n): _curve(n, (15.0,) if n < 5 else ()) for n in range(2, 12)}})
    dips = review.shared_dips("1", {"sectors": [1], "period_days": 10.0, "epoch_days": 5.0,
                                    "duration_hours": 2.4}, curves)
    assert [d["shared"] for d in dips] == [False, True, False]
    assert all(d["z"] > 10 and d["others"] == 10 for d in dips)
    assert dips[1]["others_dipping"] >= 3


def test_a_dip_in_a_gap_is_not_measured(review):
    time, flux = _curve(0)
    keep = np.abs(time - 10.0) > 0.5
    assert np.isnan(review.dip_significance(time[keep], flux[keep], np.array([10.0]), 0.1))[0]


def test_only_a_neighbour_bright_and_near_enough_can_make_the_dip(review):
    def star(tic, tmag, arcsec):
        return {"ID": tic, "Tmag": tmag, "dstArcSec": arcsec}

    around = [star(1, 10.0, 0.0), star(2, 15.0, 20.0), star(3, 17.0, 20.0), star(4, 12.0, 60.0),
              star(5, None, 5.0), star(6, 10.0, 2.0) | {"disposition": "DUPLICATE"}]
    assert [s["tic"] for s in review.bright_enough(around, "1", 10.0, 5000.0)] == ["2"]


def test_a_catalogue_without_the_expected_columns_is_an_error_not_an_empty_list(review):
    table = review._table("tid,p,d\n5,3.2,FP\n5,,PC\n", "list", "tid", "p", "d")
    assert [(e["period_days"], e["note"]) for e in table["5"]] == [(3.2, "FP"), (None, "PC")]
    with pytest.raises(SystemExit, match="no columns"):
        review._table("<html>busy</html>", "list", "tid", "p", "d")


def test_limits_take_the_best_sector_and_keep_unknowns(review):
    def sector(*radii):
        return {"smallest_radius_rearth": {"period_days": [1.0, 3.0, 5.0, 10.0],
                                           "found_nine_times_in_ten": list(radii)}}

    row = {"sensitivity": [sector(0.8, 1.2, 1.3, None), sector(0.9, 1.0, 1.1, None), {"note": "no radius"}]}
    assert list(review.limits(row).values()) == [0.8, 1.0, None]
    assert list(review.limits({"failure": "OSError"}).values()) == [None, None, None]
