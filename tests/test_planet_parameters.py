"""Published-value comparison of fitted known planets."""

import math

import pytest

from transiteye.evaluation.planet_parameters import (
    compare,
    load_archive,
    published,
    pull,
    select_planets,
    summarise_pulls,
)

ROW = {
    "pl_name": "X b", "pl_tsystemref": "BJD-TDB", "pl_ratrorlim": "0", "pl_impparlim": "0",
    "pl_orbper": "3.0", "pl_orbpererr1": "0.0001", "pl_orbpererr2": "-0.0001",
    "pl_ratror": "0.10", "pl_ratrorerr1": "0.003", "pl_ratrorerr2": "-0.004",
    "pl_imppar": "0.3", "pl_impparerr1": "0.1", "pl_impparerr2": "-0.1",
    "st_dens": "", "st_denserr1": "", "st_denserr2": "",
    "pl_tranmid": "2458000.0", "pl_tranmiderr1": "0.0004", "pl_tranmiderr2": "-0.0004",
}


def _q(median, sigma):
    return (median - 2 * sigma, median - sigma, median, median + sigma, median + 2 * sigma)


def test_pull_uses_the_errors_that_face_each_other():
    theirs = published(ROW, "pl_ratror")
    assert theirs == (0.10, 0.004, 0.003)
    # Ours above: our lower error against their upper one.
    assert pull((0.0, 0.106, 0.110, 0.2, 0.3), theirs) == pytest.approx(0.01 / 0.005)
    # Ours below: our upper error against their lower one.
    assert pull((0.0, 0.0, 0.090, 0.093, 0.1), theirs) == pytest.approx(-0.01 / 0.005)


def test_limits_and_missing_errors_are_not_measurements():
    assert published(ROW, "st_dens") is None
    assert published(ROW | {"pl_impparlim": "1"}, "pl_imppar") is None


def test_transit_time_is_carried_with_the_published_period_and_its_error():
    # 100 cycles later: the published ephemeris is uncertain by hypot(0.0004, 100 x 0.0001).
    ours = {"period": _q(3.0, 1e-4), "k": _q(0.1, 0.003), "b": _q(0.3, 0.1),
            "rho_star": _q(1.4, 0.2), "t0": _q(1300.02, 0.001)}
    pulls = compare(ours, ROW)
    assert pulls["t0"] == pytest.approx(0.02 / math.sqrt(0.001**2 + 0.0004**2 + 0.01**2), rel=1e-6)
    assert "rho_star" not in pulls and pulls["k"] == 0.0
    assert "t0" not in compare(ours, ROW | {"pl_tsystemref": "BJD"})
    # A drift of a quarter period leaves the cycle count, and so the comparison, undefined.
    assert "t0" not in compare(ours, ROW | {"pl_orbpererr1": "0.01"})


def test_archive_file_is_reused_and_selection_is_deterministic(tmp_path):
    path = tmp_path / "ps.csv"
    names = [f"X {c}" for c in "bcdefg"]
    path.write_text(",".join(ROW) + "\n" + "\n".join(
        ",".join((ROW | {"pl_name": n}).values()) for n in names) + "\n")
    archive = load_archive(path)
    rows = [{"record_id": n, "failure": None,
             "reason": "recovered" if n != "X g" else "recovered_at_alias"} for n in names]
    rows.append({"record_id": "absent", "failure": None, "reason": "recovered"})
    first = select_planets(rows, archive, 3, 1)
    assert first == select_planets(rows[::-1], archive, 3, 1) and len(first) == 3
    assert {r["record_id"] for r in select_planets(rows, archive, 99, 1)} == set(names[:-1])


def test_summary_leaves_unusable_fits_out_and_lists_them():
    good = {"failure": None, "usable": True}
    pulls = {"period": 0.5, "t0": -0.4, "k": 3.5, "b": 0.1, "rho_star": 0.2}
    rows = [good | {"record_id": "a", "pulls": pulls},
            good | {"record_id": "b", "pulls": pulls | {"k": 0.2}},
            good | {"record_id": "c", "pulls": pulls | {"k": -0.3}},
            {"record_id": "d", "failure": None, "usable": False, "pulls": {"k": 50.0}},
            {"record_id": "e", "failure": "ValueError: x"}]
    summary = summarise_pulls(rows)
    assert summary["passes"] and summary["unusable"] == ["d"] and summary["failures"] == 1
    assert summary["parameters"]["k"]["median_abs_pull"] == pytest.approx(0.3)
    assert summary["parameters"]["k"]["beyond_3_sigma"] == ["a"]
    assert not summarise_pulls(rows[:1])["passes"]
