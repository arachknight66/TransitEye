"""Choice of new stars for the second confirming run."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_multisector_sample.py"


@pytest.fixture(scope="module")
def sample():
    spec = importlib.util.spec_from_file_location("build_multisector_sample", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _toi(tic, disposition="PC", period="5.0"):
    return {"toi": f"{tic}.01", "tid": tic, "tfopwg_disp": disposition, "pl_orbper": period,
            "pl_trandep": "500", "pl_trandurh": "2.0"}


def test_new_stars_exclude_everything_seen_before(sample):
    toi = [_toi("1"), _toi("2"), _toi("3"), _toi("4", "FP"), _toi("5"), _toi("5", "FP"),
           _toi("6", period="200"), _toi("7", period="")]
    audit = [{"source_group_id": "tic-2"}]
    chosen = sample.choose_new(toi, audit, ["tic-1", "tic-2", "tic-3", "tic-8", "other"], {"3"})
    assert set(chosen["planet"]) == {"1"}
    assert set(chosen["inverted"]) == {"8"}  # neither a star with candidates nor a used one


def test_expected_snr_counts_the_transits_of_one_sector(sample):
    planet = {"depth_ppm": 500.0, "duration_hours": 2.0, "period_days": 6.0}
    assert sample.one_sector_snr(planet, 250.0) == pytest.approx(4.0)
    assert sample.one_sector_snr(planet | {"period_days": 60.0}, 250.0) == pytest.approx(2.0)
