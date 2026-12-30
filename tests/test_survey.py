"""The fixed star list and the bookkeeping of the first survey."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


@pytest.fixture
def survey(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("survey", SCRIPTS / "survey.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _header(**values):
    return b"".join(f"{k:<8}= {v:>20} / text".ljust(80).encode() for k, v in values.items())


STAR = {"RADIUS": 0.4, "TEFF": 3500.0, "TESSMAG": 11.0, "CROWDSAP": 0.95}


def test_header_gives_the_star_and_tolerates_missing_values(survey):
    values = survey.header_values(_header(OBJECT="'TIC 5'", RADIUS="0.4", TEFF="", TESSMAG="11.0"))
    assert values == {"OBJECT": "TIC 5", "RADIUS": 0.4, "TEFF": "", "TESSMAG": 11.0}
    assert not survey.wanted(values)


@pytest.mark.parametrize("change", [{"RADIUS": 0.9}, {"TEFF": 31000.0}, {"TESSMAG": 13.0},
                                    {"CROWDSAP": 0.5}, {"RADIUS": ""}])
def test_only_small_cool_bright_uncrowded_stars_are_wanted(survey, change):
    assert survey.wanted(STAR)
    assert not survey.wanted(STAR | change)


def test_list_leaves_out_known_and_used_stars(survey, monkeypatch, tmp_path):
    monkeypatch.setattr(survey, "LAST_SECTOR", 8)
    monkeypatch.setattr(survey, "sector_index", lambda sector: {
        t: f"s{sector}/{t}" for t in ("1", "2", "3") + (("4",) if sector < 3 else ())})
    monkeypatch.setattr(survey, "_get", lambda url, headers=None: _header(**STAR))
    (tmp_path / "toi.csv").write_text("toi,tid\n1.01,1\n", encoding="utf-8")
    (tmp_path / "used.json").write_text('[{"tic_id": "TIC 2"}, {"star_id": "tic-7"}]', encoding="utf-8")
    survey.build_list(SimpleNamespace(toi=tmp_path / "toi.csv", used=[tmp_path / "used.json"],
                                      downloads=2, stars=5, out=tmp_path / "out"))
    (star,) = json.loads((tmp_path / "out" / "survey_list.json").read_text(encoding="utf-8"))["stars"]
    assert star["star_id"] == "3"  # 1 has a candidate, 2 was used, 4 has two sectors
    assert star["sectors_available"] == 8
    assert [f["sector"] for f in star["files"]] == [1, 2, 4, 5, 7, 8]


def test_run_resumes_and_records_failures(survey, monkeypatch, tmp_path):
    stars = [{"star_id": t, "star": {}, "files": []} for t in ("1", "2")]
    (tmp_path / "survey_list.json").write_text(json.dumps({"stars": stars}), encoding="utf-8")
    seen = []

    def fake(star, out):
        seen.append(star["star_id"])
        return {"star_id": star["star_id"], "failure": "OSError: gone"}

    monkeypatch.setattr(survey, "survey_star", fake)
    survey.run(SimpleNamespace(out=tmp_path, workers=1, limit=1))
    survey.run(SimpleNamespace(out=tmp_path, workers=1, limit=None))
    assert seen == ["1", "2"]
    assert len((tmp_path / "survey_rows.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_a_star_that_cannot_be_fetched_is_a_failure_not_a_silence(survey, monkeypatch, tmp_path):
    def broken(*_):
        raise OSError("no such file")

    monkeypatch.setattr(survey, "_fetch", broken)
    row = survey.survey_star({"star_id": "1", "star": {}, "files": [{"sector": 1, "key": "k"}]}, tmp_path)
    assert "no such file" in row["failure"]
    assert "signals" not in row


def test_signals_of_all_sectors_together_are_told_apart(survey):
    entry = {"candidate": {"period_days": 5.0, "detection_snr": 9.0}, "vetting": {"status": "candidate"}}
    row = survey.signals({"star_signals": [], "sectors": [{"sector": 3, "candidates": [entry]}],
                          "joint": {"sector": None, "candidates": [entry | {"joint_snr": 7.5}]}})
    assert [(s["sector"], s["joint_snr"]) for s in row["signals"]] == [(3, None), ("all", 7.5)]


def test_full_reports_wait_for_the_whole_list(survey, monkeypatch, tmp_path):
    stars = [{"star_id": t, "files": []} for t in ("1", "2", "3")]
    (tmp_path / "survey_list.json").write_text(json.dumps({"stars": stars}), encoding="utf-8")
    rows = [{"star_id": "1", "star_signals": [{}]}, {"star_id": "2", "star_signals": []}]
    path = tmp_path / "survey_rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    made = []
    monkeypatch.setattr(survey, "report_star", lambda star, out: made.append(star["star_id"]))
    with pytest.raises(SystemExit):
        survey.reports(SimpleNamespace(out=tmp_path, workers=1))
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"star_id": "3", "failure": "OSError"}) + "\n")
    survey.reports(SimpleNamespace(out=tmp_path, workers=1))
    assert made == ["1"]


def test_a_star_with_a_signal_keeps_its_figures(survey, monkeypatch, tmp_path):
    def detect(files, folder, options):
        folder.mkdir(parents=True)
        for name in ("report.json", "report.html"):
            (folder / name).write_text("{}", encoding="utf-8")
        return {"star_signals": [{"period_days": 3.0}], "sectors": [], "joint": None}

    monkeypatch.setattr(survey, "_fetch", lambda *_: Path("x"))
    monkeypatch.setattr(survey, "_detect", detect)
    row = survey.survey_star({"star_id": "1", "star": {}, "files": [{}]}, tmp_path)
    assert row["failure"] is None and (tmp_path / "searches" / "1" / "report.html").exists()
    assert not (tmp_path / "reports").exists()
