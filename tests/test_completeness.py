"""Injection-recovery completeness engine (completeness plan, Phase 2)."""

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from transiteye.evaluation.completeness import (
    CompletenessConfig,
    binned_noise,
    load_config,
    match_candidate,
    noise_at,
    per_trial_strong_gate,
    run_completeness,
    strong_signal_gate,
    trial_specs,
    wilson_interval,
)


def test_wilson_interval_matches_reference_values():
    # Reference: Brown, Cai & DasGupta (2001); 0/10 at 95% gives [0, 0.2775].
    low, high = wilson_interval(0, 10, 1.959963984540054)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)
    low, high = wilson_interval(5, 10, 1.959963984540054)
    assert (low, high) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson_interval(0, 0, 1.96) == (0.0, 1.0)


def test_match_requires_period_and_epoch_and_reports_aliases():
    candidate = {"period_days": 6.0, "epoch_days": 1.02, "duration_hours": 3.0}
    assert match_candidate([candidate], 3.0, 1.0, 3.0) == (0, 2.0)
    shifted = dict(candidate, epoch_days=1.5)
    assert match_candidate([shifted], 3.0, 1.0, 3.0) == (None, None)
    wrong = dict(candidate, period_days=4.1)
    assert match_candidate([wrong, candidate], 3.0, 1.0, 3.0) == (1, 2.0)
    # An epoch one full period later is the same ephemeris.
    later = {"period_days": 3.01, "epoch_days": 4.0, "duration_hours": 3.0}
    assert match_candidate([later], 3.0, 1.0, 3.0) == (0, 1.0)


def _config(**changes):
    values = dict(seed=1, period_edges_days=(1.0, 2.0, 4.0), radius_edges_rearth=(4.0, 8.0),
                  trials_per_cell=3, max_impact_parameter=0.5, limb_darkening=(0.38, 0.21),
                  manifest="m.json", archive_root=".", split="train", substrate_size=2)
    values.update(changes)
    return CompletenessConfig(**values)


def test_trial_draws_are_deterministic_and_inside_their_cells():
    config = _config()
    first, second = trial_specs(config, 5), trial_specs(config, 5)
    assert first == second
    assert len(first) == 2 * 1 * 3
    for spec in first:
        low, high = config.period_edges_days[spec.period_bin:spec.period_bin + 2]
        assert low <= spec.period_days <= high
        assert 4.0 <= spec.radius_rearth <= 8.0
        assert 0.0 <= spec.impact_parameter <= 0.5
    # Adding trials to a cell does not change the existing ones.
    more = trial_specs(_config(trials_per_cell=4), 5)
    assert [s for s in more if s.index < 3] == first


def test_configuration_identity_ignores_input_locations_only():
    assert _config().identity() == _config(manifest="other.json", archive_root="/x").identity()
    assert _config().identity() != _config(seed=2).identity()
    with pytest.raises(ValueError):
        _config(split="selection")
    assert _config(split="completeness_substrate").split == "completeness_substrate"


def _write_host(path: Path, seed: int) -> str:
    rng = np.random.default_rng(seed)
    time = np.arange(1000.0, 1010.0, 10.0 / 1440.0)
    flux = 2000.0 * (1 + rng.normal(0, 3e-4, time.size))
    columns = [
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="PDCSAP_FLUX", format="D", array=flux),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=np.full(time.size, 0.6)),
        fits.Column(name="QUALITY", format="K", array=np.zeros(time.size, dtype=np.int64)),
        fits.Column(name="CADENCENO", format="K", array=np.arange(time.size, dtype=np.int64)),
        fits.Column(name="MOM_CENTR1", format="D", array=np.zeros(time.size)),
        fits.Column(name="MOM_CENTR2", format="D", array=np.zeros(time.size)),
    ]
    table = fits.BinTableHDU.from_columns(columns)
    table.header.update({"TIMESYS": "TDB", "BJDREFI": 2457000, "CROWDSAP": 0.99,
                         "INT_TIME": 7.2, "NUM_FRM": 75})
    primary = fits.PrimaryHDU()
    primary.header.update({"TICID": 100 + seed, "SECTOR": 1, "MISSION": "TESS", "CREATOR": "test",
                           "RADIUS": 1.0, "LOGG": 4.44, "TEFF": 5800.0})
    fits.HDUList([primary, table]).writeto(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _miniature(tmp_path: Path) -> Path:
    archive = tmp_path / "archive"
    archive.mkdir()
    products = []
    for seed in range(3):
        name = f"host{seed}.fits"
        products.append({
            "product_id": f"p{seed}", "relative_path": name, "source_group_id": f"tic-{seed}",
            "split": "train" if seed < 2 else "selection",
            "expected_sha256": _write_host(archive / name, seed),
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"products": products}))
    config = tmp_path / "completeness.toml"
    config.write_text(f"""
seed = 7
[grid]
period_min_days = 1.0
period_max_days = 3.0
period_bins = 1
radius_min_rearth = 6.0
radius_max_rearth = 12.0
radius_bins = 2
trials_per_cell = 2
[injection]
max_impact_parameter = 0.5
limb_darkening = [0.38, 0.21]
[substrate]
manifest = "{manifest}"
archive_root = "{archive}"
split = "train"
size = 2
[analysis]
max_candidates = 2
snr_threshold = 7.0
screen_snr_threshold = 5.0
device = "cpu"
""")
    return config


def test_miniature_map_is_reproducible_resumable_and_recovers_large_planets(tmp_path):
    config_path = _miniature(tmp_path)
    first = run_completeness(config_path, tmp_path / "a", workers=1)
    second = run_completeness(config_path, tmp_path / "b", workers=2)
    assert (tmp_path / "a" / "completeness.json").read_bytes() == \
        (tmp_path / "b" / "completeness.json").read_bytes()
    assert first == second
    assert first["complete"] and first["trials"] == 4 and first["failures"] == 0
    assert first["counted"] + first["excluded"] == 4
    # Selection-partition products never enter the substrate.
    substrate = json.loads((tmp_path / "a" / "substrate.json").read_text())
    assert {h["host_id"] for h in substrate["hosts"]} == {"tic-0", "tic-1"}
    # 6-12 Earth radii around a Sun-like star at 300 ppm noise: SNR in the hundreds.
    assert first["recovered"] == 4
    assert all(c["wilson95"][0] > 0.3 for c in first["cells"])
    for name in ("completeness.png", "recovery_vs_snr.png", "trials.parquet"):
        assert (tmp_path / "a" / name).stat().st_size > 0
    # Resuming a complete run adds nothing and reproduces the summary.
    again = run_completeness(config_path, tmp_path / "a", workers=1)
    assert again == first
    lines = sum(len(p.read_text().splitlines()) for p in (tmp_path / "a" / "trials").glob("*"))
    assert lines == 4


def test_config_file_in_repository_loads():
    config = load_config(Path(__file__).resolve().parent.parent / "configs" /
                         "completeness.v1.toml")
    assert len(config.period_edges_days) == 9 and len(config.radius_edges_rearth) == 9
    assert config.analysis_settings.bls_duration_policy == "physical"
    assert config.trials_per_cell >= 50


def test_bls_identity_unchanged_by_search_backend_option():
    # The identity of a BLS run must not move when the TLS option was added (resumability).
    assert _config().identity() == _config(search_backend="bls", tls_sde_threshold=9.0).identity()
    assert _config().identity() != _config(search_backend="tls").identity()
    with pytest.raises(ValueError):
        _config(search_backend="fft")


def test_tls_and_bls_runs_pair_trial_by_trial(tmp_path):
    pytest.importorskip("transitleastsquares")
    from transiteye.evaluation.search_comparison import compare_runs, holm, mcnemar_exact

    config_path = _miniature(tmp_path)
    tls_path = tmp_path / "tls.toml"
    tls_path.write_text(config_path.read_text() + '\n[search]\nbackend = "tls"\n')
    bls = run_completeness(config_path, tmp_path / "bls", workers=1)
    tls = run_completeness(tls_path, tmp_path / "tls", workers=1)
    assert tls["config_sha256"] != bls["config_sha256"]
    assert tls["failures"] == 0 and tls["recovered"] == tls["counted"]
    comparison = compare_runs(tmp_path / "bls", tmp_path / "tls")
    assert comparison["overall"]["paired"] == bls["counted"]
    assert comparison["overall"]["mcnemar_p"] == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_tls_config_differs_from_bls_config_only_in_search():
    root = Path(__file__).resolve().parent.parent / "configs"
    bls, tls = load_config(root / "completeness.v1.toml"), load_config(root / "completeness_tls.v1.toml")
    assert tls.search_backend == "tls"
    assert dataclasses.replace(tls, search_backend="bls", tls_sde_threshold=7.0) == bls


def test_match_carries_an_old_reference_epoch_with_the_true_period():
    # Catalogue epoch ~800 cycles before the data; the search's period is 0.03% off.
    true_period, true_epoch = 3.0, -1000.0
    data_epoch = true_epoch + 800 * true_period + 0.01  # a transit inside the data
    found = [{"period_days": true_period * 1.0003, "epoch_days": data_epoch,
              "duration_hours": 2.0}]
    assert match_candidate(found, true_period, true_epoch, 2.0) == (0, 1.0)
    # A candidate half a period away is still rejected.
    shifted = [dict(found[0], epoch_days=data_epoch + 1.5)]
    assert match_candidate(shifted, true_period, true_epoch, 2.0) == (None, None)


def test_binned_noise_falls_as_white_noise_and_slower_for_red_noise():
    rng = np.random.default_rng(3)
    time = np.arange(0.0, 27.0, 2.0 / 1440.0)
    white = 1.0 + rng.normal(0.0, 1e-3, time.size)
    table = binned_noise(time, white)
    # 1 h holds 30 cadences: 1000 / sqrt(30) = 183 ppm.
    assert table["1"] == pytest.approx(1000 / math.sqrt(30), rel=0.1)
    assert noise_at(table, 1.0) == pytest.approx(table["1"])
    assert noise_at(table, 0.25) == pytest.approx(table["0.5"] * math.sqrt(2))
    assert noise_at(table, 48.0) is None
    # A 1 d sinusoid of 500 ppm barely averages down over a few hours.
    red = white + 5e-4 * np.sin(2 * np.pi * time)
    assert binned_noise(time, red)["6"] > 3 * table["6"]


def test_strong_signal_gate_uses_only_qualifying_cells():
    def cell(snr, fraction, counted=60):
        return {"period_days": [1, 2], "radius_rearth": [4, 8], "counted": counted,
                "searchable": counted, "searchable_fraction": fraction,
                "searchable_median_expected_snr_red": snr}
    summary = {"cells": [cell(30, 0.97), cell(10, 0.2), cell(40, 0.5, counted=20)]}
    assert strong_signal_gate(summary) == {"qualifying_cells": 1, "failing_cells": 0,
                                           "passes": True, "failing": []}
    summary["cells"].append(cell(25, 0.9))
    assert strong_signal_gate(summary)["passes"] is False


def test_run_records_correlated_noise_snr_and_the_revised_gate(tmp_path):
    summary = run_completeness(_miniature(tmp_path), tmp_path / "out", workers=1)
    assert "strong_signal_gate" in summary
    cells = [c for c in summary["cells"] if c["searchable"]]
    assert cells and all(c["searchable_median_expected_snr_red"] > 0 for c in cells)


def test_per_trial_gate_ignores_weak_trials_and_needs_every_cell():
    def rows(cell, n, missed, snr=30.0, **extra):
        return [{"trial_id": f"{cell}-{snr}-{i}", "period_bin": cell, "radius_bin": 7,
                 "period_days": 3.0, "searched_max_period_days": 13.0, "transits_in_data": 5,
                 "expected_snr_red": snr, "recovered": i >= missed} | extra for i in range(n)]
    good = rows(0, 200, 0) + rows(1, 200, 2)
    weak = rows(0, 50, 50, snr=10.0)  # weak misses on noisy stars do not count
    unsearchable = rows(0, 50, 50, snr=40.0, period_days=20.0)
    gate = per_trial_strong_gate(good + weak + unsearchable)
    assert gate["passes"] and gate["strong_trials"] == 400 and gate["cells_tested"] == 2
    assert len(gate["missed_trial_ids"]) == 2
    # One bad cell fails the gate although the pooled rate stays high.
    bad = per_trial_strong_gate(good + rows(2, 20, 2, snr=31.0))
    assert bad["wilson95"][0] > 0.95 and not bad["passes"]
    # Too few strong trials cannot pass on a perfect record.
    assert not per_trial_strong_gate(rows(0, 25, 0))["passes"]


def test_v3_differs_from_v2_only_in_seed_and_stars():
    root = Path(__file__).resolve().parent.parent / "configs"
    v2, v3 = load_config(root / "completeness.v2.toml"), load_config(root / "completeness.v3.toml")
    assert v3.seed != v2.seed and v3.manifest != v2.manifest
    assert dataclasses.replace(v3, seed=v2.seed, manifest=v2.manifest,
                               archive_root=v2.archive_root) == v2
