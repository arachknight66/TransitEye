"""Known-planet audit (completeness plan, Phase 3)."""

import hashlib
from pathlib import Path

import numpy as np
from astropy.io import fits

from transiteye.domain.models import AnalysisSettings
from transiteye.evaluation.known_planet_audit import (
    audit_product,
    classify_miss,
    select_products,
    summarise_audit,
)
from transiteye.evaluation.physical_injection import (
    Host,
    PlanetInjection,
    stellar_density_gcc,
    transit_geometry,
    transit_model,
)

SETTINGS = AnalysisSettings(max_candidates=3, snr_threshold=7.0, screen_snr_threshold=5.0,
                            device="cpu")
BASE = {"period_days": 3.0, "transits_in_data": 5, "expected_snr": 20.0, "true_depth_ppm": 1000.0,
        "search_depth_ppm": 900.0, "period_only_match": False, "candidate_count": 1}


def test_ladder_takes_the_first_applicable_reason():
    assert classify_miss(BASE | {"period_days": 20.0}, SETTINGS, 13.0) == \
        "period_outside_search_range"
    assert classify_miss(BASE | {"transits_in_data": 1, "expected_snr": 1.0}, SETTINGS, 13.0) == \
        "fewer_than_two_transits"
    assert classify_miss(BASE | {"expected_snr": 5.0}, SETTINGS, 13.0) == \
        "expected_snr_below_threshold"
    assert classify_miss(BASE | {"search_depth_ppm": 300.0}, SETTINGS, 13.0) == \
        "removed_by_detrending"
    assert classify_miss(BASE | {"period_only_match": True}, SETTINGS, 13.0) == \
        "period_found_epoch_mismatch"
    assert classify_miss(BASE | {"candidate_count": 3}, SETTINGS, 13.0) == \
        "outranked_by_other_signals"
    # Real transits at 100, 103, 106, ...; a candidate at 4.5 d on the transit at 103.
    gap = {"epoch_days": 100.0, "duration_hours": 2.0, "candidate_count": 3,
           "candidates": [{"period_days": 4.5, "epoch_days": 103.0, "duration_hours": 2.0}]}
    assert classify_miss(BASE | gap, SETTINGS, 13.0) == "found_at_gap_alias"
    # The candidate's epoch may be its own event at 107.5, which is no transit of the planet.
    gap["candidates"][0]["epoch_days"] = 107.5
    assert classify_miss(BASE | gap, SETTINGS, 13.0) == "found_at_gap_alias"
    gap["candidates"][0]["epoch_days"] = 101.0
    assert classify_miss(BASE | gap, SETTINGS, 13.0) == "outranked_by_other_signals"
    assert classify_miss(BASE, SETTINGS, 13.0) == "unexplained"


def _write(path: Path, flux: np.ndarray, time: np.ndarray) -> str:
    columns = [
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="PDCSAP_FLUX", format="D", array=flux),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=np.full(time.size, 0.5)),
        fits.Column(name="QUALITY", format="K", array=np.zeros(time.size, dtype=np.int64)),
        fits.Column(name="CADENCENO", format="K", array=np.arange(time.size, dtype=np.int64)),
        fits.Column(name="MOM_CENTR1", format="D", array=np.zeros(time.size)),
        fits.Column(name="MOM_CENTR2", format="D", array=np.zeros(time.size)),
    ]
    table = fits.BinTableHDU.from_columns(columns)
    table.header.update({"TIMESYS": "TDB", "BJDREFI": 2457000, "INT_TIME": 7.2, "NUM_FRM": 75})
    primary = fits.PrimaryHDU()
    primary.header.update({"TICID": 5, "SECTOR": 1, "MISSION": "TESS", "CREATOR": "test",
                           "RADIUS": 1.0, "LOGG": 4.44, "TEFF": 5800.0})
    fits.HDUList([primary, table]).writeto(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_audit_recovers_a_planet_and_explains_a_shallow_one(tmp_path):
    rng = np.random.default_rng(4)
    time = np.arange(1500.0, 1513.0, 10.0 / 1440.0)
    sun = Host(1.0, stellar_density_gcc(1.0, mass_msun=1.0), (0.38, 0.21))
    big = PlanetInjection(2.9, 1500.7, 6.0, 0.2)
    tiny = PlanetInjection(4.1, 1501.3, 0.3, 0.2)
    model_big, geo_big = transit_model(time, big, sun, 10 / 1440)
    model_tiny, geo_tiny = transit_model(time, tiny, sun, 10 / 1440)
    flux = 1000.0 * model_big * model_tiny * (1 + rng.normal(0, 3e-4, time.size))
    digest = _write(tmp_path / "lc.fits", flux, time)
    record = {
        "product_id": "p", "relative_path": "lc.fits", "expected_sha256": digest,
        "source_group_id": "tic-5", "split": "train", "label": "transit_like", "sector": 1,
        "event_refs": [
            {"record_id": "X b", "catalog": "NASA Exoplanet Archive pscomppars",
             "period_days": 2.9, "epoch_days_bjd_minus_2457000": 1500.7 + 2 * 2.9,
             "duration_hours": geo_big.duration_hours},
            {"record_id": "X c", "catalog": "NASA Exoplanet Archive pscomppars",
             "period_days": 4.1, "epoch_days_bjd_minus_2457000": 1501.3,
             "duration_hours": geo_tiny.duration_hours},
        ],
    }
    rows = audit_product(record, str(tmp_path), SETTINGS)
    by_id = {r["record_id"]: r for r in rows}
    assert by_id["X b"]["reason"] == "recovered"
    assert by_id["X b"]["radius_rearth_from_depth"] is not None
    assert by_id["X c"]["reason"] == "expected_snr_below_threshold"
    summary = summarise_audit(rows, map_probability=lambda r: 0.9 if r["record_id"] == "X b"
                              else 0.05)
    assert summary["recovered"] == 1 and summary["reasons"]["unexplained"] == 0
    assert abs(summary["map_calibration"]["expected_recovered"] - 0.95) < 1e-12
    assert transit_geometry(big, sun).transits


def test_selection_is_train_confirmed_one_product_per_source():
    refs = [{"catalog": "NASA Exoplanet Archive pscomppars", "period_days": 1.0}]
    products = [
        {"product_id": "b", "source_group_id": "s1", "split": "train", "label": "transit_like",
         "sector": 9, "event_refs": refs},
        {"product_id": "a", "source_group_id": "s1", "split": "train", "label": "transit_like",
         "sector": 3, "event_refs": refs},
        {"product_id": "c", "source_group_id": "s2", "split": "selection",
         "label": "transit_like", "sector": 1, "event_refs": refs},
        {"product_id": "d", "source_group_id": "s3", "split": "train", "label": "transit_like",
         "sector": 1, "event_refs": [{"catalog": "ExoFOP-TESS TOI", "period_days": 1.0}]},
    ]
    assert [p["product_id"] for p in select_products({"products": products})] == ["a"]


def test_rescore_turns_drift_mismatches_into_recoveries():
    from transiteye.domain.models import AnalysisSettings
    from transiteye.evaluation.known_planet_audit import rescore_rows

    settings = AnalysisSettings(3, 7.0, 5.0, "cpu")
    row = {"failure": None, "reason": "period_found_epoch_mismatch", "period_days": 3.0,
           "epoch_days": -1000.0, "duration_hours": 2.0,
           "candidates": [{"period_days": 3.0009, "epoch_days": 1400.01, "duration_hours": 2.0}]}
    (new,), changes = rescore_rows([row], settings)
    assert new["reason"] == "recovered" and new["matched_rank"] == 0
    assert changes == {"period_found_epoch_mismatch -> recovered": 1}


def test_rescore_moves_gap_aliases_and_checks_the_map(tmp_path):
    import json

    from transiteye.evaluation.known_planet_audit import rescore_audit

    base = {"failure": None, "period_days": 3.0, "epoch_days": 100.0, "duration_hours": 2.0,
            "transits_in_data": 2, "expected_snr": 12.0, "searched_max_period": 13.0,
            "radius_rearth_from_depth": 2.0}
    rows = [
        base | {"reason": "unexplained", "candidates": [
            {"period_days": 4.5, "epoch_days": 103.0, "duration_hours": 2.0}]},
        base | {"reason": "recovered", "candidates": [
            {"period_days": 3.0, "epoch_days": 100.0, "duration_hours": 2.0}]},
        base | {"reason": "expected_snr_below_threshold", "expected_snr": 3.0, "candidates": [],
                "radius_rearth_from_depth": None},
    ]
    (tmp_path / "audit_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "audit_summary.json").write_text("{}")
    completeness = {
        "config_sha256": "x",
        "cells": [{"period_days": [2.0, 4.0], "radius_rearth": [1.0, 3.0], "fraction": 0.5}],
        "recovery_vs_expected_snr": [{"expected_snr": [0, 10], "fraction": 0.1},
                                     {"expected_snr": [10, 1e9], "fraction": 0.8}],
    }
    summary = rescore_audit(tmp_path, SETTINGS, completeness)
    assert summary["reasons"]["found_at_gap_alias"] == 1
    assert summary["recovered"] == 1  # a gap alias is still a miss
    by_map, by_snr = summary["map_calibration"], summary["snr_calibration"]
    assert (by_map["planets_in_map"], by_map["expected_recovered"]) == (2, 1.0)
    assert by_snr["planets_in_map"] == 3 and abs(by_snr["expected_recovered"] - 1.7) < 1e-12


def test_noise_matching_compares_planets_with_similar_hosts():
    from transiteye.evaluation.known_planet_audit import noise_matched_calibration
    from transiteye.evaluation.physical_injection import R_EARTH_CM, R_SUN_CM

    # Quiet map hosts always recover, noisy ones never; every planet orbits a noisy star.
    hosts = [{"host_id": "quiet", "radius_rsun": 1.0, "noise_ppm": 100.0},
             {"host_id": "noisy", "radius_rsun": 1.0, "noise_ppm": 5000.0}]
    trials = [{"trial_id": f"{h}{i}", "host_id": h, "period_bin": 0, "radius_bin": 0,
               "recovered": h == "quiet", "failure": None, "excluded": None}
              for h in ("quiet", "noisy") for i in range(20)]
    grid = [{"period_bin": 0, "radius_bin": 0, "period_days": [1.0, 4.0],
             "radius_rearth": [1.0, 4.0]}]
    depth = (2.0 * R_EARTH_CM / R_SUN_CM) ** 2 * 1e6
    planet = {"failure": None, "period_days": 2.0, "radius_rearth_from_depth": 2.0,
              "true_depth_ppm": depth, "noise_ppm": 5500.0, "recovered": False}
    result = noise_matched_calibration(
        [planet, planet | {"noise_ppm": 900.0}], hosts, trials, grid)
    assert (result["planets_matched"], result["planets_without_similar_hosts"]) == (1, 1)
    assert result["expected_recovered"] == 0.0 and result["observed_recovered"] == 0
    assert result["expected_without_noise_matching"] == 0.5
