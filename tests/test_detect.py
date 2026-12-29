"""End-to-end smoke test of `transiteye detect` on a synthetic planet, and its vetting rules."""

import json
import math

import batman
import numpy as np
import pytest

from transiteye.characterization.mcmc import GRAZING_FLAG, MISFIT_FLAG, McmcSettings
from transiteye.domain.models import AnalysisSettings, Candidate, LightCurve, Provenance
from transiteye.execution.detect import (
    DISCLAIMER,
    INTERVAL_NOTE,
    JOINT_NOTE,
    DetectSettings,
    _interval,
    _repeats_html,
    analyse_joint,
    completeness_at,
    detect_target,
    duplicate_of,
    joint_inputs,
    load_completeness,
    matched_completeness,
    render_html,
    repeated_signals,
    star_signals,
    usable_posterior,
    vet_candidate,
)

PERIOD, EPOCH, K, B, A = 3.5, 1.0, 0.1, 0.3, 10.0
SIGMA = 1e-3


def _planet_curve() -> LightCurve:
    time = np.arange(0.0, 27.0, 2.0 / 1440.0)
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = EPOCH, PERIOD, K, A
    p.inc, p.ecc, p.w = math.degrees(math.acos(B / A)), 0.0, 90.0
    p.u, p.limb_dark = [0.4, 0.25], "quadratic"
    clean = batman.TransitModel(p, time, supersample_factor=5, exp_time=2 / 1440).light_curve(p)
    flux = clean + np.random.default_rng(7).normal(0.0, SIGMA, time.size)
    provenance = Provenance(
        source_uri="synthetic", source_path=None, checksum_sha256=None, product_type="synthetic",
        target_id="synthetic-planet", sector=1, time_system="TDB", time_reference="BTJD",
    )
    return LightCurve(
        time_days=time, flux=flux, flux_error=np.full(time.size, SIGMA), quality=None,
        cadence_number=None, centroid_column=None, centroid_row=None, flux_kind="PDCSAP_FLUX",
        flux_unit=None, provenance=provenance,
        metadata={"logg": "4.438", "radius": "1.0", "teff": "5772"},
    )


def _candidate(**updates) -> Candidate:
    base = dict(candidate_id="c", period_days=3.5, epoch_days=1.0, duration_hours=3.0,
                depth_ppm=1e4, observed_event_count=7, detection_snr=40.0,
                search_significance=None, odd_even_depth_z=0.4, secondary_snr=1.0)
    return Candidate(**{**base, **updates})


def test_vetting_thresholds():
    assert vet_candidate(_candidate(), 10.0).status == "candidate"
    assert vet_candidate(_candidate(odd_even_depth_z=5.0), 10.0).failed == ("odd_even",)
    assert vet_candidate(_candidate(secondary_snr=12.0), 10.0).failed == ("secondary",)
    assert vet_candidate(_candidate(), 30.0).failed == ("radius",)
    assert vet_candidate(_candidate(odd_even_depth_z=None), 10.0).status == "insufficient_vetting"
    # A dip no stronger than the star's own drifting noise is neither accepted nor rejected.
    assert vet_candidate(_candidate(red_noise_snr=4.9), 10.0).status == "insufficient_vetting"
    assert vet_candidate(_candidate(red_noise_snr=5.0), 10.0).status == "candidate"
    assert vet_candidate(_candidate(red_noise_snr=4.9), 30.0).status == "likely_false_positive"


def test_rules_against_variable_stars_and_unknown_radii():
    # A dip far too long for the star is variability; one that is too short may be an eccentric orbit.
    assert vet_candidate(_candidate(stellar_density_z=-2.1), 10.0).failed == ("stellar_density",)
    assert vet_candidate(_candidate(stellar_density_z=2.1), 10.0).status == "candidate"
    # The spread over the other phases is secondary depth / secondary SNR: here 2,000 ppm.
    spread = dict(secondary_depth_ppm=4000.0, secondary_snr=2.0)
    assert vet_candidate(_candidate(depth_ppm=8900.0, **spread), 10.0).status == "insufficient_vetting"
    assert vet_candidate(_candidate(depth_ppm=9100.0, **spread), 10.0).status == "candidate"
    # Without the star's radius the companion may be a star.
    assert vet_candidate(_candidate(), None).status == "insufficient_vetting"


def test_previous_status_keeps_the_old_rules():
    from transiteye.evaluation.vetting_reliability import previous_status

    for updates, radius in ((dict(stellar_density_z=-2.1), 10.0), ({}, None),
                            (dict(secondary_depth_ppm=4000.0, secondary_snr=2.0, depth_ppm=100.0), 10.0)):
        candidate = _candidate(**updates)
        verdict = vet_candidate(candidate, radius)
        assert verdict.status != "candidate"
        assert previous_status(candidate, verdict) == "candidate"
    bad = _candidate(stellar_density_z=-3.5)
    assert previous_status(bad, vet_candidate(bad, 10.0)) == "likely_false_positive"


def test_completeness_lookup():
    summary = {"cells": [{"period_days": [1.0, 4.0], "radius_rearth": [8.0, 16.0],
                          "fraction": 0.9, "wilson68": [0.85, 0.94], "counted": 50}]}
    assert completeness_at(summary, 3.5, 10.9)["fraction"] == 0.9
    assert completeness_at(summary, 10.0, 10.9)["fraction"] is None
    assert completeness_at(None, 3.5, 10.9) is None


def test_detect_end_to_end(tmp_path):
    completeness = tmp_path / "completeness.json"
    completeness.write_text(json.dumps({"config_sha256": "x", "cells": [
        {"period_days": [2.0, 5.0], "radius_rearth": [8.0, 16.0], "fraction": 0.96,
         "wilson68": [0.93, 0.98], "counted": 50}]}))
    settings = AnalysisSettings(1, 7.0, 5.0, "cpu", bootstrap_replicates=10)
    report = detect_target(
        [_planet_curve()], config=None, analysis_settings=settings,
        detect_settings=DetectSettings(mcmc=McmcSettings(block_steps=500, max_steps=1000, seed=1),
                                       completeness_path=completeness),
        output_dir=tmp_path / "out",
    )
    (entry,) = report["sectors"][0]["candidates"]
    assert entry["candidate"]["period_days"] == pytest.approx(PERIOD, rel=1e-3)
    assert entry["vetting"]["status"] == "candidate"
    # A 1,000-step chain cannot pass the 50-tau rule; the report must say so, not hide it.
    assert entry["mcmc"]["converged"] is False
    assert "mcmc_unconverged" in entry["mcmc"]["flags"]
    assert entry["mcmc"]["summary"]["period"][2] == pytest.approx(PERIOD, rel=1e-3)
    assert entry["radius_rearth"] == pytest.approx(10.9, rel=0.15)
    assert entry["completeness"]["fraction"] == 0.96
    page = (tmp_path / "out" / "report.html").read_text()
    assert DISCLAIMER in page and "data:image/png;base64," in page
    assert "NOT converged" in page
    # Intervals are shown only for a usable posterior, and then with their known limitation.
    assert INTERVAL_NOTE not in page
    entry["mcmc"] |= {"converged": True, "flags": []}
    assert INTERVAL_NOTE in render_html(report)
    assert json.loads((tmp_path / "out" / "report.json").read_text())["disclaimer"] == DISCLAIMER


def test_report_interval_uses_hpd_when_given():
    # Impact parameter piled against b = 0: the HPD interval reaches the boundary.
    quantiles = [0.0, 0.05, 0.20, 0.45, 0.8]
    assert _interval(quantiles) == "0.20 <small>−0.15 / +0.25</small>"
    assert _interval(quantiles, [0.0, 0.36, 0.0, 0.7]) == "0.20 <small>−0.20 / +0.16</small>"


def test_a_repeated_ephemeris_is_reported_once():
    def cand(cid, period, epoch, hours=3.0):
        return Candidate(candidate_id=cid, period_days=period, epoch_days=epoch,
                         duration_hours=hours, depth_ppm=1e5, observed_event_count=5,
                         detection_snr=50.0, search_significance=None)
    first = cand("a", 2.6414, 100.0)
    assert duplicate_of(cand("b", 2.6420, 100.0 + 3 * 2.6414 + 0.02), [first]) == "a"
    assert duplicate_of(cand("c", 2.6414, 101.3), [first]) is None   # other phase
    assert duplicate_of(cand("d", 5.2828, 100.0), [first]) is None   # other period


def test_only_converged_fitting_posteriors_are_usable():
    assert usable_posterior({"converged": True, "flags": []})
    assert not usable_posterior({"converged": False, "flags": ["mcmc_unconverged"]})
    assert not usable_posterior({"converged": True, "flags": [MISFIT_FLAG]})
    assert not usable_posterior({"converged": True, "flags": [GRAZING_FLAG]})


def test_completeness_uses_stars_of_similar_noise(tmp_path):
    cell = {"period_bin": 0, "radius_bin": 0, "period_days": [1.0, 4.0],
            "radius_rearth": [1.0, 4.0], "fraction": 0.5}
    (tmp_path / "completeness.json").write_text(json.dumps({"cells": [cell]}))
    assert matched_completeness(load_completeness(tmp_path / "completeness.json"),
                                2.0, 2.0, 1.0, 100.0) is None  # summary alone
    (tmp_path / "substrate.json").write_text(json.dumps({"hosts": [
        {"host_id": "quiet", "radius_rsun": 1.0, "noise_ppm": 100.0},
        {"host_id": "noisy", "radius_rsun": 2.0, "noise_ppm": 1000.0}]}))
    (tmp_path / "trials").mkdir()
    (tmp_path / "trials" / "t.jsonl").write_text("\n".join(json.dumps(
        {"host_id": h, "period_bin": 0, "radius_bin": 0, "recovered": h == "quiet",
         "failure": None, "excluded": None}) for h in ("quiet", "noisy") for _ in range(12)))
    summary = load_completeness(tmp_path / "completeness.json")
    assert matched_completeness(summary, 2.0, 2.0, 1.0, 110.0)["fraction"] == 1.0
    # A small star with four times the noise is as hard as the large one: R^2 sigma matches.
    assert matched_completeness(summary, 2.0, 2.0, 1.0, 4000.0)["fraction"] == 0.0
    beyond = matched_completeness(summary, 2.0, 2.0, 1.0, 50000.0)
    assert beyond["fraction"] is None and beyond["counted"] == 0


def _sectors(period, depth, starts, epoch=4.0, cadence_minutes=10.0):
    curves = []
    for number, start in enumerate(starts, start=1):
        time = np.arange(start, start + 26.0, cadence_minutes / 1440.0)
        phase = np.abs((time - epoch + period / 2) % period - period / 2)
        flux = 1.0 - depth * np.clip((0.09 - phase) / 0.02, 0.0, 1.0)
        flux += np.random.default_rng(number).normal(0.0, 5e-4, time.size)
        provenance = Provenance(
            source_uri="synthetic", source_path=None, checksum_sha256=None,
            product_type="synthetic", target_id="star", sector=number, time_system="TDB",
            time_reference="BTJD")
        curves.append(LightCurve(
            time_days=time, flux=flux * (1.0 + 0.1 * number),
            flux_error=np.full(time.size, 5e-4 * (1.0 + 0.1 * number)), quality=None,
            cadence_number=None, centroid_column=None, centroid_row=None,
            flux_kind="PDCSAP_FLUX", flux_unit=None, provenance=provenance,
            metadata={"logg": "4.438", "radius": "1.0", "teff": "5772"}))
    return curves


def test_joint_section_finds_a_planet_with_one_transit_per_sector(tmp_path):
    report = detect_target(
        _sectors(21.3, 2.5e-3, (0.0, 27.0, 54.0)), config=None,
        analysis_settings=AnalysisSettings(1, 7.0, 5.0, "cpu", bootstrap_replicates=1,
                                           bls_max_period_days=3.0,
                                           trapezoid_exposure_days=10.0 / 1440.0),
        detect_settings=DetectSettings(mcmc_snr_threshold=1e9, completeness_path=None, joint=True),
        output_dir=tmp_path)
    joint = report["joint"]
    assert joint["sectors"] == [1, 2, 3]
    (entry,) = joint["candidates"]
    assert entry["candidate"]["period_days"] == pytest.approx(21.3, rel=1e-3)
    assert entry["completeness"] is None
    signal = report["star_signals"][0]  # one sector alone may add a wrong period for the same dip
    assert signal["period_days"] == pytest.approx(21.3, rel=1e-3)
    assert signal["reasons"] == ["all sectors together"] and signal["snr"] == entry["joint_snr"]
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "All sectors: what counts" in page
    assert "sectors 1, 2, 3 together" in page and JOINT_NOTE in page


def test_star_signals_group_periods_and_give_reasons():
    def section(sector, period, snr, **extra):
        return {"sector": sector, "candidates": [
            {"candidate": {"period_days": period, "detection_snr": snr},
             "vetting": {"status": "candidate"}, **extra}]}

    signals = star_signals([section(1, 3.0, 7.4), section(2, 3.001, 7.2), section(3, 5.0, 7.5)],
                           section(None, 3.0005, 30.0, joint_snr=12.0))
    assert signals == [{"period_days": 3.0005, "snr": 12.0, "sectors": [1, 2],
                        "reasons": ["all sectors together", "repeats between sectors"]}]


def test_joint_inputs_take_one_cadence_and_need_two_sectors(tmp_path):
    slow = _sectors(5.0, 0.0, (0.0, 27.0))
    fast = _sectors(5.0, 0.0, (0.0,), cadence_minutes=2.0)
    used, left = joint_inputs([*fast, *slow])
    assert [c.time_days.size for c in used] == [c.time_days.size for c in slow] and left == []
    alone = analyse_joint(fast, config=None, analysis_settings=AnalysisSettings(1, 7.0, 5.0, "cpu"),
                          detect_settings=DetectSettings(), output_dir=tmp_path)
    assert "two sectors" in alone["note"] and alone["candidates"] == []


def test_ambiguous_period_softens_only_period_dependent_failures():
    ambiguous = {"flags": ("period_ambiguous",), "aliases_days": (7.0, 10.5)}
    assert vet_candidate(_candidate(stellar_density_z=5.0, **ambiguous),
                         10.0).status == "insufficient_vetting"
    assert vet_candidate(_candidate(stellar_density_z=5.0), 10.0).status == "likely_false_positive"
    assert vet_candidate(_candidate(centroid_shift_z=9.0, **ambiguous),
                         10.0).status == "likely_false_positive"
    assert any("not unique" in note for note in vet_candidate(_candidate(**ambiguous), 10.0).notes)


def test_signals_that_repeat_between_sectors_are_listed():
    def section(sector, *signals):
        return {"sector": sector, "candidates": [
            {"candidate": {"period_days": p, "detection_snr": snr}, "vetting": {"status": status}}
            for p, snr, status in signals]}

    repeats = repeated_signals([
        section(2, (3.690, 12.0, "candidate"), (7.45, 9.0, "likely_false_positive")),
        section(5, (3.693, 15.0, "candidate"), (5.10, 8.0, "candidate")),
        section(8, (3.691, 8.0, "insufficient_vetting"), (3.692, 7.5, "candidate"))])
    assert [r["period_days"] for r in repeats] == [3.693]
    assert repeats[0]["sectors"] == [2, 5, 8]
    assert repeats[0]["sectors_as_candidate"] == [2, 5, 8]
    assert "3.693" in _repeats_html(repeats) and _repeats_html([]) == ""
    assert repeated_signals([section(2, (3.69, 12.0, "candidate"), (3.69, 8.0, "candidate"))]) == []
