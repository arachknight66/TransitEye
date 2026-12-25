"""Tests for result bundle generation, persistence, and diagnostic figure vetting sheets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits

from transiteye.reporting.figures import generate_vetting_sheet


def _create_mock_bundle(bundle_dir: Path) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)

    res_data = {
        "analysis_id": "test_reporting_01",
        "target_id": "88877766",
        "status": "completed",
        "created_at": "2026-10-24T12:00:00Z",
    }
    (bundle_dir / "result.json").write_text(json.dumps(res_data), encoding="utf-8")

    t = np.linspace(1.0, 10.0, 1000)
    raw = np.ones_like(t)
    detrended = np.ones_like(t)
    detrended[200:230] = 0.99
    trend = np.ones_like(t)
    err = np.full_like(t, 0.001)
    mask = np.ones(len(t), dtype=bool)
    periods = np.linspace(0.5, 5.0, 50)
    powers = np.random.default_rng(42).uniform(0.0, 10.0, 50)
    powers[20] = 40.0
    tpf = np.ones((9, 9))
    diff = np.zeros((9, 9))

    np.savez_compressed(
        bundle_dir / "arrays.npz",
        time=t,
        raw_flux=raw,
        flux=detrended,
        trend=trend,
        flux_err=err,
        quality_mask=mask,
        bls_periods=periods,
        bls_powers=powers,
        tpf_stamp=tpf,
        tpf_diff=diff,
    )

    cand_data = {
        "candidate_id": ["cand_01"],
        "period_days": [2.5],
        "epoch_days": [2.2],
        "duration_hours": [2.0],
        "depth_ppm": [10000.0],
        "detection_snr": [18.4],
        "search_significance": [7.2],
        "predicted_class": ["transit_like"],
        "calibrated_confidence": [0.94],
        "abstained": [False],
        "source_assessment": ["target_consistent"],
        "flags": [["FLAG_OK"]],
        "centroid_shift_sigma": [0.6],
        "crowdsap_value": [0.96],
        "sap_to_pdcsap_depth_ratio": [1.01],
    }
    schema = pa.schema([
        ("candidate_id", pa.string()),
        ("period_days", pa.float64()),
        ("epoch_days", pa.float64()),
        ("duration_hours", pa.float64()),
        ("depth_ppm", pa.float64()),
        ("detection_snr", pa.float64()),
        ("search_significance", pa.float64()),
        ("predicted_class", pa.string()),
        ("calibrated_confidence", pa.float64()),
        ("abstained", pa.bool_()),
        ("source_assessment", pa.string()),
        ("flags", pa.list_(pa.string())),
        ("centroid_shift_sigma", pa.float64()),
        ("crowdsap_value", pa.float64()),
        ("sap_to_pdcsap_depth_ratio", pa.float64()),
    ])
    tbl = pa.Table.from_pydict(cand_data, schema=schema)
    pq.write_table(tbl, bundle_dir / "candidates.parquet")

    return bundle_dir


def test_generate_vetting_sheet_png(tmp_path: Path) -> None:
    """Verify diagnostic vetting sheet is rendered to 300dpi PNG without GUI display."""
    bundle_dir = _create_mock_bundle(tmp_path / "mock_bundle")
    out_png = tmp_path / "vetting_sheet.png"

    res = generate_vetting_sheet(bundle_dir, out_png, candidate_index=0)
    assert res.exists()
    assert res.stat().st_size > 10000  # Non-trivial image file


def test_vetting_sheet_displays_missing_source_measurements(tmp_path: Path, monkeypatch) -> None:
    from matplotlib.figure import Figure

    bundle = _create_mock_bundle(tmp_path / "bundle")
    parquet = bundle / "candidates.parquet"
    table = pq.read_table(parquet)
    for name in ("centroid_shift_sigma", "crowdsap_value"):
        index = table.schema.get_field_index(name)
        table = table.set_column(index, name, pa.array([float("nan")]))
    pq.write_table(table, parquet)
    captured = []
    original = Figure.savefig

    def capture(figure, *args, **kwargs):
        captured.extend(text.get_text() for axis in figure.axes for text in axis.texts)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    generate_vetting_sheet(bundle, tmp_path / "sheet.png")
    card = next(text for text in captured if "CANDIDATE CHARACTERIZATION" in text)
    assert "Centroid Shift:      unavailable" in card
    assert "CROWDSAP:            unavailable" in card
    assert "NO (High Confidence)" not in card


def test_vetting_sheet_prints_the_final_warnings(tmp_path: Path, monkeypatch) -> None:
    from matplotlib.figure import Figure

    bundle = _create_mock_bundle(tmp_path / "bundle")
    cand_id = pq.read_table(bundle / "candidates.parquet").to_pylist()[0]["candidate_id"]
    doc = json.loads((bundle / "result.json").read_text())
    doc["candidates"] = [{"candidate_id": cand_id, "flags": ["weak_two_event", "significant_secondary"]}]
    (bundle / "result.json").write_text(json.dumps(doc))
    captured = []
    monkeypatch.setattr(Figure, "savefig", lambda figure, *args, **kwargs: captured.extend(
        text.get_text() for axis in figure.axes for text in axis.texts))
    generate_vetting_sheet(bundle, tmp_path / "sheet.png")
    warnings = next(text for text in captured if text.startswith("•"))
    assert "Two-event period may be ambiguous." in warnings
    assert "significant second dip" in warnings


def test_parquet_and_json_record_the_same_warnings(tmp_path: Path) -> None:
    """The vetting stages add flags after the fit; both files must carry them."""
    from transiteye.characterization.fitting import evaluate_trapezoid
    from transiteye.execution.service import analyze_light_curve
    from transiteye.io.fits import read_tess_light_curve

    t = np.linspace(1.0, 27.0, 8000)
    common = {"period_days": 3.0, "duration_days": 2.5 / 24.0, "ingress_fraction": 0.2}
    flux = (
        evaluate_trapezoid(t, epoch_days=2.0, depth=0.012, **common)
        * evaluate_trapezoid(t, epoch_days=3.5, depth=0.004, **common)
        + np.random.default_rng(3).normal(0, 0.0003, size=len(t))
    )
    path = tmp_path / "binary_lc.fits"
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="TIME", format="D", array=t),
        fits.Column(name="PDCSAP_FLUX", format="D", array=flux),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=np.full_like(flux, 0.0003)),
        fits.Column(name="QUALITY", format="K", array=np.zeros(len(t), dtype=np.int64)),
        fits.Column(name="CADENCENO", format="K", array=np.arange(len(t), dtype=np.int64)),
    ])
    table.header["TIMESYS"], table.header["BJDREFI"] = "TDB", 2457000
    primary = fits.PrimaryHDU()
    primary.header["TICID"], primary.header["SECTOR"] = 1002, 1
    fits.HDUList([primary, table]).writeto(path)
    bundle = tmp_path / "bundle"
    analyze_light_curve(read_tess_light_curve(path), device="cpu", max_candidates=1, output_dir=bundle)

    final = json.loads((bundle / "result.json").read_text())["candidates"][0]
    saved = pq.read_table(bundle / "candidates.parquet").to_pylist()[0]
    assert "significant_secondary" in final["flags"]
    assert saved["flags"] == final["flags"]
    assert saved["aliases_days"] == final["aliases_days"]
