"""The opened historical evaluation must fail before accessing data."""

from pathlib import Path
from runpy import run_path

import pytest


def test_opened_historical_evaluation_is_disabled_before_reading_inputs(tmp_path: Path) -> None:
    evaluate = run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "evaluate_real_cohort.py"))["evaluate"]
    with pytest.raises(RuntimeError, match="test was already opened"):
        evaluate(tmp_path / "missing-config.toml", tmp_path / "output")
    assert not (tmp_path / "output").exists()
