"""The Colab setup bundle is deterministic and refuses an inconsistent cohort."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "build_colab_setup_bundle",
    Path(__file__).resolve().parents[1] / "scripts/build_colab_setup_bundle.py",
)
assert SPEC is not None and SPEC.loader is not None
bundle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bundle)


def _cohort(tmp_path: Path, rows: list[dict]) -> tuple[Path, Path]:
    manifest = tmp_path / "development.json"
    names = tmp_path / "archive_names.json"
    manifest.write_text(json.dumps({"protocol_id": bundle.EXPECTED_PROTOCOL, "products": rows}))
    names.write_text(
        json.dumps({row["relative_path"]: f"tess-{i}_lc.fits" for i, row in enumerate(rows)})
    )
    return manifest, names


def _row(seed: str, split: str = "train", group: str = "TIC1") -> dict:
    digest = hashlib.sha256(seed.encode()).hexdigest()
    return {
        "relative_path": f"fits/{digest[:2]}/{digest}.fits",
        "expected_sha256": digest,
        "split": split,
        "source_group_id": group,
    }


def test_bundle_is_byte_reproducible_and_self_describing(tmp_path: Path) -> None:
    manifest, names = _cohort(tmp_path, [_row("a"), _row("b", "selection", "TIC2")])
    first = bundle.build(manifest, names, tmp_path / "one.zip")
    second = bundle.build(manifest, names, tmp_path / "two.zip")
    assert first == second
    with zipfile.ZipFile(tmp_path / "one.zip") as archive:
        record = json.loads(archive.read("BUNDLE_MANIFEST.json"))
        assert record["distinct_fits"] == 2
        for name, digest in record["members"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert "src/transiteye/classification/hybrid.py" in record["members"]
        assert not any("__pycache__" in name for name in archive.namelist())


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([_row("a", "fresh_holdout")], "must not reach Colab"),
        ([_row("a", "train", "TIC1"), _row("b", "selection", "TIC1")], "spans partitions"),
        ([{**_row("a"), "relative_path": "fits/zz/a.fits"}], "content-addressed"),
    ],
)
def test_bundle_rejects_leaky_or_inconsistent_cohorts(
    tmp_path: Path, rows: list[dict], message: str
) -> None:
    manifest, names = _cohort(tmp_path, rows)
    with pytest.raises(ValueError, match=message):
        bundle.build(manifest, names, tmp_path / "out.zip")
