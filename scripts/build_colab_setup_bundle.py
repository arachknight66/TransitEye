"""Build the reproducible Colab setup bundle (code + frozen development manifest).

The bundle carries no light curves. Colab fills the Drive dataset folder from MAST and checks
every file against the SHA-256 in ``development.json``, so the bundle stays a few megabytes and
the 39 GiB of FITS never pass through a home uplink.

The ZIP is deterministic: members are sorted, timestamps fixed and permissions normalised, so
the same inputs and commit always give the same archive hash, which the notebook pins.

Usage::

    uv run python scripts/build_colab_setup_bundle.py \
        --development-manifest .transiteye-workspace/colab/TransitEye-FITS/development.json \
        --archive-names archive_names.json --output TransitEye-setup.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PROTOCOL = "labeled_catalog_event_candidate_sequence_binary_v1"
FIXED_TIME = (2020, 1, 1, 0, 0, 0)
CODE_FILES = (
    "uv.lock",
    "scripts/train_labeled_candidate_sequence.py",
    "configs/labeled_candidate_sequence.v1.toml",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _code_members() -> dict[str, bytes]:
    members = {
        path.relative_to(ROOT).as_posix(): path.read_bytes()
        for path in sorted((ROOT / "src/transiteye").rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    for name in CODE_FILES:
        members[name] = (ROOT / name).read_bytes()
    return members


def _validate(manifest: dict, archive_names: dict[str, str]) -> tuple[int, int]:
    if manifest.get("protocol_id") != EXPECTED_PROTOCOL:
        raise ValueError(f"Unexpected protocol {manifest.get('protocol_id')!r}")
    partitions: dict[str, str] = {}
    payloads: dict[str, str] = {}
    for row in manifest["products"]:
        split, group = row["split"], row["source_group_id"]
        if split not in {"train", "calibration", "selection"}:
            raise ValueError(f"Partition {split!r} must not reach Colab")
        if partitions.setdefault(group, split) != split:
            raise ValueError(f"Source {group} spans partitions")
        path, digest = row["relative_path"], row["expected_sha256"]
        if payloads.setdefault(path, digest) != digest:
            raise ValueError(f"{path} has two digests")
        if path != f"fits/{digest[:2]}/{digest}.fits":
            raise ValueError(f"{path} is not content-addressed")
        if path not in archive_names:
            raise ValueError(f"No MAST product name for {path}")
    extra = set(archive_names) - set(payloads)
    if extra:
        raise ValueError(f"{len(extra)} archive names have no manifest product")
    return len(manifest["products"]), len(payloads)


def build(development_manifest: Path, archive_names_path: Path, output: Path) -> str:
    manifest_bytes = development_manifest.read_bytes()
    names_bytes = archive_names_path.read_bytes()
    records, payloads = _validate(json.loads(manifest_bytes), json.loads(names_bytes))
    members = _code_members()
    members["development.json"] = manifest_bytes
    members["archive_names.json"] = names_bytes
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    members["BUNDLE_MANIFEST.json"] = json.dumps(
        {
            "code_commit": commit,
            "development_manifest_sha256": _sha256(manifest_bytes),
            "product_records": records,
            "distinct_fits": payloads,
            "members": {name: _sha256(data) for name, data in sorted(members.items())},
        },
        indent=1,
        sort_keys=True,
    ).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, members[name])
    digest = _sha256(output.read_bytes())
    print(f"{output}: {records} records, {payloads} FITS, commit {commit[:12]}, sha256 {digest}")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--development-manifest", type=Path, required=True)
    parser.add_argument("--archive-names", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("TransitEye-setup.zip"))
    args = parser.parse_args()
    build(args.development_manifest, args.archive_names, args.output)


if __name__ == "__main__":
    main()
