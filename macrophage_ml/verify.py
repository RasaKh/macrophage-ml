"""Stdlib-only artifact verification and shared constants."""

import csv
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("con", "IFNg", "IL4", "TNFa+PGE2+P3C")


def digest(path):
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(path):
    """Verify release manifest hashes, run identity, splits, and sample coverage."""
    path = Path(path)
    manifest = json.loads((path / "run_manifest.json").read_text())
    if manifest["smoke"]:
        raise ValueError("A smoke run cannot be released")
    for filename, expected in manifest["files"].items():
        target = path / filename
        if not target.is_file() or digest(target) != expected:
            raise ValueError(f"Changed or missing artifact: {filename}")
    with gzip.open(path / "predictions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    task = json.loads((path / "task_definition.json").read_text())
    splits = json.loads((path / "splits.json").read_text())
    models_present = {row["model_id"] for row in rows}
    if task["task_hash"] != manifest["task_hash"] or len(models_present) != len(manifest["procedures"]):
        raise ValueError("Run identity or model coverage mismatch")
    for fold in splits:
        if set(fold["train_donors"]) & set(fold["held_donors"]):
            raise ValueError("Donor overlap in stored split")
    expected_samples = set(task["sample_ids"])
    by_model = {}
    for row in rows:
        by_model.setdefault(row["model_id"], []).append(row["sample_id"])
    for name in manifest["procedures"]:
        sample_ids = by_model.get(name, [])
        if len(sample_ids) != len(set(sample_ids)) or set(sample_ids) != expected_samples:
            raise ValueError(f"Incomplete held-out coverage for {name}")
    return manifest
