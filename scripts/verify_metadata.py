"""Verify row counts, duplicate paths, per-split counts, and SHA-256 checksums of split CSVs."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

EXPECTED_FULL_ROWS = 12614
SPLIT_FILES = [
    Path("data/splits/split_assignments.csv"),
    Path("data/splits/split_with_sizes.csv"),
    Path("data/splits/jpg_only_split_assignments.csv"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_split_csv(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing split CSV: {path}")

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    paths = [r["path"] for r in rows]
    dup_count = len(paths) - len(set(paths))
    split_counts = dict(sorted(Counter(r["split"] for r in rows).items()))
    label_counts = dict(sorted(Counter(int(r["label"]) for r in rows).items()))
    digest = sha256_file(path)

    print(f"FILE: {path}")
    print(f"  Rows:            {len(rows)}")
    print(f"  Duplicate paths: {dup_count}")
    print(f"  Per-split:       {split_counts}")
    print(f"  Labels (0/1):    {label_counts}")
    print(f"  SHA-256:         {digest}")

    assert dup_count == 0, f"Duplicate paths found in {path}: {dup_count}"
    if path.name != "jpg_only_split_assignments.csv":
        assert len(rows) == EXPECTED_FULL_ROWS, (
            f"Expected {EXPECTED_FULL_ROWS} rows in {path}, got {len(rows)}"
        )


def main() -> None:
    print("METADATA & SPLIT CSV VERIFICATION")
    print("=================================")
    for p in SPLIT_FILES:
        verify_split_csv(p)
    print("\nAll split CSV checks passed.")


if __name__ == "__main__":
    main()
