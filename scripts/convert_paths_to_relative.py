"""Convert absolute Windows dataset paths in metadata CSVs to portable relative paths.

Uses Python's built-in csv module so every non-path column stays byte-identical
(no numeric reformatting, no rounding, no reordering, and empty strings stay "").

Reads the dataset root from configs/data.yaml, strips that prefix case-insensitively
(accepting both '\\' and '/'), and converts remaining backslashes to forward slashes.
"""

import argparse
import csv
import sys
from pathlib import Path

# Allow importing from src/ when running directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.paths import load_config

PATH_COLUMNS = (
    "path",
    "mask_path",
    "expected_mask_path",
    "manifest_mask_path",
    "split_mask_path",
)


def to_relative_posix(value: str, root_norm_lower: str, root_prefix_len: int) -> str:
    """Strip dataset root prefix (case-insensitive, \\ or /) and return POSIX relative path."""
    if value == "":
        return ""

    slash_norm = value.replace("\\", "/")
    slash_lower = slash_norm.lower()

    if slash_lower.startswith(root_norm_lower):
        rel = slash_norm[root_prefix_len:]
    else:
        raise ValueError(
            f"Path does not start with configured dataset root '{root_norm_lower}': {value!r}"
        )

    # Strip any accidental leading slashes
    rel = rel.lstrip("/")
    if not rel:
        raise ValueError(f"Path reduced to empty string after stripping root: {value!r}")
    return rel


def convert_csv(csv_path: Path, dataset_root: str) -> dict[str, int]:
    """Rewrite csv_path in place with portable relative forward-slash paths."""
    root_clean = dataset_root.replace("\\", "/").rstrip("/") + "/"
    root_lower = root_clean.lower()
    root_len = len(root_clean)

    # Detect original line terminator so untouched rows stay byte-identical
    raw_bytes = csv_path.read_bytes()
    lineterminator = "\r\n" if b"\r\n" in raw_bytes else "\n"

    # Read all rows as exact raw strings via csv module (never touches floats or empty strings)
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    target_indices = [i for i, col in enumerate(header) if col in PATH_COLUMNS]
    if not target_indices:
        raise KeyError(f"No path/mask_path columns found in {csv_path}. Header: {header}")

    counts = {header[i]: 0 for i in target_indices}
    converted_rows = []
    for row in rows:
        new_row = list(row)
        for idx in target_indices:
            col_name = header[idx]
            old_val = new_row[idx]
            new_val = to_relative_posix(old_val, root_lower, root_len)
            if new_val != old_val:
                counts[col_name] += 1
            new_row[idx] = new_val
        converted_rows.append(new_row)

    # Write UTF-8 with exact same column order and line ending
    tmp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator=lineterminator)
        writer.writerow(header)
        writer.writerows(converted_rows)
    tmp_path.replace(csv_path)

    return {"rows": len(converted_rows), **counts}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert path and mask_path columns to dataset-root-relative POSIX paths."
    )
    parser.add_argument(
        "csv_files",
        nargs="+",
        help="One or more CSV files to convert in place.",
    )
    parser.add_argument(
        "--config",
        default="configs/data.yaml",
        help="Path to data YAML configuration (default: configs/data.yaml).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_root = str(cfg["root"])
    print(f"Using dataset root from {args.config}: {dataset_root}")

    for raw_file in args.csv_files:
        p = Path(raw_file)
        if not p.exists():
            raise FileNotFoundError(f"CSV file not found: {p}")
        stats = convert_csv(p, dataset_root)
        print(f"Converted {p}: {stats}")


if __name__ == "__main__":
    main()
