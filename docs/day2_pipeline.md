# Day 2 — PyTorch Data Pipeline Documentation

This document summarizes the verified, reproducible PyTorch data pipeline built in Day 2 for **Image Forgery Detection and Manipulated Region Localization**.

All splits, audits, and original dataset files under `C:\datasets\casia` were kept read-only and unmodified.

---

## A. Configuration

Configured in `configs/data.yaml` and executed in the Python 3.12 virtual environment (`%USERPROFILE%\venvs\casia-day2`):

- **OS / Python:** Windows-11-10.0.26300-SP0 / Python `3.12.10`
- **Core framework versions (measured in `casia-day2`):**
  - `torch`: `2.16.0+cpu` (`cuda_available: False`)
  - `torchvision`: `0.29.2+cpu`
  - `numpy`: `2.5.5`
  - `pandas`: `3.1.2`
  - `pillow`: `13.0.0`
  - `pyyaml`: `6.0.5`
  - `matplotlib`: `3.11.2`
  - `pytest`: `9.2.0`
- **Dataset root:** `C:/datasets/casia`
- **Split file:** `data/splits/split_with_sizes.csv`
- **Image size:** `256 × 256`
- **Batch size:** `8`
- **Number of workers:** `2`
- **Random seed:** `42`
- **Normalization:** ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`
- **Forged-area bins:** `small: < 0.01`, `medium: 0.01 to < 0.10`, `large: >= 0.10`

---

## B. Image Preprocessing (`src/data/transforms.py`)

1. Load image with **PIL** (`PIL.Image.open`) only.
2. Convert to **RGB** (`.convert("RGB")`).
3. **Never apply EXIF rotation** (no `ImageOps.exif_transpose`).
4. Resize to `256 × 256` using **PIL bilinear** interpolation (`Image.BILINEAR`).
5. Convert to tensor with `torchvision.transforms.ToTensor()` (`float32` in `[0.0, 1.0]`).
6. Normalize using ImageNet mean and standard deviation.
7. Output shape: **`[3, 256, 256]`**, dtype: **`torch.float32`**.

---

## C. Mask Preprocessing (`src/data/transforms.py`)

1. Load mask with **PIL** (`PIL.Image.open`) only.
2. Convert to grayscale using **`.convert("L")`** (ignoring alpha channels in `RGBA`/`LA`).
3. Resize to `256 × 256` using **PIL nearest-neighbour** interpolation only (`Image.NEAREST`).
4. Threshold directly on raw `0–255` pixel values with **`> 127`** (before any tensor scaling).
5. Convert to a binary **`float32`** tensor containing **only `0.0` and `1.0`**.
6. Output shape: **`[1, 256, 256]`**, dtype: **`torch.float32`**.
7. **Authentic images (`label = 0`):** no physical mask file is loaded; an all-zero tensor `[1, 256, 256]` (`float32`) is created in memory.
8. Masks are never normalized, smoothly interpolated, or rotated/flipped independently.

---

## D. Dataset Implementation (`src/data/dataset.py`)

`ForgeryDataset(split_csv_path, config, split=None)` extends `torch.utils.data.Dataset`:

- **CSV loading & validation:** reads the CSV with `pandas`, requires `path`, `label`, and `area_ratio`, filters on the `split` column when a split name is provided (or keeps all rows when no `split` column exists), and validates labels (`0`/`1`) and finite `area_ratio` in `[0.0, 1.0]`.
- **Metadata preservation:** retains existing `area_bin`, `size_category`, and `group_id` columns as dataset attributes without modifying split assignments.
- **Image-mask pairing (`src/data/paths.py`):**
  - `resolve(path)` resolves relative or absolute paths (normalizing Windows separators) strictly inside `config["root"]` and raises `FileNotFoundError` if missing.
  - `mask_path_for(image_path)` returns `None` for `Au/`, and for `Tp/` checks `Gt/<stem>_gt.png` first and `Gt/<stem>_gt<original_ext>` second (verified CASIA v2 `_gt` suffix).
- **Pre-resize dimension check:** for tampered rows (`label = 1`), opens both image and mask with PIL and raises a `RuntimeError` naming both files if raw `(width, height)` differ before resizing.
- **Size categories (`size_bin`):** derived authoritatively from `label` and `area_ratio` using `config["bins"]`: authentic rows (`label = 0`) get **`"na"`** (never `"small"`), while tampered rows (`label = 1`) get `< 0.01` → `"small"`, `0.01 to < 0.10` → `"medium"`, `>= 0.10` → `"large"`. Per-bin counts are printed once at dataset load time.
- **Returned dictionary keys:**
  - `image`: `torch.float32` tensor `[3, 256, 256]`
  - `mask`: `torch.float32` tensor `[1, 256, 256]`
  - `label`: `torch.int64` scalar tensor (`0` or `1`)
  - `path`: `str` (resolved image path)
  - `area_ratio`: `float`
  - `size_bin`: `str` (`"na"`, `"small"`, `"medium"`, or `"large"`)

No augmentation is applied in this Day 2 baseline pipeline.

---

## E. DataLoaders (`src/data/loaders.py`)

`build_loaders(config)` checks for separate `train.csv`/`val.csv`/`test.csv` under `splits_dir` first, falling back to the combined `split_file` (`data/splits/split_with_sizes.csv`) with `split="train"/"val"/"test"`. Before returning, it verifies all three splits are non-empty, have no duplicate paths within or across splits, and sum to **12,614** records.

| Loader | `batch_size` | `shuffle` | `drop_last` | `num_workers` | Seeding | `pin_memory` |
|---|---:|---|---|---:|---|---|
| **Train** | `8` | `True` | `True` | `2` | `seed_worker` + `torch.Generator(seed=42)` | `torch.cuda.is_available()` |
| **Validation** | `8` | `False` | `False` | `2` | `seed_worker` | `torch.cuda.is_available()` |
| **Test** | `8` | `False` | `False` | `2` | `seed_worker` | `torch.cuda.is_available()` |

*(On CPU, `pin_memory` evaluates to `False` automatically; on a Kaggle/Colab T4 CUDA GPU it evaluates to `True`.)*

---

## F. Verified Split Statistics

| Split | Authentic | Tampered | Total |
|---|---:|---:|---:|
| Train | 5,243 | 3,586 | 8,829 |
| Validation | 1,124 | 769 | 1,893 |
| Test | 1,124 | 768 | 1,892 |
| **Total** | **7,491** | **5,123** | **12,614** |

Tampered-only category counts (`small` / `medium` / `large`):
- **Train:** `784` / `1,962` / `840`
- **Validation:** `168` / `421` / `180`
- **Test:** `168` / `420` / `180`

### Authoritative `size_bin` Assignment (`"na"` for Authentic Rows)

Authentic rows (`label = 0`) carry **`size_bin = "na"`** (never `"small"`), keeping per-bin tables uncontaminated. Only tampered rows (`label = 1`) are assigned `small`, `medium`, or `large`:

| Scope | `na` (Authentic) | `small` (`< 0.01`) | `medium` (`0.01–< 0.10`) | `large` (`>= 0.10`) | Total |
|---|---:|---:|---:|---:|---:|
| **Full dataset** | **7,491** | **1,120** | **2,803** | **1,200** | **12,614** |
| **Test split** | **1,124** | **168** | **420** | **180** | **1,892** |

---

## G. Aggregate Positive-Pixel Fractions (Measured Across DataLoaders)

- **Train:** **`3.6202%`** (`20,935,178 / 578,289,664` px across `8,824` iterated samples — **excludes `5` records** in `1` dropped remainder batch because `drop_last=True`)
- **Validation:** **`3.5978%`** (`4,463,469 / 124,059,648` px across all `1,893` records)
- **Test:** **`3.7810%`** (`4,688,167 / 123,994,112` px across all `1,892` records)

*(Sum of positive pixels across the three loaders: `30,086,814`, matching `direct 256×256` in `data/audits/pixel_imbalance_report.txt` identically.)*

---

## H. Resize Verification (All 5,123 Tampered Masks)

Scanned end-to-end through `ForgeryDataset` (`scripts/visualize_batch.py`) and cross-checked with `data/audits/resize_audit.csv` (`direct` `256 × 256`, `Image.NEAREST`):

- **Total tampered masks checked:** **5,123**
- **Train empty masks after resize:** **0** (`small=0, medium=0, large=0`)
- **Validation empty masks after resize:** **0** (`small=0, medium=0, large=0`)
- **Test empty masks after resize:** **0** (`small=0, medium=0, large=0`)
- **Non-empty masks with `1–9` forged pixels:** **0** across all three splits and all categories.

---

## I. Visual Verification

Generated by `scripts/visualize_batch.py` (`seed = 42`, red contour overlays drawn from the transformed binary mask tensor):

- `figures/day2/samples_test.png` (`3,125,633` bytes, 150 DPI) — 10 rows × 3 columns (4 `small`, 3 `medium`, 3 `large` tampered Test samples: transformed RGB, transformed binary mask, RGB + red boundary). All 10 samples were visually inspected and align accurately with the visible forged regions.
- `figures/day2/samples_by_split.png` (`2,828,552` bytes, 150 DPI) — 3 rows × 3 columns (3 distinct tampered samples each from Train, Validation, and Test). All 9 samples were visually inspected and align cleanly.

---

## J. Complete Test Suite Results

Command:
```powershell
& "$env:USERPROFILE\venvs\casia-day2\Scripts\python.exe" -m pytest tests/ -q
```

Result:
```text
...................                                                      [100%]
19 passed in 105.36s (0:01:45)
```

- **Passed:** `19` (`test_seed.py`: 4, `test_audit_helpers.py`: 3, `test_paths.py`: 5, `test_dataset.py`: 7)
- **Failed:** `0`
- **Skipped:** `0`
- **Warnings:** `0`

*(Note: the first run of `pytest tests/` in `casia-day2` hit a collection error in `tests/test_audit_helpers.py` because `opencv-python-headless`, `scikit-learn` [providing `scipy`], and `tqdm` from `requirements.txt` had not yet been installed in `casia-day2`. After installing those three `requirements.txt` packages into `casia-day2` only, all 19 tests passed.)*

---

## K. Exact Reproduction Commands

All commands run from the project root using the `casia-day2` Python 3.12 virtual environment:

```powershell
# 1. Path resolution tests
& "$env:USERPROFILE\venvs\casia-day2\Scripts\python.exe" -m pytest tests/test_paths.py -q

# 2. Transformation self-check
& "$env:USERPROFILE\venvs\casia-day2\Scripts\python.exe" -m src.data.transforms

# 3. Dataset self-check
& "$env:USERPROFILE\venvs\casia-day2\Scripts\python.exe" -m src.data.dataset

# 4. DataLoader diagnostic across all splits
& "$env:USERPROFILE\venvs\casia-day2\Scripts\python.exe" -m src.data.loaders

# 5. Dataset unit tests
& "$env:USERPROFILE\venvs\casia-day2\Scripts\python.exe" -m pytest tests/test_dataset.py -q -s

# 6. Visual verification and full 5,123-mask scan
& "$env:USERPROFILE\venvs\casia-day2\Scripts\python.exe" scripts/visualize_batch.py

# 7. Complete test suite
& "$env:USERPROFILE\venvs\casia-day2\Scripts\python.exe" -m pytest tests/ -q
```
