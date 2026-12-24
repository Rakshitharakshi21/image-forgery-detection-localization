# Data Decisions and Known Limitations (CASIA v2)

This document records the decisions finalized after inspecting and auditing `C:\datasets\casia` (12,614 images: 7,491 authentic in `Au`, 5,123 tampered in `Tp` paired with 5,123 masks in `Gt`; `Au/Thumbs.db` skipped).

No dataset files and no rows in `data/manifest.csv` were modified or deleted.

---

## 1. Finalized Data Decisions

1. **Mask loading and alpha channels:**
   - Ignore alpha channels in `RGBA` and `LA` masks.
   - Load every mask with Pillow (`PIL.Image.open`) only, convert with `.convert("L")`, and binarize at `> 127` (`1` = forged, `0` = authentic).
2. **EXIF orientation:**
   - Never apply EXIF rotation (do **not** call `ImageOps.exif_transpose`).
   - Keep the single `orientation=6` image (`Tp_S_NNN_S_N_sec00012_sec00012_11230.jpg`) in its raw `384 × 256` orientation, because its mask is `384 × 256` (not `256 × 384`) and visually aligns with the raw unrotated image.
3. **Retaining flagged rows (delete nothing):**
   - Keep all **17** `non_binary_mask` rows.
   - Keep all **4** `full_mask` rows (`area_ratio > 0.90`).
   - Keep the **1** `exif_rotated` row (`orientation=6`).
   - All **22** flagged rows are documented with `decision = keep` in `data/exclusions.csv`.
4. **Duplicate grouping rules:**
   - Authentic images (`label = 0`) are grouped by **image SHA-256**: **196 duplicate groups** (**196 extra duplicate files**).
   - Tampered images (`label = 1`) are grouped by **mask SHA-256**: **14 duplicate groups** (**19 extra duplicate files**).
   - Cross-folder `Au` vs `Tp` exact byte duplicates: **0**.

---

## 2. Alpha Channel Check Summary

Four of the 17 non-binary masks have alpha pixel values other than `255` (`C3`, `C4`, `C10`, `C11` in `data/flagged_rows.csv`). Comparing `mask_L = convert("L") > 127` against `mask_alpha = mask_L & (alpha > 127)`:

| ID | Image | Mode | Size (W×H) | `diff_px` | `alpha < 255` & `L > 127` | `alpha < 255` & `L <= 127` | `forged_L` | `area_L` | `forged_alpha` | `area_alpha` |
|---|---|---|---|---|---|---|---|---|---|---|
| C3 | `Tp_D_NRN_M_N_nat10134_nat00095_11912.jpg` | `LA` | 600×600 | 4 | 58 | 417 | 57,618 | 0.160050 | 57,614 | 0.160039 |
| C4 | `Tp_D_NRN_M_N_nat10134_nat10124_11913.jpg` | `LA` | 600×600 | 4 | 58 | 417 | 57,618 | 0.160050 | 57,614 | 0.160039 |
| C10 | `Tp_S_NNN_S_N_sec00074_sec00074_00751.tif` | `RGBA` | 256×384 | 0 | 4 | 0 | 2,015 | 0.020498 | 2,015 | 0.020498 |
| C11 | `Tp_S_NRN_S_B_ind10002_ind10002_20010.jpg` | `RGBA` | 450×600 | 0 | 3 | 2,093 | 1,497 | 0.005544 | 1,497 | 0.005544 |

- `C3` and `C4` share the exact same mask file content (`dup_group_id = tp_1077`) and differ by only **4 pixels out of 360,000** (`0.000011` in `area_ratio`).
- `C10` and `C11` differ by **0 pixels**.
- All other `RGBA` masks in the flagged set have alpha = `255` everywhere, and all `RGB`/`RGBA` masks in the flagged set have `R == G == B`.
- Visual side-by-side panels are saved in `figures/audit/alpha_check/`.

---

## 3. Source-ID Grouping Summary (`data/source_groups.csv`)

- **ID parsing rule:**
  - Authentic (`label = 0`): normalize `Au_<type>_<id>` to `<type><id>` (e.g., `Au_ani_00001.jpg` -> `ani00001`). Bare numeric IDs alone are **not** unique across categories (only **1,186** unique numeric strings exist across **7,491** authentic images), whereas `<type><id>` is unique for all **7,491 / 7,491** authentic images.
  - Tampered (`label = 1`): extract both `<type><id>` tokens (`bg_id` and `fg_id`, positions `tok5` and `tok6`) and link them with union-find.
  - **1,954** of the **1,964** unique tampered source IDs match an exact authentic image in `Au`. The remaining **10** IDs (`xxx00001`–`xxx00010`) do not appear in `Au`.
- **Union-find results (from `data/source_groups.csv`, 12,614 rows):**
  - Total groups: **6,523** (`5,537` authentic-only, `986` mixed authentic + tampered, `0` tampered-only).
  - Largest group: **`g_0001`** with **3,814 files** (**794** authentic, **3,020** tampered — **59.0%** of all 5,123 tampered images).
  - Authentic images sharing a `group_id` with at least one tampered image: **1,954**.
  - Group-size buckets: `size=1`: 5,537 | `size=2`: 397 | `size=3-5`: 514 | `size=6-10`: 52 | `size=11-20`: 18 | `size=21-50`: 4 | `size=51-100`: 0 | `size>100`: 1.

---

## 4. Known Limitations

1. **Copy-move area note:** Total forged area in a mask can exceed 100% if a copy-move source region and its duplicated target region are both counted/summed separately. In our binary pixel masks, each image pixel is counted at most once, so `area_ratio = forged_pixels / (width * height)` is bounded within `[0, 1]` (observed range in CASIA v2: `0.000196` to `0.963003`).
2. **Mixed mask channel formats:** Ground-truth masks in `Gt/` are stored in four modes: `L` (2,458), `RGB` (1,582), `RGBA` (1,081), and `LA` (2). Loaders must always convert with `.convert("L")`.
3. **Minor non-binary values:** 17 masks contain intermediate grayscale values before binarization, affecting `0.0004%` to `0.167%` of pixels per mask (14 of the 17 have only 1–16 non-binary pixels).
4. **Full masks (> 90% forged area):** 4 tampered images (`area_ratio` from `0.903117` to `0.963003`) mark the surrounding sky, water, or background around a foreground object rather than a small edited region. These are kept for transparency and will be accounted for when reporting size-stratified metrics.
5. **Giant connected source component:** Because common donor images are reused across many splicing pairs, union-find over `(bg_id, fg_id)` links **3,814 files** (`3,020` tampered, `794` authentic) into one component (`g_0001`). A strict component-level split cannot evenly distribute `g_0001` across train/val/test without putting ~59% of tampered images into a single split; this constraint must be handled explicitly when designing the split in the next phase.
6. **Authentic duplicate filenames:** **193 of the 196** authentic SHA-256 duplicate groups span more than one filename-based `group_id` (byte-identical images saved under two different IDs, such as `Au_ani_10125.jpg` and `Au_ani_20001.jpg`). Any split must also keep identical SHA-256 authentic copies together so they do not leak across splits. (All **14** tampered mask SHA-256 duplicate groups already fall inside a single `group_id`.)
7. **Sobel alignment score limits:** In `data/alignment_scores.csv`, **435 / 5,123 (8.49%)** tampered pairs have `alignment_ratio < 1.0`. Visual inspection of the 10 lowest scores (`figures/audit/lowest10_overlays.png`, `figures/audit/lowest10_verification.csv`) showed `0` empty masks, `0` dimension mismatches, and `0` non-binary masks; all 10 are object-removal or patching edits over flat sky, shadow, wall, or tile backgrounds, so the score only flags candidates for review.
8. **Skipped OS file:** `C:\datasets\casia\Au\Thumbs.db` (Windows hidden system file, 77,312 bytes) is excluded from `data/manifest.csv`.

---

## 5. Supporting Files

- `data/manifest.csv` — full metadata manifest (12,614 rows, untouched)
- `data/audit_report.txt` — summary computed directly from `data/manifest.csv`
- `data/flagged_rows.csv` and `data/flagged_rows_report.txt` — detailed check of the 22 flagged rows
- `data/exclusions.csv` — decision log covering all 22 flagged rows (all marked `keep`)
- `data/source_groups.csv` — source IDs and union-find `group_id` for all 12,614 rows
- `data/alignment_scores.csv` — Sobel boundary alignment scores for all 5,123 tampered pairs
- `figures/audit/` — histogram, `quantiles.csv`, overlays, `alpha_check/`, `lowest10_overlays.png`, `lowest10_verification.csv`
