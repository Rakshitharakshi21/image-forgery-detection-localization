# Dataset Split Methodology (CASIA v2)

This document describes the reproducible, leakage-aware **70 / 15 / 15** Train / Validation / Test split created for this project using `seed = 42` (`configs/base.yaml`).

All **12,614** records (**7,491** authentic, **5,123** tampered) are retained. No original image, mask, or row in `data/manifest.csv` was modified, moved, or deleted.

---

## 1. Why Not Full Transitive `source_groups.csv`?

An earlier audit (`data/source_groups.csv`) linked both `bg_id` and `fg_id` via union-find. Because splicing (`tok1 = D`) reuses **458** donor (`fg_id`) images across many different backgrounds, transitive chaining collapsed **3,814 files** (**30.24%** of the dataset, **58.95%** of all tampered images, and **88.40%** of all `tok1 = D` images) into a single giant component (`g_0001`). Keeping `g_0001` intact makes a balanced 70/15/15 split impossible.

---

## 2. Approved Grouping Rules (`bg_id` + SHA-256 Duplicates)

`data/splits/generate_splits.py` recomputes indivisible connected groups using union-find with **no `fg_id` splicing edges**:

1. All tampered images (`Tp`) sharing the same background/host `bg_id`.
2. Each matching authentic `Au_<bg_id>` image (normalized `<type><id>`, e.g., `Au_ani_00001.jpg` → `ani00001`) placed in the same group.
3. All **196** authentic image SHA-256 duplicate groups kept together (even when their filenames carry different IDs).
4. All **14** tampered mask SHA-256 duplicate groups kept together.

**Resulting groups:** **7,295** indivisible groups (**5,468** authentic-only, **1,827** mixed `Au + Tp`, **0** tampered-only; largest group = **19** files).

---

## 3. Deterministic Balancing Strategy (`seed = 42`)

Groups are kept completely intact and assigned to `train` (70%), `val` (15%), and `test` (15%) in three deterministic stages:

1. **Multi-start seeded greedy initialization (8 starts, `seed + 0..7`):** places the **1,827** mixed (`Au + Tp`) groups to minimize weighted normalized squared error relative to 70/15/15 targets across:
   - `tp_count` (weight `8.0`)
   - `au_count` mixed share (`1.5`)
   - `d_count`, `s_count` (`5.0` each)
   - five fine area bins (`<0.005`, `0.005_to_<0.01`, `0.01_to_<0.05`, `0.05_to_<0.10`, `>=0.10`) (`2.5` each)
   - three final reporting categories (`Small`: `<0.01`, `Medium`: `0.01 <= area < 0.10`, `Large`: `>=0.10`) (`4.0` each)
   - `mixed_grp` count (`3.0`), preventing small groups from piling up in Train and large groups in Val/Test.
2. **Local-search refinement:** deterministic single-group move passes (**2** passes, **24** accepted moves) followed by deterministic pairwise swap passes (**2** passes, **39** accepted swaps), accepting only strictly improving changes (`best init obj = 4.15253363e-01` → `final obj = 4.13891805e-01`).
3. **Authentic-only placement:** assigns the **5,468** authentic-only groups deterministically to meet integer `Au` targets (`train = 5,243`, `val = 1,124`, `test = 1,124`).

*(Note: `data/splits/generate_splits.py` uses pandas/numpy only — no image loading or EXIF rotation. Image/mask loading across the project uses PIL only with `convert("L") > 127` and no EXIF rotation, per `AGENTS.md` and `docs/data_decisions.md`.)*

---

## 4. Split Distribution Summary

### Totals and classes

| Split | Total (`%`) | `Au` (`% of Au`) | `Tp` (`% of Tp`) | Total groups | Mixed groups | Mean / median `Tp` per mixed group |
|---|---:|---:|---:|---:|---:|---:|
| Train | 8,829 (`69.99%`) | 5,243 (`69.99%`) | 3,586 (`70.00%`) | 5,047 | 1,333 | `2.69` / `2.0` |
| Val | 1,893 (`15.01%`) | 1,124 (`15.00%`) | 769 (`15.01%`) | 1,124 | 247 | `3.11` / `2.0` |
| Test | 1,892 (`15.00%`) | 1,124 (`15.00%`) | 768 (`14.99%`) | 1,124 | 247 | `3.11` / `3.0` |

### Manipulation types (`tok1`: `D` vs `S`, tampered only)

| Split | `D` (`% of D`, `% of split Tp`) | `S` (`% of S`, `% of split Tp`) |
|---|---:|---:|
| Train | 1,280 (`70.02%`, `35.69%`) | 2,306 (`69.98%`, `64.31%`) |
| Val | 274 (`14.99%`, `35.63%`) | 495 (`15.02%`, `64.37%`) |
| Test | 274 (`14.99%`, `35.68%`) | 494 (`14.99%`, `64.32%`) |

### Five fine forged-area bins (tampered only)

| Bin | Total | Train (`% of bin`) | Val (`% of bin`) | Test (`% of bin`) |
|---|---:|---:|---:|---:|
| `< 0.005` | 487 | 341 (`70.02%`) | 73 (`14.99%`) | 73 (`14.99%`) |
| `0.005 to < 0.01` | 633 | 443 (`69.98%`) | 95 (`15.01%`) | 95 (`15.01%`) |
| `0.01 to < 0.05` | 2,029 | 1,420 (`69.99%`) | 305 (`15.03%`) | 304 (`14.98%`) |
| `0.05 to < 0.10` | 774 | 542 (`70.03%`) | 116 (`14.99%`) | 116 (`14.99%`) |
| `>= 0.10` | 1,200 | 840 (`70.00%`) | 180 (`15.00%`) | 180 (`15.00%`) |

### Final reporting categories (`Small` / `Medium` / `Large`, tampered only)

| Category | Definition | Total | Train | Val | Test |
|---|---|---:|---:|---:|---:|
| Small | `area_ratio < 0.01` | 1,120 | 784 (`70.00%`) | 168 (`15.00%`) | 168 (`15.00%`) |
| Medium | `0.01 <= area_ratio < 0.10` | 2,803 | 1,962 (`70.00%`) | 421 (`15.02%`) | 420 (`14.98%`) |
| Large | `area_ratio >= 0.10` | 1,200 | 840 (`70.00%`) | 180 (`15.00%`) | 180 (`15.00%`) |

---

## 5. Verification & Residual Donor Overlap Audit

### Mandatory hard constraints (all passed with `0` violations)

- Total records assigned: **12,614** (`7,491` `Au`, `5,123` `Tp`)
- Total groups assigned: **7,295** (each exactly once; `0` divided groups)
- Missing or duplicate paths: **0**
- `bg_id` overlap between splits: **0**
- Authentic SHA-256 duplicate overlap between splits: **0**
- Tampered mask SHA-256 duplicate overlap between splits: **0**
- Matching `Au_<bg_id>` / `bg_id` overlap between splits: **0**

### Residual donor (`fg_id`) overlap — NOT zero leakage

Because `fg_id` splicing edges are excluded from grouping, donor overlap remains and must be reported honestly:

- Unique donor IDs (`fg_id`) shared between splits:
  - Train vs Val: **174**
  - Train vs Test: **160**
  - Val vs Test: **95**
- Train `Au` images appearing as a donor `fg_id` in:
  - Val `Tp`: **109**
  - Test `Tp`: **95**
- **Validation `Tp` (`n = 769`):**
  - `fg_id` in Train `Tp fg_id`: **375 (`48.76%`)**
  - `fg_id` in Train `Au`: **190 (`24.71%`)**
  - `fg_id` in Train `Tp bg_id`: **182 (`23.67%`)**
  - `fg_id` in **any** Train role: **385 (`50.07%`)**
  - **Strictly unseen** (`bg_id` AND `fg_id` absent from ALL Train roles): **382 / 769 (`49.67%`)** — `D`: **10 / 274 (`3.65%`)**, `S`: **372 / 495 (`75.15%`)**
- **Test `Tp` (`n = 768`):**
  - `fg_id` in Train `Tp fg_id`: **343 (`44.66%`)**
  - `fg_id` in Train `Au`: **182 (`23.70%`)**
  - `fg_id` in Train `Tp bg_id`: **176 (`22.92%`)**
  - `fg_id` in **any** Train role: **345 (`44.92%`)**
  - **Strictly unseen** (`bg_id` AND `fg_id` absent from ALL Train roles): **416 / 768 (`54.17%`)** — `D`: **10 / 274 (`3.65%`)**, `S`: **406 / 494 (`82.19%`)**

*(Why `fg_id_in_train_any + strictly_unseen` is slightly less than the split `Tp` total — 2 records in Val and 7 records in Test: those records have an unseen `fg_id`, while their `bg_id` was used as a donor `fg_id` inside some Train `D` splicing image.)*

---

## 6. Known Limitations

1. **Donor (`fg_id`) overlap is non-zero:** Roughly half of Val (`50.07%`) and nearly half of Test (`44.92%`) tampered images share a donor `fg_id` that appeared in some role in Train. This is an inherent property of CASIA v2's heavily reused splicing donors (`458` donors shared across multiple backgrounds).
2. **Few strictly unseen `D` images:** In a balanced 70/15/15 split, only **10 / 274 (`3.65%`)** of Test `D` (splicing) images have both `bg_id` and `fg_id` completely absent from Train, whereas **406 / 494 (`82.19%`)** of Test `S` (copy-move) images are strictly unseen.
3. **Evaluation mitigation:** Report Test metrics both overall **and** on the **strictly unseen Test subset (`n = 416`)** (and separately for `D` vs `S`), and rely on **cross-dataset testing (Phase 5)** for donor-independent generalization.
4. **Placeholder donor IDs:** 10 tampered donor tokens (`xxx00001`–`xxx00010`) do not correspond to any file in `Au/`.
5. **Minor group-size skew remains:** Because `bg_id` groups are indivisible, Train has slightly smaller average mixed groups (`2.69` `Tp`/group) than Val/Test (`3.11` `Tp`/group).

---

## 7. Reproducing

From the project root:

```bash
python data/splits/generate_splits.py
```

The script reads `seed` and `paths.data_dir` from `configs/base.yaml`, reads `data/manifest.csv` read-only, verifies all mandatory assertions, and deterministically regenerates:

- `data/splits/split_assignments.csv`
- `data/splits/group_assignments.csv`
- `data/splits/split_report.txt`
