# Test Set Limitations and Donor Overlap Audit (CASIA v2)

This document summarizes the independent read-only verification of `data/splits/split_assignments.csv` against `data/manifest.csv`. The approved 70/15/15 split (`seed = 42`) was **not** modified.

---

## 1. Independent Verification vs Reference Values

### Hard constraints (all verified at zero violations)

- `bg_id` overlap across Train / Val / Test: **0**
- Authentic SHA-256 duplicate overlap across splits: **0**
- Tampered mask SHA-256 duplicate overlap across splits: **0**

### Donor (`fg_id`) overlap & strictly unseen subset

| Check | Independent result | Reference value | Status |
|---|---|---|---|
| Validation `Tp` with `fg_id` in **any** Train role | **385 / 769 (`50.07%`)** | `385 / 769 (50.07%)` | **Exact match** |
| Test `Tp` with `fg_id` in **any** Train role | **345 / 768 (`44.92%`)** | `345 / 768 (44.92%)` | **Exact match** |
| Strictly unseen Test (`bg_id` & `fg_id` absent from ALL Train roles) | **416 / 768 (`54.17%`)** | `416 / 768 (54.17%)` | **Exact match** |
| Strictly unseen Test — splicing (`D`) | **10 / 274 (`3.65%`)** | `10 / 274` | **Exact match** |
| Strictly unseen Test — copy-move (`S`) | **406 / 494 (`82.19%`)** | `406 / 494` | **Exact match** |

*(For reference, Validation strictly unseen is **382 / 769 (`49.67%`)**: `D` = `10 / 274`, `S` = `372 / 495`.)*

---

## 2. How to Interpret These Results

1. **Full Test set (`n = 1,892`: `1,124 Au`, `768 Tp`):**
   - Measures performance on the approved CASIA host-group split (`bg_id` + `Au_<bg_id>` + SHA-256 duplicate groups).
   - Background scenes, exact authentic copies, and identical masks never cross splits, **but residual donor (`fg_id`) overlap remains** (`44.92%` of Test `Tp` images share an `fg_id` seen in some role in Train).
2. **Strictly unseen Test subset (`n = 416` `Tp` images):**
   - Provides a more restrictive within-CASIA evaluation where neither `bg_id` nor `fg_id` appeared anywhere in Train (as `bg_id`, `fg_id`, or `Au` source ID).
   - **Important composition shift:** this subset is heavily dominated by copy-move images (`406 S` vs only `10 D`).
3. **Strictly unseen splicing subset (`D`: `n = 10 / 274`):**
   - **Too small** (`10` images) for reliable standalone generalization conclusions or tight confidence intervals. It should be reported transparently as a descriptive check only, not as the main splicing benchmark.
4. **Disclosure in the research paper:**
   - Donor overlap **must be disclosed explicitly**. Do **not** claim "zero donor leakage" or "completely disjoint sources" for the full CASIA split.
5. **Cross-dataset evaluation (future Phase 5):**
   - Because CASIA v2 reuses 458 splicing donors across multiple backgrounds (forcing a transitive component of 3,814 files if chained), true donor-independent generalization must be evaluated on an **external dataset** with completely unseen images and donors.

---

## 3. Additional Format Shortcut Limitation

In addition to donor overlap, the full dataset contains a severe file-format imbalance (`3,059` tampered `.tif` vs `0` authentic `.tif`). See `data/audits/format_audit.csv` and `data/splits/jpg_only_split_assignments.csv` for the controlled JPG-only subset planned for later ablation.
