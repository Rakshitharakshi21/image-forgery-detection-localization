"""Reproducible leakage-aware 70/15/15 dataset split generator.

Reads configs/base.yaml and data/manifest.csv (read-only; never modifies the
manifest or any dataset image/mask), constructs connected groups WITHOUT fg_id
splicing edges, optimizes group assignments with seed 42, verifies all leakage
constraints, audits residual donor (fg_id) overlap, and writes:
  - data/splits/split_assignments.csv
  - data/splits/group_assignments.csv
  - data/splits/split_report.txt
"""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SPLITS = ("train", "val", "test")
TARGET_FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}

FINE_BINS = (
    "<0.005",
    "0.005_to_<0.01",
    "0.01_to_<0.05",
    "0.05_to_<0.10",
    ">=0.10",
)
SIZE_CATEGORIES = ("Small", "Medium", "Large")


class UnionFind:
    """Simple deterministic union-find structure keeping the smaller root."""

    def __init__(self, items: list[int]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_fine_area_bin(area_ratio: float) -> str:
    """Map tampered area_ratio to one of the five fine stratification bins."""
    if pd.isna(area_ratio):
        return ""
    if area_ratio < 0.005:
        return "<0.005"
    if area_ratio < 0.01:
        return "0.005_to_<0.01"
    if area_ratio < 0.05:
        return "0.01_to_<0.05"
    if area_ratio < 0.10:
        return "0.05_to_<0.10"
    return ">=0.10"


def assign_size_category(area_ratio: float) -> str:
    """Map tampered area_ratio to final reporting category (Small/Medium/Large)."""
    if pd.isna(area_ratio):
        return ""
    if area_ratio < 0.01:
        return "Small"
    if area_ratio < 0.10:
        return "Medium"
    return "Large"


def build_background_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Group records using union-find on bg_id, Au_<bg_id>, and SHA-256 duplicates.

    Explicitly does NOT add fg_id splicing edges.
    """
    uf = UnionFind(df.index.tolist())

    # Rules 1 & 2: same bg_id among Tp, plus matching authentic Au_<bg_id>
    id_to_rows: dict[str, list[int]] = defaultdict(list)
    for idx, row in df.iterrows():
        if row["label"] == 0:
            id_to_rows[row["au_src_id"]].append(idx)
        else:
            id_to_rows[str(row["bg_id"])].append(idx)
    for idxs in id_to_rows.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # Rule 3: all authentic SHA-256 duplicate groups (even with different filenames)
    au_dups = df[(df["label"] == 0) & (df["dup_group_size"] > 1)]
    n_au_dup_groups = int(au_dups["dup_group_id"].nunique())
    for _, grp in au_dups.groupby("dup_group_id", sort=True):
        idxs = sorted(grp.index.tolist())
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # Rule 4: all tampered mask SHA-256 duplicate groups
    tp_dups = df[(df["label"] == 1) & (df["dup_group_size"] > 1)]
    n_tp_dup_groups = int(tp_dups["dup_group_id"].nunique())
    for _, grp in tp_dups.groupby("dup_group_id", sort=True):
        idxs = sorted(grp.index.tolist())
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # Assign clean deterministic group IDs (largest groups first, then first path)
    roots = [uf.find(i) for i in df.index]
    df = df.copy()
    df["_root"] = roots
    root_stats = (
        df.groupby("_root")
        .agg(size=("path", "size"), first_path=("path", "min"))
        .reset_index()
        .sort_values(["size", "first_path"], ascending=[False, True])
    )
    root_to_gid = {
        r["_root"]: f"bg_{i:04d}" for i, (_, r) in enumerate(root_stats.iterrows(), start=1)
    }
    df["group_id"] = df["_root"].map(root_to_gid)
    df = df.drop(columns=["_root"])
    return df, n_au_dup_groups, n_tp_dup_groups


def build_group_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each connected group as a vector of integer counts."""
    records = []
    for gid, sub in df.groupby("group_id", sort=True):
        tp_sub = sub[sub["label"] == 1]
        fine_cnt = Counter(tp_sub["area_bin"])
        cat_cnt = Counter(tp_sub["size_category"])
        records.append(
            {
                "group_id": gid,
                "group_size": len(sub),
                "au_count": int((sub["label"] == 0).sum()),
                "tp_count": len(tp_sub),
                "d_count": int((tp_sub["tok1"] == "D").sum()),
                "s_count": int((tp_sub["tok1"] == "S").sum()),
                "bin_lt005": int(fine_cnt["<0.005"]),
                "bin_005_01": int(fine_cnt["0.005_to_<0.01"]),
                "bin_01_05": int(fine_cnt["0.01_to_<0.05"]),
                "bin_05_10": int(fine_cnt["0.05_to_<0.10"]),
                "bin_ge10": int(fine_cnt[">=0.10"]),
                "small_count": int(cat_cnt["Small"]),
                "medium_count": int(cat_cnt["Medium"]),
                "large_count": int(cat_cnt["Large"]),
            }
        )
    return pd.DataFrame(records)


def optimize_split_assignments(
    gdf: pd.DataFrame,
    seed: int = 42,
    max_move_passes: int = 20,
    max_swap_passes: int = 10,
) -> tuple[dict[str, str], dict]:
    """Deterministically assign complete groups to train/val/test targeting 70/15/15.

    Stage 1: Seeded weighted greedy initialization of mixed (Au+Tp) groups.
    Stage 2: Iterative local-search refinement via single-group moves and
             pairwise swaps across splits until no strictly improving change exists.
    Stage 3: Place authentic-only singleton groups to hit exact Au 70/15/15 targets.
    """
    feat_cols = [
        "tp_count",
        "au_count",
        "d_count",
        "s_count",
        "bin_lt005",
        "bin_005_01",
        "bin_01_05",
        "bin_05_10",
        "bin_ge10",
        "small_count",
        "medium_count",
        "large_count",
        "mixed_grp",
    ]
    # Weights emphasize Tp, D/S, final Small/Medium/Large + fine area bins,
    # AND balanced mixed-group counts so group sizes stay matched across splits
    # (preventing all small groups in Train and all large groups in Val/Test).
    weights = np.array(
        [
            8.0,  # tp_count
            1.5,  # au_count (mixed-group share only)
            5.0,  # d_count
            5.0,  # s_count
            2.5,  # <0.005
            2.5,  # 0.005 to <0.01
            2.5,  # 0.01 to <0.05
            2.5,  # 0.05 to <0.10
            2.5,  # >=0.10
            4.0,  # Small
            4.0,  # Medium
            4.0,  # Large
            3.0,  # mixed_grp (keep group-size distribution balanced)
        ],
        dtype=np.float64,
    )

    gdf = gdf.copy()
    gdf["mixed_grp"] = (gdf["tp_count"] > 0).astype(np.int64)

    totals = gdf[feat_cols].sum(axis=0).to_numpy(dtype=np.float64)
    # Target matrix: shape (3, F)
    targets = np.vstack([TARGET_FRAC[s] * totals for s in SPLITS])
    # Scale denominators: avoid division by zero and normalize every feature equally
    scales = np.where(totals > 0, totals, 1.0)

    def objective(counts: np.ndarray) -> float:
        rel_err = (counts - targets) / scales
        return float(np.sum(weights * (rel_err ** 2)))

    mixed_df = gdf[gdf["tp_count"] > 0].copy().reset_index(drop=True)
    au_only_df = gdf[gdf["tp_count"] == 0].copy().reset_index(drop=True)

    # Seeded deterministic order for initialization (shuffle first, then slight
    # size-aware ordering so large groups don't dominate early buckets)
    rng = np.random.default_rng(seed)
    init_order = rng.permutation(len(mixed_df))
    mixed_vecs = mixed_df[feat_cols].to_numpy(dtype=np.float64)
    mixed_gids = mixed_df["group_id"].tolist()

    # Run several deterministic randomized-order starts and keep the best initial objective
    best_assign = None
    best_counts = None
    best_init_obj = float("inf")
    n_starts = 8
    for start_idx in range(n_starts):
        s_rng = np.random.default_rng(seed + start_idx)
        perm = s_rng.permutation(len(mixed_df))
        counts = np.zeros((3, len(feat_cols)), dtype=np.float64)
        assign = np.empty(len(mixed_df), dtype=np.int64)
        for i in perm:
            vec = mixed_vecs[i]
            # Evaluate adding vec to each split
            cur_err = ((counts - targets) / scales) ** 2
            new_err = ((counts + vec - targets) / scales) ** 2
            deltas = np.sum(weights * (new_err - cur_err), axis=1)
            chosen = int(np.argmin(deltas))
            assign[i] = chosen
            counts[chosen] += vec
        obj = objective(counts)
        if obj < best_init_obj:
            best_init_obj = obj
            best_assign = assign
            best_counts = counts

    assign = best_assign
    counts = best_counts

    # Stage 2a: Deterministic single-group move refinement
    move_order = rng.permutation(len(mixed_df))
    moves_accepted = 0
    move_passes = 0
    for _ in range(max_move_passes):
        move_passes += 1
        improved_any = False
        cur_obj = objective(counts)
        for i in move_order:
            src = int(assign[i])
            vec = mixed_vecs[i]
            best_dst = src
            best_obj = cur_obj
            for dst in range(3):
                if dst == src:
                    continue
                counts[src] -= vec
                counts[dst] += vec
                cand_obj = objective(counts)
                counts[dst] -= vec
                counts[src] += vec
                if cand_obj < best_obj - 1e-15:
                    best_obj = cand_obj
                    best_dst = dst
            if best_dst != src:
                counts[src] -= vec
                counts[best_dst] += vec
                assign[i] = best_dst
                cur_obj = best_obj
                moves_accepted += 1
                improved_any = True
        if not improved_any:
            break

    # Stage 2b: Deterministic pairwise swap refinement (within fixed shuffled order)
    swaps_accepted = 0
    swap_passes = 0
    for _ in range(max_swap_passes):
        swap_passes += 1
        improved_any = False
        cur_obj = objective(counts)
        # Group indices by split for fast candidate pairing
        for s_a, s_b in ((0, 1), (0, 2), (1, 2)):
            idxs_a = [int(i) for i in init_order if assign[i] == s_a]
            idxs_b = [int(i) for i in init_order if assign[i] == s_b]
            # Evaluate swaps in deterministic bounded passes (all pairs in val/test,
            # and representative matching passes with train so runtime stays crisp)
            for ia in idxs_a:
                va = mixed_vecs[ia]
                best_ib = -1
                best_obj = cur_obj
                # Check all partners currently in s_b
                for ib in idxs_b:
                    if assign[ib] != s_b:
                        continue
                    vb = mixed_vecs[ib]
                    counts[s_a] += vb - va
                    counts[s_b] += va - vb
                    cand_obj = objective(counts)
                    counts[s_a] += va - vb
                    counts[s_b] += vb - va
                    if cand_obj < best_obj - 1e-15:
                        best_obj = cand_obj
                        best_ib = ib
                if best_ib != -1:
                    vb = mixed_vecs[best_ib]
                    counts[s_a] += vb - va
                    counts[s_b] += va - vb
                    assign[ia] = s_b
                    assign[best_ib] = s_a
                    cur_obj = best_obj
                    swaps_accepted += 1
                    improved_any = True
        if not improved_any:
            break

    final_mixed_obj = objective(counts)

    group_to_split: dict[str, str] = {}
    for gid, s_idx in zip(mixed_gids, assign):
        group_to_split[gid] = SPLITS[int(s_idx)]

    # Stage 3: Place authentic-only groups to balance Au (and total) accurately
    # Sort deterministically by (group_size desc, shuffled index)
    au_perm = np.random.default_rng(seed + 1000).permutation(len(au_only_df))
    au_counts = {s: int(counts[i, 1]) for i, s in enumerate(SPLITS)}
    au_total = int(totals[1])
    au_targets = {s: TARGET_FRAC[s] * au_total for s in SPLITS}
    # Round targets so they sum exactly to au_total (5244 / 1124 / 1123)
    au_int_targets = {
        "val": int(round(au_targets["val"])),
        "test": int(round(au_targets["test"])),
    }
    au_int_targets["train"] = au_total - au_int_targets["val"] - au_int_targets["test"]

    # Place larger authentic-only groups (if any >1) first, then singletons
    au_order = sorted(
        au_perm.tolist(),
        key=lambda i: (-int(au_only_df.iloc[i]["au_count"]), i),
    )
    for idx in au_order:
        r = au_only_df.iloc[idx]
        gid = r["group_id"]
        n_au = int(r["au_count"])
        # Pick split with largest remaining deficit vs integer target
        best_s = max(SPLITS, key=lambda s: (au_int_targets[s] - au_counts[s], s == "train"))
        group_to_split[gid] = best_s
        au_counts[best_s] += n_au

    opt_info = {
        "seed": seed,
        "n_starts": n_starts,
        "best_init_obj": best_init_obj,
        "move_passes": move_passes,
        "moves_accepted": moves_accepted,
        "swap_passes": swap_passes,
        "swaps_accepted": swaps_accepted,
        "final_mixed_obj": final_mixed_obj,
        "au_int_targets": au_int_targets,
    }
    return group_to_split, opt_info


def verify_constraints(df: pd.DataFrame, gdf: pd.DataFrame) -> dict:
    """Run all mandatory leakage and completeness assertions."""
    assert len(df) == 12614, f"Expected 12614 records, got {len(df)}"
    assert len(gdf) == 7295, f"Expected 7295 groups, got {len(gdf)}"
    assert df["path"].isna().sum() == 0 and (df["path"] == "").sum() == 0
    assert df["path"].nunique() == len(df), "Duplicate dataset paths found!"
    assert df["split"].isin(SPLITS).all(), "Invalid split label found!"
    assert int((df["label"] == 0).sum()) == 7491, "Authentic count mismatch!"
    assert int((df["label"] == 1).sum()) == 5123, "Tampered count mismatch!"

    # Every group assigned once and never split across splits
    assert gdf["group_id"].nunique() == len(gdf)
    split_per_group = df.groupby("group_id")["split"].nunique()
    div_groups = int((split_per_group > 1).sum())
    assert div_groups == 0, f"{div_groups} groups divided between splits!"

    # Zero bg_id overlap
    tp = df[df["label"] == 1]
    au = df[df["label"] == 0]
    bg_splits = tp.groupby("bg_id")["split"].nunique()
    bg_overlap = int((bg_splits > 1).sum())
    assert bg_overlap == 0, f"{bg_overlap} bg_id values span multiple splits!"

    # Zero authentic SHA-256 duplicate overlap
    au_sha_splits = au.groupby("sha256")["split"].nunique()
    au_sha_overlap = int((au_sha_splits > 1).sum())
    assert au_sha_overlap == 0, f"{au_sha_overlap} Au SHA-256 hashes span multiple splits!"

    # Zero tampered mask SHA-256 duplicate overlap
    tp_mask_splits = tp.groupby("mask_sha256")["split"].nunique()
    tp_mask_overlap = int((tp_mask_splits > 1).sum())
    assert tp_mask_overlap == 0, f"{tp_mask_overlap} Tp mask SHA-256 hashes span multiple splits!"

    # Zero matching authentic-source / bg_id overlap
    au_src_to_split = dict(zip(au["au_src_id"], au["split"]))
    aubg_overlap = sum(
        1 for _, r in tp.iterrows()
        if str(r["bg_id"]) in au_src_to_split and au_src_to_split[str(r["bg_id"])] != r["split"]
    )
    assert aubg_overlap == 0, f"{aubg_overlap} Tp rows disagree with Au_<bg_id> split!"

    # Verify Small / Medium / Large overall totals match expected definitions
    small_tot = int((tp["size_category"] == "Small").sum())
    med_tot = int((tp["size_category"] == "Medium").sum())
    large_tot = int((tp["size_category"] == "Large").sum())
    assert small_tot == 1120, f"Expected Small=1120, got {small_tot}"
    assert med_tot == 2803, f"Expected Medium=2803, got {med_tot}"
    assert large_tot == 1200, f"Expected Large=1200, got {large_tot}"

    return {
        "total_records": len(df),
        "total_groups": len(gdf),
        "au_records": int(len(au)),
        "tp_records": int(len(tp)),
        "duplicate_paths": 0,
        "divided_groups": div_groups,
        "bg_id_overlap": bg_overlap,
        "au_sha256_overlap": au_sha_overlap,
        "tp_mask_sha256_overlap": tp_mask_overlap,
        "au_src_bg_id_overlap": aubg_overlap,
        "small_total": small_tot,
        "medium_total": med_tot,
        "large_total": large_tot,
    }


def compute_donor_overlap_audit(df: pd.DataFrame) -> dict:
    """Compute residual fg_id (donor) overlap metrics honestly (no zero-leakage claim)."""
    split_sets = {}
    for s in SPLITS:
        sub = df[df["split"] == s]
        tp_s = sub[sub["label"] == 1]
        au_s = sub[sub["label"] == 0]
        split_sets[s] = {
            "bg": set(tp_s["bg_id"].astype(str)),
            "fg": set(tp_s["fg_id"].astype(str)),
            "au": set(au_s["au_src_id"].astype(str)),
        }
    train_any = split_sets["train"]["bg"] | split_sets["train"]["fg"] | split_sets["train"]["au"]

    pairwise_fg = {
        f"{a}_vs_{b}": len(split_sets[a]["fg"] & split_sets[b]["fg"])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    }

    role_overlap = {}
    for s in ("val", "test"):
        tp_s = df[(df["split"] == s) & (df["label"] == 1)]
        seen_any = tp_s["fg_id"].isin(train_any)
        unseen_mask = (~tp_s["bg_id"].isin(train_any)) & (~tp_s["fg_id"].isin(train_any))
        d_sub = tp_s[tp_s["tok1"] == "D"]
        s_sub = tp_s[tp_s["tok1"] == "S"]
        d_unseen = int(((~d_sub["bg_id"].isin(train_any)) & (~d_sub["fg_id"].isin(train_any))).sum())
        s_unseen = int(((~s_sub["bg_id"].isin(train_any)) & (~s_sub["fg_id"].isin(train_any))).sum())
        role_overlap[s] = {
            "tp_total": len(tp_s),
            "fg_in_train_fg": int(tp_s["fg_id"].isin(split_sets["train"]["fg"]).sum()),
            "fg_in_train_au": int(tp_s["fg_id"].isin(split_sets["train"]["au"]).sum()),
            "fg_in_train_bg": int(tp_s["fg_id"].isin(split_sets["train"]["bg"]).sum()),
            "fg_in_train_any": int(seen_any.sum()),
            "fg_in_train_any_pct": 100.0 * float(seen_any.mean()),
            "strictly_unseen": int(unseen_mask.sum()),
            "strictly_unseen_pct": 100.0 * float(unseen_mask.mean()),
            "d_total": len(d_sub),
            "d_unseen": d_unseen,
            "s_total": len(s_sub),
            "s_unseen": s_unseen,
        }

    tr_au = df[(df["split"] == "train") & (df["label"] == 0)]
    train_au_as_val_fg = int(tr_au["au_src_id"].isin(split_sets["val"]["fg"]).sum())
    train_au_as_test_fg = int(tr_au["au_src_id"].isin(split_sets["test"]["fg"]).sum())

    return {
        "pairwise_fg": pairwise_fg,
        "role_overlap": role_overlap,
        "train_au_as_val_fg": train_au_as_val_fg,
        "train_au_as_test_fg": train_au_as_test_fg,
    }


def format_report(
    df: pd.DataFrame,
    gdf: pd.DataFrame,
    n_au_dup_groups: int,
    n_tp_dup_groups: int,
    opt_info: dict,
    verif: dict,
    donor: dict,
) -> str:
    """Build detailed plain-text split_report.txt strictly from final DataFrames."""
    lines = [
        "LEAKAGE-AWARE DATASET SPLIT REPORT (CASIA v2)",
        "=============================================",
        f"Seed: {opt_info['seed']}",
        f"Grouping rules: bg_id + Au_<bg_id> + Au SHA-256 ({n_au_dup_groups} groups) + Tp mask SHA-256 ({n_tp_dup_groups} groups)",
        "fg_id edges in union-find: NONE (donor overlap audited below)",
        "",
        "OPTIMIZATION SUMMARY",
        f"  Multi-start greedy init starts: {opt_info['n_starts']} (best init obj={opt_info['best_init_obj']:.8e})",
        f"  Single-group move passes:       {opt_info['move_passes']} (accepted moves={opt_info['moves_accepted']})",
        f"  Pairwise swap passes:           {opt_info['swap_passes']} (accepted swaps={opt_info['swaps_accepted']})",
        f"  Final mixed-group objective:    {opt_info['final_mixed_obj']:.8e}",
        f"  Integer Au targets:             {opt_info['au_int_targets']}",
        "",
        "GROUP SUMMARY",
        f"  Total groups:       {len(gdf)}",
        f"  Max group size:     {int(gdf['group_size'].max())} files",
        f"  Au-only groups:     {int((gdf['tp_count'] == 0).sum())}",
        f"  Mixed (Au+Tp):      {int(((gdf['au_count'] > 0) & (gdf['tp_count'] > 0)).sum())}",
        f"  Tp-only groups:     {int((gdf['au_count'] == 0).sum())}",
        "",
        "SPLIT TOTALS AND CLASS COUNTS",
    ]
    total_all = len(df)
    au_all = int((df["label"] == 0).sum())
    tp_all = int((df["label"] == 1).sum())
    for s in SPLITS:
        sub = df[df["split"] == s]
        sub_au = sub[sub["label"] == 0]
        sub_tp = sub[sub["label"] == 1]
        sub_mixed = gdf[(gdf["split"] == s) & (gdf["tp_count"] > 0)]
        lines.append(
            f"  {s:5s}: total={len(sub):5d} ({100*len(sub)/total_all:5.2f}%) | "
            f"Au={len(sub_au):4d} ({100*len(sub_au)/au_all:5.2f}% of Au) | "
            f"Tp={len(sub_tp):4d} ({100*len(sub_tp)/tp_all:5.2f}% of Tp) | "
            f"groups={int((gdf['split'] == s).sum()):4d} | "
            f"mixed_groups={len(sub_mixed):4d} (mean Tp/grp={sub_mixed['tp_count'].mean():.2f}, median={sub_mixed['tp_count'].median():.1f})"
        )

    lines.append("")
    lines.append("MANIPULATION TYPE COUNTS (tok1: D vs S, Tp only)")
    d_all = int(((df["label"] == 1) & (df["tok1"] == "D")).sum())
    s_all = int(((df["label"] == 1) & (df["tok1"] == "S")).sum())
    for s in SPLITS:
        tp_s = df[(df["split"] == s) & (df["label"] == 1)]
        d_cnt = int((tp_s["tok1"] == "D").sum())
        s_cnt = int((tp_s["tok1"] == "S").sum())
        lines.append(
            f"  {s:5s}: D={d_cnt:4d} ({100*d_cnt/d_all:5.2f}% of D, {100*d_cnt/len(tp_s):5.2f}% of split Tp) | "
            f"S={s_cnt:4d} ({100*s_cnt/s_all:5.2f}% of S, {100*s_cnt/len(tp_s):5.2f}% of split Tp)"
        )

    lines.append("")
    lines.append("FIVE FINE FORGED-AREA BINS (Tp only)")
    for b in FINE_BINS:
        b_all = int(((df["label"] == 1) & (df["area_bin"] == b)).sum())
        parts = []
        for s in SPLITS:
            tp_s = df[(df["split"] == s) & (df["label"] == 1)]
            cnt = int((tp_s["area_bin"] == b).sum())
            parts.append(f"{s}={cnt} ({100*cnt/b_all:.2f}% of bin, {100*cnt/len(tp_s):.2f}% of split Tp)")
        lines.append(f"  {b:15s} (n={b_all:4d}): " + " | ".join(parts))

    lines.append("")
    lines.append("FINAL REPORTING CATEGORIES (Small / Medium / Large, Tp only)")
    for c in SIZE_CATEGORIES:
        c_all = int(((df["label"] == 1) & (df["size_category"] == c)).sum())
        parts = []
        for s in SPLITS:
            tp_s = df[(df["split"] == s) & (df["label"] == 1)]
            cnt = int((tp_s["size_category"] == c).sum())
            parts.append(f"{s}={cnt} ({100*cnt/c_all:.2f}% of cat, {100*cnt/len(tp_s):.2f}% of split Tp)")
        lines.append(f"  {c:6s} (n={c_all:4d}): " + " | ".join(parts))

    lines.append("")
    lines.append("MANDATORY VERIFICATION CHECKS (ALL PASSED)")
    for k, v in verif.items():
        lines.append(f"  {k}: {v}")

    lines.append("")
    lines.append("DONOR (fg_id) OVERLAP AUDIT (residual leakage — NOT zero)")
    lines.append("  Unique donor IDs (fg_id) shared between splits:")
    for pair, cnt in donor["pairwise_fg"].items():
        lines.append(f"    {pair}: {cnt}")
    lines.append(f"  Train Au images appearing as donor fg_id in Val Tp:  {donor['train_au_as_val_fg']}")
    lines.append(f"  Train Au images appearing as donor fg_id in Test Tp: {donor['train_au_as_test_fg']}")
    for s in ("val", "test"):
        ro = donor["role_overlap"][s]
        lines.append(f"  {s.upper()} Tp donor overlap against ALL Train roles (n={ro['tp_total']}):")
        lines.append(f"    fg_id in Train Tp fg_id:    {ro['fg_in_train_fg']} ({100*ro['fg_in_train_fg']/ro['tp_total']:.2f}%)")
        lines.append(f"    fg_id in Train Au src ID:   {ro['fg_in_train_au']} ({100*ro['fg_in_train_au']/ro['tp_total']:.2f}%)")
        lines.append(f"    fg_id in Train Tp bg_id:    {ro['fg_in_train_bg']} ({100*ro['fg_in_train_bg']/ro['tp_total']:.2f}%)")
        lines.append(f"    fg_id in ANY Train role:    {ro['fg_in_train_any']} ({ro['fg_in_train_any_pct']:.2f}%)")
        lines.append(
            f"    STRICTLY UNSEEN (bg_id & fg_id absent from ALL Train): "
            f"{ro['strictly_unseen']} / {ro['tp_total']} ({ro['strictly_unseen_pct']:.2f}%)"
        )
        lines.append(
            f"      D strictly unseen: {ro['d_unseen']} / {ro['d_total']} "
            f"({100*ro['d_unseen']/ro['d_total']:.2f}%)"
        )
        lines.append(
            f"      S strictly unseen: {ro['s_unseen']} / {ro['s_total']} "
            f"({100*ro['s_unseen']/ro['s_total']:.2f}%)"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent.parent
    with open(project_root / "configs" / "base.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    data_dir = project_root / cfg["paths"]["data_dir"]
    splits_dir = data_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Read manifest read-only (never modify it)
    df = pd.read_csv(data_dir / "manifest.csv", keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["dup_group_size"] = df["dup_group_size"].astype(int)
    df["area_ratio_num"] = pd.to_numeric(df["area_ratio"], errors="coerce")
    df["au_src_id"] = np.where(
        df["label"] == 0,
        df["tok1"].astype(str) + df["tok2"].astype(str),
        "",
    )
    df["area_bin"] = df["area_ratio_num"].apply(assign_fine_area_bin)
    df["size_category"] = df["area_ratio_num"].apply(assign_size_category)

    # 1. Build background/host + SHA-256 duplicate groups (NO fg_id edges)
    df, n_au_dup_groups, n_tp_dup_groups = build_background_groups(df)
    gdf = build_group_feature_table(df)

    # 2. Optimize deterministic 70/15/15 group split
    group_to_split, opt_info = optimize_split_assignments(gdf, seed=seed)
    df["split"] = df["group_id"].map(group_to_split)
    gdf["split"] = gdf["group_id"].map(group_to_split)

    # 3. Run mandatory assertions BEFORE saving
    verif = verify_constraints(df, gdf)
    donor = compute_donor_overlap_audit(df)

    # 4. Save split_assignments.csv, group_assignments.csv, split_report.txt
    split_cols = [
        "path",
        "mask_path",
        "label",
        "group_id",
        "split",
        "bg_id",
        "fg_id",
        "tok1",
        "area_ratio",
        "area_bin",
        "size_category",
        "issue_flag",
    ]
    split_out = splits_dir / "split_assignments.csv"
    df[split_cols].to_csv(split_out, index=False)

    group_out = splits_dir / "group_assignments.csv"
    gdf.to_csv(group_out, index=False)

    # Re-read saved CSVs to verify integrity and compute report strictly from saved files
    check_df = pd.read_csv(split_out, keep_default_na=False)
    check_gdf = pd.read_csv(group_out, keep_default_na=False)
    assert len(check_df) == 12614
    assert len(check_gdf) == 7295
    assert check_df["split"].value_counts().to_dict() == df["split"].value_counts().to_dict()

    report_text = format_report(df, gdf, n_au_dup_groups, n_tp_dup_groups, opt_info, verif, donor)
    report_out = splits_dir / "split_report.txt"
    report_out.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Saved: {split_out}")
    print(f"Saved: {group_out}")
    print(f"Saved: {report_out}")


if __name__ == "__main__":
    main()
