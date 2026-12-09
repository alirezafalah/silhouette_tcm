#!/usr/bin/env python3
"""
Deterministic 5-fold tool-level outer cross-validation split generator
strictly following ali_sil_v0_en_AM.pdf (Figure 1 & Section 1/5).

Rules enforced:
1. Unit of partitioning = entire tool (zero frame-level leakage).
2. Primary binary task: normal (new + used, y=0) vs fractured (y=1).
3. Supplementary classes: worn and deposit are EXCLUDED from all train/val/test
   primary splits and stored separately for post-hoc supplementary evaluation.
4. Outer 5-fold CV is stratified by (binary_label, condition, type) via deterministic
   round-robin assignment within each stratum so both condition and geometry are
   as balanced as possible across all 5 folds.
5. Inner split inside each outer fold's development set:
   - ae_train_tools: ~75% of dev normal tools ONLY (new/used). Never sees any defect.
   - val_normal_tools: remaining ~25% of dev normal tools (used by V1, V2, V3).
   - val_fractured_tools: all dev fractured tools (used ONLY by V2 and V3).
"""

import json
import os
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

META_CSV = "/home/alifalah/Projects/silhouette_tcm/data/raw/tool_condition_summary.csv"
OUT_JSON = "/home/alifalah/Projects/silhouette_tcm/splits/outer_5fold_v1.json"


def stratified_k_folds(df: pd.DataFrame, k: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]

    # Group by (binary_label, condition, type) for maximal balance
    strata = defaultdict(list)
    for _, row in df.iterrows():
        key = (row["binary_label"], row["condition"], row["type"])
        strata[key].append(row["tool_id"])

    # Assign largest strata first, balancing fold sizes within each binary class
    fold_class_counts = [{0: 0, 1: 0} for _ in range(k)]
    for key in sorted(strata.keys(), key=lambda x: (-len(strata[x]), x)):
        tids = list(strata[key])
        rng.shuffle(tids)
        cls = key[0]
        for tid in tids:
            # Pick fold with smallest count for this class (tie-break by total size, then rng)
            best_f = min(
                range(k),
                key=lambda f: (fold_class_counts[f][cls], len(folds[f]), rng.random()),
            )
            folds[best_f].append(tid)
            fold_class_counts[best_f][cls] += 1

    return [sorted(f) for f in folds]


def split_dev_normal(dev_normal_df: pd.DataFrame, val_frac: float = 0.25, seed: int = 100):
    """Stratified split of development normal tools into ae_train and val_normal."""
    rng = np.random.default_rng(seed)
    n_total = len(dev_normal_df)
    n_val_target = max(6, int(round(n_total * val_frac)))

    # Group by (condition, type)
    strata = defaultdict(list)
    for _, row in dev_normal_df.iterrows():
        strata[(row["condition"], row["type"])].append(row["tool_id"])

    val_tools = []
    train_tools = []
    # Allocate proportional count per stratum using Hamilton largest-remainder method
    quotas = {}
    remainders = []
    for k, tids in strata.items():
        q = len(tids) * (n_val_target / n_total)
        quotas[k] = int(np.floor(q))
        remainders.append((q - quotas[k], k))
    rem_needed = n_val_target - sum(quotas.values())
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, k in remainders[:rem_needed]:
        quotas[k] += 1

    for k, tids in sorted(strata.items()):
        tids = list(tids)
        rng.shuffle(tids)
        nv = min(quotas[k], max(0, len(tids) - 1)) if len(tids) > 1 else quotas[k]
        val_tools.extend(tids[:nv])
        train_tools.extend(tids[nv:])

    return sorted(train_tools), sorted(val_tools)


def main():
    df = pd.read_csv(META_CSV)
    primary = df[df["condition"].isin(["new", "used", "fractured"])].copy()
    primary["binary_label"] = (primary["condition"] == "fractured").astype(int)

    worn_tools = sorted(df[df["condition"] == "worn"]["tool_id"].tolist())
    deposit_tools = sorted(df[df["condition"] == "deposit"]["tool_id"].tolist())

    # Geometry-matched subset: tool types that have BOTH normal and fractured instances
    type_cond = primary.groupby("type")["binary_label"].nunique()
    matched_types = sorted(type_cond[type_cond == 2].index.tolist())
    unmatched_types = sorted(type_cond[type_cond < 2].index.tolist())

    outer_test_folds = stratified_k_folds(primary, k=5, seed=42)

    folds_payload = []
    id_to_row = primary.set_index("tool_id").to_dict(orient="index")

    for fold_idx in range(5):
        test_tools = outer_test_folds[fold_idx]
        test_set = set(test_tools)
        dev_df = primary[~primary["tool_id"].isin(test_set)].copy()

        dev_normal_df = dev_df[dev_df["binary_label"] == 0]
        dev_fractured_tools = sorted(dev_df[dev_df["binary_label"] == 1]["tool_id"].tolist())

        ae_train_tools, val_normal_tools = split_dev_normal(
            dev_normal_df, val_frac=0.25, seed=100 + fold_idx
        )

        # Strict disjointness assertions
        s_train = set(ae_train_tools)
        s_val_n = set(val_normal_tools)
        s_val_f = set(dev_fractured_tools)
        s_supp = set(worn_tools + deposit_tools)
        assert not (s_train & s_val_n)
        assert not (s_train & s_val_f)
        assert not (s_train & test_set)
        assert not (s_val_n & test_set)
        assert not (s_val_f & test_set)
        assert not ((s_train | s_val_n | s_val_f | test_set) & s_supp)
        assert all(id_to_row[t]["binary_label"] == 0 for t in ae_train_tools)
        assert all(id_to_row[t]["binary_label"] == 0 for t in val_normal_tools)
        assert all(id_to_row[t]["binary_label"] == 1 for t in dev_fractured_tools)

        test_normal = sorted(t for t in test_tools if id_to_row[t]["binary_label"] == 0)
        test_fractured = sorted(t for t in test_tools if id_to_row[t]["binary_label"] == 1)

        folds_payload.append({
            "fold": fold_idx,
            "ae_train_normal": ae_train_tools,
            "val_normal": val_normal_tools,
            "val_fractured": dev_fractured_tools,
            "test_normal": test_normal,
            "test_fractured": test_fractured,
            "test_all": test_tools,
        })

        print(
            f"Fold {fold_idx}: ae_train={len(ae_train_tools)}N | "
            f"val={len(val_normal_tools)}N+{len(dev_fractured_tools)}F | "
            f"test={len(test_normal)}N+{len(test_fractured)}F "
            f"| test_types={dict(Counter(id_to_row[t]['type'] for t in test_tools))}"
        )

    payload = {
        "version": "outer_5fold_v1",
        "seed": 42,
        "primary_total": len(primary),
        "normal_total": int((primary["binary_label"] == 0).sum()),
        "fractured_total": int((primary["binary_label"] == 1).sum()),
        "geometry_matched_types": matched_types,
        "geometry_unmatched_types": unmatched_types,
        "supplementary": {
            "worn": worn_tools,
            "deposit": deposit_tools,
        },
        "folds": folds_payload,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved locked splits to {OUT_JSON}")
    print(f"Geometry-matched types ({matched_types}): {primary['type'].isin(matched_types).sum()} tools")
    print(f"Geometry-unmatched types ({unmatched_types}): {primary['type'].isin(unmatched_types).sum()} tools")
    print(f"Supplementary: worn={len(worn_tools)}, deposit={len(deposit_tools)}")


if __name__ == "__main__":
    main()
