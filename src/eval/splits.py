#!/usr/bin/env python3
"""
Deterministic 5-fold tool-level outer cross-validation split generator
(v2_clean84) following ali_sil_v0_en_AM.pdf with domain-verified exclusions:

Excluded from ALL primary training, validation, and testing (reported separately
in supplementary evaluation tables):
- All taper tools (19 tools: 6 used, 11 fractured, 1 worn, 1 deposit)
- Artifact / micro-chipped normal tools: tool085, tool086, tool090, tool093 (4 tools)
- Non-taper worn (5 tools) and deposit (3 tools)

Primary evaluation cohort (84 tools):
- Normal (new + used, y=0): 29 tools (22 endmill, 7 drill)
- Fractured (y=1): 55 tools (40 endmill, 6 drill, 5 chamfer, 2 central_drill, 1 reamer, 1 t_slot)
- Geometry-matched subset (endmill + drill): 75 tools (29 normal + 46 fractured)
"""

import json
import os
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

ROOT = "/home/alifalah/Projects/silhouette_tcm"
META_CSV = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
OUT_JSON = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")

EXCLUDED_TYPES = {"taper"}
EXCLUDED_ARTIFACT_IDS = {"tool085", "tool086", "tool090", "tool093"}


def stratified_k_folds(df: pd.DataFrame, k: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]

    strata = defaultdict(list)
    for _, row in df.iterrows():
        key = (row["binary_label"], row["condition"], row["type"])
        strata[key].append(row["tool_id"])

    fold_class_counts = [{0: 0, 1: 0} for _ in range(k)]
    for key in sorted(strata.keys(), key=lambda x: (-len(strata[x]), x)):
        tids = list(strata[key])
        rng.shuffle(tids)
        cls = key[0]
        for tid in tids:
            best_f = min(
                range(k),
                key=lambda f: (fold_class_counts[f][cls], len(folds[f]), rng.random()),
            )
            folds[best_f].append(tid)
            fold_class_counts[best_f][cls] += 1

    return [sorted(f) for f in folds]


def split_dev_normal(dev_normal_df: pd.DataFrame, val_frac: float = 0.25, seed: int = 100):
    rng = np.random.default_rng(seed)
    n_total = len(dev_normal_df)
    n_val_target = max(6, int(round(n_total * val_frac)))

    strata = defaultdict(list)
    for _, row in dev_normal_df.iterrows():
        strata[(row["condition"], row["type"])].append(row["tool_id"])

    val_tools, train_tools = [], []
    quotas, remainders = {}, []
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

    is_taper = df["type"].isin(EXCLUDED_TYPES)
    is_artifact = df["tool_id"].isin(EXCLUDED_ARTIFACT_IDS)
    is_excl = is_taper | is_artifact

    clean_df = df[~is_excl].copy()
    primary = clean_df[clean_df["condition"].isin(["new", "used", "fractured"])].copy()
    primary["binary_label"] = (primary["condition"] == "fractured").astype(int)

    worn_tools = sorted(clean_df[clean_df["condition"] == "worn"]["tool_id"].tolist())
    deposit_tools = sorted(clean_df[clean_df["condition"] == "deposit"]["tool_id"].tolist())
    taper_used = sorted(df[is_taper & df["condition"].isin(["new", "used"])]["tool_id"].tolist())
    taper_frac = sorted(df[is_taper & (df["condition"] == "fractured")]["tool_id"].tolist())
    taper_other = sorted(df[is_taper & df["condition"].isin(["worn", "deposit"])]["tool_id"].tolist())
    artifact_tools = sorted(df[is_artifact]["tool_id"].tolist())

    type_cond = primary.groupby("type")["binary_label"].nunique()
    matched_types = sorted(type_cond[type_cond == 2].index.tolist())
    unmatched_types = sorted(type_cond[type_cond < 2].index.tolist())

    outer_test_folds = stratified_k_folds(primary, k=5, seed=42)
    id_to_row = primary.set_index("tool_id").to_dict(orient="index")

    s_all_supp = set(worn_tools + deposit_tools + taper_used + taper_frac + taper_other + artifact_tools)

    folds_payload = []
    for fold_idx in range(5):
        test_tools = outer_test_folds[fold_idx]
        test_set = set(test_tools)
        dev_df = primary[~primary["tool_id"].isin(test_set)].copy()

        dev_normal_df = dev_df[dev_df["binary_label"] == 0]
        dev_fractured_tools = sorted(dev_df[dev_df["binary_label"] == 1]["tool_id"].tolist())

        ae_train_tools, val_normal_tools = split_dev_normal(
            dev_normal_df, val_frac=0.25, seed=100 + fold_idx
        )

        s_train = set(ae_train_tools)
        s_val_n = set(val_normal_tools)
        s_val_f = set(dev_fractured_tools)
        assert not (s_train & s_val_n)
        assert not (s_train & s_val_f)
        assert not (s_train & test_set)
        assert not (s_val_n & test_set)
        assert not (s_val_f & test_set)
        assert not ((s_train | s_val_n | s_val_f | test_set) & s_all_supp)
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
        "version": "outer_5fold_v2_clean84",
        "seed": 42,
        "exclusions": {
            "excluded_types": sorted(EXCLUDED_TYPES),
            "excluded_tool_ids": sorted(EXCLUDED_ARTIFACT_IDS),
            "reason": "Taper tools excluded due to helical thread geometry confounding; tool085/tool086 excluded due to mask/signal artifacts; tool090/tool093 excluded due to documented micro-chipping in used state.",
        },
        "primary_total": len(primary),
        "normal_total": int((primary["binary_label"] == 0).sum()),
        "fractured_total": int((primary["binary_label"] == 1).sum()),
        "geometry_matched_types": matched_types,
        "geometry_unmatched_types": unmatched_types,
        "supplementary": {
            "worn": worn_tools,
            "deposit": deposit_tools,
            "excluded_artifacts": artifact_tools,
            "excluded_taper_normal": taper_used,
            "excluded_taper_fractured": taper_frac,
            "excluded_taper_other": taper_other,
        },
        "folds": folds_payload,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved locked clean splits -> {OUT_JSON}")
    print(f"Primary cohort: {len(primary)} tools ({payload['normal_total']}N + {payload['fractured_total']}F)")
    print(f"Geometry-matched ({matched_types}): {int(primary['type'].isin(matched_types).sum())} tools")
    print(f"Geometry-unmatched ({unmatched_types}): {int(primary['type'].isin(unmatched_types).sum())} tools")
    print(
        f"Supplementary: worn={len(worn_tools)}, deposit={len(deposit_tools)}, "
        f"excluded_artifacts={len(artifact_tools)}, excluded_tapers={len(taper_used)+len(taper_frac)+len(taper_other)}"
    )


if __name__ == "__main__":
    main()
