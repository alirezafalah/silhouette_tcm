#!/usr/bin/env python3
"""
Compare all completed experiments in results/*.json side-by-side, print a
publication-ready leaderboard table, and run per-tool failure diagnosis across methods.
"""

from __future__ import annotations

import glob
import json
import os
import pandas as pd

ROOT = "/home/alifalah/Projects/silhouette_tcm"
RESULTS_DIR = os.path.join(ROOT, "results")


def extract_rows(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    name = data.get("exp_name", os.path.splitext(os.path.basename(path))[0])

    rows = []
    # Handle both local baseline format (top-level 'summary') and GPU runner format ('primary_recon_latent')
    summary_block = data.get("primary_recon_latent", data).get("summary", {})
    for variant, vd in summary_block.items():
        m_all = vd.get("all_primary", vd.get("all_primary_105"))
        m_mat = vd.get("geometry_matched", vd.get("geometry_matched_96"))
        supp = vd["supplementary"]
        rows.append({
            "experiment": name,
            "variant": variant,
            "bal_acc": m_all["balanced_accuracy"] * 100,
            "macro_f1": m_all["macro_f1"] * 100,
            "recall": m_all["recall"] * 100,
            "fpr": m_all["fpr"] * 100,
            "roc_auc": m_all["roc_auc"],
            "pr_auc": m_all["pr_auc"],
            "bal_acc_match": m_mat["balanced_accuracy"] * 100,
            "macro_f1_match": m_mat["macro_f1"] * 100,
            "worn_pct": supp["worn"]["mean_flagged_rate"] * 100,
            "dep_pct": supp["deposit"]["mean_flagged_rate"] * 100,
            "art_pct": supp.get("excluded_artifacts", {}).get("mean_flagged_rate", float("nan")) * 100,
            "tapN_pct": supp.get("excluded_taper_normal", {}).get("mean_flagged_rate", float("nan")) * 100,
            "tapF_pct": supp.get("excluded_taper_fractured", {}).get("mean_flagged_rate", float("nan")) * 100,
        })

    if "primary_plus_dsi_v3" in data:
        vd = data["primary_plus_dsi_v3"]
        m_all = vd.get("all_primary", vd.get("all_primary_105"))
        m_mat = vd.get("geometry_matched", vd.get("geometry_matched_96"))
        supp = vd["supplementary"]
        rows.append({
            "experiment": name,
            "variant": "V3+DSI",
            "bal_acc": m_all["balanced_accuracy"] * 100,
            "macro_f1": m_all["macro_f1"] * 100,
            "recall": m_all["recall"] * 100,
            "fpr": m_all["fpr"] * 100,
            "roc_auc": m_all["roc_auc"],
            "pr_auc": m_all["pr_auc"],
            "bal_acc_match": m_mat["balanced_accuracy"] * 100,
            "macro_f1_match": m_mat["macro_f1"] * 100,
            "worn_pct": supp["worn"]["mean_flagged_rate"] * 100,
            "dep_pct": supp["deposit"]["mean_flagged_rate"] * 100,
            "art_pct": supp.get("excluded_artifacts", {}).get("mean_flagged_rate", float("nan")) * 100,
            "tapN_pct": supp.get("excluded_taper_normal", {}).get("mean_flagged_rate", float("nan")) * 100,
            "tapF_pct": supp.get("excluded_taper_fractured", {}).get("mean_flagged_rate", float("nan")) * 100,
        })
    return rows


def main():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")))
    if not files:
        print("No result files found in", RESULTS_DIR)
        return

    all_rows = []
    for p in files:
        all_rows.extend(extract_rows(p))
    df = pd.DataFrame(all_rows)
    df = df.sort_values(["macro_f1", "bal_acc"], ascending=False).reset_index(drop=True)

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 240)
    print("\n================ EXPERIMENT LEADERBOARD — CLEAN 84-TOOL COHORT (sorted by Macro-F1) ================")
    print(df.round(2).to_string(index=False))

    out_csv = os.path.join(RESULTS_DIR, "leaderboard.csv")
    df.to_csv(out_csv, index=False)
    print("\nSaved leaderboard ->", out_csv)


if __name__ == "__main__":
    main()
