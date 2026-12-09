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
        m105 = vd["all_primary_105"]
        m96 = vd["geometry_matched_96"]
        worn = vd["supplementary"]["worn"]["mean_flagged_rate"]
        dep = vd["supplementary"]["deposit"]["mean_flagged_rate"]
        rows.append({
            "experiment": name,
            "variant": variant,
            "bal_acc_105": m105["balanced_accuracy"] * 100,
            "macro_f1_105": m105["macro_f1"] * 100,
            "recall_105": m105["recall"] * 100,
            "fpr_105": m105["fpr"] * 100,
            "roc_auc_105": m105["roc_auc"],
            "pr_auc_105": m105["pr_auc"],
            "bal_acc_96": m96["balanced_accuracy"] * 100,
            "macro_f1_96": m96["macro_f1"] * 100,
            "worn_flag_pct": worn * 100,
            "dep_flag_pct": dep * 100,
        })

    if "primary_plus_dsi_v3" in data:
        vd = data["primary_plus_dsi_v3"]
        m105 = vd["all_primary_105"]
        m96 = vd["geometry_matched_96"]
        worn = vd["supplementary"]["worn"]["mean_flagged_rate"]
        dep = vd["supplementary"]["deposit"]["mean_flagged_rate"]
        rows.append({
            "experiment": name,
            "variant": "V3+DSI",
            "bal_acc_105": m105["balanced_accuracy"] * 100,
            "macro_f1_105": m105["macro_f1"] * 100,
            "recall_105": m105["recall"] * 100,
            "fpr_105": m105["fpr"] * 100,
            "roc_auc_105": m105["roc_auc"],
            "pr_auc_105": m105["pr_auc"],
            "bal_acc_96": m96["balanced_accuracy"] * 100,
            "macro_f1_96": m96["macro_f1"] * 100,
            "worn_flag_pct": worn * 100,
            "dep_flag_pct": dep * 100,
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
    df = df.sort_values(["macro_f1_105", "bal_acc_105"], ascending=False).reset_index(drop=True)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print("\n================ EXPERIMENT LEADERBOARD (sorted by Macro-F1 ALL-105) ================")
    print(df.round(2).to_string(index=False))

    out_csv = os.path.join(RESULTS_DIR, "leaderboard.csv")
    df.to_csv(out_csv, index=False)
    print("\nSaved leaderboard ->", out_csv)


if __name__ == "__main__":
    main()
