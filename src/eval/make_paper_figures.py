#!/usr/bin/env python3
"""
Generate publication-ready figures & error-diagnosis reports from results/*.json:
- Method comparison bar/forest plot (Balanced Accuracy & Macro-F1 with 95% CI)
- Confusion matrices for top variants
- Per-tool error matrix showing which tools are persistently missed across methods
- Angular error profile plots e_i(theta) (paper Figure 2 style) when available
"""

from __future__ import annotations

import glob
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_sil")
ROOT = "/home/alifalah/Projects/silhouette_tcm"
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")))
    if not files:
        print("No experiment JSONs in", RESULTS_DIR)
        return

    best_per_exp = []
    err_matrix = {}

    for p in files:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        name = data.get("exp_name", os.path.splitext(os.path.basename(p))[0])
        block = data.get("primary_recon_latent", data)
        summary = block.get("summary", {})
        oof = block.get("oof_predictions", {})

        for var in ["V2", "V3"]:
            if var not in summary:
                continue
            m105 = summary[var].get("all_primary", summary[var].get("all_primary_105"))
            ci_b = m105["bootstrap_95ci"]["balanced_accuracy"]
            ci_f = m105["bootstrap_95ci"]["macro_f1"]
            best_per_exp.append({
                "label": f"{name} [{var}]",
                "bal_acc": m105["balanced_accuracy"] * 100,
                "bal_lo": ci_b[0] * 100,
                "bal_hi": ci_b[1] * 100,
                "macro_f1": m105["macro_f1"] * 100,
                "f1_lo": ci_f[0] * 100,
                "f1_hi": ci_f[1] * 100,
                "roc_auc": m105["roc_auc"],
            })
            if var in oof:
                odf = pd.DataFrame(oof[var]).set_index("tool_id")
                err_matrix[f"{name}_{var}"] = (odf["y_true"] != odf["y_pred"]).astype(int)

    if not best_per_exp:
        return

    df = pd.DataFrame(best_per_exp).sort_values("macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(11, max(4, 0.45 * len(df))), dpi=150)
    y = np.arange(len(df))
    ax.barh(y - 0.18, df["bal_acc"], height=0.34, label="Balanced Accuracy (%)", color="#2563EB")
    ax.barh(y + 0.18, df["macro_f1"], height=0.34, label="Macro-F1 (%)", color="#0F766E")
    ax.axvline(90.0, color="red", ls="--", lw=1.2, label="90% Target")
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=8)
    ax.set_xlim(40, 102)
    ax.set_xlabel("Tool-Level Outer 5-Fold CV Score (%)")
    ax.set_title("ELTE-TCM-46k Silhouette Anomaly Detection — Method Leaderboard (Clean 84-Tool Cohort)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "leaderboard_comparison.png")
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    print("Saved:", out_fig)

    if err_matrix:
        edf = pd.DataFrame(err_matrix)
        edf["error_count"] = edf.sum(axis=1)
        meta = pd.read_csv(os.path.join(ROOT, "data/raw/tool_condition_summary.csv")).set_index("tool_id")
        hard = edf[edf["error_count"] > 0].join(meta[["type", "condition", "symmetrical", "diameter_mm", "flute_number", "max_dsi_pct", "notes"]])
        hard = hard.sort_values("error_count", ascending=False)
        out_hard = os.path.join(RESULTS_DIR, "hard_tools_diagnosis.csv")
        hard.to_csv(out_hard)
        print(f"Saved hard-tool failure diagnosis ({len(hard)} tools with >=1 error) -> {out_hard}")


if __name__ == "__main__":
    main()
