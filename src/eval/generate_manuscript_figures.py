#!/usr/bin/env python3
"""
Generate publication-quality 300-DPI figures (PDF + PNG) for both manuscripts:
  - Paper 1: Deep Learning & Machine Learning Anomaly Detection on CNC Tool Silhouettes
  - Paper 2: Physics-Informed Rotational Symmetry vs. Deep Learning on ELTE-TCM-46k

Automatically detects and incorporates exp21a, exp21b, exp22 if present in results/.
"""
from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec


def roc_curve_np(y_true: np.ndarray, scores: np.ndarray):
    order = np.argsort(-scores)
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    tpr = np.r_[0.0, tp / max(1, tp[-1])]
    fpr = np.r_[0.0, fp / max(1, fp[-1])]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def pr_curve_np(y_true: np.ndarray, scores: np.ndarray):
    order = np.argsort(-scores)
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    rec = np.r_[0.0, tp / max(1, tp[-1])]
    prec = np.r_[1.0, tp / np.maximum(1, tp + fp)]
    # Average precision / step-function PR-AUC matching sklearn average_precision
    ap = float(np.sum(np.diff(rec) * prec[1:]))
    return rec, prec, ap

ROOT = "/home/alifalah/Projects/silhouette_tcm"
OUT_DIR = os.path.join(ROOT, "papers", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Clean journal typography (Scientific Data / IJAMT style)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito / Nature palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#6E6E6E"
C_DARK = "#222222"


def load_json(rel_path: str):
    p = os.path.join(ROOT, rel_path)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def get_variant(d: dict, key: str):
    """Unified getter across exp00..09 and exp10..22 JSON schemas."""
    if d is None:
        return None
    if key == "V3+DSI":
        b = d.get("primary_plus_dsi_v3")
        if b is None:
            return None
        return b["summary"]["V3"] if "summary" in b else b
    if key.startswith("Cross:"):
        vk = key.split(":", 1)[1]
        c = d.get("cross_tool_patchcore")
        if c is None:
            return None
        return c["summary"][vk] if "summary" in c else c.get(vk)
    if key == "DualBank:V3":
        b = d.get("dual_bank_v3")
        return b
    if "summary" in d:
        return d["summary"].get(key)
    if "primary_recon_latent" in d:
        return d["primary_recon_latent"]["summary"].get(key)
    return None


def get_oof(d: dict, key: str):
    """Return list of OOF prediction dicts for a given variant."""
    if d is None:
        return None
    if key == "V3+DSI":
        # Check if oof_predictions exist
        b = d.get("primary_plus_dsi_v3")
        if isinstance(b, dict) and "oof_predictions" in b:
            return b["oof_predictions"].get("V3")
        return None
    if "oof_predictions" in d:
        return d["oof_predictions"].get(key)
    if "primary_recon_latent" in d and "oof_predictions" in d["primary_recon_latent"]:
        return d["primary_recon_latent"]["oof_predictions"].get(key)
    return None


def save_fig(fig, stem: str):
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


def panel_label(ax, letter: str, x=-0.12, y=1.06):
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=11, fontweight="bold", va="top", ha="left", color=C_DARK
    )


# =============================================================================
# FIG 1: Cohort Partition & Zero-Leakage 5-Fold Outer Tool-Level CV Protocol
# =============================================================================
def make_fig1():
    qa = pd.read_csv(os.path.join(ROOT, "qa/tool_qa_summary.csv"))
    sp = load_json("splits/outer_5fold_v2_clean84.json")

    fig = plt.figure(figsize=(10.5, 4.3))
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    # Panel a: Cohort breakdown
    ax1 = fig.add_subplot(gs[0])
    categories = [
        "Primary Normal\n(Endmill 22, Drill 7)",
        "Primary Fractured\n(Matched: EM 40, DR 6)",
        "Primary Fractured\n(Unmatched: 9 tools)",
        "Supp.: Worn\n(Non-taper)",
        "Supp.: Deposit\n(Non-taper)",
        "Supp.: Artifact /\nMicro-Chipped Normals",
        "Supp.: Helical Tapers\n(6N, 11F, 1W, 1D)",
    ]
    counts = [29, 46, 9, 5, 3, 4, 19]
    colors = [C_BLUE, C_ORANGE, "#F28E2B", C_YELLOW, C_PURPLE, "#999999", "#B07AA1"]
    y_pos = np.arange(len(categories))[::-1]
    bars = ax1.barh(y_pos, counts, color=colors, edgecolor="white", height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(categories, fontsize=7.8)
    ax1.set_xlabel("Number of Cutting Tools (Total = 115 tools, 43,712 frames)")
    ax1.set_title("ELTE-TCM-46k Cohort Partition", pad=8)
    ax1.set_xlim(0, 70)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    for b, c in zip(bars, counts):
        ax1.text(
            b.get_width() + 0.9, b.get_y() + b.get_height() / 2,
            f"n = {c} ({c/115*100:.1f}%)", va="center", ha="left", fontsize=7.4, fontweight="bold"
        )

    # Bracket annotating Primary 84 vs Supplementary 31
    ax1.axhline(3.5, color=C_DARK, linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.text(68.5, 6.1, "Primary Eval.\nCohort (n = 84)\n[Match-75 + 9]", ha="right", va="top",
             fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", fc="#EEF5FA", ec=C_BLUE, lw=0.8))
    ax1.text(68.5, 3.1, "Supplementary\nCohorts (n = 31)\n[Zero-Train Eval.]", ha="right", va="top",
             fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", fc="#F7F3F8", ec=C_PURPLE, lw=0.8))
    panel_label(ax1, "a", x=-0.30, y=1.06)

    # Panel b: 5-Fold Zero-Leakage Tool-Level CV Schematic
    ax2 = fig.add_subplot(gs[1])
    folds = sp["folds"]
    y_folds = np.arange(len(folds))[::-1]
    for idx, fd in enumerate(folds):
        y = y_folds[idx]
        n_ae = len(fd["ae_train_normal"])
        n_vn = len(fd["val_normal"])
        n_vf = len(fd["val_fractured"])
        n_tn = len(fd["test_normal"])
        n_tf = len(fd["test_fractured"])

        left = 0
        segs = [
            (n_ae, C_BLUE, f"{n_ae}N"),
            (n_vn, C_SKY, f"{n_vn}N"),
            (n_vf, "#F4B183", f"{n_vf}F"),
            (n_tn, C_GREEN, f"{n_tn}N"),
            (n_tf, C_ORANGE, f"{n_tf}F"),
        ]
        for w, col, txt in segs:
            ax2.barh(y, w, left=left, height=0.58, color=col, edgecolor="white", linewidth=0.8)
            if w >= 5:
                tc = "white" if col in (C_BLUE, C_GREEN, C_ORANGE) else C_DARK
                ax2.text(left + w / 2, y, txt, ha="center", va="center", fontsize=7.0,
                         fontweight="bold", color=tc)
            left += w

    ax2.set_yticks(y_folds)
    ax2.set_yticklabels([f"Fold {i}" for i in range(5)], fontsize=8.2)
    ax2.set_xlabel("Tools per Fold (Strict Tool-Level Partition, Zero Frame Leakage)")
    ax2.set_title("Zero-Leakage 5-Fold Outer CV Protocol", pad=8)
    ax2.set_xlim(0, 86)

    # Legend below/above
    leg_items = [
        patches.Patch(color=C_BLUE, label="AE / Bank Train (Normal)"),
        patches.Patch(color=C_SKY, label="Val Normal (V1/V2/V3)"),
        patches.Patch(color="#F4B183", label="Val Fractured (V2/V3)"),
        patches.Patch(color=C_GREEN, label="Held-Out Test Normal"),
        patches.Patch(color=C_ORANGE, label="Held-Out Test Fractured"),
    ]
    ax2.legend(handles=leg_items, loc="upper center", bbox_to_anchor=(0.48, -0.18),
               ncol=2, frameon=False, fontsize=7.3)
    panel_label(ax2, "b", x=-0.14, y=1.06)

    save_fig(fig, "fig1_protocol_and_cohort")


# =============================================================================
# FIG 2: Preprocessing QA Showcase & 4-Zone Multi-Band Native Blue Curves
# =============================================================================
def make_fig2():
    qa = pd.read_csv(os.path.join(ROOT, "qa/tool_qa_summary.csv")).set_index("tool_id")
    c256 = np.load(os.path.join(ROOT, "data/colab_pack/crops_256_packbits.npz"))
    tid_idx = {str(t): i for i, t in enumerate(c256["tool_ids"])}
    mb = np.load(os.path.join(ROOT, "data/colab_pack/multiband_blue_curves_360.npz"))
    mb_map = {str(t): mb["curves"][i] for i, t in enumerate(mb["tool_ids"])}

    fig = plt.figure(figsize=(10.8, 5.6))
    gs = GridSpec(2, 4, height_ratios=[1.05, 1.05], hspace=0.42, wspace=0.36)

    # Top row (a): 4 representative normalized 256x256 crops with 4-zone vertical bands overlaid
    examples = [
        ("tool001", "tool001: Intact 6-Flute\nEndmill (D=10.0 mm)"),
        ("tool002", "tool002: Intact 2-Flute\nDrill (D=10.0 mm)"),
        ("tool021", "tool021: Fractured 6-Flute\nEndmill (D=8.0 mm)"),
        ("tool077", "tool077: Fractured 6-Flute\nT-Slot (D=13.5 mm)"),
    ]
    for col_i, (tid, title) in enumerate(examples):
        ax = fig.add_subplot(gs[0, col_i])
        i = tid_idx[tid]
        s_idx = int(c256["starts"][i])
        packed = c256["packbits"][s_idx]
        img = np.unpackbits(packed)[:256 * 256].reshape(256, 256)
        ax.imshow(img, cmap="gray", origin="upper", interpolation="nearest")

        # Map physical sub-bands onto 256x256 crop:
        # In crop: S = 1.25 * W_env, bottom margin = 0.08 * W_env -> y_bot_crop = 256 * (1 - 0.08/1.25) = 239.6
        # Band height 0.15 * W_env -> 256 * (0.15 / 1.25) = 30.7 px each
        yb = 256.0 * (1.0 - 0.08 / 1.25)
        bh = 256.0 * (0.15 / 1.25)
        band_specs = [
            (yb - bh, bh, C_ORANGE, "Tip 0–15%"),
            (yb - 2 * bh, bh, C_YELLOW, "Mid 15–30%"),
            (yb - 3 * bh, bh, C_SKY, "Up 30–45%"),
        ]
        for y0, h, col, lbl in band_specs:
            rect = patches.Rectangle((3, y0), 250, h, linewidth=1.1, edgecolor=col,
                                     facecolor=col, alpha=0.18)
            ax.add_patch(rect)
            ax.axhline(y0, color=col, linewidth=0.9, linestyle="--")
        ax.axhline(yb, color=C_GREEN, linewidth=1.1)
        ax.axvline(128, color=C_SKY, linewidth=0.8, linestyle=":")
        ax.set_title(title, fontsize=7.9, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        if col_i == 0:
            ax.text(8, yb - 0.5 * bh, "B0: 0–15%", color="white", fontsize=6.5, fontweight="bold",
                    bbox=dict(fc=C_ORANGE, alpha=0.85, pad=1.2, ec="none"))
            ax.text(8, yb - 1.5 * bh, "B1: 15–30%", color="black", fontsize=6.5, fontweight="bold",
                    bbox=dict(fc=C_YELLOW, alpha=0.85, pad=1.2, ec="none"))
            ax.text(8, yb - 2.5 * bh, "B2: 30–45%", color="black", fontsize=6.5, fontweight="bold",
                    bbox=dict(fc=C_SKY, alpha=0.85, pad=1.2, ec="none"))
            panel_label(ax, "a", x=-0.18, y=1.15)

    # Bottom row (b, c): Native blue curves comparing Full ROI (0-45%) vs Tip Sub-band (0-15%)
    # Left: Intact 4-flute endmill (tool012), Right: Subtle tip-chipped fractured endmill (tool009)
    ang = np.arange(360)
    for pi, (tid, lbl_title, letter) in enumerate([
        ("tool012", "Intact 2-Flute Endmill (tool012): Periodic Profile", "b"),
        ("tool009", "Tip-Fractured 4-Flute Endmill (tool009): Tip Band Amplifies Chip", "c"),
    ]):
        ax = fig.add_subplot(gs[1, pi * 2 : pi * 2 + 2])
        c = mb_map[tid]  # (10, 360): 0..3 right bands, 4..7 left bands
        # Normalize each band to % deviation around its mean for clean visual comparison
        def norm_pct(x):
            return (x / max(1.0, np.mean(x)) - 1.0) * 100.0

        full_r = norm_pct(c[3])
        tip_r = norm_pct(c[0])
        up_r = norm_pct(c[2])

        ax.plot(ang, up_r, color=C_SKY, lw=1.2, alpha=0.85, label="Upper band B2 (30–45% W)")
        ax.plot(ang, full_r, color=C_BLUE, lw=1.6, label="Full ROI B3 (0–45% W, classical DSI)")
        ax.plot(ang, tip_r, color=C_ORANGE, lw=1.8, label="Tip sub-band B0 (0–15% W, Track G-v2)")
        ax.axhline(0, color=C_GRAY, lw=0.7, ls=":")
        for k in range(0, 361, 90):
            ax.axvline(k, color="#CCCCCC", lw=0.7, ls="--")
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlabel("Rotation Angle $\\theta$ (deg)")
        ax.set_ylabel("Right-Half Area Dev. (%)")
        ax.set_title(lbl_title, fontsize=8.4, pad=5)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        if pi == 0:
            ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.1)
        panel_label(ax, letter, x=-0.12, y=1.12)

    save_fig(fig, "fig2_preprocessing_and_multiband")


# =============================================================================
# FIG 3: Machine Learning / Deep Learning Tracks Benchmark + Score Ablations (Paper 1)
# =============================================================================
def make_fig3():
    # Gather all ML/DL experiments (including exp21a, exp21b, exp22 if available)
    ml_specs = [
        ("exp04_sino_pca_ae_normal_only", "Track C: 2D Sino PCA AE", "V1_p95", "V3", None),
        ("exp10_trackG_blue_curve_1d_ae", "Track G: 1D Blue-Curve AE", "V1_p95", "V3", "V3+DSI"),
        ("exp11_trackC_sino_wedge_ae", "Track C: 2D Sino Wedge AE", "V1_p95", "V3", "V3+DSI"),
        ("exp14_trackA_convae256_std_z64", "Track A: Std ConvAE 256", "V1_p95", "V2", "V3+DSI"),
        ("exp15_trackA_masked_ae256_bnd_z64", "Track A: Masked+Bnd AE 256", "V1_p95", "V3", "V3+DSI"),
        ("exp22_trackA_masked_ae512_bnd_z64", "Track A: Masked+Bnd AE 512", "V1_p95", "V2", "V3+DSI"),
        ("exp16_trackB_cross_angle_mv256", "Track B: Cross-Angle MV AE", "V1_p95", "V2", "V3+DSI"),
        ("exp20_trackB_per_tool_periodic_nf", "Track B: Per-Tool Periodic NF", "V1_p95", "V2", "V3+DSI"),
        ("exp12_trackD_patchcore_resnet50", "Track D: ResNet50 PatchCore 256", "V1_p95", "V2", "V3+DSI"),
        ("exp13_trackD_patchcore_convnext", "Track D: ConvNeXt-S PatchCore 256", "V1_p95", "V3", "V3+DSI"),
        ("exp18_trackD_sr_patchcore_convnext_512", "Track D: ConvNeXt-B SR/Cross 512", "Cross:V1_p95", "V3", "V3+DSI"),
        ("exp19_trackD_sr_patchcore_dinov2_518", "Track D: DINOv2 SR/Cross 518", "Cross:V1_p95", "Cross:V2", "V3+DSI"),
        ("exp21a_trackH_attention_mil_dinov2", "Track H: Gated Attn-MIL (DINOv2)", "V1_p95", "V3", "V3+DSI"),
        ("exp21b_trackH_attention_mil_convnext", "Track H: Gated Attn-MIL (ConvNeXt)", "V1_p95", "V3", "V3+DSI"),
    ]

    rows = []
    for fn, label, k_v1, k_best, k_hyb in ml_specs:
        d = load_json(f"results/{fn}.json")
        if d is None:
            continue
        v1 = get_variant(d, k_v1)
        vb = get_variant(d, k_best)
        vh = get_variant(d, k_hyb) if k_hyb else None
        rows.append((label, v1, vb, vh))

    fig = plt.figure(figsize=(10.8, 5.6))
    gs = GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.30)

    # Panel a: Dot + 95% CI plot for V1_p95, Best Standalone ML, and Hybrid V3+DSI
    ax1 = fig.add_subplot(gs[0])
    y = np.arange(len(rows))[::-1]
    off = 0.24

    for idx, (label, v1, vb, vh) in enumerate(rows):
        yi = y[idx]
        for v, dy, col, mk, leg_lbl in [
            (v1, +off, C_SKY, "o", "V1 (Normal-Only Unsupervised)"),
            (vb, 0.0, C_BLUE, "s", "Best Standalone ML (V2/V3)"),
            (vh, -off, C_ORANGE, "D", "Hybrid ML + Classical DSI (V3+DSI)"),
        ]:
            if v is None:
                continue
            m = v["all_primary"]
            val = m["balanced_accuracy"] * 100
            lo, hi = [x * 100 for x in m["bootstrap_95ci"]["balanced_accuracy"]]
            ax1.errorbar(
                val, yi + dy, xerr=[[val - lo], [hi - val]],
                fmt=mk, color=col, markersize=5.0, elinewidth=1.1, capsize=2.2,
                label=leg_lbl if idx == 1 else None
            )

    ax1.axvline(50, color=C_GRAY, lw=0.8, ls=":")
    ax1.axvline(87.65, color=C_GREEN, lw=1.0, ls="--", alpha=0.8, label="Classical CSV DSI Ref. (87.65%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax1.set_xlabel("Balanced Accuracy (%) with 95% Tool-Level Bootstrap CI (Clean-84)")
    ax1.set_title("Machine Learning & Deep Learning Silhouette Tracks", pad=8)
    ax1.set_xlim(40, 100)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, frameon=False, fontsize=7.2)
    panel_label(ax1, "a", x=-0.34, y=1.05)

    # Panel b: Score-definition ablation across Track A (exp14, exp15) & Track B (exp16)
    ax2 = fig.add_subplot(gs[1])
    score_keys = [
        ("e_std_p95", "Global BCE+Dice\n(e_std, P95)"),
        ("e_bnd_p95", "Boundary Band\n(e_bnd, P95)"),
        ("e_tip_l1_p95", "Tip ROI L1\n(e_tip_l1, P95)"),
        ("e_tip_bnd_l1_p95", "Tip Boundary L1\n(e_tip_bnd, P95)"),
        ("e_tip_patch_max_top5", "Tip 9×9 Patch Max\n(e_patch_max, Top-5)"),
    ]
    d14 = load_json("results/exp14_trackA_convae256_std_z64.json")
    d15 = load_json("results/exp15_trackA_masked_ae256_bnd_z64.json")
    d22 = load_json("results/exp22_trackA_masked_ae512_bnd_z64.json")
    d16 = load_json("results/exp16_trackB_cross_angle_mv256.json")

    x = np.arange(len(score_keys))
    w = 0.20
    ab_models = [
        (d14, "exp14: Std ConvAE 256", C_SKY),
        (d15, "exp15: Masked+Bnd AE 256", C_BLUE),
        (d22, "exp22: Masked+Bnd AE 512", C_GREEN),
        (d16, "exp16: Cross-Angle MV 256", C_ORANGE),
    ]
    for mi, (d, name, col) in enumerate(ab_models):
        if d is None:
            continue
        vals = [
            d["score_ablations"][sk].get("summary", d["score_ablations"][sk])["V1_p95"]["all_primary"]["balanced_accuracy"] * 100
            for sk, _ in score_keys
        ]
        bars = ax2.bar(x + (mi - 1.5) * w, vals, width=w, color=col, edgecolor="white", label=name)
        for b, val in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, val + 0.5, f"{val:.1f}",
                     ha="center", va="bottom", fontsize=5.8, rotation=90)

    ax2.axhline(50, color=C_GRAY, lw=0.8, ls=":")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in score_keys], fontsize=7.0, rotation=18, ha="right")
    ax2.set_ylabel("Unsupervised V1_p95 Balanced Accuracy (%)")
    ax2.set_title("Anomaly Score Localization Ablation (V1_p95)", pad=8)
    ax2.set_ylim(42, 78)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.1)
    panel_label(ax2, "b", x=-0.14, y=1.05)

    save_fig(fig, "fig3_ml_tracks_benchmark")


# =============================================================================
# FIG 4: ML vs. Classical Master Benchmark + ROC & PR Curves (Paper 2)
# =============================================================================
def make_fig4():
    master_specs = [
        # (filename, variant_key, label, group_color)
        ("exp17b_trackG2_multiband_blend", "V1_p95", "Track G-v2: 4-Zone Multi-Band (V1, Unsup.)", C_GREEN),
        ("exp17b_trackG2_multiband_blend", "V2", "Track G-v2: 4-Zone Multi-Band (V2, Thresh.)", C_GREEN),
        ("exp09_trackG_blue_curve_mod_normalized", "V1_p95", "Track G-v1: Mod-Norm Blue Curve (V1)", C_GREEN),
        ("exp08_trackG_blue_curve_multiscale_dsi", "V2", "Track G-v1: R+L Multi-Scale DSI (V2)", C_GREEN),
        ("exp00_dsi_baseline_csv_max", "V2", "Classical CSV Max DSI (Prior Paper, V2)", "#2CA02C"),
        ("exp01_dsi_refined_masks_b10", "V1_p95", "Refined-Mask Zero-Override DSI (V1)", "#2CA02C"),
        ("exp13_trackD_patchcore_convnext", "V3+DSI", "Hybrid: ConvNeXt-S PatchCore + DSI (V3)", C_YELLOW),
        ("exp15_trackA_masked_ae256_bnd_z64", "V3+DSI", "Hybrid: Masked+Bnd ConvAE + DSI (V3)", C_YELLOW),
        ("exp11_trackC_sino_wedge_ae", "V3+DSI", "Hybrid: 2D Sino Wedge AE + DSI (V3)", C_YELLOW),
        ("exp06_trackE_2d_self_consistency_metadata_free", "V3", "Track E: 2D Silhouette XOR (V3)", C_SKY),
        ("exp04_sino_pca_ae_normal_only", "V3", "Track C: 2D Sinogram PCA AE (V3)", C_BLUE),
        ("exp13_trackD_patchcore_convnext", "V3", "Track D: ConvNeXt-S PatchCore 256 (V3)", C_BLUE),
        ("exp12_trackD_patchcore_resnet50", "V2", "Track D: ResNet50 PatchCore 256 (V2)", C_BLUE),
        ("exp15_trackA_masked_ae256_bnd_z64", "V3", "Track A: Masked+Bnd ConvAE 256 (V3)", C_ORANGE),
        ("exp11_trackC_sino_wedge_ae", "V3", "Track C: 2D Sino Wedge ConvAE (V3)", C_ORANGE),
        ("exp10_trackG_blue_curve_1d_ae", "V3", "Track G: 1D Blue-Curve ConvAE (V3)", C_ORANGE),
        ("exp16_trackB_cross_angle_mv256", "V2", "Track B: Cross-Angle MV AE 256 (V2)", C_ORANGE),
        ("exp19_trackD_sr_patchcore_dinov2_518", "Cross:V2", "Track D: DINOv2 Cross PatchCore 518 (V2)", C_PURPLE),
        ("exp14_trackA_convae256_std_z64", "V2", "Track A: Std Silhouette ConvAE 256 (V2)", C_ORANGE),
        ("exp20_trackB_per_tool_periodic_nf", "V1_p95", "Track B: Per-Tool Periodic NF (V1)", C_ORANGE),
        ("exp02_sino_2d_periodicity_metadata_free", "V3", "Track C: 2D Sinogram Periodicity (V3)", C_GRAY),
        ("exp18_trackD_sr_patchcore_convnext_512", "Cross:V1_p95", "Track D: ConvNeXt-B Cross 512 (V1)", C_PURPLE),
    ]
    # Add exp21a, exp21b, exp22 if present
    for fn, vk, lbl, col in [
        ("exp21a_trackH_attention_mil_dinov2", "V3+DSI", "Hybrid: DINOv2 Attn-MIL + DSI (V3)", C_YELLOW),
        ("exp21b_trackH_attention_mil_convnext", "V3", "Track H: Gated Attn-MIL ConvNeXt (V3)", C_PURPLE),
        ("exp21a_trackH_attention_mil_dinov2", "V1_p95", "Track H: Gated Attn-MIL DINOv2 (V1)", C_PURPLE),
        ("exp22_trackA_masked_ae512_bnd_z64", "V2", "Track A: Masked+Bnd ConvAE 512 (V2)", C_ORANGE),
    ]:
        if load_json(f"results/{fn}.json") is not None:
            master_specs.append((fn, vk, lbl, col))

    # Extract metrics & sort by Balanced Accuracy descending
    parsed = []
    for fn, vk, lbl, col in master_specs:
        d = load_json(f"results/{fn}.json")
        v = get_variant(d, vk)
        if v is None:
            continue
        m = v["all_primary"]
        parsed.append((m["balanced_accuracy"] * 100, m["macro_f1"] * 100,
                       m["bootstrap_95ci"]["balanced_accuracy"], lbl, col))
    parsed.sort(key=lambda r: r[0], reverse=True)

    fig = plt.figure(figsize=(11.2, 6.8))
    gs = GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.36)

    # Panel a (spans both rows on left): Master Leaderboard
    ax1 = fig.add_subplot(gs[:, 0])
    y = np.arange(len(parsed))[::-1]
    for i, (ba, mf, ci, lbl, col) in enumerate(parsed):
        yi = y[i]
        lo, hi = ci[0] * 100, ci[1] * 100
        ax1.barh(yi, ba, height=0.66, color=col, alpha=0.82, edgecolor="white")
        ax1.errorbar(ba, yi, xerr=[[ba - lo], [hi - ba]], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=1.8)
        ax1.scatter(mf, yi, color=C_DARK, marker="d", s=16, zorder=5,
                    label="Macro-F1 (%)" if i == 0 else None)
        ax1.text(hi + 0.7, yi, f"{ba:.1f}%", va="center", ha="left", fontsize=6.7, color=C_DARK)

    ax1.axvline(90.0, color="#B22222", lw=1.1, ls="--", label="90% Target Benchmark")
    ax1.axvline(50.0, color=C_GRAY, lw=0.8, ls=":")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[3] for r in parsed], fontsize=7.2)
    ax1.set_xlabel("Out-of-Fold Balanced Accuracy (%) [Bars + 95% CI] & Macro-F1 [Diamonds]")
    ax1.set_title("Master Zero-Leakage Benchmark (Clean-84 Cohort)", pad=8)
    ax1.set_xlim(40, 105)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    leg_patches = [
        patches.Patch(color=C_GREEN, label="Physics-Informed Blue Curve / DSI"),
        patches.Patch(color=C_YELLOW, label="Hybrid Deep Vision + DSI (V3+DSI)"),
        patches.Patch(color=C_BLUE, label="Pretrained PatchCore (256) / PCA"),
        patches.Patch(color=C_ORANGE, label="Scratch ConvAEs / Periodic NF"),
        patches.Patch(color=C_PURPLE, label="High-Res 512/518 PatchCore / MIL"),
    ]
    ax1.legend(handles=leg_patches + ax1.get_legend_handles_labels()[0],
               loc="upper center", bbox_to_anchor=(0.45, -0.10), ncol=2, frameon=False, fontsize=6.9)
    panel_label(ax1, "a", x=-0.42, y=1.03)

    # Panels b & c: ROC and PR curves for top representative of each paradigm
    roc_specs = [
        ("exp17b_trackG2_multiband_blend", "V1_p95", "4-Zone Multi-Band (exp17b)", C_GREEN, "-"),
        ("exp09_trackG_blue_curve_mod_normalized", "V1_p95", "Mod-Norm Blue Curve (exp09)", "#2CA02C", "--"),
        ("exp00_dsi_baseline_csv_max", "V2", "Classical CSV DSI (exp00)", C_SKY, "-."),
        ("exp21b_trackH_attention_mil_convnext", "V2", "Gated Attn-MIL ConvNeXt (exp21b)", C_PURPLE, "-"),
        ("exp13_trackD_patchcore_convnext", "V3", "ConvNeXt-S PatchCore (exp13 V3)", C_BLUE, "-"),
        ("exp06_trackE_2d_self_consistency_metadata_free", "V1_p95", "2D Silhouette XOR (exp06)", C_YELLOW, "--"),
        ("exp22_trackA_masked_ae512_bnd_z64", "V2", "Masked+Bnd ConvAE 512 (exp22)", C_ORANGE, "-"),
        ("exp14_trackA_convae256_std_z64", "V2", "Std Silhouette ConvAE 256 (exp14)", C_GRAY, "--"),
    ]
    ax_roc = fig.add_subplot(gs[0, 1])
    ax_pr = fig.add_subplot(gs[1, 1])

    for fn, vk, lbl, col, ls in roc_specs:
        d = load_json(f"results/{fn}.json")
        oof = get_oof(d, vk)
        if not oof:
            continue
        yt = np.array([p["y_true"] for p in oof])
        sc = np.array([p["score"] for p in oof])
        fpr, tpr, roc_a = roc_curve_np(yt, sc)
        rec, prec, pr_a = pr_curve_np(yt, sc)
        ax_roc.plot(fpr, tpr, color=col, ls=ls, lw=1.55, label=f"{lbl} ({roc_a:.3f})")
        ax_pr.plot(rec, prec, color=col, ls=ls, lw=1.55, label=f"{lbl} ({pr_a:.3f})")

    ax_roc.plot([0, 1], [0, 1], color="#AAAAAA", lw=0.8, ls=":")
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("Out-of-Fold ROC Curves (Clean-84)", pad=6)
    ax_roc.grid(linestyle=":", alpha=0.4)
    ax_roc.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.4)
    panel_label(ax_roc, "b", x=-0.16, y=1.10)

    ax_pr.axhline(55 / 84, color="#AAAAAA", lw=0.8, ls=":", label="Prevalence (0.655)")
    ax_pr.set_xlabel("Recall (Fractured Detection Rate)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Out-of-Fold Precision–Recall Curves", pad=6)
    ax_pr.set_ylim(0.55, 1.02)
    ax_pr.grid(linestyle=":", alpha=0.4)
    ax_pr.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.4)
    panel_label(ax_pr, "c", x=-0.16, y=1.10)

    save_fig(fig, "fig4_ml_vs_classical_master")


# =============================================================================
# FIG 5: Angular Anomaly Profiles e_i(theta), Supplementary Complementarity & CMs
# =============================================================================
def make_fig5():
    d15 = load_json("results/exp15_trackA_masked_ae256_bnd_z64.json")
    ap = d15["angular_profiles_sample"]

    fig = plt.figure(figsize=(11.6, 6.4))
    gs = GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.15], wspace=0.52, hspace=0.44)

    # Panel a: Angular anomaly profiles e_i(theta) from Masked+Boundary ConvAE (Béla PDF Fig. 2!)
    ax1 = fig.add_subplot(gs[0, 0])
    prof_specs = [
        ("tool001", "tool001 (Normal 6-flute EM)", C_BLUE, "-"),
        ("tool012", "tool012 (Normal 2-flute EM)", C_SKY, "--"),
        ("tool014", "tool014 (Fractured 4-flute EM)", C_ORANGE, "-"),
        ("tool021", "tool021 (Fractured 6-flute EM)", "#B22222", "-."),
        ("tool023", "tool023 (Deposit 4-flute EM)", C_PURPLE, ":"),
    ]
    for tid, lbl, col, ls in prof_specs:
        if tid not in ap:
            continue
        ang = np.array(ap[tid]["angles"])
        err = np.array(ap[tid]["errors"])
        order = np.argsort(ang)
        ax1.plot(ang[order], err[order], color=col, ls=ls, lw=1.45, label=lbl)
    ax1.set_xlim(0, 360)
    ax1.set_xticks([0, 90, 180, 270, 360])
    ax1.set_xlabel("Rotation Angle $\\theta$ (deg)")
    ax1.set_ylabel("Masked+Bnd AE Error $e_i(\\theta)$")
    ax1.set_title("Angular Silhouette Error Profiles (exp15)", pad=7)
    ax1.grid(linestyle=":", alpha=0.4)
    ax1.set_ylim(0, 0.56)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)
    panel_label(ax1, "a", x=-0.16, y=1.10)

    # Panel b: Supplementary Cohort Flagging Heatmap (Worn, Deposit, Artifacts, Taper N, Taper F)
    ax2 = fig.add_subplot(gs[0, 1])
    hm_models = [
        ("exp17b_trackG2_multiband_blend", "V2", "4-Zone Multi-Band (V2)"),
        ("exp17b_trackG2_multiband_blend", "V1_p95", "4-Zone Multi-Band (V1)"),
        ("exp00_dsi_baseline_csv_max", "V2", "Classical CSV DSI (V2)"),
        ("exp21a_trackH_attention_mil_dinov2", "V3+DSI", "Hybrid DINOv2 MIL + DSI"),
        ("exp13_trackD_patchcore_convnext", "V3+DSI", "Hybrid ConvNeXt PC + DSI"),
        ("exp21b_trackH_attention_mil_convnext", "V3", "Gated Attn-MIL ConvNeXt (V3)"),
        ("exp13_trackD_patchcore_convnext", "V3", "ConvNeXt-S PatchCore (V3)"),
        ("exp22_trackA_masked_ae512_bnd_z64", "V2", "Masked+Bnd ConvAE 512 (V2)"),
        ("exp15_trackA_masked_ae256_bnd_z64", "V3", "Masked+Bnd ConvAE 256 (V3)"),
        ("exp20_trackB_per_tool_periodic_nf", "V1_p95", "Per-Tool Periodic NF (V1)"),
    ]
    supp_cols = [
        ("worn", "Worn\n(n=5)"),
        ("deposit", "Deposit\n(n=3)"),
        ("excluded_artifacts", "Artifacts\n(n=4)"),
        ("excluded_taper_normal", "Taper N\n(n=6)"),
        ("excluded_taper_fractured", "Taper F\n(n=11)"),
    ]
    mat = np.zeros((len(hm_models), len(supp_cols)))
    for ri, (fn, vk, _) in enumerate(hm_models):
        v = get_variant(load_json(f"results/{fn}.json"), vk)
        sup = v["supplementary"]
        for ci, (sk, _) in enumerate(supp_cols):
            mat[ri, ci] = sup[sk]["mean_flagged_rate"] * 100.0

    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(np.arange(len(supp_cols)))
    ax2.set_xticklabels([c[1] for c in supp_cols], fontsize=7.4)
    ax2.set_yticks(np.arange(len(hm_models)))
    ax2.set_yticklabels([m[2] for m in hm_models], fontsize=7.4)
    ax2.set_title("Supplementary Cohort Flagging Rates (%)", pad=7)
    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            val = mat[ri, ci]
            tc = "white" if val >= 55 else C_DARK
            ax2.text(ci, ri, f"{val:.0f}%", ha="center", va="center", fontsize=7.2,
                     fontweight="bold" if val >= 80 else "normal", color=tc)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)
    cbar.set_label("Flagged Rate (%)", fontsize=7.5)
    panel_label(ax2, "b", x=-0.46, y=1.10)

    # Bottom row (c): 4 compact 2x2 Confusion Matrices side-by-side
    gs_cm = gs[1, :].subgridspec(1, 4, wspace=0.30)
    cm_specs = [
        ("exp17b_trackG2_multiband_blend", "V1_p95", "4-Zone Multi-Band\n(V1_p95 Unsup.)"),
        ("exp17b_trackG2_multiband_blend", "V2", "4-Zone Multi-Band\n(V2 Threshold)"),
        ("exp21b_trackH_attention_mil_convnext", "V3", "Gated Attn-MIL ConvNeXt\n(Best Pure DL, V3)"),
        ("exp21a_trackH_attention_mil_dinov2", "V3+DSI", "Hybrid DINOv2 MIL + DSI\n(Best Hybrid, V3+DSI)"),
    ]
    for ci, (fn, vk, title) in enumerate(cm_specs):
        ax = fig.add_subplot(gs_cm[0, ci])
        m = get_variant(load_json(f"results/{fn}.json"), vk)["all_primary"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred N", "Pred F"], fontsize=7.5)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["True N", "True F"], fontsize=7.5)
        ax.set_title(f"{title}\nBA={m['balanced_accuracy']*100:.1f}%, MF1={m['macro_f1']*100:.1f}%",
                     fontsize=7.6, pad=4)
        for r in range(2):
            for c_i in range(2):
                tc = "white" if cm_pct[r, c_i] > 55 else C_DARK
                ax.text(c_i, r, f"{cm[r, c_i]}\n({cm_pct[r, c_i]:.1f}%)",
                        ha="center", va="center", fontsize=7.5, fontweight="bold", color=tc)
        if ci == 0:
            panel_label(ax, "c", x=-0.28, y=1.18)

    save_fig(fig, "fig5_angular_profiles_and_complementarity")


# =============================================================================
# FIG 6: Cohort Screening Ablation (All-105 vs Clean-84) + Score Distributions
# =============================================================================
def make_fig6():
    pairs = [
        ("exp00_dsi_baseline_csv_max", "V1_p95", "CSV DSI\n(V1_p95)"),
        ("exp00_dsi_baseline_csv_max", "V2", "CSV DSI\n(V2)"),
        ("exp01_dsi_refined_masks_b10", "V1_p95", "Refined DSI\n(V1_p95)"),
        ("exp01_dsi_refined_masks_b10", "V2", "Refined DSI\n(V2)"),
        ("exp06_trackE_2d_self_consistency_metadata_free", "V1_p95", "2D XOR\n(V1_p95)"),
        ("exp06_trackE_2d_self_consistency_metadata_free", "V3", "2D XOR\n(V3)"),
        ("exp04_sino_pca_ae_normal_only", "V3", "Sino PCA\n(V3)"),
    ]

    ba_105, ba_84, auc_105, auc_84, lbls = [], [], [], [], []
    for fn, vk, lbl in pairs:
        d105 = load_json(f"results/archive_all105/{fn}.json")
        d84 = load_json(f"results/{fn}.json")
        v105 = get_variant(d105, vk)
        v84 = get_variant(d84, vk)
        m105 = v105.get("all_primary_105", v105.get("all_primary"))
        m84 = v84["all_primary"]
        ba_105.append(m105["balanced_accuracy"] * 100)
        ba_84.append(m84["balanced_accuracy"] * 100)
        auc_105.append(m105["roc_auc"] * 100)
        auc_84.append(m84["roc_auc"] * 100)
        lbls.append(lbl)

    fig = plt.figure(figsize=(10.6, 4.4))
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    # Panel a: Paired bars All-105 vs Clean-84
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(lbls))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ba_105, width=w, color="#A6CEE3", edgecolor="white", label="All-105 (Includes Tapers + Artifacts)")
    b2 = ax1.bar(x + w / 2, ba_84, width=w, color=C_BLUE, edgecolor="white", label="Clean-84 (Tapers & Artifacts Screened)")
    for i in range(len(lbls)):
        diff = ba_84[i] - ba_105[i]
        ax1.text(x[i] + w / 2, ba_84[i] + 0.8, f"+{diff:.1f}", ha="center", va="bottom",
                 fontsize=6.9, fontweight="bold", color=C_GREEN)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=6.8, rotation=14, ha="right")
    ax1.set_ylabel("Out-of-Fold Balanced Accuracy (%)")
    ax1.set_title("Impact of Taper & Artifact Cohort Screening", pad=8)
    ax1.set_ylim(45, 98)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)
    panel_label(ax1, "a", x=-0.13, y=1.06)

    # Panel b: Per-tool OOF + Supplementary score distribution for exp17b (log scale)
    ax2 = fig.add_subplot(gs[1])
    d17b = load_json("results/exp17b_trackG2_multiband_blend.json")
    oof = d17b["primary_recon_latent"]["oof_predictions"]["V1_p95"]
    sup = d17b["primary_recon_latent"]["summary"]["V1_p95"]["supplementary"]

    groups = [
        ("Normal\n(n=29)", [p["score"] for p in oof if p["y_true"] == 0], C_BLUE),
        ("Fractured\n(n=55)", [p["score"] for p in oof if p["y_true"] == 1], C_ORANGE),
        ("Worn\n(n=5)", [v["mean_score"] for v in sup["worn"]["per_tool"].values()], C_YELLOW),
        ("Deposit\n(n=3)", [v["mean_score"] for v in sup["deposit"]["per_tool"].values()], C_PURPLE),
        ("Artifacts\n(n=4)", [v["mean_score"] for v in sup["excluded_artifacts"]["per_tool"].values()], C_GRAY),
        ("Taper N\n(n=6)", [v["mean_score"] for v in sup["excluded_taper_normal"]["per_tool"].values()], "#8C564B"),
        ("Taper F\n(n=11)", [v["mean_score"] for v in sup["excluded_taper_fractured"]["per_tool"].values()], "#D62728"),
    ]
    rng = np.random.default_rng(42)
    for gi, (glbl, vals, col) in enumerate(groups):
        arr = np.array(vals)
        jitter = rng.uniform(-0.18, 0.18, size=len(arr))
        ax2.scatter(np.full(len(arr), gi) + jitter, arr, color=col, alpha=0.82, s=22, edgecolors="white", lw=0.4)
        ax2.hlines(np.median(arr), gi - 0.28, gi + 0.28, colors=C_DARK, lw=1.8, zorder=5)

    # Mean V1_p95 & V2 thresholds across folds
    t_v1 = np.mean([fd["thresholds"]["V1_p95"] for fd in d17b["primary_recon_latent"]["folds"]])
    t_v2 = np.mean([fd["thresholds"]["V2"] for fd in d17b["primary_recon_latent"]["folds"]])
    ax2.axhline(t_v1, color=C_GREEN, ls="--", lw=1.1, label=f"Mean V1_p95 Thresh. ({t_v1:.2f})")
    ax2.axhline(t_v2, color="#B22222", ls=":", lw=1.1, label=f"Mean V2 Thresh. ({t_v2:.2f})")
    ax2.set_yscale("log")
    ax2.set_xticks(np.arange(len(groups)))
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.2)
    ax2.set_ylabel("4-Zone Multi-Band Anomaly Score (log scale)")
    ax2.set_title("Track G-v2 (exp17b) Scores Across All 115 Tools", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)
    panel_label(ax2, "b", x=-0.16, y=1.06)

    save_fig(fig, "fig6_cohort_screening_ablation")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 manuscript figures generated successfully in", OUT_DIR)
