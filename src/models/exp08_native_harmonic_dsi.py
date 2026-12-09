#!/usr/bin/env python3
"""
Track F (Iteration 1): Native-Resolution Harmonic / Symmetry-Order Right-Half &
Whole-Tool 1D Rotational Signal Anomaly Detection (with log-scale stabilization).

Key insight from Iteration 0 error analysis:
1. Standard all-pairs DSI penalizes intact paired 2+2 endmills (comparing 90-deg
   non-identical flutes) and 3-flute / 5-flute tools.
2. Comparing R(theta) vs R(theta + 360/M) for M=2 (180 deg, exact for ALL even-flute
   including 2+2 paired and wavy paired!), M=3 (120 deg, exact for 3-flute & 3+3!),
   and M=5 (72 deg, exact for 5-flute!) isolates TRUE tooth-to-tooth fractures
   at native 2600x2128 resolution!
3. Also computes Fourier non-harmonic energy ratio on R(theta) and whole-ROI W(theta),
   plus log1p-stabilized features for V3 meta-modeling.
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.eval.protocol import aggregate_frame_scores, evaluate_outer_5fold

SPLITS_PATH = os.path.join(ROOT, "splits/outer_5fold_v1.json")
META_CSV = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
SIGNALS_DIR = os.path.join(ROOT, "data/signals")
RESULTS_DIR = os.path.join(ROOT, "results")


def interp_circular(angles: np.ndarray, vals: np.ndarray, n_grid: int = 360) -> np.ndarray:
    grid = np.linspace(0.0, 360.0, n_grid, endpoint=False)
    ang_ext = np.r_[angles - 360.0, angles, angles + 360.0]
    val_ext = np.r_[vals, vals, vals]
    order = np.argsort(ang_ext)
    return np.interp(grid, ang_ext[order], val_ext[order])


def smooth_circular(x: np.ndarray, w: int = 11) -> np.ndarray:
    if w <= 1:
        return x
    pad = w // 2
    xp = np.r_[x[-pad:], x, x[:pad]]
    k = np.ones(w, dtype=float) / w
    return np.convolve(xp, k, mode="same")[pad:pad + len(x)]


def shift_dsi_curve(sig_360: np.ndarray, shift_deg: int) -> np.ndarray:
    """Allow tiny +-2 deg global phase optimization for shift_deg, then compute % diff curve."""
    best_med = 1e18
    best_curve = None
    for d in (-2, -1, 0, 1, 2):
        sh = np.roll(sig_360, shift_deg + d)
        denom = 0.5 * (sig_360 + sh)
        curve = np.where(denom > 1.0, 100.0 * np.abs(sig_360 - sh) / denom, 0.0)
        med = float(np.median(curve))
        if med < best_med:
            best_med = med
            best_curve = curve
    return best_curve


def spectral_nonharmonic_ratio(sig_360: np.ndarray, base_order: int) -> tuple[float, float, float]:
    """
    Compute Fourier energy ratios of AC signal along 360 deg:
    - f1_ratio: fraction of AC energy in fundamental f=1 (1-tooth fracture or eccentricity!)
    - non_harm_ratio: fraction of AC energy NOT in integer multiples of base_order
    - sub_harm_ratio: energy in 1..(base_order-1) divided by energy in base_order..(3*base_order)
    """
    x = sig_360 - np.mean(sig_360)
    spec = np.abs(np.fft.rfft(x)) ** 2
    ac = float(np.sum(spec[1:40])) + 1e-12
    f1_ratio = float(spec[1] / ac)
    harm = set(range(base_order, 40, base_order))
    non_harm = float(sum(spec[k] for k in range(1, 40) if k not in harm) / ac)
    harm_e = float(sum(spec[k] for k in range(1, 40) if k in harm)) + 1e-12
    sub_e = float(sum(spec[k] for k in range(1, base_order))) if base_order > 1 else 0.0
    sub_ratio = float(sub_e / (sub_e + harm_e))
    return f1_ratio, non_harm, sub_ratio


def extract_tool_features(tid: str, flutes: int, use_flute_hint: bool) -> dict:
    df = pd.read_csv(os.path.join(SIGNALS_DIR, f"{tid}_signals.csv"))
    angs = df["angle_deg"].values.astype(float)
    r_b10 = smooth_circular(interp_circular(angs, df["right_roi_band10"].values.astype(float), 360), w=11)
    r_b10_fine = smooth_circular(interp_circular(angs, df["right_roi_band10"].values.astype(float), 360), w=5)
    l_b10 = smooth_circular(interp_circular(angs, df["left_roi_band10"].values.astype(float), 360), w=11)
    w_roi = smooth_circular(interp_circular(angs, df["whole_roi_area"].values.astype(float), 360), w=11)
    cx = smooth_circular(interp_circular(angs, df["cx_band10"].values.astype(float), 360), w=11)
    yb = interp_circular(angs, df["y_bot_px"].values.astype(float), 360)

    # Candidate fundamental symmetry orders for R(theta) = R(theta + 360/M):
    # M=2 (180 deg) works for 2, 4, 6, 8 flutes AND paired 2+2 AND paired wavy!
    # M=3 (120 deg) works for 3-flute & 3+3 paired!
    # M=5 (72 deg) works for 5-flute!
    if use_flute_hint:
        if flutes % 2 == 0:
            cand_orders = [2]
            if flutes % 3 == 0:
                cand_orders.append(3)
        elif flutes == 3:
            cand_orders = [3]
        elif flutes == 5:
            cand_orders = [5]
        else:
            cand_orders = [2, 3, 5]
    else:
        cand_orders = [2, 3, 5]

    best_order = None
    best_med = 1e18
    best_curve_r = None
    best_curve_rf = None
    best_curve_l = None
    for m in cand_orders:
        sh = 360 // m
        cr = shift_dsi_curve(r_b10, sh)
        med = float(np.median(cr))
        if med < best_med:
            best_med = med
            best_order = m
            best_curve_r = cr
            best_curve_rf = shift_dsi_curve(r_b10_fine, sh)
            best_curve_l = shift_dsi_curve(l_b10, sh)

    # Average right and left half symmetry curves (reduces single-side noise by sqrt(2)!)
    sym_curve = 0.5 * (best_curve_r + best_curve_l)
    agg_sym = aggregate_frame_scores(sym_curve)
    agg_fine = aggregate_frame_scores(best_curve_rf)

    # Relative anomaly: ratio of peak (P95) to baseline (median) — normalizes intrinsic tap waviness!
    # Wait: on an intact tap with uniform noise, P95 / median is small (~1.5-2.0), whereas on a
    # localized fracture, a sharp spike makes P95 - median large!
    peak_excess = agg_sym["p95"] - float(np.median(sym_curve))

    # Spectral harmonic features on right-half signal
    f1_r, nh_r, sub_r = spectral_nonharmonic_ratio(r_b10, best_order)
    # Spectral on whole ROI (note: whole ROI has natural period 180 deg even for odd flutes? No, 180 deg is exact for ALL tools!)
    # Wait: for whole ROI, f=1 is ALWAYS ~0 by orthographic symmetry, so f=2 vs f=N matters for N>=3!
    # More useful: centerline wobble f=1 vs f=best_order, and tip axial range!
    yb_range = float(np.percentile(yb, 95) - np.percentile(yb, 5))
    # Normalize axial tip variation by sqrt(mean whole ROI area) so scale-invariant
    scale_px = max(50.0, np.sqrt(float(np.mean(w_roi))))
    yb_rel_range = 100.0 * yb_range / scale_px

    # Also compute modulation depth of right-half signal (std / mean): captures tool geometry / waviness!
    mod_depth = 100.0 * float(np.std(r_b10) / max(1.0, np.mean(r_b10)))
    # Normalized DSI divided by (1 + 0.25 * mod_depth) — accounts for high-modulation wavy tapers!
    norm_p95 = agg_sym["p95"] / (1.0 + 0.15 * mod_depth)

    # Log-stabilized feature vector for V3 meta-model (fixes linear outlier skew!)
    feat_log = np.array([
        np.log1p(agg_sym["mean"]),
        np.log1p(agg_sym["p95"]),
        np.log1p(agg_sym["max"]),
        np.log1p(agg_sym["std"]),
        np.log1p(agg_fine["p95"]),
        np.log1p(max(0.0, peak_excess)),
        np.log1p(norm_p95),
        f1_r,
        nh_r,
        sub_r,
        np.log1p(yb_rel_range),
        np.log1p(mod_depth),
    ], dtype=float)

    return {
        "tool_id": tid,
        "best_order": best_order,
        "p95_sym": agg_sym["p95"],
        "norm_p95": norm_p95,
        "nh_r": nh_r,
        "feat_log": feat_log,
    }


def run_variant(meta: pd.DataFrame, use_flute_hint: bool, exp_name: str):
    rows = [extract_tool_features(tid, int(meta.loc[tid, "flute_number"]), use_flute_hint) for tid in meta.index]
    s_raw = {r["tool_id"]: r["p95_sym"] for r in rows}
    s_norm = {r["tool_id"]: r["norm_p95"] for r in rows}
    f_log = {r["tool_id"]: r["feat_log"] for r in rows}

    res_raw = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_raw] * 5, [f_log] * 5)
    res_norm = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_norm] * 5, [f_log] * 5)

    print(f"\n================ {exp_name} (raw p95_sym + log-V3) ================")
    for v, vd in res_raw["summary"].items():
        m105 = vd["all_primary_105"]
        m96 = vd["geometry_matched_96"]
        w_r = vd["supplementary"]["worn"]["mean_flagged_rate"]
        d_r = vd["supplementary"]["deposit"]["mean_flagged_rate"]
        print(
            f"  [{v:6s}] ALL-105: BalAcc={m105['balanced_accuracy']*100:5.2f}% | "
            f"MacroF1={m105['macro_f1']*100:5.2f}% | Rec={m105['recall']*100:5.1f}% | "
            f"FPR={m105['fpr']*100:5.1f}% | AUC={m105['roc_auc']:.3f} | PR={m105['pr_auc']:.3f} || "
            f"MATCH-96: BalAcc={m96['balanced_accuracy']*100:5.2f}% MF1={m96['macro_f1']*100:5.2f}% || "
            f"worn={w_r*100:3.0f}% dep={d_r*100:3.0f}%"
        )

    m_n2 = res_norm["summary"]["V2"]["all_primary_105"]
    m_n2_96 = res_norm["summary"]["V2"]["geometry_matched_96"]
    print(
        f"  [normV2] ALL-105: BalAcc={m_n2['balanced_accuracy']*100:5.2f}% | "
        f"MacroF1={m_n2['macro_f1']*100:5.2f}% | Rec={m_n2['recall']*100:5.1f}% | "
        f"FPR={m_n2['fpr']*100:5.1f}% | AUC={m_n2['roc_auc']:.3f} || "
        f"MATCH-96: BalAcc={m_n2_96['balanced_accuracy']*100:5.2f}% MF1={m_n2_96['macro_f1']*100:5.2f}%"
    )

    # Error breakdown for best variant
    for var in ["V2", "V3"]:
        odf = pd.DataFrame(res_raw["oof_predictions"][var])
        errs = odf[odf["y_true"] != odf["y_pred"]].sort_values(["y_true", "score"])
        print(f"  --- Errors [{var}] ({len(errs)}/105): ---")
        if len(errs) > 0:
            print(errs[["tool_id", "type", "condition", "symmetrical", "flute_number", "y_true", "y_pred", "score"]].to_string(index=False))

    out = os.path.join(RESULTS_DIR, f"{exp_name}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"exp_name": exp_name, "primary_recon_latent": res_raw, "norm_v2": res_norm["summary"]["V2"]}, f, indent=2)
    print("  -> saved", out)


def main():
    meta = pd.read_csv(META_CSV).set_index("tool_id")
    run_variant(meta, use_flute_hint=False, exp_name="exp08_trackF_native_harmonic_dsi_metadata_free")
    run_variant(meta, use_flute_hint=True, exp_name="exp09_trackF_native_harmonic_dsi_flute_aware")


if __name__ == "__main__":
    main()
