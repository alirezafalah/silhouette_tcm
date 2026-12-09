#!/usr/bin/env python3
"""
Track G: Centerline-Stabilized 1D Blue-Curve (Right/Left Half ROI) Multi-Scale
Rotational Symmetry & Spectral Anomaly Detection on the Clean 84-Tool Cohort.

Combines rich physics features extracted directly from the native-resolution
(2128x2600) centerline-stabilized blue curves (right_roi_band10 & left_roi_band10):
1. Multi-window all-pairs flute DSI (W=20 standard + W=7 micro-chip sensitive).
2. Adjacent-flute (360/N) vs Opposite-flute (180 deg) DSI (captures both 1-tooth
   and symmetric 2-tooth fractures while separating paired 2+2 intact tools!).
3. Flute-to-flute peak height CV, trough depth CV, and area integral CV across N flutes.
4. Fourier non-harmonic energy ratio (energy outside harmonics of N & N/2).
5. Centerline-stabilized paired left+right redundancy (reduces noise by sqrt(2)).
6. Strictly evaluated via V1, V2, and log1p-stabilized V3 on splits/outer_5fold_v2_clean84.json.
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

SPLITS_PATH = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")
META_CSV = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
SIGNALS_DIR = os.path.join(ROOT, "data/signals")
RESULTS_DIR = os.path.join(ROOT, "results")


def interp_circ(angles: np.ndarray, vals: np.ndarray, n_grid: int = 360) -> np.ndarray:
    grid = np.linspace(0.0, 360.0, n_grid, endpoint=False)
    ang_ext = np.r_[angles - 360.0, angles, angles + 360.0]
    val_ext = np.r_[vals, vals, vals]
    order = np.argsort(ang_ext)
    return np.interp(grid, ang_ext[order], val_ext[order])


def smooth_circ(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    pad = w // 2
    xp = np.r_[x[-pad:], x, x[:pad]]
    k = np.ones(w, dtype=float) / w
    return np.convolve(xp, k, mode="same")[pad:pad + len(x)]


def all_pairs_flute_dsi(sig_360: np.ndarray, flutes: int) -> dict:
    """Compute all (N choose 2) pairwise flute DSI curves (matching dataset paper)."""
    n_f = max(2, int(flutes))
    pitch = 360.0 / n_f
    span = 180.0 / n_f
    n_pts = max(12, int(round(span)))
    rel = np.linspace(0.0, span, n_pts, endpoint=False)
    ang_full = np.arange(360, dtype=float)
    ang_ext = np.r_[ang_full - 360.0, ang_full, ang_full + 360.0]
    val_ext = np.r_[sig_360, sig_360, sig_360]

    segs = [np.interp(k * pitch + rel, ang_ext, val_ext) for k in range(n_f)]
    all_curves = []
    opp_curves = []
    for i in range(n_f):
        for j in range(i + 1, n_f):
            diff = np.abs(segs[i] - segs[j])
            tot = segs[i] + segs[j]
            dsi = np.where(tot > 1.0, 200.0 * diff / tot, 0.0)
            all_curves.append(dsi)
            if n_f % 2 == 0 and (j - i) == (n_f // 2):
                opp_curves.append(dsi)

    all_mat = np.vstack(all_curves)
    # Per-phase max across pairs (captures worst broken flute at each relative angle!)
    worst_pair_curve = np.max(all_mat, axis=0)
    mean_pair_curve = np.mean(all_mat, axis=0)

    # Flute-level summary statistics across the N flute segments (peak, trough, area CV!)
    peaks = np.array([np.max(s) for s in segs])
    troughs = np.array([np.min(s) for s in segs])
    areas = np.array([np.mean(s) for s in segs])
    peak_cv = 100.0 * float(np.std(peaks) / max(1.0, np.mean(peaks)))
    trough_cv = 100.0 * float(np.std(troughs) / max(1.0, np.mean(troughs)))
    area_cv = 100.0 * float(np.std(areas) / max(1.0, np.mean(areas)))
    peak_range_pct = 100.0 * float((np.max(peaks) - np.min(peaks)) / max(1.0, np.mean(peaks)))

    opp_max = float(np.max(np.vstack(opp_curves))) if opp_curves else float(np.max(all_mat))
    opp_mean = float(np.mean(np.vstack(opp_curves))) if opp_curves else float(np.mean(all_mat))

    # Pairwise Pearson correlation between flutes (1 - min_corr detects shape distortion!)
    corrs = []
    for i in range(n_f):
        for j in range(i + 1, n_f):
            si = segs[i] - np.mean(segs[i])
            sj = segs[j] - np.mean(segs[j])
            denom = np.linalg.norm(si) * np.linalg.norm(sj)
            c = float(np.dot(si, sj) / denom) if denom > 1e-8 else 1.0
            corrs.append(1.0 - c)
    max_shape_dissim = float(max(corrs)) if corrs else 0.0

    return {
        "mean_dsi": float(np.mean(all_mat)),
        "p95_dsi": float(np.percentile(worst_pair_curve, 95)),
        "max_dsi": float(np.max(all_mat)),
        "std_dsi": float(np.std(worst_pair_curve)),
        "opp_mean_dsi": opp_mean,
        "opp_max_dsi": opp_max,
        "peak_cv": peak_cv,
        "trough_cv": trough_cv,
        "area_cv": area_cv,
        "peak_range_pct": peak_range_pct,
        "max_shape_dissim": max_shape_dissim,
    }


def spectral_features(sig_360: np.ndarray, flutes: int) -> tuple[float, float, float]:
    x = sig_360 - np.mean(sig_360)
    spec = np.abs(np.fft.rfft(x)) ** 2
    ac = float(np.sum(spec[1:40])) + 1e-12
    f1 = float(spec[1] / ac)
    # Harmonics of N AND N/2 (for paired 2+2 / 3+3 tools!)
    harm_n = set(range(flutes, 40, flutes))
    base_half = flutes // 2 if (flutes >= 4 and flutes % 2 == 0) else flutes
    harm_pair = set(range(base_half, 40, base_half))
    nh_strict = float(sum(spec[k] for k in range(1, 40) if k not in harm_n) / ac)
    nh_paired = float(sum(spec[k] for k in range(1, 40) if k not in harm_pair) / ac)
    return f1, nh_strict, nh_paired


def extract_tool_blue_curve(tid: str, flutes: int) -> dict:
    df = pd.read_csv(os.path.join(SIGNALS_DIR, f"{tid}_signals.csv"))
    angs = df["angle_deg"].values.astype(float)

    r_raw = interp_circ(angs, df["right_roi_band10"].values.astype(float), 360)
    l_raw = interp_circ(angs, df["left_roi_band10"].values.astype(float), 360)
    w_raw = interp_circ(angs, df["whole_roi_area"].values.astype(float), 360)
    yb = interp_circ(angs, df["y_bot_px"].values.astype(float), 360)

    r_w20 = smooth_circ(r_raw, 20)
    r_w7 = smooth_circ(r_raw, 7)
    l_w20 = smooth_circ(l_raw, 20)

    d_r20 = all_pairs_flute_dsi(r_w20, flutes)
    d_r7 = all_pairs_flute_dsi(r_w7, flutes)
    d_l20 = all_pairs_flute_dsi(l_w20, flutes)

    # Combined right+left smoothed score (averages out slight calibration-band noise!)
    rl_max_dsi = 0.5 * (d_r20["max_dsi"] + d_l20["max_dsi"])
    rl_p95_dsi = 0.5 * (d_r20["p95_dsi"] + d_l20["p95_dsi"])
    rl_mean_dsi = 0.5 * (d_r20["mean_dsi"] + d_l20["mean_dsi"])

    f1, nh_strict, nh_paired = spectral_features(r_w20, flutes)

    # Modulation depth of right-half curve (distinguishes smooth 2/4/6-flute from deep 3-flute / wavy!)
    mod_depth = 100.0 * float(np.std(r_w20) / max(1.0, np.mean(r_w20)))
    # Normalized DSI (accounts for intrinsic flute depth on 3-flute & wavy tools!)
    norm_dsi = rl_max_dsi / (1.0 + 0.08 * mod_depth)

    # Axial tip height variation (scale-normalized)
    scale_px = max(50.0, np.sqrt(float(np.mean(w_raw))))
    yb_rel = 100.0 * float(np.percentile(yb, 95) - np.percentile(yb, 5)) / scale_px

    feat = np.array([
        np.log1p(rl_mean_dsi),
        np.log1p(rl_p95_dsi),
        np.log1p(rl_max_dsi),
        np.log1p(d_r7["max_dsi"]),
        np.log1p(d_r20["opp_max_dsi"]),
        np.log1p(d_r20["peak_cv"]),
        np.log1p(d_r20["trough_cv"]),
        np.log1p(d_r20["area_cv"]),
        np.log1p(d_r20["peak_range_pct"]),
        np.log1p(100.0 * d_r20["max_shape_dissim"]),
        f1,
        nh_strict,
        nh_paired,
        np.log1p(mod_depth),
        np.log1p(norm_dsi),
        np.log1p(yb_rel),
    ], dtype=float)

    return {
        "tool_id": tid,
        "rl_max_dsi": rl_max_dsi,
        "norm_dsi": norm_dsi,
        "feat": feat,
    }


def main():
    meta = pd.read_csv(META_CSV).set_index("tool_id")
    rows = [extract_tool_blue_curve(tid, int(meta.loc[tid, "flute_number"])) for tid in meta.index]

    s_rl = {r["tool_id"]: r["rl_max_dsi"] for r in rows}
    s_norm = {r["tool_id"]: r["norm_dsi"] for r in rows}
    f_all = {r["tool_id"]: r["feat"] for r in rows}

    for exp_name, sc in [
        ("exp08_trackG_blue_curve_multiscale_dsi", s_rl),
        ("exp09_trackG_blue_curve_mod_normalized", s_norm),
    ]:
        res = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [sc] * 5, [f_all] * 5)
        print(f"\n================ {exp_name} ================")
        for v, vd in res["summary"].items():
            m = vd["all_primary"]
            m75 = vd["geometry_matched"]
            ci_b = m["bootstrap_95ci"]["balanced_accuracy"]
            ci_f = m["bootstrap_95ci"]["macro_f1"]
            supp = vd["supplementary"]
            print(
                f"  [{v:6s}] CLEAN-84: BalAcc={m['balanced_accuracy']*100:5.2f}% [{ci_b[0]*100:4.1f}-{ci_b[1]*100:4.1f}] | "
                f"MacroF1={m['macro_f1']*100:5.2f}% [{ci_f[0]*100:4.1f}-{ci_f[1]*100:4.1f}] | "
                f"Rec={m['recall']*100:5.1f}% | FPR={m['fpr']*100:5.1f}% | AUC={m['roc_auc']:.3f} | PR={m['pr_auc']:.3f} || "
                f"MATCH-75: BalAcc={m75['balanced_accuracy']*100:5.2f}% MF1={m75['macro_f1']*100:5.2f}% || "
                f"worn={supp['worn']['mean_flagged_rate']*100:3.0f}% dep={supp['deposit']['mean_flagged_rate']*100:3.0f}% "
                f"art={supp['excluded_artifacts']['mean_flagged_rate']*100:3.0f}%"
            )
        for var in ["V2", "V3"]:
            odf = pd.DataFrame(res["oof_predictions"][var])
            errs = odf[odf["y_true"] != odf["y_pred"]].sort_values(["y_true", "score"])
            print(f"  --- Errors [{var}] ({len(errs)}/84): ---")
            if len(errs) > 0:
                print(errs[["tool_id", "type", "condition", "symmetrical", "flute_number", "y_true", "y_pred", "score"]].to_string(index=False))

        out = os.path.join(RESULTS_DIR, f"{exp_name}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"exp_name": exp_name, "primary_recon_latent": res}, f, indent=2)
        print("  -> saved", out)


if __name__ == "__main__":
    main()
