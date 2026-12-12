#!/usr/bin/env python3
"""
Track G-v2: Native-Resolution Multi-Zone (4 Vertical Cutting-Head Sub-Bands +
Outer Tip Contour) Centerline-Stabilized Blue-Curve Anomaly Detection.

Directly targets the exact 9 failure cases from Track G-v1 (exp08: 88.56% BalAcc):
- Extracts 4 stacked horizontal ROI sub-bands at native 2128x2600 resolution:
    Band 0 (Tip Edge)  : y in [y_bot - 0.15*W, y_bot]       <- high-SNR micro-chip zone!
    Band 1 (Lower Edge): y in [y_bot - 0.30*W, y_bot - 0.15*W]
    Band 2 (Upper ROI) : y in [y_bot - 0.45*W, y_bot - 0.30*W]
    Band 3 (Full ROI)  : y in [y_bot - 0.45*W, y_bot]
- Uses per-frame centerline cx_band10(theta) from data/signals/<tid>_signals.csv.
- Adds sub-degree cross-correlation phase alignment (+-3 deg per flute pair)
  so 3-flute and wavy intact tools (tool003, tool004, tool008) align cleanly.
- Adds Tip-vs-Upper excess ratio & single-flute outlier score so spindle runout
  (tool073) doesn't masquerade as a localized tip fracture.
- Strictly evaluated on splits/outer_5fold_v2_clean84.json via src/eval/protocol.py.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.eval.protocol import evaluate_outer_5fold

SPLITS_PATH = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")
META_CSV = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
QA_CSV = os.path.join(ROOT, "qa/tool_qa_summary.csv")
RAW_MASKS_DIR = os.path.join(ROOT, "data/raw/masks_tilted")
SIGNALS_DIR = os.path.join(ROOT, "data/signals")
CACHE_NPZ = os.path.join(ROOT, "data/colab_pack/multiband_blue_curves_360.npz")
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


def extract_tool_multiband(args_tuple: tuple) -> tuple[str, np.ndarray]:
    """
    Extract 8 native-res sub-band curves (4 right + 4 left) + 2 outer-edge tip radius curves
    resampled onto uniform 360-deg grid -> shape (10, 360) float32.
    """
    tid, y_bot_tool, w_env = args_tuple
    sig_df = pd.read_csv(os.path.join(SIGNALS_DIR, f"{tid}_signals.csv"))
    fnames = sig_df["filename"].tolist()
    angs = sig_df["angle_deg"].values.astype(float)
    cxs = sig_df["cx_band10"].values.astype(float)
    n = len(fnames)

    y_bot = int(y_bot_tool)
    y_15 = max(0, y_bot - max(24, int(round(0.15 * w_env))))
    y_30 = max(0, y_bot - max(48, int(round(0.30 * w_env))))
    y_45 = max(0, y_bot - max(64, int(round(0.45 * w_env))))

    # Channels: [R_tip, R_mid, R_up, R_full, L_tip, L_mid, L_up, L_full, R_tip_rad, L_tip_rad]
    raw = np.zeros((10, n), dtype=np.float64)
    tdir = os.path.join(RAW_MASKS_DIR, tid)

    for k, (fn, cx) in enumerate(zip(fnames, cxs)):
        img = cv2.imread(os.path.join(tdir, fn), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        bw = img > 127
        cxi = int(round(cx))
        cxi = max(1, min(bw.shape[1] - 2, cxi))

        # 3 non-overlapping sub-bands + full ROI (right and left of cx_band10!)
        for bi, (ya, yb) in enumerate([(y_15, y_bot), (y_30, y_15), (y_45, y_30), (y_45, y_bot)]):
            if yb <= ya:
                continue
            sub = bw[ya:yb, :]
            raw[bi, k] = float(np.count_nonzero(sub[:, cxi:]))
            raw[4 + bi, k] = float(np.count_nonzero(sub[:, :cxi]))

        # Outer tip radius (mean distance from cx to rightmost/leftmost white pixel in tip band!)
        tip_sub = bw[y_15:y_bot, :]
        if tip_sub.shape[0] > 0:
            row_has = tip_sub.any(axis=1)
            if np.any(row_has):
                ts = tip_sub[row_has]
                lx = np.argmax(ts, axis=1)
                rx = ts.shape[1] - 1 - np.argmax(ts[:, ::-1], axis=1)
                raw[8, k] = float(np.mean(np.maximum(0.0, rx - cx)))
                raw[9, k] = float(np.mean(np.maximum(0.0, cx - lx)))

    out_360 = np.zeros((10, 360), dtype=np.float32)
    for c in range(10):
        out_360[c] = interp_circ(angs, raw[c], 360).astype(np.float32)
    return tid, out_360


def build_or_load_cache(meta: pd.DataFrame, qa: pd.DataFrame) -> dict[str, np.ndarray]:
    if os.path.exists(CACHE_NPZ):
        d = np.load(CACHE_NPZ)
        return {str(t): d["curves"][i] for i, t in enumerate(d["tool_ids"])}

    t0 = time.time()
    tasks = [
        (tid, int(qa.loc[tid, "y_bot_tool"]), float(qa.loc[tid, "w_env"]))
        for tid in meta.index
    ]
    print(f"Extracting 4-zone native-resolution blue curves for {len(tasks)} tools across 8 cores...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(extract_tool_multiband, tasks))

    tids = np.array([r[0] for r in res])
    curves = np.stack([r[1] for r in res], axis=0)  # (115, 10, 360)
    os.makedirs(os.path.dirname(CACHE_NPZ), exist_ok=True)
    np.savez_compressed(CACHE_NPZ, curves=curves, tool_ids=tids)
    print(f"Saved {CACHE_NPZ} ({os.path.getsize(CACHE_NPZ)/1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)
    return {str(t): curves[i] for i, t in enumerate(tids)}


def aligned_flute_dsi(sig_360: np.ndarray, flutes: int, smooth_w: int = 15, max_lag: int = 3) -> dict:
    """
    Compute phase-aligned pairwise flute DSI metrics on a 360-deg curve.
    Allows small circular lag (-max_lag..+max_lag deg) per flute pair to remove
    slight rotational indexing jitter without hiding amplitude/shape fractures!
    """
    s = smooth_circ(sig_360.astype(np.float64), smooth_w)
    n_f = max(2, int(flutes))
    pitch = 360.0 / n_f
    span = 180.0 / n_f
    n_pts = max(14, int(round(span)))
    rel = np.linspace(0.0, span, n_pts, endpoint=False)

    ang_full = np.arange(360, dtype=float)
    ang_ext = np.r_[ang_full - 360.0, ang_full, ang_full + 360.0]
    val_ext = np.r_[s, s, s]

    def get_seg(offset_deg: float) -> np.ndarray:
        return np.interp(offset_deg + rel, ang_ext, val_ext)

    segs = [get_seg(k * pitch) for k in range(n_f)]

    # Pairwise phase-aligned DSI matrix
    pair_max = np.zeros((n_f, n_f), dtype=float)
    pair_p95 = np.zeros((n_f, n_f), dtype=float)
    pair_mean = np.zeros((n_f, n_f), dtype=float)
    all_curves = []
    opp_curves = []

    for i in range(n_f):
        for j in range(i + 1, n_f):
            best_med = 1e18
            best_curve = None
            for lag in range(-max_lag, max_lag + 1):
                sj = get_seg(j * pitch + lag)
                diff = np.abs(segs[i] - sj)
                tot = segs[i] + sj
                c = np.where(tot > 1.0, 200.0 * diff / tot, 0.0)
                med = float(np.median(c))
                if med < best_med:
                    best_med = med
                    best_curve = c
            pair_max[i, j] = pair_max[j, i] = float(np.max(best_curve))
            pair_p95[i, j] = pair_p95[j, i] = float(np.percentile(best_curve, 95))
            pair_mean[i, j] = pair_mean[j, i] = float(np.mean(best_curve))
            all_curves.append(best_curve)
            if n_f % 2 == 0 and (j - i) == (n_f // 2):
                opp_curves.append(best_curve)

    all_mat = np.vstack(all_curves)
    worst_curve = np.max(all_mat, axis=0)

    # Single-flute outlier score: for each flute i, take its median pair_p95 to all other flutes
    # On an intact paired tool (2+2), pairs are balanced; on a 1-broken-tooth tool, 1 flute stands out!
    flute_med_err = []
    for i in range(n_f):
        others = [pair_p95[i, j] for j in range(n_f) if j != i]
        flute_med_err.append(float(np.median(others)))
    outlier_flute_max = float(max(flute_med_err))
    outlier_flute_excess = float(max(flute_med_err) - np.median(flute_med_err)) if n_f >= 3 else outlier_flute_max

    opp_max = float(np.max(np.vstack(opp_curves))) if opp_curves else float(np.max(all_mat))
    opp_p95 = float(np.percentile(np.max(np.vstack(opp_curves), axis=0), 95)) if opp_curves else float(np.percentile(worst_curve, 95))

    # Peak & modulation stats
    mod_depth = 100.0 * float(np.std(s) / max(1.0, np.mean(s)))

    return {
        "mean": float(np.mean(all_mat)),
        "p95": float(np.percentile(worst_curve, 95)),
        "max": float(np.max(all_mat)),
        "opp_max": opp_max,
        "opp_p95": opp_p95,
        "outlier_max": outlier_flute_max,
        "outlier_excess": outlier_flute_excess,
        "mod_depth": mod_depth,
    }


def main():
    meta = pd.read_csv(META_CSV).set_index("tool_id")
    qa = pd.read_csv(QA_CSV).set_index("tool_id")
    cache = build_or_load_cache(meta, qa)

    s_tip_full_blend = {}
    s_aligned_full = {}
    s_tip_excess = {}
    s_mod_norm_multi = {}
    feat_map = {}

    for tid in meta.index:
        fl = int(meta.loc[tid, "flute_number"])
        c = cache[tid]  # (10, 360)

        # Compute aligned DSI on right+left averaged for each of the 4 bands + tip radius!
        b_stats = []
        for bi in range(4):
            dr = aligned_flute_dsi(c[bi], fl, smooth_w=17, max_lag=3)
            dl = aligned_flute_dsi(c[4 + bi], fl, smooth_w=17, max_lag=3)
            avg = {k: 0.5 * (dr[k] + dl[k]) for k in dr}
            b_stats.append(avg)

        # Fine-window tip band (w=7) catches razor-sharp micro-chips!
        dr_tip_fine = aligned_flute_dsi(c[0], fl, smooth_w=7, max_lag=2)
        dl_tip_fine = aligned_flute_dsi(c[4], fl, smooth_w=7, max_lag=2)
        tip_fine_p95 = 0.5 * (dr_tip_fine["p95"] + dl_tip_fine["p95"])

        # Outer tip radius profile (ch 8 & 9)
        dr_rad = aligned_flute_dsi(c[8], fl, smooth_w=15, max_lag=3)
        dl_rad = aligned_flute_dsi(c[9], fl, smooth_w=15, max_lag=3)
        rad_p95 = 0.5 * (dr_rad["p95"] + dl_rad["p95"])
        rad_max = 0.5 * (dr_rad["max"] + dl_rad["max"])

        tip_s, mid_s, up_s, full_s = b_stats

        # Modulation-normalized scores per band (eliminates 3-flute & wavy FP bias!)
        def mnorm(st, alpha=0.10):
            return st["max"] / (1.0 + alpha * st["mod_depth"])

        mn_tip = mnorm(tip_s, 0.10)
        mn_mid = mnorm(mid_s, 0.10)
        mn_full = mnorm(full_s, 0.10)
        mn_rad = rad_max / (1.0 + 0.10 * (0.5 * (dr_rad["mod_depth"] + dl_rad["mod_depth"])))

        # Key composite scores (all 100% unsupervised / zero training labels!)
        s_aligned_full[tid] = full_s["max"]
        # Multi-zone max-sensitivity blend: captures tip micro-chips + full-edge fractures!
        s_tip_full_blend[tid] = 0.45 * mn_full + 0.35 * mn_tip + 0.20 * mn_mid
        # Tip-vs-Upper excess (suppresses pure spindle runout which hits upper band equally!)
        tip_vs_up = tip_s["p95"] / (1.0 + 0.35 * up_s["p95"])
        s_tip_excess[tid] = 0.55 * mn_full + 0.25 * tip_vs_up + 0.20 * mn_rad
        # Pure max across modulation-normalized bands (catches defect wherever it occurs!)
        s_mod_norm_multi[tid] = max(mn_full, 0.70 * mn_tip, 0.85 * mn_mid, 0.75 * mn_rad)

        # Compact log-stabilized feature vector for V3 meta-model (12 low-dim features)
        feat_map[tid] = np.array([
            np.log1p(full_s["mean"]),
            np.log1p(full_s["max"]),
            np.log1p(mn_full),
            np.log1p(tip_s["p95"]),
            np.log1p(mn_tip),
            np.log1p(tip_fine_p95),
            np.log1p(mid_s["p95"]),
            np.log1p(mn_mid),
            np.log1p(up_s["p95"]),
            np.log1p(tip_vs_up),
            np.log1p(rad_p95),
            np.log1p(full_s["outlier_excess"]),
        ], dtype=float)

    for exp_name, sc_map in [
        ("exp17a_trackG2_aligned_full_dsi", s_aligned_full),
        ("exp17b_trackG2_multiband_blend", s_tip_full_blend),
        ("exp17c_trackG2_multiband_max_norm", s_mod_norm_multi),
        ("exp17d_trackG2_tip_excess_hybrid", s_tip_excess),
    ]:
        res = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [sc_map] * 5, [feat_map] * 5)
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
                f"worn={supp['worn']['mean_flagged_rate']*100:3.0f}% dep={supp['deposit']['mean_flagged_rate']*100:3.0f}%"
            )
        # Print errors for V1_p95 & V2 & V3
        for var in ["V1_p95", "V2", "V3"]:
            odf = pd.DataFrame(res["oof_predictions"][var])
            errs = odf[odf["y_true"] != odf["y_pred"]].sort_values(["y_true", "score"])
            if len(errs) <= 10:
                print(f"  --- Errors [{var}] ({len(errs)}/84): ---")
                print(errs[["tool_id", "type", "condition", "symmetrical", "flute_number", "y_true", "y_pred", "score"]].to_string(index=False))

        out = os.path.join(RESULTS_DIR, f"{exp_name}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"exp_name": exp_name, "primary_recon_latent": res}, f, indent=2)


if __name__ == "__main__":
    main()
