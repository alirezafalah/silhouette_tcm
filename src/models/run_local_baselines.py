#!/usr/bin/env python3
"""
Local CPU Baselines & Track C (2D Rotational Sinogram + Rotational Periodicity)
evaluated strictly on splits/outer_5fold_v1.json using src/eval/protocol.py.

Experiments run:
1. exp00_dsi_csv_max       : Baseline from dataset CSV max_dsi_pct (Sec 5 baseline)
2. exp01_dsi_refined_b10   : Recomputed max & mean DSI on Nov-5 refined masks (band10)
3. exp02_sino_periodicity  : Metadata-free 2D Rotational Sinogram Cross-Angle Periodicity
                             (min over M in {2,3,4,5,6} of |S(theta) - S(theta + 360/M)|)
4. exp03_sino_periodicity_flute : Same 2D Sinogram Periodicity using known flute symmetry
5. exp04_sino_pca_ae       : Normal-only frame-level Sinogram PCA Autoencoder (V1, V2, V3)
6. exp05_sino_hybrid_v3    : Normal-only Sinogram PCA-AE + Cross-Angle Periodicity V3 Meta-Model
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np
import pandas as pd

ROOT = "/home/alifalah/Projects/silhouette_tcm"
sys.path.insert(0, ROOT)

from src.eval.protocol import aggregate_frame_scores, evaluate_outer_5fold

SPLITS_PATH = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")
META_CSV = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
QA_CSV = os.path.join(ROOT, "qa/tool_qa_summary.csv")
SINO_DIR = os.path.join(ROOT, "data/processed/sinograms")
RESULTS_DIR = os.path.join(ROOT, "results")


def load_sinogram_channels(tid: str) -> dict:
    d = np.load(os.path.join(SINO_DIR, f"{tid}.npz"))
    # All arrays are (180, 128): angles 0, 2, 4, ..., 358 deg
    return {k: d[k].astype(np.float64) for k in d.files}


def remove_first_harmonic(mat: np.ndarray) -> np.ndarray:
    """
    Remove f=1 (360-deg spindle wobble / runout) from a (180, D) periodic signal
    ONLY for center/left/right lateral shift, while keeping f=0 and f>=2 intact!
    Wait: a 1-tooth fracture ALSO has an f=1 component, so we compute BOTH raw
    and runout-centered versions!
    """
    n = mat.shape[0]
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c1 = np.cos(theta)[:, None]
    s1 = np.sin(theta)[:, None]
    a1 = (2.0 / n) * np.sum(mat * c1, axis=0, keepdims=True)
    b1 = (2.0 / n) * np.sum(mat * s1, axis=0, keepdims=True)
    return mat - (a1 * c1 + b1 * s1)


def compute_sinogram_periodicity_features(sino: dict, flutes: int | None = None) -> dict:
    """
    Compute 2D cross-angle self-consistency residuals across rotational periods.
    For an intact tool of rotational symmetry order M:
      S(theta, y) == S(theta + 360/M, y)
    We focus on the active cutting head (bottom ~65% of crop: rows 44..127)
    and bottom tip profile (tip_y: cols 12..116).
    """
    left = sino["left"][:, 44:]     # (180, 84)
    right = sino["right"][:, 44:]   # (180, 84)
    width = sino["width"][:, 44:]   # (180, 84)
    tip = sino["tip_y"][:, 12:116]  # (180, 104)

    # Smooth slightly along theta (3-bin = 6 deg circular kernel) to suppress 1-px quantization jitter
    def smooth_circ(x, k=3):
        if k <= 1:
            return x
        pad = k // 2
        xp = np.vstack([x[-pad:], x, x[:pad]])
        out = np.zeros_like(x)
        for i in range(k):
            out += xp[i:i + len(x)]
        return out / k

    left_s = smooth_circ(left, 3)
    right_s = smooth_circ(right, 3)
    width_s = smooth_circ(width, 3)
    tip_s = smooth_circ(tip, 3)

    # Also compute center-invariant edge profiles (subtract per-frame upper-body center shift)
    # Using upper rows 20..44 as runout reference!
    ref_center = np.mean(sino["center"][:, 20:44], axis=1, keepdims=True)  # (180, 1)
    left_rc = smooth_circ(sino["left"][:, 44:] + ref_center, 3)
    right_rc = smooth_circ(sino["right"][:, 44:] - ref_center, 3)

    # Candidate symmetry orders M: shift in 180-grid = 180 / M
    # 180 is cleanly divisible by 2 (90), 3 (60), 4 (45), 5 (36), 6 (30)!
    cand_M = [2, 3, 4, 5, 6]
    if flutes is not None and flutes in (2, 3, 4, 5, 6, 8):
        # For paired flutes (4->2, 6->2 or 3, 8->2 or 4), allow divisors of flutes >= 2
        divisors = [m for m in cand_M if flutes % m == 0]
        if not divisors:
            divisors = cand_M
    else:
        divisors = cand_M

    # Normalize by mean cutting-head width so micro (2mm) and large (20mm) tools are scale-invariant
    scale = max(0.05, float(np.mean(width_s)))

    def eval_order(M: int):
        shift = 180 // M
        # Compare frame theta with theta + 360/M (and average with theta - 360/M)
        d_l = np.abs(left_rc - np.roll(left_rc, shift, axis=0)) / scale
        d_r = np.abs(right_rc - np.roll(right_rc, shift, axis=0)) / scale
        d_w = np.abs(width_s - np.roll(width_s, shift, axis=0)) / scale
        d_t = np.abs(tip_s - np.roll(tip_s, shift, axis=0)) / scale

        # Frame-level score: combine mean abs diff + top-10% localized diff (catches tiny corner chips!)
        def frame_err(dmat):
            mean_e = np.mean(dmat, axis=1)
            p95_e = np.percentile(dmat, 95, axis=1)
            return 0.5 * mean_e + 0.5 * p95_e

        e_lr = 0.5 * (frame_err(d_l) + frame_err(d_r))
        e_w = frame_err(d_w)
        e_t = frame_err(d_t)
        e_comb = 0.45 * e_lr + 0.35 * e_w + 0.20 * e_t
        # Also localized max-patch error (top 5% of rows in worst angle)
        e_peak = np.percentile(np.maximum(d_l, d_r), 97, axis=1)
        return {
            "M": M,
            "med_err": float(np.median(e_comb)),
            "e_comb": e_comb,
            "e_lr": e_lr,
            "e_w": e_w,
            "e_t": e_t,
            "e_peak": e_peak,
        }

    evals = [eval_order(m) for m in divisors]
    # Pick the period M that gives the smallest median error across the rotation (true periodicity)
    best = min(evals, key=lambda x: x["med_err"])

    # Also compute non-harmonic Fourier residual along theta for best M
    M_best = best["M"]
    spec = np.abs(np.fft.rfft(width_s, axis=0)) ** 2  # (91, 84)
    # Ignore DC (0); harmonic bins = k * M_best (k >= 1)
    harm_bins = set(range(M_best, spec.shape[0], M_best))
    ac_energy = float(np.sum(spec[1:])) + 1e-12
    non_harm_energy = float(sum(np.sum(spec[b]) for b in range(1, spec.shape[0]) if b not in harm_bins))
    non_harm_ratio = non_harm_energy / ac_energy

    # Mirror left-right asymmetry of the 360-deg average silhouette:
    # For ANY intact axisymmetric/helical tool, the 360-deg mean left profile == mean right profile!
    mean_l = np.mean(left_s, axis=0)
    mean_r = np.mean(right_s, axis=0)
    env_asym = float(np.mean(np.abs(mean_l - mean_r)) / scale)

    # Tip axial variation across 360 deg (catches missing tip teeth!)
    tip_min_per_angle = np.max(tip_s, axis=1)  # max y (lowest pixel) per angle
    tip_axial_range = float((np.percentile(tip_min_per_angle, 95) - np.percentile(tip_min_per_angle, 5)) / scale)

    agg_comb = aggregate_frame_scores(best["e_comb"])
    agg_peak = aggregate_frame_scores(best["e_peak"])
    agg_t = aggregate_frame_scores(best["e_t"])

    return {
        "best_M": M_best,
        "p95_comb": agg_comb["p95"],
        "mean_comb": agg_comb["mean"],
        "max_comb": agg_comb["max"],
        "std_comb": agg_comb["std"],
        "top5_comb": agg_comb["top5_mean"],
        "p95_peak": agg_peak["p95"],
        "p95_tip": agg_t["p95"],
        "non_harm_ratio": non_harm_ratio,
        "env_asym": env_asym,
        "tip_axial_range": tip_axial_range,
        "frame_scores": best["e_comb"],
    }


def print_result_table(name: str, res: dict):
    print(f"\n================ {name} ================")
    for v, vdict in res["summary"].items():
        m105 = vdict["all_primary"]
        m96 = vdict["geometry_matched"]
        ci_b = m105["bootstrap_95ci"]["balanced_accuracy"]
        ci_f = m105["bootstrap_95ci"]["macro_f1"]
        worn_r = vdict["supplementary"]["worn"]["mean_flagged_rate"]
        dep_r = vdict["supplementary"]["deposit"]["mean_flagged_rate"]
        print(
            f"  [{v:6s}] CLEAN-84: BalAcc={m105['balanced_accuracy']*100:5.2f}% "
            f"[{ci_b[0]*100:4.1f}-{ci_b[1]*100:4.1f}] | MacroF1={m105['macro_f1']*100:5.2f}% "
            f"[{ci_f[0]*100:4.1f}-{ci_f[1]*100:4.1f}] | Rec={m105['recall']*100:5.1f}% | "
            f"FPR={m105['fpr']*100:5.1f}% | AUC={m105['roc_auc']:.3f} | PR={m105['pr_auc']:.3f} "
            f"|| MATCH-75: BalAcc={m96['balanced_accuracy']*100:5.2f}% MF1={m96['macro_f1']*100:5.2f}% "
            f"|| worn={worn_r*100:4.0f}% dep={dep_r*100:4.0f}%"
        )


def save_exp(name: str, res: dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"  -> saved {out}")


def main():
    meta = pd.read_csv(META_CSV).set_index("tool_id")
    qa = pd.read_csv(QA_CSV).set_index("tool_id")
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    all_tids = meta.index.tolist()

    # 1. Baseline 0a: CSV max_dsi_pct (fill missing tool077 with refined DSI so no NaN)
    dsi_csv_max = {}
    dsi_ref_b10_max = {}
    dsi_ref_b10_feat = {}
    for tid in all_tids:
        v_csv = meta.loc[tid, "max_dsi_pct"]
        v_b10_max = float(qa.loc[tid, "dsi_b10_max"])
        v_b10_mean = float(qa.loc[tid, "dsi_b10_mean"])
        v_env_max = float(qa.loc[tid, "dsi_env_max"])
        dsi_csv_max[tid] = float(v_csv) if pd.notna(v_csv) else v_b10_max
        dsi_ref_b10_max[tid] = v_b10_max
        dsi_ref_b10_feat[tid] = np.array([v_b10_mean, v_b10_max, v_env_max], dtype=float)

    res0 = evaluate_outer_5fold(
        SPLITS_PATH, META_CSV,
        fold_tool_scores=[dsi_csv_max] * 5,
        fold_tool_features=[dsi_ref_b10_feat] * 5,
    )
    print_result_table("exp00_dsi_baseline_csv_max", res0)
    save_exp("exp00_dsi_baseline_csv_max", res0)

    res1 = evaluate_outer_5fold(
        SPLITS_PATH, META_CSV,
        fold_tool_scores=[dsi_ref_b10_max] * 5,
        fold_tool_features=[dsi_ref_b10_feat] * 5,
    )
    print_result_table("exp01_dsi_refined_masks_b10", res1)
    save_exp("exp01_dsi_refined_masks_b10", res1)

    # 2. Track C: 2D Rotational Sinogram Periodicity (metadata-free AND flute-aware)
    print("\nComputing 2D Rotational Sinogram features for all 115 tools...")
    sinos = {tid: load_sinogram_channels(tid) for tid in all_tids}

    per_free = {}
    per_flute = {}
    for tid in all_tids:
        fl = int(meta.loc[tid, "flute_number"])
        per_free[tid] = compute_sinogram_periodicity_features(sinos[tid], flutes=None)
        per_flute[tid] = compute_sinogram_periodicity_features(sinos[tid], flutes=fl)

    def make_per_feat(d_map):
        s_map = {t: d_map[t]["p95_comb"] for t in all_tids}
        f_map = {
            t: np.array([
                d_map[t]["mean_comb"],
                d_map[t]["p95_comb"],
                d_map[t]["max_comb"],
                d_map[t]["std_comb"],
                d_map[t]["p95_peak"],
                d_map[t]["p95_tip"],
                d_map[t]["non_harm_ratio"],
                d_map[t]["env_asym"],
                d_map[t]["tip_axial_range"],
            ], dtype=float)
            for t in all_tids
        }
        return s_map, f_map

    s_free, f_free = make_per_feat(per_free)
    res2 = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_free] * 5, [f_free] * 5)
    print_result_table("exp02_sino_2d_periodicity_metadata_free", res2)
    save_exp("exp02_sino_2d_periodicity_metadata_free", res2)

    s_fl, f_fl = make_per_feat(per_flute)
    res3 = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_fl] * 5, [f_fl] * 5)
    print_result_table("exp03_sino_2d_periodicity_flute_aware", res3)
    save_exp("exp03_sino_2d_periodicity_flute_aware", res3)

    # 3. Normal-Only Frame-Level Sinogram PCA Autoencoder (strictly fit on ae_train_normal per fold!)
    print("\nRunning 5-fold Normal-Only Sinogram PCA Autoencoder...")
    # Frame vector per angle: concat(left[44::2], right[44::2], width[44::2], tip_y[12:116:2]) -> 42+42+42+52 = 178 dims
    def tool_frame_matrix(tid: str) -> np.ndarray:
        s = sinos[tid]
        return np.hstack([
            s["left"][:, 44::2],
            s["right"][:, 44::2],
            s["width"][:, 44::2],
            s["tip_y"][:, 12:116:2],
        ])  # (180, 178)

    frame_mats = {tid: tool_frame_matrix(tid) for tid in all_tids}

    fold_pca_scores = []
    fold_pca_feats = []
    fold_hybrid_feats = []

    for fold_obj in splits["folds"]:
        tr_ids = fold_obj["ae_train_normal"]
        X_tr = np.vstack([frame_mats[t] for t in tr_ids])  # (~4140, 178)
        mu = np.mean(X_tr, axis=0, keepdims=True)
        Xc = X_tr - mu
        # SVD PCA with bottleneck k=16
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        k_lat = 16
        W = vt[:k_lat]  # (16, 178)
        Z_tr = Xc @ W.T
        z_mu = np.mean(Z_tr, axis=0, keepdims=True)
        z_std = np.std(Z_tr, axis=0, keepdims=True) + 1e-6

        s_fold = {}
        f_fold = {}
        h_fold = {}
        for tid in all_tids:
            X = frame_mats[tid] - mu
            Z = X @ W.T
            X_hat = Z @ W
            e_frame = np.sqrt(np.mean((X - X_hat) ** 2, axis=1))
            agg = aggregate_frame_scores(e_frame)
            # Latent distance to normal centroid (standardized L2)
            dz_frame = np.linalg.norm((Z - z_mu) / z_std, axis=1)
            dz_p95 = float(np.percentile(dz_frame, 95))

            s_fold[tid] = agg["p95"]
            f_fold[tid] = np.array([
                agg["mean"], agg["p95"], agg["max"], agg["std"], dz_p95,
                float(qa.loc[tid, "dsi_b10_max"]),
            ], dtype=float)
            h_fold[tid] = np.r_[
                agg["mean"], agg["p95"], agg["max"], agg["std"], dz_p95,
                f_free[tid],
            ]
        fold_pca_scores.append(s_fold)
        fold_pca_feats.append(f_fold)
        fold_hybrid_feats.append(h_fold)

    res4 = evaluate_outer_5fold(SPLITS_PATH, META_CSV, fold_pca_scores, fold_pca_feats)
    print_result_table("exp04_sino_pca_ae_normal_only", res4)
    save_exp("exp04_sino_pca_ae_normal_only", res4)

    res5 = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_free] * 5, fold_hybrid_feats)
    print_result_table("exp05_sino_pca_plus_periodicity_hybrid", res5)
    save_exp("exp05_sino_pca_plus_periodicity_hybrid", res5)

    # Error analysis on the best local method so far (V2 & V3 of exp02 / exp05)
    for label, res_obj, var in [
        ("exp02_sino_periodicity V2", res2, "V2"),
        ("exp05_hybrid V3", res5, "V3"),
    ]:
        odf = pd.DataFrame(res_obj["oof_predictions"][var])
        errs = odf[odf["y_true"] != odf["y_pred"]].sort_values(["y_true", "score"])
        print(f"\n--- Error Analysis: {label} ({len(errs)}/105 errors) ---")
        if len(errs) > 0:
            print(errs[["tool_id", "type", "condition", "symmetrical", "flute_number", "diameter_mm", "y_true", "y_pred", "score"]].to_string(index=False))


if __name__ == "__main__":
    main()
