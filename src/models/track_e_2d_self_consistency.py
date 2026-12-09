#!/usr/bin/env python3
"""
Track E: Runout-Aligned 2D Silhouette Cross-Angle Self-Consistency & Morphological
Residual-Blob Anomaly Detection (Zero-Training-Geometry-Bias Method).

Core Physics:
- Every intact rotating CNC cutting tool (2, 3, 4, 5, 6, 8 flutes; straight, helical,
  paired 2+2, wavy roughing, or spiral tap) exhibits exact rotational self-similarity
  at some symmetry order M in {2, 3, 4, 5, 6} (shift Delta_theta = 360 / M).
- Comparing 2D silhouette M_i(theta) against M_i(theta + Delta_theta) after aligning
  spindle runout (dx, dy) via upper-body cross-correlation cancels 100% of fixture
  wobble and 100% of intrinsic odd-flute / wavy-flute asymmetry!
- Applying morphological opening (3x3) to the 2D XOR residual suppresses 1-px phase/
  quantization jitter along edges while preserving localized coherent fracture blobs
  (missing tooth corners, micro-chipping, broken tips).
- Strictly evaluated on splits/outer_5fold_v1.json via src/eval/protocol.py (V1/V2/V3).
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.eval.protocol import aggregate_frame_scores, evaluate_outer_5fold

SPLITS_PATH = os.path.join(ROOT, "splits/outer_5fold_v1.json")
META_CSV = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
QA_CSV = os.path.join(ROOT, "qa/tool_qa_summary.csv")
PROC_256_DIR = os.path.join(ROOT, "data/processed/per_tool_256")
RESULTS_DIR = os.path.join(ROOT, "results")


def shift_binary_2d(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w = img.shape
    out = np.zeros_like(img)
    sx0 = max(0, -dx)
    sx1 = min(w, w - dx)
    sy0 = max(0, -dy)
    sy1 = min(h, h - dy)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = img[sy0:sy1, sx0:sx1]
    return out


def align_by_upper_body(ref: np.ndarray, mov: np.ndarray) -> tuple[int, int]:
    """
    Estimate integer runout shift (dx, dy) aligning mov -> ref using:
    - dx from horizontal centroid difference in upper half (rows 16..120, away from tip fractures)
    - refined dx in [dx0-3..dx0+3], dy in [-2..2] minimizing upper-body XOR!
    """
    up_r = ref[16:128, :]
    up_m = mov[16:128, :]
    xr = np.where(up_r > 0)[1]
    xm = np.where(up_m > 0)[1]
    if len(xr) == 0 or len(xm) == 0:
        return 0, 0
    dx0 = int(round(float(np.mean(xr) - np.mean(xm))))
    dx0 = max(-24, min(24, dx0))

    best_err = 10**9
    best_d = (dx0, 0)
    # Fast coarse-to-fine search on upper body (only 7 x 3 = 21 tiny XORs!)
    for dx in range(dx0 - 3, dx0 + 4):
        for dy in (-1, 0, 1):
            sh = shift_binary_2d(up_m, dx, dy)
            err = int(np.count_nonzero(up_r ^ sh))
            if err < best_err:
                best_err = err
                best_d = (dx, dy)
    return best_d


def score_tool_2d_self_consistency(args_tuple: tuple) -> dict:
    tid, flutes, use_flute_hint = args_tuple
    d = np.load(os.path.join(PROC_256_DIR, f"{tid}.npz"))
    pb = d["packbits"]  # (K, 256, 32)
    angs = d["angles"]  # (K,)
    frames = np.unpackbits(pb, axis=2)  # (K, 256, 256) uint8 {0, 1}
    n_k = len(angs)

    # Evaluate on 90 evenly spaced angles (every 4 degrees -> fast & covers every tooth!)
    eval_idxs = np.linspace(0, n_k - 1, min(90, n_k), dtype=int)

    cand_M = [2, 3, 4, 5, 6]
    if use_flute_hint and flutes in (2, 3, 4, 5, 6, 8):
        divs = [m for m in cand_M if flutes % m == 0]
        if divs:
            cand_M = divs

    kernel_open3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_open5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # Active cutting-head region inside 256x256 crop: rows 112..256 (bottom ~56% of crop)
    y_head0 = 112

    order_results = []
    for M in cand_M:
        delta_deg = 360.0 / M
        # Also test tiny phase offset adjustments (-2, -1, 0, +1, +2 frames) globally per order M
        # to account for slight non-uniformity of angular indexing!
        # First match nearest angle to theta + delta_deg
        e_xor_raw = np.zeros(len(eval_idxs), dtype=np.float64)
        e_xor_open3 = np.zeros(len(eval_idxs), dtype=np.float64)
        e_xor_open5 = np.zeros(len(eval_idxs), dtype=np.float64)
        e_max_blob = np.zeros(len(eval_idxs), dtype=np.float64)
        e_tip_open3 = np.zeros(len(eval_idxs), dtype=np.float64)

        for ei, k in enumerate(eval_idxs):
            ref = frames[k]
            tgt_a = (angs[k] + delta_deg) % 360.0
            diff_a = np.abs(angs - tgt_a)
            diff_a = np.minimum(diff_a, 360.0 - diff_a)
            k2_center = int(np.argmin(diff_a))

            # Check k2 in {k2_center - 1, k2_center, k2_center + 1} for sub-degree phase alignment
            best_xor_val = 10**9
            best_xor_head = None
            for dk in (-1, 0, 1):
                k2 = (k2_center + dk) % n_k
                mov = frames[k2]
                dx, dy = align_by_upper_body(ref, mov)
                mov_al = shift_binary_2d(mov, dx, dy)
                xor_h = (ref[y_head0:, :] ^ mov_al[y_head0:, :]).astype(np.uint8)
                v = int(np.count_nonzero(xor_h))
                if v < best_xor_val:
                    best_xor_val = v
                    best_xor_head = xor_h

            head_area = max(100.0, float(np.count_nonzero(ref[y_head0:, :])))
            e_xor_raw[ei] = best_xor_val / head_area

            op3 = cv2.morphologyEx(best_xor_head, cv2.MORPH_OPEN, kernel_open3)
            op5 = cv2.morphologyEx(best_xor_head, cv2.MORPH_OPEN, kernel_open5)
            e_xor_open3[ei] = float(np.count_nonzero(op3)) / head_area
            e_xor_open5[ei] = float(np.count_nonzero(op5)) / head_area

            # Tip-focused zone (bottom 72 rows of crop = rows 184..256 -> idx 72..144 in xor_head)
            tip_area = max(50.0, float(np.count_nonzero(ref[184:, :])))
            e_tip_open3[ei] = float(np.count_nonzero(op3[72:, :])) / tip_area

            # Largest coherent residual blob in cutting head (after 3x3 opening!)
            ncc, _, stats, _ = cv2.connectedComponentsWithStats(op3)
            max_blob = float(stats[1:, cv2.CC_STAT_AREA].max()) if ncc > 1 else 0.0
            e_max_blob[ei] = max_blob / head_area

        order_results.append({
            "M": M,
            "med_open3": float(np.median(e_xor_open3)),
            "med_raw": float(np.median(e_xor_raw)),
            "e_raw": e_xor_raw,
            "e_open3": e_xor_open3,
            "e_open5": e_xor_open5,
            "e_max_blob": e_max_blob,
            "e_tip_open3": e_tip_open3,
        })

    # Choose symmetry order M with smallest median raw XOR (locks onto true rotational period!)
    best = min(order_results, key=lambda x: x["med_raw"])

    agg_raw = aggregate_frame_scores(best["e_raw"])
    agg_op3 = aggregate_frame_scores(best["e_open3"])
    agg_op5 = aggregate_frame_scores(best["e_open5"])
    agg_blob = aggregate_frame_scores(best["e_max_blob"])
    agg_tip = aggregate_frame_scores(best["e_tip_open3"])

    # Composite single scalar score (morphologically denoised XOR + coherent blob!)
    e_comp = 0.45 * best["e_open3"] + 0.35 * best["e_max_blob"] + 0.20 * best["e_tip_open3"]
    agg_comp = aggregate_frame_scores(e_comp)

    return {
        "tool_id": tid,
        "best_M": best["M"],
        "p95_comp": agg_comp["p95"],
        "p95_open3": agg_op3["p95"],
        "p95_open5": agg_op5["p95"],
        "p95_blob": agg_blob["p95"],
        "p95_tip": agg_tip["p95"],
        "p95_raw": agg_raw["p95"],
        "feat": [
            agg_raw["mean"], agg_raw["p95"], agg_raw["max"],
            agg_op3["mean"], agg_op3["p95"], agg_op3["max"], agg_op3["std"],
            agg_op5["p95"],
            agg_blob["mean"], agg_blob["p95"], agg_blob["max"],
            agg_tip["p95"], agg_tip["max"],
        ],
    }


def run_mode(meta: pd.DataFrame, qa: pd.DataFrame, use_flute_hint: bool, exp_name: str):
    t0 = time.time()
    tasks = [(tid, int(meta.loc[tid, "flute_number"]), use_flute_hint) for tid in meta.index]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(score_tool_2d_self_consistency, tasks))

    s_comp = {r["tool_id"]: r["p95_comp"] for r in rows}
    s_op3 = {r["tool_id"]: r["p95_open3"] for r in rows}
    s_blob = {r["tool_id"]: r["p95_blob"] for r in rows}
    f_only = {r["tool_id"]: np.array(r["feat"], dtype=float) for r in rows}
    f_plus_dsi = {
        r["tool_id"]: np.r_[r["feat"], float(qa.loc[r["tool_id"], "dsi_b10_mean"]), float(qa.loc[r["tool_id"], "dsi_b10_max"])]
        for r in rows
    }

    res = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_comp] * 5, [f_only] * 5)
    res_dsi = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_comp] * 5, [f_plus_dsi] * 5)
    res_op3 = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_op3] * 5, None)
    res_blob = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_blob] * 5, None)

    print(f"\n================ {exp_name} ({time.time() - t0:.1f}s) ================")
    for v, vd in res["summary"].items():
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
    m_d = res_dsi["summary"]["V3"]["all_primary_105"]
    m_d96 = res_dsi["summary"]["V3"]["geometry_matched_96"]
    print(
        f"  [V3+DSI] ALL-105: BalAcc={m_d['balanced_accuracy']*100:5.2f}% | "
        f"MacroF1={m_d['macro_f1']*100:5.2f}% | Rec={m_d['recall']*100:5.1f}% | "
        f"FPR={m_d['fpr']*100:5.1f}% | AUC={m_d['roc_auc']:.3f} || "
        f"MATCH-96: BalAcc={m_d96['balanced_accuracy']*100:5.2f}% MF1={m_d96['macro_f1']*100:5.2f}%"
    )
    print(
        f"  (Ablations V2 ALL-105: open3 BalAcc={res_op3['summary']['V2']['all_primary_105']['balanced_accuracy']*100:.2f}% "
        f"MF1={res_op3['summary']['V2']['all_primary_105']['macro_f1']*100:.2f}% | "
        f"blob BalAcc={res_blob['summary']['V2']['all_primary_105']['balanced_accuracy']*100:.2f}% "
        f"MF1={res_blob['summary']['V2']['all_primary_105']['macro_f1']*100:.2f}%)"
    )

    # Error breakdown for V2 and V3
    for var in ["V2", "V3"]:
        odf = pd.DataFrame(res["oof_predictions"][var])
        errs = odf[odf["y_true"] != odf["y_pred"]].sort_values(["y_true", "score"])
        print(f"  --- Errors [{var}] ({len(errs)}/105): ---")
        if len(errs) > 0:
            print(errs[["tool_id", "type", "condition", "symmetrical", "flute_number", "y_true", "y_pred", "score"]].to_string(index=False))

    payload = {
        "exp_name": exp_name,
        "use_flute_hint": use_flute_hint,
        "primary_recon_latent": res,
        "primary_plus_dsi_v3": res_dsi["summary"]["V3"],
        "per_tool_best_M": {r["tool_id"]: r["best_M"] for r in rows},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{exp_name}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("  -> saved", out)


def main():
    meta = pd.read_csv(META_CSV).set_index("tool_id")
    qa = pd.read_csv(QA_CSV).set_index("tool_id")
    run_mode(meta, qa, use_flute_hint=False, exp_name="exp06_trackE_2d_self_consistency_metadata_free")
    run_mode(meta, qa, use_flute_hint=True, exp_name="exp07_trackE_2d_self_consistency_flute_aware")


if __name__ == "__main__":
    main()
