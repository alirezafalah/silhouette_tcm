#!/usr/bin/env python3
"""
Full 115-tool (43,712-frame) Mask Audit, Per-Frame Centerline & Cutting-Head ROI
Extraction, centerline_debug QA Figure Generation, 1D Signal Export, 2D Rotational
Sinogram Extraction, and Bit-Packed 256x256 / 512x512 Binary Crop Generation.

Strictly uniform, label-free geometric rule (zero per-tool manual overrides):
1. Per frame: threshold > 127, keep Largest Connected Component (LCC) to remove
   detached background specks.
2. Robust tip y_bot_k = lowest row with row_width >= 8 px (ignores 1-3px fibers).
   Tool-level tip anchor y_bot_tool = round(P90_k(y_bot_k)).
3. Cutting-head 360-deg swept envelope:
   - First estimate median max width W_med in lower 1200 px above y_bot_tool.
   - Inside cutting head [y_bot_tool - round(1.15 * W_med), y_bot_tool], find
     x_left_k and x_right_k per frame.
   - x_min_env = P1_k(x_left_k), x_max_env = P99_k(x_right_k).
   - W_env = x_max_env - x_min_env + 1, cx_env = 0.5 * (x_min_env + x_max_env).
4. Dynamic ROI (for 1D signals & centerline QA):
   - H_roi = max(64, round(0.45 * W_env)), roi_top = max(0, y_bot_tool - H_roi).
   - Per-frame above-ROI 10-row centerline cx_band10_k from [roi_top - 10, roi_top].
5. Uniform Cutting-Head Square Crop (for 2D Autoencoders & Vision Models):
   - S = max(128, round(1.25 * W_env))
   - Horizontal center = cx_env (preserves asymmetric fractures without recentering them)
   - Bottom edge = y_bot_tool + round(0.08 * W_env) (preserves axial tip loss)
   - Zero-padded outside original image bounds; resized via INTER_NEAREST to strictly
     preserve binary {0, 1} masks at 256x256 and 512x512.
"""

from __future__ import annotations

import glob
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_sil")

ROOT = "/home/alifalah/Projects/silhouette_tcm"
RAW_MASKS_DIR = os.path.join(ROOT, "data/raw/masks_tilted")
META_CSV = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
SIGNALS_DIR = os.path.join(ROOT, "data/signals")
QA_DIR = os.path.join(ROOT, "qa")
QA_DEBUG_DIR = os.path.join(QA_DIR, "centerline_debug")
PROC_256_DIR = os.path.join(ROOT, "data/processed/per_tool_256")
PROC_512_DIR = os.path.join(ROOT, "data/processed/per_tool_512")
SINO_DIR = os.path.join(ROOT, "data/processed/sinograms")


def parse_angle(fpath: str, idx: int, total: int) -> float:
    base = os.path.basename(fpath)
    m = re.search(r"([0-9]+\.?[0-9]*)_degrees", base)
    if m:
        return float(m.group(1))
    m = re.match(r"^([0-9]+\.?[0-9]*)", base)
    if m:
        return float(m.group(1))
    return float(idx) * (360.0 / max(1, total))


def extract_lcc(img_gray: np.ndarray):
    bw = (img_gray > 127).astype(np.uint8)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return bw, 0, 0, 0
    if len(contours) == 1:
        main_area = int(cv2.countNonZero(bw))
        return bw, main_area, 0, 0
    areas = [cv2.contourArea(c) for c in contours]
    main_i = int(np.argmax(areas))
    lcc = np.zeros_like(bw)
    cv2.drawContours(lcc, contours, main_i, 1, thickness=cv2.FILLED)
    # Preserve interior holes if any by intersecting with original bw
    lcc &= bw
    main_area = int(cv2.countNonZero(lcc))
    total_white = int(cv2.countNonZero(bw))
    removed_px = max(0, total_white - main_area)
    n_extra_cc = sum(1 for i, a in enumerate(areas) if i != main_i and a >= 20.0)
    return lcc, main_area, removed_px, n_extra_cc


def crop_square_zeropad(bw: np.ndarray, x0: int, y0: int, size: int) -> np.ndarray:
    h, w = bw.shape
    out = np.zeros((size, size), dtype=np.uint8)
    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(w, x0 + size)
    sy1 = min(h, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        dx0 = sx0 - x0
        dy0 = sy0 - y0
        out[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = bw[sy0:sy1, sx0:sx1]
    return out


def compute_dsi_from_right_signal(angles: np.ndarray, counts: np.ndarray, flutes: int) -> tuple[float, float]:
    """Recompute mean & max DSI (%) using smooth window=20 matching the dataset paper."""
    if flutes < 2 or len(counts) < 20:
        return float("nan"), float("nan")
    pitch = 360.0 / flutes
    span = 180.0 / flutes
    # Moving average window 20 (centered, edge-padded circularly)
    w = 20
    pad = w // 2
    padded = np.r_[counts[-pad:], counts, counts[:pad]]
    kernel = np.ones(w, dtype=float) / w
    smooth = np.convolve(padded, kernel, mode="same")[pad:pad + len(counts)]

    # Interpolate each flute region onto uniform 1-deg grid of length int(round(span))
    n_grid = max(10, int(round(span)))
    rel_grid = np.linspace(0.0, span, n_grid, endpoint=False)
    # Handle wrap-around cleanly via periodic interpolation
    ang_ext = np.r_[angles - 360.0, angles, angles + 360.0]
    val_ext = np.r_[smooth, smooth, smooth]
    order = np.argsort(ang_ext)
    ang_ext, val_ext = ang_ext[order], val_ext[order]

    segs = []
    for k in range(flutes):
        q = k * pitch + rel_grid
        segs.append(np.interp(q, ang_ext, val_ext))

    pair_dsis = []
    for i in range(flutes):
        for j in range(i + 1, flutes):
            diff = np.abs(segs[i] - segs[j])
            tot = segs[i] + segs[j]
            dsi_curve = np.where(tot > 0, 200.0 * diff / tot, 0.0)
            pair_dsis.append(dsi_curve)
    all_dsi = np.vstack(pair_dsis)  # (n_pairs, n_grid)
    mean_dsi = float(np.mean(all_dsi))
    max_dsi = float(np.max(all_dsi))
    return mean_dsi, max_dsi


def process_tool(tool_row: dict) -> dict:
    t0 = time.time()
    tid = tool_row["tool_id"]
    ttype = str(tool_row["type"])
    cond = str(tool_row["condition"])
    flutes = int(tool_row["flute_number"])
    diam = float(tool_row["diameter_mm"])

    tdir = os.path.join(RAW_MASKS_DIR, tid)
    raw_files = sorted(glob.glob(os.path.join(tdir, "*.png")))
    n_frames = len(raw_files)
    raw_angles = [parse_angle(f, i, n_frames) for i, f in enumerate(raw_files)]
    order = np.argsort(raw_angles)
    files = [raw_files[i] for i in order]
    angles = np.array([raw_angles[i] for i in order], dtype=np.float32)

    # Pass A+B combined: fast 48-frame uniform sweep (~every 7.5 deg) for exact tool-level anchors (tiny RAM!)
    scout_idxs = np.linspace(0, n_frames - 1, min(48, n_frames), dtype=int)
    scout_ybots = []
    xl_list, xr_list = [], []
    for k in scout_idxs:
        img = cv2.imread(files[k], cv2.IMREAD_GRAYSCALE)
        lcc, _, _, _ = extract_lcc(img)
        row_w = lcc.sum(axis=1)
        valid_rows = np.where(row_w >= 8)[0]
        if len(valid_rows) == 0:
            valid_rows = np.where(row_w > 0)[0]
        yb = int(valid_rows[-1]) if len(valid_rows) > 0 else 0
        scout_ybots.append(yb)
        sub_rw = row_w[max(0, yb - 1200):yb + 1]
        w_low = int(sub_rw.max()) if len(sub_rw) > 0 else 0
        hy0 = max(0, int(round(yb - 1.15 * w_low)))
        xs = np.where(lcc[hy0:yb + 1, :].any(axis=0))[0]
        if len(xs) > 0:
            xl_list.append(int(xs[0]))
            xr_list.append(int(xs[-1]))

    y_bot_tool = int(round(float(np.percentile(scout_ybots, 90))))

    y_bots = np.zeros(n_frames, dtype=np.int32)
    removed_pxs = np.zeros(n_frames, dtype=np.int32)
    extra_ccs = np.zeros(n_frames, dtype=np.int32)

    x_min_env = float(np.percentile(xl_list, 1)) if xl_list else 0.0
    x_max_env = float(np.percentile(xr_list, 99)) if xr_list else 2599.0
    w_env = max(64.0, x_max_env - x_min_env + 1.0)
    cx_env = 0.5 * (x_min_env + x_max_env)

    # Dynamic ROI (0.45 * W_env, zero overrides)
    h_roi = max(64, int(round(0.45 * w_env)))
    roi_bottom = y_bot_tool
    roi_top = max(0, roi_bottom - h_roi)

    # Uniform square cutting-head crop (1.25 * W_env)
    crop_size = max(128, int(round(1.25 * w_env)))
    crop_x0 = int(round(cx_env - 0.5 * crop_size))
    crop_y1 = y_bot_tool + int(round(0.08 * w_env))
    crop_y0 = crop_y1 - crop_size

    # Pass C: Extract all frames -> signals, audit stats, 256 & 512 bit-packed crops, and sinogram profiles!
    crops_256_packed = np.zeros((n_frames, 256, 32), dtype=np.uint8)
    crops_512_packed = np.zeros((n_frames, 512, 64), dtype=np.uint8)

    # Raw sinogram arrays per frame (128 vertical bins inside cutting-head crop)
    n_sino_y = 128
    sino_left = np.zeros((n_frames, n_sino_y), dtype=np.float32)
    sino_right = np.zeros((n_frames, n_sino_y), dtype=np.float32)
    sino_width = np.zeros((n_frames, n_sino_y), dtype=np.float32)
    sino_center = np.zeros((n_frames, n_sino_y), dtype=np.float32)
    sino_tip_y = np.zeros((n_frames, 128), dtype=np.float32)  # bottom profile across 128 x-columns!

    sig_rows = []
    clip_left_cnt = 0
    clip_right_cnt = 0
    clip_bottom_cnt = 0
    min_margin_l = 9999
    min_margin_r = 9999
    min_margin_b = 9999

    cx_band10_arr = np.zeros(n_frames, dtype=np.float32)
    right_band10_arr = np.zeros(n_frames, dtype=np.float64)
    right_env_arr = np.zeros(n_frames, dtype=np.float64)
    whole_roi_arr = np.zeros(n_frames, dtype=np.float64)

    for k, fp in enumerate(files):
        img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        lcc, main_area, rem_px, n_ex = extract_lcc(img)
        removed_pxs[k] = rem_px
        extra_ccs[k] = n_ex
        h_img, w_img = lcc.shape

        # Per-frame y_bot (fast scan from bottom)
        row_w_bot = lcc[max(0, y_bot_tool - 250):min(h_img, y_bot_tool + 200)].sum(axis=1)
        v_r = np.where(row_w_bot >= 8)[0]
        if len(v_r) > 0:
            y_bots[k] = max(0, y_bot_tool - 250) + int(v_r[-1])
        else:
            ys_all = np.where(lcc.any(axis=1))[0]
            y_bots[k] = int(ys_all[-1]) if len(ys_all) > 0 else 0

        # 10-row calibration band immediately above roi_top
        b_y0 = max(0, roi_top - 10)
        b_y1 = roi_top
        if b_y1 - b_y0 < 5:
            b_y0 = roi_top
            b_y1 = min(h_img, roi_top + 10)
        mids = []
        for y in range(b_y0, b_y1):
            xs = np.where(lcc[y] > 0)[0]
            if len(xs) > 1:
                mids.append(0.5 * (xs[0] + xs[-1]))
        cx_b10 = float(np.mean(mids)) if mids else float(cx_env)
        cx_band10_arr[k] = cx_b10

        # ROI pixel counts (whole, right_band10, left_band10, right_env, left_env)
        roi_sub = lcc[roi_top:roi_bottom, :]
        cols = np.arange(w_img, dtype=np.float32)[None, :]
        whole_px = int(roi_sub.sum())
        r_b10 = int(roi_sub[:, cols[0] > cx_b10].sum())
        l_b10 = whole_px - r_b10
        r_env = int(roi_sub[:, cols[0] > cx_env].sum())
        l_env = whole_px - r_env

        whole_roi_arr[k] = whole_px
        right_band10_arr[k] = r_b10
        right_env_arr[k] = r_env

        # Cutting-head square crop
        sq = crop_square_zeropad(lcc, crop_x0, crop_y0, crop_size)

        # Check clipping margins on the full-res crop
        c_left = int(sq[:, 0].any())
        c_right = int(sq[:, -1].any())
        c_bottom = int(sq[-1, :].any())
        clip_left_cnt += c_left
        clip_right_cnt += c_right
        clip_bottom_cnt += c_bottom

        xs_sq = np.where(sq.any(axis=0))[0]
        ys_sq = np.where(sq.any(axis=1))[0]
        ml = int(xs_sq[0]) if len(xs_sq) > 0 else crop_size
        mr = int(crop_size - 1 - xs_sq[-1]) if len(xs_sq) > 0 else crop_size
        mb = int(crop_size - 1 - ys_sq[-1]) if len(ys_sq) > 0 else crop_size
        min_margin_l = min(min_margin_l, ml)
        min_margin_r = min(min_margin_r, mr)
        min_margin_b = min(min_margin_b, mb)

        # Resize strictly binary via INTER_NEAREST
        c512 = cv2.resize(sq, (512, 512), interpolation=cv2.INTER_NEAREST)
        c256 = cv2.resize(sq, (256, 256), interpolation=cv2.INTER_NEAREST)
        crops_512_packed[k] = np.packbits(c512 > 0, axis=1)
        crops_256_packed[k] = np.packbits(c256 > 0, axis=1)

        # Extract 128-bin vertical geometric profiles from c256 (fast, clean, normalized to [0, 1])
        c128 = cv2.resize(sq, (128, 128), interpolation=cv2.INTER_NEAREST) > 0
        # For each row y in 0..127: leftmost x, rightmost x, width, midpoint (normalized by 128)
        has_row = c128.any(axis=1)
        left_x = np.where(has_row, np.argmax(c128, axis=1), 64) / 128.0
        right_x = np.where(has_row, 127 - np.argmax(c128[:, ::-1], axis=1), 64) / 128.0
        sino_left[k] = np.where(has_row, 0.5 - left_x, 0.0)
        sino_right[k] = np.where(has_row, right_x - 0.5, 0.0)
        sino_width[k] = c128.sum(axis=1) / 128.0
        sino_center[k] = np.where(has_row, 0.5 * (left_x + right_x) - 0.5, 0.0)
        # Bottom tip profile across x in 0..127 (distance from bottom of crop!)
        has_col = c128.any(axis=0)
        bot_y = np.where(has_col, 127 - np.argmax(c128[::-1, :], axis=0), 0) / 128.0
        sino_tip_y[k] = bot_y

        sig_rows.append({
            "frame_idx": k,
            "filename": os.path.basename(fp),
            "angle_deg": round(float(angles[k]), 4),
            "y_bot_px": int(y_bots[k]),
            "cx_band10": round(cx_b10, 2),
            "cx_env": round(float(cx_env), 2),
            "whole_roi_area": whole_px,
            "right_roi_band10": r_b10,
            "left_roi_band10": l_b10,
            "right_roi_env": r_env,
            "left_roi_env": l_env,
            "main_area_full": main_area,
            "removed_speck_px": rem_px,
            "extra_cc_cnt": n_ex,
            "clip_l": c_left,
            "clip_r": c_right,
            "clip_b": c_bottom,
        })

    # Save regenerated 1D signals CSV
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(os.path.join(SIGNALS_DIR, f"{tid}_signals.csv"), index=False)

    # Save bit-packed 256 and 512 crops
    np.savez_compressed(
        os.path.join(PROC_256_DIR, f"{tid}.npz"),
        packbits=crops_256_packed,
        angles=angles,
        cx_band10=cx_band10_arr,
        cx_env=np.float32(cx_env),
        y_bot_tool=np.int32(y_bot_tool),
        w_env=np.float32(w_env),
        crop_box=np.array([crop_x0, crop_y0, crop_size], dtype=np.int32),
    )
    np.savez_compressed(
        os.path.join(PROC_512_DIR, f"{tid}.npz"),
        packbits=crops_512_packed,
        angles=angles,
    )

    # Interpolate sinograms onto uniform 180-angle grid [0, 360) for Track C!
    ang_grid = np.linspace(0.0, 360.0, 180, endpoint=False, dtype=np.float32)
    ang_ext = np.r_[angles - 360.0, angles, angles + 360.0]

    def interp_2d(mat):
        # mat: (n_frames, D) -> (180, D)
        mat_ext = np.vstack([mat, mat, mat])
        out = np.empty((180, mat.shape[1]), dtype=np.float32)
        for d in range(mat.shape[1]):
            out[:, d] = np.interp(ang_grid, ang_ext, mat_ext[:, d])
        return out

    np.savez_compressed(
        os.path.join(SINO_DIR, f"{tid}.npz"),
        angles_180=ang_grid,
        left=interp_2d(sino_left),
        right=interp_2d(sino_right),
        width=interp_2d(sino_width),
        center=interp_2d(sino_center),
        tip_y=interp_2d(sino_tip_y),
        whole_roi=np.interp(ang_grid, ang_ext, np.r_[whole_roi_arr, whole_roi_arr, whole_roi_arr]).astype(np.float32),
        right_band10=np.interp(ang_grid, ang_ext, np.r_[right_band10_arr, right_band10_arr, right_band10_arr]).astype(np.float32),
        right_env=np.interp(ang_grid, ang_ext, np.r_[right_env_arr, right_env_arr, right_env_arr]).astype(np.float32),
    )

    # Recompute DSI on refined masks (both band10 and env)
    mean_dsi_b10, max_dsi_b10 = compute_dsi_from_right_signal(angles, right_band10_arr, flutes)
    mean_dsi_env, max_dsi_env = compute_dsi_from_right_signal(angles, right_env_arr, flutes)

    # Centerline smoothness diagnostics
    cx_diffs = np.abs(np.diff(cx_band10_arr))
    max_cx_jump = float(np.max(cx_diffs)) if len(cx_diffs) else 0.0
    worst_jump_idx = int(np.argmax(cx_diffs)) + 1 if len(cx_diffs) else 0
    cx_std = float(np.std(cx_band10_arr))
    cx_max_dev_env = float(np.max(np.abs(cx_band10_arr - cx_env)))

    # Generate per-tool centerline_debug QA figure (4 angles: 0, 90, 180, 270 + worst jump + 256 crop + curves)
    target_degs = [0.0, 90.0, 180.0, 270.0]
    pick_idxs = [int(np.argmin(np.abs(angles - td))) for td in target_degs]
    if worst_jump_idx not in pick_idxs:
        pick_idxs.append(worst_jump_idx)
    else:
        pick_idxs.append(int(np.argmin(np.abs(angles - 45.0))))

    fig = plt.figure(figsize=(18, 9), dpi=110)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.2, 1.0], hspace=0.30, wspace=0.20)
    fig.suptitle(
        f"{tid} | {ttype} | {cond} | D={diam}mm | F={flutes} | "
        f"W_env={w_env:.0f}px | S={crop_size}px | y_bot={y_bot_tool} | "
        f"DSI(b10)={mean_dsi_b10:.2f}/{max_dsi_b10:.2f}% | clips(L/R/B)={clip_left_cnt}/{clip_right_cnt}/{clip_bottom_cnt}",
        fontsize=11,
        fontweight="bold",
    )

    for col_i, k_idx in enumerate(pick_idxs):
        ax = fig.add_subplot(gs[0, col_i])
        img = cv2.imread(files[k_idx], cv2.IMREAD_GRAYSCALE)
        lcc, _, _, _ = extract_lcc(img)
        ax.imshow(lcc * 255, cmap="gray", vmin=0, vmax=255)
        # Dynamic ROI lines
        ax.axhline(roi_top, color="gold", ls="--", lw=1.1, label="ROI top" if col_i == 0 else None)
        ax.axhline(roi_bottom, color="orange", ls="-", lw=1.2, label="y_bot_tool" if col_i == 0 else None)
        # 10-row calib band
        ax.axhspan(max(0, roi_top - 10), roi_top, color="lime", alpha=0.45)
        # Centerlines
        ax.axvline(cx_band10_arr[k_idx], color="lime", lw=1.3, label="cx_band10" if col_i == 0 else None)
        ax.axvline(cx_env, color="magenta", ls="--", lw=1.3, label="cx_env" if col_i == 0 else None)
        # Square cutting-head crop box
        rect = Rectangle(
            (crop_x0, crop_y0), crop_size, crop_size,
            linewidth=1.5, edgecolor="cyan", facecolor="none",
            label="1.25W crop" if col_i == 0 else None,
        )
        ax.add_patch(rect)
        # Zoom view slightly around the crop box
        pad_v = max(120, int(0.15 * crop_size))
        ax.set_xlim(max(0, crop_x0 - pad_v), min(2600, crop_x0 + crop_size + pad_v))
        ax.set_ylim(min(2128, crop_y1 + pad_v), max(0, crop_y0 - pad_v))
        tag = "WORST JUMP" if col_i == 4 else f"{target_degs[col_i]:.0f}°"
        ax.set_title(f"{tag} ({angles[k_idx]:.1f}°)\ncx_b10={cx_band10_arr[k_idx]:.1f}", fontsize=9)
        ax.tick_params(labelsize=7)
        if col_i == 0:
            ax.legend(loc="upper right", fontsize=7, framealpha=0.8)

        # Bottom row cols 0..2: show 256x256 binary crops for 0°, 90°, worst jump
        if col_i in (0, 1, 4):
            bcol = 0 if col_i == 0 else (1 if col_i == 1 else 2)
            ax2 = fig.add_subplot(gs[1, bcol])
            c256_vis = np.unpackbits(crops_256_packed[k_idx], axis=1)
            ax2.imshow(c256_vis, cmap="gray", vmin=0, vmax=1)
            ax2.axvline(128, color="magenta", ls="--", lw=1.0, alpha=0.8)
            ax2.axhline(int(round(256 * (1.0 - 0.08 / 1.25))), color="orange", ls=":", lw=1.0, alpha=0.8)
            ax2.set_title(f"256x256 binary crop ({angles[k_idx]:.1f}°)", fontsize=9)
            ax2.tick_params(labelsize=7)

    # Bottom row cols 3..4: Centerline & y_bot trajectory across 360 deg + Right-half signal
    ax_c = fig.add_subplot(gs[1, 3])
    ax_c.plot(angles, cx_band10_arr, color="green", lw=1.2, label="cx_band10(θ)")
    ax_c.axhline(cx_env, color="magenta", ls="--", lw=1.2, label=f"cx_env={cx_env:.1f}")
    ax_c.set_title(f"Centerline vs Angle (max jump={max_cx_jump:.1f}px)", fontsize=9)
    ax_c.set_xlabel("Angle (deg)", fontsize=8)
    ax_c.set_ylabel("x (px)", fontsize=8)
    ax_c.grid(True, alpha=0.3)
    ax_c.legend(fontsize=7)
    ax_c.tick_params(labelsize=7)

    ax_s = fig.add_subplot(gs[1, 4])
    ax_s.plot(angles, right_band10_arr / 1e3, color="tab:blue", lw=1.1, label="Right ROI (b10)")
    ax_s.plot(angles, right_env_arr / 1e3, color="tab:purple", lw=1.0, alpha=0.8, label="Right ROI (env)")
    ax_s.set_title("Right-Half ROI Area (k px) vs Angle", fontsize=9)
    ax_s.set_xlabel("Angle (deg)", fontsize=8)
    ax_s.set_ylabel("Pixels (thousands)", fontsize=8)
    ax_s.grid(True, alpha=0.3)
    ax_s.legend(fontsize=7)
    ax_s.tick_params(labelsize=7)

    fig.savefig(os.path.join(QA_DEBUG_DIR, f"{tid}_debug.png"), bbox_inches="tight")
    plt.close(fig)

    # Return summary row + thumbnail (0-deg 256x256 crop) for global overview contact sheets
    thumb_0 = np.unpackbits(crops_256_packed[pick_idxs[0]], axis=1)
    return {
        "tool_id": tid,
        "type": ttype,
        "condition": cond,
        "diameter_mm": diam,
        "flute_number": flutes,
        "n_frames": n_frames,
        "y_bot_tool": y_bot_tool,
        "y_bot_min": int(y_bots.min()),
        "y_bot_max": int(y_bots.max()),
        "w_env": round(w_env, 1),
        "cx_env": round(cx_env, 2),
        "h_roi": h_roi,
        "crop_size": crop_size,
        "crop_x0": crop_x0,
        "crop_y0": crop_y0,
        "cx_band10_std": round(cx_std, 2),
        "cx_band10_max_jump": round(max_cx_jump, 2),
        "cx_band10_max_dev_env": round(cx_max_dev_env, 2),
        "clip_left_frames": clip_left_cnt,
        "clip_right_frames": clip_right_cnt,
        "clip_bottom_frames": clip_bottom_cnt,
        "min_margin_l_px": min_margin_l,
        "min_margin_r_px": min_margin_r,
        "min_margin_b_px": min_margin_b,
        "frames_with_specks": int(np.sum(removed_pxs > 0)),
        "max_removed_speck_px": int(removed_pxs.max()),
        "dsi_b10_mean": round(mean_dsi_b10, 3),
        "dsi_b10_max": round(max_dsi_b10, 3),
        "dsi_env_mean": round(mean_dsi_env, 3),
        "dsi_env_max": round(max_dsi_env, 3),
        "csv_mean_dsi": tool_row["mean_dsi_pct"],
        "csv_max_dsi": tool_row["max_dsi_pct"],
        "elapsed_s": round(time.time() - t0, 2),
        "_thumb": thumb_0,
    }


def make_contact_sheets(results: list[dict]):
    """Render 3 contact sheets covering all 115 tools (40 per sheet) for instant visual QA."""
    per_page = 40
    n_pages = int(np.ceil(len(results) / per_page))
    for p in range(n_pages):
        batch = results[p * per_page:(p + 1) * per_page]
        fig, axes = plt.subplots(5, 8, figsize=(20, 13), dpi=120)
        fig.suptitle(
            f"All-Tool 256x256 Cutting-Head Binary Crop QA — Page {p + 1}/{n_pages} "
            f"({batch[0]['tool_id']}..{batch[-1]['tool_id']})",
            fontsize=14,
            fontweight="bold",
        )
        for ax, r in zip(axes.flat, batch):
            ax.imshow(r["_thumb"], cmap="gray", vmin=0, vmax=1)
            ax.axvline(128, color="magenta", ls="--", lw=0.7, alpha=0.75)
            ax.axhline(int(round(256 * (1.0 - 0.08 / 1.25))), color="orange", ls=":", lw=0.7, alpha=0.8)
            color = "green" if r["condition"] in ("new", "used") else (
                "red" if r["condition"] == "fractured" else "darkorange"
            )
            clips = r["clip_left_frames"] + r["clip_right_frames"] + r["clip_bottom_frames"]
            flag = f" CLIP:{clips}" if clips > 0 else ""
            ax.set_title(
                f"{r['tool_id']} ({r['condition'][:4]})\n{r['type'][:7]} S={r['crop_size']}{flag}",
                fontsize=7.5,
                color=color,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes.flat[len(batch):]:
            ax.axis("off")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        out_p = os.path.join(QA_DIR, f"all_tools_crops_overview_p{p + 1}.png")
        fig.savefig(out_p, dpi=120)
        plt.close(fig)
        print("Saved contact sheet:", out_p)


def main():
    for d in [SIGNALS_DIR, QA_DIR, QA_DEBUG_DIR, PROC_256_DIR, PROC_512_DIR, SINO_DIR]:
        os.makedirs(d, exist_ok=True)

    meta = pd.read_csv(META_CSV)
    rows_in = meta.to_dict(orient="records")
    t_start = time.time()
    print(f"Processing {len(rows_in)} tools across 8 CPU workers...")

    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(process_tool, rows_in), 1):
            results.append(res)
            if i % 10 == 0 or i == len(rows_in):
                print(
                    f"  [{i:3d}/{len(rows_in)}] {res['tool_id']} ({res['condition']}) "
                    f"S={res['crop_size']} clips={res['clip_left_frames']}/{res['clip_right_frames']}/{res['clip_bottom_frames']} "
                    f"({time.time() - t_start:.1f}s elapsed)",
                    flush=True,
                )

    make_contact_sheets(results)

    # Strip thumbs and save QA summary CSV
    clean_rows = [{k: v for k, v in r.items() if k != "_thumb"} for r in results]
    qa_df = pd.DataFrame(clean_rows)
    out_csv = os.path.join(QA_DIR, "tool_qa_summary.csv")
    qa_df.to_csv(out_csv, index=False)

    print(f"\n=== AUDIT COMPLETE in {time.time() - t_start:.1f}s ===")
    print("Total tools:", len(qa_df), "| Total frames:", int(qa_df["n_frames"].sum()))
    print("Tools with ANY left clip:", qa_df[qa_df["clip_left_frames"] > 0][["tool_id", "clip_left_frames", "min_margin_l_px"]].to_dict("records"))
    print("Tools with ANY right clip:", qa_df[qa_df["clip_right_frames"] > 0][["tool_id", "clip_right_frames", "min_margin_r_px"]].to_dict("records"))
    print("Tools with ANY bottom clip:", qa_df[qa_df["clip_bottom_frames"] > 0][["tool_id", "clip_bottom_frames", "min_margin_b_px"]].to_dict("records"))
    print("Top 10 largest cx_band10 frame-to-frame jumps:")
    print(qa_df.nlargest(10, "cx_band10_max_jump")[["tool_id", "type", "condition", "flute_number", "cx_band10_max_jump", "cx_band10_std"]].to_string(index=False))
    print("Saved QA summary:", out_csv)


if __name__ == "__main__":
    main()
