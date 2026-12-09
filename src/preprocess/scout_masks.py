#!/usr/bin/env python3
"""Scout mask dimensions, binary health, connected components, and geometry ranges across all 115 tools."""

import glob
import os
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import pandas as pd

BASE = "/home/alifalah/Projects/silhouette_tcm/data/raw/masks_tilted"
META_CSV = "/home/alifalah/Projects/silhouette_tcm/data/raw/tool_condition_summary.csv"


def scout_tool(tool_id: str) -> dict:
    tdir = os.path.join(BASE, tool_id)
    files = sorted(glob.glob(os.path.join(tdir, "*.png")))
    n = len(files)
    if n == 0:
        return dict(tool_id=tool_id, n_files=0)

    idxs = np.linspace(0, n - 1, min(12, n), dtype=int)
    shapes = set()
    non_binary = 0
    multi_cc = 0
    y_bots, y_tops, widths_max, widths_top, widths_mid = [], [], [], [], []
    cx_diffs = []

    for idx in idxs:
        img = cv2.imread(files[idx], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        shapes.add(img.shape)
        u = np.unique(img)
        if not set(u.tolist()).issubset({0, 255}):
            non_binary += 1
        bw = (img > 127).astype(np.uint8)
        num_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw)
        big_cc = sum(1 for c in range(1, num_cc) if stats[c, cv2.CC_STAT_AREA] >= 20)
        if big_cc > 1:
            multi_cc += 1

        ys = np.where(bw.any(axis=1))[0]
        if len(ys) == 0:
            continue
        y_tops.append(int(ys[0]))
        y_bots.append(int(ys[-1]))
        row_w = bw.sum(axis=1)
        widths_max.append(int(row_w.max()))
        widths_top.append(float(np.median(row_w[max(0, ys[0] + 10):min(img.shape[0], ys[0] + 50)])))
        y_ref = max(ys[0], ys[-1] - 200)
        widths_mid.append(float(row_w[y_ref]))

        # Compare centerline from top band vs above-0.45W band
        w_est = int(row_w.max())
        roi_h = int(round(0.45 * w_est))
        roi_top = max(0, int(ys[-1]) - roi_h)
        band_y0 = max(0, roi_top - 10)
        band_y1 = max(band_y0 + 1, roi_top)
        mids = []
        for y in range(band_y0, band_y1):
            xs = np.where(bw[y] > 0)[0]
            if len(xs) > 1:
                mids.append(0.5 * (xs[0] + xs[-1]))
        if mids:
            cx_diffs.append(float(np.mean(mids)))

    return dict(
        tool_id=tool_id,
        n_files=n,
        shapes=str(shapes),
        non_binary=non_binary,
        multi_cc=multi_cc,
        y_top_min=min(y_tops) if y_tops else -1,
        y_bot_min=min(y_bots) if y_bots else -1,
        y_bot_max=max(y_bots) if y_bots else -1,
        y_bot_span=(max(y_bots) - min(y_bots)) if y_bots else -1,
        w_max_med=int(np.median(widths_max)) if widths_max else 0,
        w_max_max=max(widths_max) if widths_max else 0,
        w_top_med=int(np.median(widths_top)) if widths_top else 0,
        w_mid_med=int(np.median(widths_mid)) if widths_mid else 0,
        cx_span=round(max(cx_diffs) - min(cx_diffs), 1) if cx_diffs else -1.0,
    )


def main():
    meta = pd.read_csv(META_CSV)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(scout_tool, meta["tool_id"].tolist()))
    df = pd.DataFrame(rows).merge(
        meta[["tool_id", "type", "diameter_mm", "flute_number", "condition", "num_frames"]],
        on="tool_id",
    )
    df["frame_diff"] = df["n_files"] - df["num_frames"]
    print("Total tools:", len(df), "Total frames:", df["n_files"].sum())
    print("Shapes:", df["shapes"].value_counts().to_dict())
    print("Non-binary tools:", df[df["non_binary"] > 0]["tool_id"].tolist())
    print("Multi-CC (>=20px) tools:", df[df["multi_cc"] > 0][["tool_id", "type", "condition", "multi_cc"]].to_dict("records"))
    print("Frame count mismatch vs CSV:", df[df["frame_diff"] != 0][["tool_id", "n_files", "num_frames"]].to_dict("records"))
    print("\nGeometry summary:")
    print(df[["y_top_min", "y_bot_min", "y_bot_max", "y_bot_span", "w_max_med", "w_top_med", "cx_span"]].describe().round(1))
    print("\nExtreme / special tools:")
    special = df[
        (df["w_max_med"] < 400)
        | (df["w_max_med"] > 1500)
        | (df["y_bot_min"] < 800)
        | (df["cx_span"] > 50)
        | (df["tool_id"].isin([
            "tool016", "tool020", "tool021", "tool052", "tool070",
            "tool073", "tool074", "tool077", "tool078", "tool092",
        ]))
    ]
    print(special[[
        "tool_id", "type", "diameter_mm", "condition",
        "y_top_min", "y_bot_min", "y_bot_max", "y_bot_span",
        "w_max_med", "w_top_med", "cx_span"
    ]].to_string(index=False))
    out_csv = "/home/alifalah/Projects/silhouette_tcm/qa/scout_geometry.csv"
    df.to_csv(out_csv, index=False)
    print("\nSaved:", out_csv)


if __name__ == "__main__":
    main()
