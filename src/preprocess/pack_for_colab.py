#!/usr/bin/env python3
"""
Pack per-tool bit-packed binary crops (256x256 and 512x512) and sinograms into
single compact archives ready for 10-second download in Google Colab from a
private Hugging Face dataset repository.
"""

from __future__ import annotations

import os
import tarfile
import time
import numpy as np
import pandas as pd

ROOT = "/home/alifalah/Projects/silhouette_tcm"
META_CSV = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
PROC_256_DIR = os.path.join(ROOT, "data/processed/per_tool_256")
PROC_512_DIR = os.path.join(ROOT, "data/processed/per_tool_512")
SINO_DIR = os.path.join(ROOT, "data/processed/sinograms")
OUT_DIR = os.path.join(ROOT, "data/colab_pack")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = pd.read_csv(META_CSV)
    tids = meta["tool_id"].tolist()

    t0 = time.time()
    # 1. Single concatenated 256x256 packbits archive (~40-60 MB, loads into Colab RAM in <2s!)
    chunks_256 = []
    angles_all = []
    tool_offsets = []
    cur = 0
    for tid in tids:
        d = np.load(os.path.join(PROC_256_DIR, f"{tid}.npz"))
        pb = d["packbits"]  # (K_i, 256, 32) uint8
        ang = d["angles"]   # (K_i,) float32
        n = pb.shape[0]
        chunks_256.append(pb)
        angles_all.append(ang)
        tool_offsets.append((tid, cur, cur + n))
        cur += n

    all_pb_256 = np.concatenate(chunks_256, axis=0)
    all_ang = np.concatenate(angles_all, axis=0)
    t_names = np.array([x[0] for x in tool_offsets])
    t_starts = np.array([x[1] for x in tool_offsets], dtype=np.int32)
    t_ends = np.array([x[2] for x in tool_offsets], dtype=np.int32)

    out_256 = os.path.join(OUT_DIR, "crops_256_packbits.npz")
    np.savez_compressed(
        out_256,
        packbits=all_pb_256,
        angles=all_ang,
        tool_ids=t_names,
        starts=t_starts,
        ends=t_ends,
    )
    sz_256 = os.path.getsize(out_256) / (1024 * 1024)
    print(f"Packed 256x256 ({all_pb_256.shape}) -> {out_256} ({sz_256:.1f} MB) in {time.time() - t0:.1f}s")

    # 2. Single sinogram pack (115, 5, 180, 128) float32 -> tiny (~15 MB!)
    t1 = time.time()
    sino_stack = np.zeros((len(tids), 5, 180, 128), dtype=np.float32)
    for i, tid in enumerate(tids):
        d = np.load(os.path.join(SINO_DIR, f"{tid}.npz"))
        sino_stack[i, 0] = d["left"]
        sino_stack[i, 1] = d["right"]
        sino_stack[i, 2] = d["width"]
        sino_stack[i, 3] = d["center"]
        sino_stack[i, 4] = d["tip_y"]
    out_sino = os.path.join(OUT_DIR, "sinograms_5x180x128.npz")
    np.savez_compressed(out_sino, sinograms=sino_stack, tool_ids=t_names)
    sz_sino = os.path.getsize(out_sino) / (1024 * 1024)
    print(f"Packed sinograms ({sino_stack.shape}) -> {out_sino} ({sz_sino:.1f} MB) in {time.time() - t1:.1f}s")

    # 3. Tar archive of per-tool 512x512 npz files (already individually compressed -> tar without gzip is instant!)
    t2 = time.time()
    out_512 = os.path.join(OUT_DIR, "crops_512_per_tool.tar")
    with tarfile.open(out_512, "w") as tf:
        for tid in tids:
            p = os.path.join(PROC_512_DIR, f"{tid}.npz")
            tf.add(p, arcname=f"per_tool_512/{tid}.npz")
    sz_512 = os.path.getsize(out_512) / (1024 * 1024)
    print(f"Packed 512x512 tar -> {out_512} ({sz_512:.1f} MB) in {time.time() - t2:.1f}s")


if __name__ == "__main__":
    main()
