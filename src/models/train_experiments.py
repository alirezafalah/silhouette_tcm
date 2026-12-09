#!/usr/bin/env python3
"""
Unified GPU/CPU Training & Evaluation Runner for Google Colab (and local runs).
Strictly enforces splits/outer_5fold_v1.json and src/eval/protocol.py.

Tracks supported:
  --track track_a_ae          : Silhouette ConvAE / Denoising-Masked AE (ali_sil_v0_en_AM.pdf)
  --track track_b_cross_angle : Cross-Angle Periodic/Neighbor Reconstruction AE (Sec 6)
  --track track_c_sino_ae     : Circular-Padded 2D Sinogram Masked-Wedge Inpainting AE
  --track track_d_patchcore   : Frozen Pretrained Vision Backbone + kNN Memory Bank on Distance Maps
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.eval.protocol import aggregate_frame_scores, evaluate_outer_5fold
from src.models.architectures import (
    BlueCurve1DMaskedAE,
    SilhouetteConvAE,
    SinogramConvAE,
    bce_dice_loss_per_sample,
    compute_frame_error_metrics,
    corrupt_silhouette_batch,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Fast in-RAM bit-packed dataset loader (256x256 or 512x512)
# ---------------------------------------------------------------------------

class BitPackedStore:
    def __init__(self, data_dir: str, img_size: int = 256):
        self.img_size = img_size
        self.tool_packbits: Dict[str, np.ndarray] = {}
        self.tool_angles: Dict[str, np.ndarray] = {}

        if img_size == 256:
            pack_path = os.path.join(data_dir, "colab_pack/crops_256_packbits.npz")
            if os.path.exists(pack_path):
                d = np.load(pack_path, allow_pickle=False)
                pb_all = d["packbits"]
                ang_all = d["angles"]
                for tid, s, e in zip(d["tool_ids"], d["starts"], d["ends"]):
                    self.tool_packbits[str(tid)] = pb_all[int(s):int(e)]
                    self.tool_angles[str(tid)] = ang_all[int(s):int(e)]
                return
            folder = os.path.join(data_dir, "processed/per_tool_256")
        else:
            folder = os.path.join(data_dir, "processed/per_tool_512")

        for fn in sorted(os.listdir(folder)):
            if not fn.endswith(".npz"):
                continue
            tid = fn[:-4]
            d = np.load(os.path.join(folder, fn))
            self.tool_packbits[tid] = d["packbits"]
            self.tool_angles[tid] = d["angles"]

    def get_frame(self, tid: str, idx: int) -> np.ndarray:
        return np.unpackbits(self.tool_packbits[tid][idx], axis=1).astype(np.float32)

    def get_all_frames(self, tid: str) -> np.ndarray:
        pb = self.tool_packbits[tid]
        return np.unpackbits(pb, axis=2).astype(np.float32)  # (K, H, W)


class SingleFrameDataset(Dataset):
    def __init__(self, store: BitPackedStore, tool_ids: List[str], stride: int = 1, hflip: bool = False, jitter_px: int = 0):
        self.store = store
        self.hflip = hflip
        self.jitter_px = int(jitter_px)
        self.items = []
        for tid in tool_ids:
            n = len(store.tool_angles[tid])
            for k in range(0, n, stride):
                self.items.append((tid, k))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        tid, k = self.items[idx]
        m = self.store.get_frame(tid, k)
        if self.hflip and np.random.rand() < 0.5:
            m = np.ascontiguousarray(m[:, ::-1])
        if self.jitter_px > 0:
            dx = int(np.random.randint(-self.jitter_px, self.jitter_px + 1))
            if dx != 0:
                shifted = np.zeros_like(m)
                if dx > 0:
                    shifted[:, dx:] = m[:, :-dx]
                else:
                    shifted[:, :dx] = m[:, -dx:]
                m = shifted
        return torch.from_numpy(m).unsqueeze(0)  # (1, H, W)


class CrossAngleDataset(Dataset):
    """Input: context frames at angle offsets; Target: frame at theta."""

    def __init__(
        self,
        store: BitPackedStore,
        tool_ids: List[str],
        offsets_deg: List[float],
        stride: int = 1,
        hflip: bool = False,
    ):
        self.store = store
        self.offsets_deg = offsets_deg
        self.hflip = hflip
        self.items = []
        # Precompute nearest neighbor indices for each angle offset per tool
        self.neighbor_map: Dict[str, np.ndarray] = {}
        for tid in tool_ids:
            angs = store.tool_angles[tid]
            n = len(angs)
            nb = np.zeros((n, len(offsets_deg)), dtype=np.int32)
            for j, off in enumerate(offsets_deg):
                target_a = (angs + off) % 360.0
                # Circular angular distance
                diff = np.abs(angs[None, :] - target_a[:, None])
                diff = np.minimum(diff, 360.0 - diff)
                nb[:, j] = np.argmin(diff, axis=1)
            self.neighbor_map[tid] = nb
            for k in range(0, n, stride):
                self.items.append((tid, k))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        tid, k = self.items[idx]
        tgt = self.store.get_frame(tid, k)
        nb_idxs = self.neighbor_map[tid][k]
        ctx = np.stack([self.store.get_frame(tid, int(ni)) for ni in nb_idxs], axis=0)
        if self.hflip and np.random.rand() < 0.5:
            tgt = np.ascontiguousarray(tgt[:, ::-1])
            ctx = np.ascontiguousarray(ctx[:, :, ::-1])
        return torch.from_numpy(ctx), torch.from_numpy(tgt).unsqueeze(0)


# ---------------------------------------------------------------------------
# Latent distance helper (kNN + standardized centroid on GPU/CPU)
# ---------------------------------------------------------------------------

def compute_latent_distances(
    train_z: np.ndarray,
    test_z: np.ndarray,
    k_nn: int = 5,
    max_bank: int = 4000,
) -> tuple[float, float]:
    mu = train_z.mean(axis=0, keepdims=True)
    sd = train_z.std(axis=0, keepdims=True) + 1e-6
    tr_s = (train_z - mu) / sd
    te_s = (test_z - mu) / sd

    # Centroid L2 distance (P95 across frames)
    d_cent = np.linalg.norm(te_s, axis=1)
    dz_cent_p95 = float(np.percentile(d_cent, 95))

    # Subsample training bank uniformly if large
    if len(tr_s) > max_bank:
        idx = np.linspace(0, len(tr_s) - 1, max_bank, dtype=int)
        bank = tr_s[idx]
    else:
        bank = tr_s

    # Pairwise squared L2 via matrix multiply
    a2 = np.sum(te_s ** 2, axis=1, keepdims=True)
    b2 = np.sum(bank ** 2, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, a2 + b2 - 2.0 * (te_s @ bank.T))
    part = np.partition(d2, kth=min(k_nn, bank.shape[0] - 1), axis=1)[:, :k_nn]
    d_knn = np.sqrt(np.mean(part, axis=1))
    dz_knn_p95 = float(np.percentile(d_knn, 95))
    return dz_cent_p95, dz_knn_p95


# ---------------------------------------------------------------------------
# Track A & B Runner (Silhouette AE & Cross-Angle AE)
# ---------------------------------------------------------------------------

def run_track_a_or_b(args, splits: dict, meta: pd.DataFrame, qa: pd.DataFrame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.exp_name}] Track={args.track} | Device={device} | img={args.img_size} | z={args.latent_dim}")

    store = BitPackedStore(os.path.join(ROOT, "data"), img_size=args.img_size)
    all_tids = meta.index.tolist()
    is_cross = args.track == "track_b_cross_angle"
    offsets = [float(x) for x in args.offsets.split(",")] if is_cross else []
    in_ch = len(offsets) if is_cross else 1

    # Store per-fold scores for multiple error definitions + V3 feature vectors
    score_keys = ["e_std", "e_bnd", "e_tip_l1", "e_tip_patch_max", "e_tip_bnd_l1"]
    fold_scores_by_key = {sk: [] for sk in score_keys}
    fold_scores_top5 = {sk: [] for sk in score_keys}
    fold_feats_recon_latent = []
    fold_feats_plus_dsi = []
    angular_profiles = {}

    for fold_obj in splits["folds"]:
        fidx = fold_obj["fold"]
        t_f0 = time.time()
        set_seed(args.seed + fidx)

        tr_tids = fold_obj["ae_train_normal"]
        if is_cross:
            tr_ds = CrossAngleDataset(store, tr_tids, offsets, stride=args.train_stride, hflip=args.hflip)
        else:
            tr_ds = SingleFrameDataset(store, tr_tids, stride=args.train_stride, hflip=args.hflip, jitter_px=args.jitter_px)

        tr_loader = DataLoader(
            tr_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )

        model = SilhouetteConvAE(
            in_channels=in_ch,
            out_channels=1,
            img_size=args.img_size,
            base_ch=args.base_ch,
            latent_dim=args.latent_dim,
            dropout=args.dropout,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        model.train()
        for ep in range(1, args.epochs + 1):
            ep_loss = 0.0
            n_b = 0
            for batch in tr_loader:
                if is_cross:
                    x_in, target = batch
                    x_in = x_in.to(device, non_blocking=True)
                    target = target.to(device, non_blocking=True)
                else:
                    target = batch.to(device, non_blocking=True)
                    x_in = corrupt_silhouette_batch(target, p_corrupt=args.corrupt_p)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits, _ = model(x_in)
                    loss = bce_dice_loss_per_sample(
                        logits,
                        target,
                        lam=args.lam,
                        use_boundary_weight=(args.loss_type == "boundary_bce_dice"),
                        boundary_radius=args.boundary_radius,
                        boundary_boost=args.boundary_boost,
                        tip_boost=args.tip_boost,
                    ).mean()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()
            if ep in (1, args.epochs // 2, args.epochs):
                print(f"  Fold {fidx} | Ep {ep:3d}/{args.epochs} | train_loss={ep_loss / max(1, n_b):.5f} ({time.time() - t_f0:.1f}s)")

        # Freeze model & evaluate ALL 115 tools (strictly tool-by-tool, no leakage)
        model.eval()
        tool_latents = {}
        tool_aggs = {}

        with torch.no_grad():
            for tid in all_tids:
                if is_cross:
                    ev_ds = CrossAngleDataset(store, [tid], offsets, stride=args.eval_stride, hflip=False)
                else:
                    ev_ds = SingleFrameDataset(store, [tid], stride=args.eval_stride, hflip=False)
                ev_loader = DataLoader(ev_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)

                z_list = []
                err_lists = {sk: [] for sk in score_keys}
                for batch in ev_loader:
                    if is_cross:
                        x_in, target = batch
                        x_in = x_in.to(device)
                        target = target.to(device)
                    else:
                        target = batch.to(device)
                        x_in = target  # clean mask at evaluation time!
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        logits, z = model(x_in)
                        em = compute_frame_error_metrics(
                            logits.float(), target.float(), lam=args.lam, boundary_radius=args.boundary_radius
                        )
                    z_list.append(z.float().cpu().numpy())
                    for sk in score_keys:
                        err_lists[sk].append(em[sk].cpu().numpy())

                tool_latents[tid] = np.concatenate(z_list, axis=0)
                tool_aggs[tid] = {}
                for sk in score_keys:
                    arr = np.concatenate(err_lists[sk], axis=0)
                    tool_aggs[tid][sk] = aggregate_frame_scores(arr)
                    # Save angular profile for outer-test tools (and supplementary) for paper Figure 2
                    if sk == args.primary_score and (
                        tid in fold_obj["test_all"] or tid in splits["supplementary"]["worn"] + splits["supplementary"]["deposit"]
                    ):
                        angs_sub = store.tool_angles[tid][::args.eval_stride]
                        angular_profiles[tid] = {
                            "fold": fidx,
                            "angles": [round(float(a), 2) for a in angs_sub],
                            "errors": [round(float(e), 6) for e in arr],
                        }

        # Fit normal latent reference STRICTLY on ae_train_normal
        train_z_all = np.vstack([tool_latents[t] for t in tr_tids])

        s_maps = {sk: {} for sk in score_keys}
        s_top5_maps = {sk: {} for sk in score_keys}
        f_rl_map = {}
        f_dsi_map = {}

        for tid in all_tids:
            dz_cent, dz_knn = compute_latent_distances(train_z_all, tool_latents[tid], k_nn=5)
            for sk in score_keys:
                s_maps[sk][tid] = tool_aggs[tid][sk]["p95"]
                s_top5_maps[sk][tid] = tool_aggs[tid][sk]["top5_mean"]

            prim = tool_aggs[tid][args.primary_score]
            bnd = tool_aggs[tid]["e_bnd"]
            pm = tool_aggs[tid]["e_tip_patch_max"]
            tb = tool_aggs[tid]["e_tip_bnd_l1"]
            # V3 feature vector (Eq. 12: mean, P95, max, std, tip-boundary, patch-max, dz_centroid, dz_knn)
            v_rl = np.array([
                prim["mean"], prim["p95"], prim["max"], prim["std"],
                bnd["p95"], tb["p95"], pm["p95"], dz_cent, dz_knn,
            ], dtype=float)
            dsi_max = np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_max"])))
            dsi_mean = np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_mean"])))
            f_rl_map[tid] = v_rl
            f_dsi_map[tid] = np.r_[v_rl, dsi_mean, dsi_max]

        for sk in score_keys:
            fold_scores_by_key[sk].append(s_maps[sk])
            fold_scores_top5[sk].append(s_top5_maps[sk])
        fold_feats_recon_latent.append(f_rl_map)
        fold_feats_plus_dsi.append(f_dsi_map)

        print(f"  Fold {fidx} evaluated in {time.time() - t_f0:.1f}s")

    # Evaluate primary score + ablations via locked protocol.py
    meta_csv = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
    splits_path = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")

    res_main = evaluate_outer_5fold(
        splits_path, meta_csv,
        fold_scores_by_key[args.primary_score],
        fold_feats_recon_latent,
    )
    res_plus_dsi = evaluate_outer_5fold(
        splits_path, meta_csv,
        fold_scores_by_key[args.primary_score],
        fold_feats_plus_dsi,
    )
    score_ablations = {}
    for sk in score_keys:
        r_p95 = evaluate_outer_5fold(splits_path, meta_csv, fold_scores_by_key[sk], None)
        r_top5 = evaluate_outer_5fold(splits_path, meta_csv, fold_scores_top5[sk], None)
        score_ablations[f"{sk}_p95"] = r_p95["summary"]
        score_ablations[f"{sk}_top5"] = r_top5["summary"]

    payload = {
        "exp_name": args.exp_name,
        "config": vars(args),
        "primary_recon_latent": res_main,
        "primary_plus_dsi_v3": res_plus_dsi["summary"]["V3"],
        "score_ablations": score_ablations,
        "angular_profiles_sample": {k: angular_profiles[k] for k in sorted(angular_profiles)[:25]},
    }
    return payload


# ---------------------------------------------------------------------------
# Track C Runner: Circular-Padded 2D Rotational Sinogram Masked-Wedge AE
# ---------------------------------------------------------------------------

def run_track_c_sino(args, splits: dict, meta: pd.DataFrame, qa: pd.DataFrame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.exp_name}] Track C Sinogram Masked-Wedge AE | Device={device}")

    sino_npz = np.load(os.path.join(ROOT, "data/colab_pack/sinograms_5x180x128.npz"))
    sino_all = sino_npz["sinograms"]  # (115, 5, 180, 128)
    tids_list = [str(t) for t in sino_npz["tool_ids"]]
    tid_to_sino = {tid: sino_all[i] for i, tid in enumerate(tids_list)}

    fold_scores = []
    fold_feats = []
    fold_feats_dsi = []

    wedge_w = args.wedge_bins  # e.g., 15 bins = 30 deg

    for fold_obj in splits["folds"]:
        fidx = fold_obj["fold"]
        set_seed(args.seed + fidx)
        tr_tids = fold_obj["ae_train_normal"]

        # Fit channel normalization strictly on training normal tools
        tr_stack = np.stack([tid_to_sino[t] for t in tr_tids], axis=0)  # (N_tr, 5, 180, 128)
        ch_mean = tr_stack.mean(axis=(0, 2, 3), keepdims=True)
        ch_std = tr_stack.std(axis=(0, 2, 3), keepdims=True) + 1e-5

        tr_tensor = torch.from_numpy((tr_stack - ch_mean) / ch_std).float().to(device)

        model = SinogramConvAE(in_channels=5, base_ch=args.base_ch, latent_dim=args.latent_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

        model.train()
        for ep in range(1, args.epochs + 1):
            # Each epoch: 8 random circular shifts + random wedge masks per normal tool!
            ep_loss = 0.0
            for _ in range(8):
                # Circular roll along theta axis (dim=2)
                shifts = torch.randint(0, 180, (len(tr_tids),), device=device)
                x = torch.stack([torch.roll(tr_tensor[i], int(shifts[i].item()), dims=1) for i in range(len(tr_tids))], dim=0)
                # Random horizontal flip of left/right channels (swap ch 0 and 1, negate ch 3, flip tip_y x-axis ch 4)
                if args.hflip:
                    fl = torch.rand(len(tr_tids), device=device) < 0.5
                    for i in range(len(tr_tids)):
                        if fl[i]:
                            x_f = x[i].clone()
                            x_f[0], x_f[1] = x[i, 1], x[i, 0]
                            x_f[3] = -x[i, 3]
                            x_f[4] = torch.flip(x[i, 4], dims=[-1])
                            x[i] = x_f

                x_in = x.clone()
                mask = torch.zeros_like(x[:, :1, :, :])
                for i in range(len(tr_tids)):
                    a0 = int(torch.randint(0, 180, (1,), device=device).item())
                    idxs = [(a0 + d) % 180 for d in range(wedge_w)]
                    x_in[i, :, idxs, :] = 0.0
                    mask[i, :, idxs, :] = 1.0

                opt.zero_grad(set_to_none=True)
                recon, _ = model(x_in)
                # Weighted L1+L2 focusing 4x on masked wedge & lower cutting-head bins (col >= 44)
                w_map = (1.0 + 3.0 * mask)
                w_head = torch.ones_like(w_map)
                w_head[:, :, :, 44:] = 2.0
                wt = w_map * w_head
                loss = (wt * F.smooth_l1_loss(recon, x, reduction="none")).mean()
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
            sched.step()

        # Evaluate ALL 115 tools via sliding masked-wedge inpainting across all 12 wedges (covering full 360 deg!)
        model.eval()
        train_zs = []
        s_fold, f_fold, f_dsi_fold = {}, {}, {}

        with torch.no_grad():
            # Clean latents for normal training tools
            _, z_tr = model(tr_tensor)
            z_tr_np = z_tr.cpu().numpy()

            for tid in tids_list:
                x_np = (tid_to_sino[tid][None, ...] - ch_mean) / ch_std
                x_t = torch.from_numpy(x_np).float().to(device)
                recon_clean, z_clean = model(x_t)

                # Sliding wedge inpainting over 12 non-overlapping 30-deg wedges
                wedge_errs = np.zeros(180, dtype=np.float64)
                n_wedges = 180 // wedge_w
                for w_i in range(n_wedges):
                    a0 = w_i * wedge_w
                    a1 = a0 + wedge_w
                    x_masked = x_t.clone()
                    x_masked[:, :, a0:a1, :] = 0.0
                    rec_w, _ = model(x_masked)
                    # Error inside the masked wedge on cutting-head bins [44:]
                    diff = (rec_w[0, :, a0:a1, 44:] - x_t[0, :, a0:a1, 44:]).abs()  # (5, wedge_w, 84)
                    # Per-angle score: mean + P95 across spatial bins
                    diff_np = diff.mean(dim=0).cpu().numpy()  # (wedge_w, 84)
                    wedge_errs[a0:a1] = 0.5 * diff_np.mean(axis=1) + 0.5 * np.percentile(diff_np, 95, axis=1)

                # Also clean reconstruction error per angle
                diff_c = (recon_clean[0, :, :, 44:] - x_t[0, :, :, 44:]).abs().mean(dim=0).cpu().numpy()
                clean_errs = 0.5 * diff_c.mean(axis=1) + 0.5 * np.percentile(diff_c, 95, axis=1)

                agg_w = aggregate_frame_scores(wedge_errs)
                agg_c = aggregate_frame_scores(clean_errs)
                dz_c, dz_k = compute_latent_distances(z_tr_np, z_clean.cpu().numpy(), k_nn=min(5, len(tr_tids)))

                s_fold[tid] = agg_w["p95"]
                v_base = np.array([
                    agg_w["mean"], agg_w["p95"], agg_w["max"], agg_w["std"],
                    agg_c["mean"], agg_c["p95"], dz_c, dz_k,
                ], dtype=float)
                f_fold[tid] = v_base
                f_dsi_fold[tid] = np.r_[
                    v_base,
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_mean"]))),
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_max"]))),
                ]

        fold_scores.append(s_fold)
        fold_feats.append(f_fold)
        fold_feats_dsi.append(f_dsi_fold)
        print(f"  Fold {fidx} done (last ep loss={ep_loss / 8:.5f})")

    meta_csv = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
    splits_path = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")
    res_main = evaluate_outer_5fold(splits_path, meta_csv, fold_scores, fold_feats)
    res_dsi = evaluate_outer_5fold(splits_path, meta_csv, fold_scores, fold_feats_dsi)
    return {
        "exp_name": args.exp_name,
        "config": vars(args),
        "primary_recon_latent": res_main,
        "primary_plus_dsi_v3": res_dsi["summary"]["V3"],
    }


# ---------------------------------------------------------------------------
# Track G Runner: Circular 1D Blue-Curve Masked-Window Inpainting ConvAE
# ---------------------------------------------------------------------------

def run_track_g_1d_ae(args, splits: dict, meta: pd.DataFrame, qa: pd.DataFrame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.exp_name}] Track G Circular 1D Blue-Curve Masked-Window AE | Device={device}")

    npz = np.load(os.path.join(ROOT, "data/colab_pack/blue_curves_4x360.npz"))
    curves_all = npz["curves"][:, :3, :]  # (115, 3, 360): [right_b10, left_b10, whole_roi]
    tids_list = [str(t) for t in npz["tool_ids"]]

    # Per-tool mean-centering (keep relative % deviation around 1.0 -> scale-invariant across 2mm..20mm!)
    curves_dev = (curves_all - 1.0) * 100.0  # percent deviation from each tool's mean!
    tid_to_c = {tid: curves_dev[i] for i, tid in enumerate(tids_list)}

    win_deg = args.wedge_bins * 2  # e.g. wedge_bins=20 -> 40 deg window
    fold_scores, fold_feats, fold_feats_dsi = [], [], []

    for fold_obj in splits["folds"]:
        fidx = fold_obj["fold"]
        set_seed(args.seed + fidx)
        tr_tids = fold_obj["ae_train_normal"]

        tr_stack = np.stack([tid_to_c[t] for t in tr_tids], axis=0)  # (N_tr, 3, 360)
        ch_std = tr_stack.std(axis=(0, 2), keepdims=True) + 1e-4
        tr_t = torch.from_numpy(tr_stack / ch_std).float().to(device)

        model = BlueCurve1DMaskedAE(in_channels=4, out_channels=3, base_ch=args.base_ch, latent_dim=args.latent_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

        model.train()
        for ep in range(1, args.epochs + 1):
            for _ in range(12):
                # Circular roll along 360 deg + random amplitude jitter + random masked window!
                shifts = torch.randint(0, 360, (len(tr_tids),), device=device)
                x = torch.stack([torch.roll(tr_t[i], int(shifts[i].item()), dims=-1) for i in range(len(tr_tids))], dim=0)
                if args.hflip:
                    fl = torch.rand(len(tr_tids), device=device) < 0.5
                    for i in range(len(tr_tids)):
                        if fl[i]:
                            x[i] = torch.flip(x[i], dims=[-1])
                            x[i, 0], x[i, 1] = x[i, 1].clone(), x[i, 0].clone()
                scale_j = (0.9 + 0.2 * torch.rand((len(tr_tids), 1, 1), device=device))
                x = x * scale_j

                x_masked = x.clone()
                mask = torch.zeros((len(tr_tids), 1, 360), device=device)
                for i in range(len(tr_tids)):
                    a0 = int(torch.randint(0, 360, (1,), device=device).item())
                    idxs = [(a0 + d) % 360 for d in range(win_deg)]
                    x_masked[i, :, idxs] = 0.0
                    mask[i, 0, idxs] = 1.0
                inp = torch.cat([x_masked, mask], dim=1)

                opt.zero_grad(set_to_none=True)
                rec, _ = model(inp)
                wt = 1.0 + 4.0 * mask
                loss = (wt * F.smooth_l1_loss(rec, x, reduction="none")).mean()
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        s_fold, f_fold, f_dsi_fold = {}, {}, {}
        with torch.no_grad():
            z_zero_m = torch.zeros((len(tr_tids), 1, 360), device=device)
            _, z_tr = model(torch.cat([tr_t, z_zero_m], dim=1))
            z_tr_np = z_tr.cpu().numpy()

            step = max(10, win_deg // 2)
            for tid in tids_list:
                x_raw = tid_to_c[tid][None, ...] / ch_std
                x_t = torch.from_numpy(x_raw).float().to(device)
                m0 = torch.zeros((1, 1, 360), device=device)
                rec_c, z_c = model(torch.cat([x_t, m0], dim=1))

                # Sliding masked-window inpainting error (in % deviation units!)
                err_accum = np.zeros(360, dtype=np.float64)
                err_cnt = np.zeros(360, dtype=np.float64)
                for a0 in range(0, 360, step):
                    idxs = [(a0 + d) % 360 for d in range(win_deg)]
                    xm = x_t.clone()
                    mm = torch.zeros((1, 1, 360), device=device)
                    xm[0, :, idxs] = 0.0
                    mm[0, 0, idxs] = 1.0
                    rec_w, _ = model(torch.cat([xm, mm], dim=1))
                    # Focus on right_b10 & left_b10 (ch 0 & 1) in original % units!
                    diff_pct = ((rec_w[0, :2, idxs] - x_t[0, :2, idxs]).cpu().numpy() * ch_std[0, :2, :])
                    e_seg = np.mean(np.abs(diff_pct), axis=0)
                    for p_i, ang_i in enumerate(idxs):
                        err_accum[ang_i] += e_seg[p_i]
                        err_cnt[ang_i] += 1.0
                win_err = err_accum / np.maximum(1.0, err_cnt)

                diff_c = ((rec_c[0, :2, :] - x_t[0, :2, :]).cpu().numpy() * ch_std[0, :2, :])
                clean_err = np.mean(np.abs(diff_c), axis=0)

                agg_w = aggregate_frame_scores(win_err)
                agg_c = aggregate_frame_scores(clean_err)
                dz_c, dz_k = compute_latent_distances(z_tr_np, z_c.cpu().numpy(), k_nn=min(5, len(tr_tids)))

                s_fold[tid] = agg_w["p95"]
                v_base = np.array([
                    np.log1p(agg_w["mean"]), np.log1p(agg_w["p95"]), np.log1p(agg_w["max"]), np.log1p(agg_w["std"]),
                    np.log1p(agg_c["mean"]), np.log1p(agg_c["p95"]), dz_c, dz_k,
                ], dtype=float)
                f_fold[tid] = v_base
                f_dsi_fold[tid] = np.r_[
                    v_base,
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_mean"]))),
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_max"]))),
                ]

        fold_scores.append(s_fold)
        fold_feats.append(f_fold)
        fold_feats_dsi.append(f_dsi_fold)
        print(f"  Fold {fidx} done.")

    meta_csv = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
    splits_path = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")
    res_main = evaluate_outer_5fold(splits_path, meta_csv, fold_scores, fold_feats)
    res_dsi = evaluate_outer_5fold(splits_path, meta_csv, fold_scores, fold_feats_dsi)
    return {
        "exp_name": args.exp_name,
        "config": vars(args),
        "primary_recon_latent": res_main,
        "primary_plus_dsi_v3": res_dsi["summary"]["V3"],
    }


# ---------------------------------------------------------------------------
# Track D Runner: Frozen Pretrained Vision Backbone + kNN Memory Bank (PatchCore-style)
# ---------------------------------------------------------------------------

def mask_to_3ch_geom(m: np.ndarray) -> np.ndarray:
    """Convert binary (H, W) mask to 3-channel geometric image for pretrained backbones:
    ch0: binary silhouette, ch1: signed distance transform (normalized), ch2: boundary contour.
    """
    bw = (m > 0.5).astype(np.uint8)
    dist_in = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform(1 - bw, cv2.DIST_L2, 5)
    sdt = np.clip((dist_in - dist_out) / 40.0, -1.0, 1.0) * 0.5 + 0.5
    kernel = np.ones((5, 5), np.uint8)
    bnd = (cv2.dilate(bw, kernel) - cv2.erode(bw, kernel)).astype(np.float32)
    return np.stack([bw.astype(np.float32), sdt.astype(np.float32), bnd], axis=0)


def run_track_d_patchcore(args, splits: dict, meta: pd.DataFrame, qa: pd.DataFrame):
    import timm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.exp_name}] Track D Frozen Backbone={args.backbone} | Device={device}")

    store = BitPackedStore(os.path.join(ROOT, "data"), img_size=args.img_size)
    all_tids = meta.index.tolist()

    backbone = timm.create_model(
        args.backbone,
        pretrained=True,
        features_only=True,
        out_indices=(2, 3),
    ).to(device).eval()

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    # Extract multi-scale spatial patch maps + global embeddings ONCE per tool (frozen pretrained!)
    tool_global = {}
    tool_patches = {}  # (K_sub, P, C)
    t0 = time.time()
    with torch.no_grad():
        for i, tid in enumerate(all_tids, 1):
            frames = store.get_all_frames(tid)[::args.eval_stride]  # e.g. stride=6 -> ~60 frames/tool
            imgs = np.stack([mask_to_3ch_geom(f) for f in frames], axis=0)
            g_list, p_list = [], []
            bs = 64
            for b0 in range(0, len(imgs), bs):
                x = torch.from_numpy(imgs[b0:b0 + bs]).to(device)
                x = (x - mean_t) / std_t
                feats = backbone(x)
                f2, f3 = feats[0], feats[1]
                # Align f3 to f2 spatial size & pool to 8x8 patch grid
                f2_p = F.adaptive_avg_pool2d(f2, (8, 8))
                f3_p = F.adaptive_avg_pool2d(f3, (8, 8))
                cat = torch.cat([F.normalize(f2_p, dim=1), F.normalize(f3_p, dim=1)], dim=1)  # (B, C, 8, 8)
                # Focus patches on lower cutting head rows 4..7 -> (B, C, 4, 8) -> 32 patches/frame!
                cat_head = cat[:, :, 4:, :].flatten(2).transpose(1, 2)  # (B, 32, C)
                g_emb = F.normalize(cat.mean(dim=(2, 3)), dim=1)
                g_list.append(g_emb.cpu().numpy().astype(np.float32))
                p_list.append(cat_head.cpu().numpy().astype(np.float32))
            tool_global[tid] = np.concatenate(g_list, axis=0)
            tool_patches[tid] = np.concatenate(p_list, axis=0)
            if i % 25 == 0 or i == len(all_tids):
                print(f"  Extracted features [{i}/{len(all_tids)}] ({time.time() - t0:.1f}s)")

    # 5-fold outer CV: build memory bank strictly from ae_train_normal per fold!
    fold_scores = []
    fold_feats = []
    fold_feats_dsi = []

    for fold_obj in splits["folds"]:
        fidx = fold_obj["fold"]
        tr_tids = fold_obj["ae_train_normal"]

        # Patch memory bank (subsample evenly to ~12,000 patches on GPU for exact fast kNN)
        bank_p = np.concatenate([tool_patches[t].reshape(-1, tool_patches[t].shape[-1]) for t in tr_tids], axis=0)
        if len(bank_p) > 12000:
            rng = np.random.default_rng(42 + fidx)
            bank_p = bank_p[rng.choice(len(bank_p), size=12000, replace=False)]
        bank_p_t = torch.from_numpy(bank_p).to(device)
        bank_p_t = F.normalize(bank_p_t, dim=1)

        bank_g = np.concatenate([tool_global[t] for t in tr_tids], axis=0)
        bank_g_t = F.normalize(torch.from_numpy(bank_g).to(device), dim=1)

        s_fold, f_fold, f_dsi_fold = {}, {}, {}
        with torch.no_grad():
            for tid in all_tids:
                # PatchCore score: max-patch kNN cosine distance per frame
                pt = F.normalize(torch.from_numpy(tool_patches[tid]).to(device), dim=-1)  # (K, 32, C)
                k_f, n_p, c_d = pt.shape
                flat = pt.reshape(-1, c_d)
                # Chunked cosine sim to bank
                sims = flat @ bank_p_t.T  # (K*32, 12000)
                top3 = torch.topk(sims, k=3, dim=1).values
                patch_dist = (1.0 - top3.mean(dim=1)).view(k_f, n_p)  # (K, 32)
                # Frame score = top-2 patch mean (robust max patch)
                frame_p = torch.topk(patch_dist, k=2, dim=1).values.mean(dim=1).cpu().numpy()

                # Global kNN cosine distance
                gt = F.normalize(torch.from_numpy(tool_global[tid]).to(device), dim=-1)
                gsim = torch.topk(gt @ bank_g_t.T, k=5, dim=1).values
                frame_g = (1.0 - gsim.mean(dim=1)).cpu().numpy()

                agg_p = aggregate_frame_scores(frame_p)
                agg_g = aggregate_frame_scores(frame_g)
                s_fold[tid] = agg_p["p95"]
                v_base = np.array([
                    agg_p["mean"], agg_p["p95"], agg_p["max"], agg_p["std"],
                    agg_g["mean"], agg_g["p95"], agg_g["max"],
                ], dtype=float)
                f_fold[tid] = v_base
                f_dsi_fold[tid] = np.r_[
                    v_base,
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_mean"]))),
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_max"]))),
                ]

        fold_scores.append(s_fold)
        fold_feats.append(f_fold)
        fold_feats_dsi.append(f_dsi_fold)
        print(f"  Fold {fidx} memory-bank scoring done.")

    meta_csv = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
    splits_path = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")
    res_main = evaluate_outer_5fold(splits_path, meta_csv, fold_scores, fold_feats)
    res_dsi = evaluate_outer_5fold(splits_path, meta_csv, fold_scores, fold_feats_dsi)
    return {
        "exp_name": args.exp_name,
        "config": vars(args),
        "primary_recon_latent": res_main,
        "primary_plus_dsi_v3": res_dsi["summary"]["V3"],
    }


# ---------------------------------------------------------------------------
# Track G Runner: Circular 1D Blue-Curve Masked-Window Inpainting ConvAE
# ---------------------------------------------------------------------------

def run_track_g_1d_ae(args, splits: dict, meta: pd.DataFrame, qa: pd.DataFrame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.exp_name}] Track G Circular 1D Blue-Curve Masked-Window AE | Device={device}")

    npz = np.load(os.path.join(ROOT, "data/colab_pack/blue_curves_4x360.npz"))
    curves_all = npz["curves"][:, :3, :]  # (115, 3, 360): [right_b10, left_b10, whole_roi]
    tids_list = [str(t) for t in npz["tool_ids"]]

    # Per-tool mean-centering (keep relative % deviation around 1.0 -> scale-invariant across 2mm..20mm!)
    curves_dev = (curves_all - 1.0) * 100.0  # percent deviation from each tool's mean!
    tid_to_c = {tid: curves_dev[i] for i, tid in enumerate(tids_list)}

    win_deg = args.wedge_bins * 2  # e.g. wedge_bins=20 -> 40 deg window
    fold_scores, fold_feats, fold_feats_dsi = [], [], []

    for fold_obj in splits["folds"]:
        fidx = fold_obj["fold"]
        set_seed(args.seed + fidx)
        tr_tids = fold_obj["ae_train_normal"]

        tr_stack = np.stack([tid_to_c[t] for t in tr_tids], axis=0)  # (N_tr, 3, 360)
        ch_std = tr_stack.std(axis=(0, 2), keepdims=True) + 1e-4
        tr_t = torch.from_numpy(tr_stack / ch_std).float().to(device)

        model = BlueCurve1DMaskedAE(in_channels=4, out_channels=3, base_ch=args.base_ch, latent_dim=args.latent_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

        model.train()
        for ep in range(1, args.epochs + 1):
            for _ in range(12):
                # Circular roll along 360 deg + random amplitude jitter + random masked window!
                shifts = torch.randint(0, 360, (len(tr_tids),), device=device)
                x = torch.stack([torch.roll(tr_t[i], int(shifts[i].item()), dims=-1) for i in range(len(tr_tids))], dim=0)
                if args.hflip:
                    fl = torch.rand(len(tr_tids), device=device) < 0.5
                    for i in range(len(tr_tids)):
                        if fl[i]:
                            x[i] = torch.flip(x[i], dims=[-1])
                            x[i, 0], x[i, 1] = x[i, 1].clone(), x[i, 0].clone()
                scale_j = (0.9 + 0.2 * torch.rand((len(tr_tids), 1, 1), device=device))
                x = x * scale_j

                x_masked = x.clone()
                mask = torch.zeros((len(tr_tids), 1, 360), device=device)
                for i in range(len(tr_tids)):
                    a0 = int(torch.randint(0, 360, (1,), device=device).item())
                    idxs = [(a0 + d) % 360 for d in range(win_deg)]
                    x_masked[i, :, idxs] = 0.0
                    mask[i, 0, idxs] = 1.0
                inp = torch.cat([x_masked, mask], dim=1)

                opt.zero_grad(set_to_none=True)
                rec, _ = model(inp)
                wt = 1.0 + 4.0 * mask
                loss = (wt * F.smooth_l1_loss(rec, x, reduction="none")).mean()
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        s_fold, f_fold, f_dsi_fold = {}, {}, {}
        with torch.no_grad():
            z_zero_m = torch.zeros((len(tr_tids), 1, 360), device=device)
            _, z_tr = model(torch.cat([tr_t, z_zero_m], dim=1))
            z_tr_np = z_tr.cpu().numpy()

            step = max(10, win_deg // 2)
            for tid in tids_list:
                x_raw = tid_to_c[tid][None, ...] / ch_std
                x_t = torch.from_numpy(x_raw).float().to(device)
                m0 = torch.zeros((1, 1, 360), device=device)
                rec_c, z_c = model(torch.cat([x_t, m0], dim=1))

                # Sliding masked-window inpainting error (in % deviation units!)
                err_accum = np.zeros(360, dtype=np.float64)
                err_cnt = np.zeros(360, dtype=np.float64)
                for a0 in range(0, 360, step):
                    idxs = [(a0 + d) % 360 for d in range(win_deg)]
                    xm = x_t.clone()
                    mm = torch.zeros((1, 1, 360), device=device)
                    xm[0, :, idxs] = 0.0
                    mm[0, 0, idxs] = 1.0
                    rec_w, _ = model(torch.cat([xm, mm], dim=1))
                    # Focus on right_b10 & left_b10 (ch 0 & 1) in original % units!
                    diff_pct = ((rec_w[0, :2, idxs] - x_t[0, :2, idxs]).cpu().numpy() * ch_std[0, :2, :])
                    e_seg = np.mean(np.abs(diff_pct), axis=0)
                    for p_i, ang_i in enumerate(idxs):
                        err_accum[ang_i] += e_seg[p_i]
                        err_cnt[ang_i] += 1.0
                win_err = err_accum / np.maximum(1.0, err_cnt)

                diff_c = ((rec_c[0, :2, :] - x_t[0, :2, :]).cpu().numpy() * ch_std[0, :2, :])
                clean_err = np.mean(np.abs(diff_c), axis=0)

                agg_w = aggregate_frame_scores(win_err)
                agg_c = aggregate_frame_scores(clean_err)
                dz_c, dz_k = compute_latent_distances(z_tr_np, z_c.cpu().numpy(), k_nn=min(5, len(tr_tids)))

                s_fold[tid] = agg_w["p95"]
                v_base = np.array([
                    np.log1p(agg_w["mean"]), np.log1p(agg_w["p95"]), np.log1p(agg_w["max"]), np.log1p(agg_w["std"]),
                    np.log1p(agg_c["mean"]), np.log1p(agg_c["p95"]), dz_c, dz_k,
                ], dtype=float)
                f_fold[tid] = v_base
                f_dsi_fold[tid] = np.r_[
                    v_base,
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_mean"]))),
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_max"]))),
                ]

        fold_scores.append(s_fold)
        fold_feats.append(f_fold)
        fold_feats_dsi.append(f_dsi_fold)
        print(f"  Fold {fidx} done.")

    meta_csv = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
    splits_path = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")
    res_main = evaluate_outer_5fold(splits_path, meta_csv, fold_scores, fold_feats)
    res_dsi = evaluate_outer_5fold(splits_path, meta_csv, fold_scores, fold_feats_dsi)
    return {
        "exp_name": args.exp_name,
        "config": vars(args),
        "primary_recon_latent": res_main,
        "primary_plus_dsi_v3": res_dsi["summary"]["V3"],
    }


def print_summary(payload: dict):
    print(f"\n================ SUMMARY: {payload['exp_name']} ================")
    res = payload["primary_recon_latent"]
    for v, vd in res["summary"].items():
        m105 = vd["all_primary"]
        m96 = vd["geometry_matched"]
        w_r = vd["supplementary"]["worn"]["mean_flagged_rate"]
        d_r = vd["supplementary"]["deposit"]["mean_flagged_rate"]
        print(
            f"  [{v:6s}] CLEAN-84: BalAcc={m105['balanced_accuracy']*100:5.2f}% | "
            f"MacroF1={m105['macro_f1']*100:5.2f}% | Rec={m105['recall']*100:5.1f}% | "
            f"FPR={m105['fpr']*100:5.1f}% | AUC={m105['roc_auc']:.3f} || "
            f"MATCH-75: BalAcc={m96['balanced_accuracy']*100:5.2f}% MF1={m96['macro_f1']*100:5.2f}% || "
            f"worn={w_r*100:3.0f}% dep={d_r*100:3.0f}%"
        )
    if "primary_plus_dsi_v3" in payload:
        m105 = payload["primary_plus_dsi_v3"]["all_primary"]
        m96 = payload["primary_plus_dsi_v3"]["geometry_matched"]
        print(
            f"  [V3+DSI] CLEAN-84: BalAcc={m105['balanced_accuracy']*100:5.2f}% | "
            f"MacroF1={m105['macro_f1']*100:5.2f}% | Rec={m105['recall']*100:5.1f}% | "
            f"FPR={m105['fpr']*100:5.1f}% | AUC={m105['roc_auc']:.3f} || "
            f"MATCH-75: BalAcc={m96['balanced_accuracy']*100:5.2f}% MF1={m96['macro_f1']*100:5.2f}%"
        )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--track", required=True, choices=["track_a_ae", "track_b_cross_angle", "track_c_sino_ae", "track_d_patchcore", "track_g_1d_ae"])
    p.add_argument("--exp_name", required=True)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--base_ch", type=int, default=32)
    p.add_argument("--latent_dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--loss_type", default="boundary_bce_dice", choices=["bce_dice", "boundary_bce_dice"])
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--boundary_radius", type=int, default=5)
    p.add_argument("--boundary_boost", type=float, default=8.0)
    p.add_argument("--tip_boost", type=float, default=2.0)
    p.add_argument("--corrupt_p", type=float, default=0.0)
    p.add_argument("--primary_score", default="e_bnd", choices=["e_std", "e_bnd", "e_tip_l1", "e_tip_patch_max", "e_tip_bnd_l1"])
    p.add_argument("--offsets", default="-15,15,180", help="Angle offsets in degrees for Track B")
    p.add_argument("--wedge_bins", type=int, default=15, help="Masked angular wedge width (bins of 2 deg) for Track C")
    p.add_argument("--backbone", default="resnet50", help="timm backbone for Track D")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--train_stride", type=int, default=2)
    p.add_argument("--eval_stride", type=int, default=2)
    p.add_argument("--hflip", action="store_true", default=True)
    p.add_argument("--jitter_px", type=int, default=4, help="Random horizontal runout jitter (px) during Track A training")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    with open(os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)
    meta = pd.read_csv(os.path.join(ROOT, "data/raw/tool_condition_summary.csv")).set_index("tool_id")
    qa = pd.read_csv(os.path.join(ROOT, "qa/tool_qa_summary.csv")).set_index("tool_id")

    if args.track in ("track_a_ae", "track_b_cross_angle"):
        payload = run_track_a_or_b(args, splits, meta, qa)
    elif args.track == "track_c_sino_ae":
        payload = run_track_c_sino(args, splits, meta, qa)
    elif args.track == "track_d_patchcore":
        payload = run_track_d_patchcore(args, splits, meta, qa)
    elif args.track == "track_g_1d_ae":
        payload = run_track_g_1d_ae(args, splits, meta, qa)
    else:
        raise ValueError(args.track)

    print_summary(payload)
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.exp_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved full experiment result -> {out_path}")


if __name__ == "__main__":
    main()
