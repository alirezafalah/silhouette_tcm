#!/usr/bin/env python3
"""
Batch 2 GPU High-Performance Tracks (targeting >90% Balanced Accuracy & Macro-F1
strictly on splits/outer_5fold_v2_clean84.json via src/eval/protocol.py):

Tracks supported:
  --track sr_patchcore         : Self-Reference Boundary PatchCore (within-tool |dtheta|>=30 deg)
                                 + Cross-Tool Normal-Bank Boundary PatchCore + Dual-Bank Fusion
                                 on 512x512 crops with ConvNeXt-Base or DINOv2 ViT-B/14!
  --track periodic_nf          : Per-Tool Huber/L1-Robust Periodic Neural Field (mathematically
                                 M-periodic decoder that cannot fit isolated tooth fractures;
                                 zero training-geometry bias!)
  --track attention_mil        : Weakly-Supervised Gated Attention-MIL over frozen DINOv2
                                 frame embeddings (+ optional multi-band blue-curve fusion)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.eval.protocol import (
    aggregate_frame_scores,
    classification_metrics,
    evaluate_outer_5fold,
    fit_v2_threshold,
    roc_auc_score_np,
    pr_auc_score_np,
    bootstrap_ci,
)

SPLITS_PATH = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")
META_CSV = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
QA_CSV = os.path.join(ROOT, "qa/tool_qa_summary.csv")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tool_frames_512(tid: str, stride: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Load binary (K, 512, 512) uint8 {0, 1} frames and angles from per_tool_512."""
    p512 = os.path.join(ROOT, f"data/processed/per_tool_512/{tid}.npz")
    if os.path.exists(p512):
        d = np.load(p512)
        pb = d["packbits"][::stride]
        angs = d["angles"][::stride]
        return np.unpackbits(pb, axis=2), angs
    # Fallback to 256 pack if 512 not extracted
    d = np.load(os.path.join(ROOT, "data/colab_pack/crops_256_packbits.npz"))
    tids = [str(t) for t in d["tool_ids"]]
    i = tids.index(tid)
    s, e = int(d["starts"][i]), int(d["ends"][i])
    pb = d["packbits"][s:e:stride]
    angs = d["angles"][s:e:stride]
    return np.unpackbits(pb, axis=2), angs


def mask_to_3ch_geom_and_bnd(m: np.ndarray, out_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert binary mask to:
    - 3-channel geometric tensor (3, out_size, out_size): [binary, signed_distance, boundary]
    - cutting-head boundary mask (out_size, out_size) float32 (rows >= 0.45 * out_size)
    """
    if m.shape[0] != out_size or m.shape[1] != out_size:
        bw = cv2.resize(m, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    else:
        bw = m
    bw = (bw > 0).astype(np.uint8)
    dist_in = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform(1 - bw, cv2.DIST_L2, 5)
    scale = max(20.0, out_size / 8.0)
    sdt = np.clip((dist_in - dist_out) / scale, -1.0, 1.0) * 0.5 + 0.5
    k = max(5, (out_size // 64) | 1)
    kernel = np.ones((k, k), np.uint8)
    bnd = (cv2.dilate(bw, kernel) - cv2.erode(bw, kernel)).astype(np.float32)

    head_bnd = bnd.copy()
    head_bnd[:int(round(0.45 * out_size)), :] = 0.0
    img3 = np.stack([bw.astype(np.float32), sdt.astype(np.float32), bnd], axis=0)
    return img3, head_bnd


# ---------------------------------------------------------------------------
# Track D-SR & D-Cross: Boundary-Masked 512x512 PatchCore (DINOv2 / ConvNeXt)
# ---------------------------------------------------------------------------

def extract_backbone_patch_maps(
    backbone: nn.Module,
    is_vit: bool,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (patch_map: B x C x Gh x Gw, global_emb: B x C)."""
    if is_vit:
        # timm ViT / DINOv2 forward_features -> (B, N_prefix + Gh*Gw, C)
        feats = backbone.forward_features(x)
        n_prefix = getattr(backbone, "num_prefix_tokens", 1)
        patch_tok = feats[:, n_prefix:, :]  # (B, N_p, C)
        b, n_p, c = patch_tok.shape
        g = int(round(n_p ** 0.5))
        pmap = patch_tok.transpose(1, 2).reshape(b, c, g, g)
        g_emb = feats[:, 0, :] if n_prefix >= 1 else patch_tok.mean(dim=1)
        return F.normalize(pmap, dim=1), F.normalize(g_emb, dim=1)
    else:
        feats = backbone(x)
        f2, f3 = feats[0], feats[1]
        # Upsample f3 to f2 spatial resolution (typically 16x16 or 32x32 on 512x512!)
        gh, gw = min(24, f2.shape[-2]), min(24, f2.shape[-1])
        f2_p = F.adaptive_avg_pool2d(f2, (gh, gw))
        f3_p = F.adaptive_avg_pool2d(f3, (gh, gw))
        pmap = torch.cat([F.normalize(f2_p, dim=1), F.normalize(f3_p, dim=1)], dim=1)
        pmap = F.normalize(pmap, dim=1)
        g_emb = F.normalize(pmap.mean(dim=(2, 3)), dim=1)
        return pmap, g_emb


def run_sr_patchcore(args, splits: dict, meta: pd.DataFrame, qa: pd.DataFrame):
    import timm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_vit = "vit" in args.backbone.lower() or "dinov2" in args.backbone.lower()
    in_size = 518 if "patch14" in args.backbone.lower() else args.img_size

    print(f"[{args.exp_name}] SR-PatchCore + Cross-PatchCore | backbone={args.backbone} | in_size={in_size} | stride={args.eval_stride} | device={device}", flush=True)

    if is_vit:
        backbone = timm.create_model(args.backbone, pretrained=True, num_classes=0, img_size=in_size).to(device).eval()
    else:
        backbone = timm.create_model(args.backbone, pretrained=True, features_only=True, out_indices=(2, 3)).to(device).eval()

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    all_tids = meta.index.tolist()
    tool_bnd_patches: Dict[str, List[np.ndarray]] = {}  # tid -> list of (N_bnd_k, C) float16
    tool_angles: Dict[str, np.ndarray] = {}
    tool_globals: Dict[str, np.ndarray] = {}  # tid -> (K, C) float32 (also cached for Track H MIL!)

    sr_scores_p95: Dict[str, float] = {}
    sr_scores_max: Dict[str, float] = {}
    sr_feats_map: Dict[str, np.ndarray] = {}

    t0 = time.time()
    with torch.no_grad():
        for idx_t, tid in enumerate(all_tids, 1):
            frames, angs = load_tool_frames_512(tid, stride=args.eval_stride)
            tool_angles[tid] = angs
            n_k = len(frames)

            # Build 3-ch geom images & cutting-head boundary masks
            imgs = np.empty((n_k, 3, in_size, in_size), dtype=np.float32)
            hbnds = np.empty((n_k, in_size, in_size), dtype=np.float32)
            for k in range(n_k):
                imgs[k], hbnds[k] = mask_to_3ch_geom_and_bnd(frames[k], in_size)

            # Forward through frozen backbone in mini-batches
            pmaps_list, g_list = [], []
            bs = 16 if in_size >= 512 else 32
            for b0 in range(0, n_k, bs):
                xb = torch.from_numpy(imgs[b0:b0 + bs]).to(device)
                xb = (xb - mean_t) / std_t
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pmap, g_emb = extract_backbone_patch_maps(backbone, is_vit, xb)
                pmaps_list.append(pmap.float().cpu())
                g_list.append(g_emb.float().cpu().numpy())

            pmaps_all = torch.cat(pmaps_list, dim=0)  # (K, C, Gh, Gw)
            tool_globals[tid] = np.concatenate(g_list, axis=0).astype(np.float32)
            gh, gw = pmaps_all.shape[-2], pmaps_all.shape[-1]

            # Downsample cutting-head boundary mask to (K, Gh, Gw) to select ONLY boundary patches!
            hb_t = torch.from_numpy(hbnds).unsqueeze(1)  # (K, 1, H, W)
            bnd_grid = F.adaptive_max_pool2d(hb_t, (gh, gw)).squeeze(1) > 0.2  # (K, Gh, Gw) bool

            # Collect per-frame cutting-head boundary patches + run Self-Reference scoring right on GPU!
            frame_patch_list = []
            frame_patch_counts = []
            for k in range(n_k):
                mask_k = bnd_grid[k].reshape(-1)  # (Gh*Gw,)
                flat_k = pmaps_all[k].flatten(1).transpose(0, 1)  # (Gh*Gw, C)
                if mask_k.sum() < 4:
                    # Fallback to bottom half if somehow empty
                    sel = flat_k[flat_k.shape[0] // 2:]
                else:
                    sel = flat_k[mask_k]
                frame_patch_list.append(sel)
                frame_patch_counts.append(sel.shape[0])

            tool_bnd_patches[tid] = [p.numpy().astype(np.float16) for p in frame_patch_list]

            # SELF-REFERENCE BOUNDARY PATCHCORE:
            # Compare every boundary patch of frame k against ALL boundary patches of frames j
            # of the SAME tool with circular angular distance >= min_ang_sep (e.g. 30 deg)!
            all_p_gpu = F.normalize(torch.cat(frame_patch_list, dim=0).to(device), dim=-1)  # (N_tot, C)
            frame_ids_gpu = torch.cat([
                torch.full((cnt,), k, dtype=torch.long, device=device)
                for k, cnt in enumerate(frame_patch_counts)
            ])
            angs_gpu = torch.from_numpy(angs.astype(np.float32)).to(device)
            # Pairwise angular separation matrix (K, K)
            da = torch.abs(angs_gpu[:, None] - angs_gpu[None, :])
            da = torch.minimum(da, 360.0 - da)
            valid_frame_pair = da >= float(args.min_ang_sep)  # (K, K)

            # Compute cosine similarity matrix in chunks to keep VRAM low
            sr_frame_top3 = np.zeros(n_k, dtype=np.float64)
            sr_frame_top1 = np.zeros(n_k, dtype=np.float64)
            sr_frame_mean = np.zeros(n_k, dtype=np.float64)

            offsets = np.cumsum([0] + frame_patch_counts)
            for k in range(n_k):
                p_k = all_p_gpu[offsets[k]:offsets[k + 1]]  # (Nk, C)
                valid_f = valid_frame_pair[k]  # (K,)
                bank_mask = valid_f[frame_ids_gpu]  # (N_tot,)
                bank_k = all_p_gpu[bank_mask]  # (Nb, C)
                if bank_k.shape[0] < 5:
                    continue
                sims = p_k @ bank_k.T  # (Nk, Nb)
                top_k = torch.topk(sims, k=min(3, bank_k.shape[0]), dim=1).values
                p_dist = 1.0 - top_k.mean(dim=1)  # (Nk,)
                sr_frame_top1[k] = float(p_dist.max().item())
                k3 = min(3, p_dist.numel())
                sr_frame_top3[k] = float(torch.topk(p_dist, k=k3).values.mean().item())
                sr_frame_mean[k] = float(p_dist.mean().item())

            agg3 = aggregate_frame_scores(sr_frame_top3)
            agg1 = aggregate_frame_scores(sr_frame_top1)
            aggm = aggregate_frame_scores(sr_frame_mean)
            sr_scores_p95[tid] = agg3["p95"]
            sr_scores_max[tid] = agg1["p95"]
            sr_feats_map[tid] = np.array([
                agg3["mean"], agg3["p95"], agg3["max"], agg3["std"], agg3["top5_mean"],
                agg1["p95"], agg1["max"], aggm["p95"],
            ], dtype=float)

            if idx_t % 20 == 0 or idx_t == len(all_tids):
                print(f"  [{idx_t:3d}/{len(all_tids)}] {tid} ({meta.loc[tid, 'condition'][:4]}) SR_p95={agg3['p95']:.4f} ({time.time() - t0:.1f}s)", flush=True)

    # Save global embeddings cache for Track H MIL!
    if args.save_emb_cache:
        emb_out = os.path.join(ROOT, f"data/processed/emb_{args.exp_name}.npz")
        os.makedirs(os.path.dirname(emb_out), exist_ok=True)
        np.savez_compressed(emb_out, **{tid: tool_globals[tid] for tid in all_tids})
        print(f"Saved frame embeddings cache -> {emb_out}", flush=True)

    # Evaluate Self-Reference PatchCore (100% zero-training-labels, zero geometry bias!)
    res_sr = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [sr_scores_p95] * 5, [sr_feats_map] * 5)

    # Now also evaluate CROSS-TOOL Normal-Bank Boundary PatchCore + DUAL-BANK (SR + Cross + optional DSI)!
    print("Running 5-fold Cross-Tool Normal-Bank + Dual-Bank Boundary PatchCore...", flush=True)
    fold_cross_scores = []
    fold_cross_feats = []
    fold_dual_feats = []
    fold_dual_dsi_feats = []

    for fold_obj in splits["folds"]:
        fidx = fold_obj["fold"]
        tr_tids = fold_obj["ae_train_normal"]

        # Subsample cutting-head boundary patches from normal training tools -> ~20,000 patches on GPU
        bank_list = [np.vstack(tool_bnd_patches[t]).astype(np.float32) for t in tr_tids]
        bank_all = np.vstack(bank_list)
        if len(bank_all) > 20000:
            rng = np.random.default_rng(42 + fidx)
            bank_all = bank_all[rng.choice(len(bank_all), size=20000, replace=False)]
        bank_t = F.normalize(torch.from_numpy(bank_all).to(device), dim=-1)

        s_c, f_c, f_dual, f_dual_dsi = {}, {}, {}, {}
        with torch.no_grad():
            for tid in all_tids:
                f_top3 = []
                f_top1 = []
                for p_np in tool_bnd_patches[tid]:
                    pt = F.normalize(torch.from_numpy(p_np.astype(np.float32)).to(device), dim=-1)
                    sims = pt @ bank_t.T
                    top3_sim = torch.topk(sims, k=3, dim=1).values.mean(dim=1)
                    d_p = 1.0 - top3_sim
                    f_top1.append(float(d_p.max().item()))
                    f_top3.append(float(torch.topk(d_p, k=min(3, d_p.numel())).values.mean().item()))
                agg_c3 = aggregate_frame_scores(np.array(f_top3))
                agg_c1 = aggregate_frame_scores(np.array(f_top1))
                s_c[tid] = agg_c3["p95"]
                vc = np.array([agg_c3["mean"], agg_c3["p95"], agg_c3["max"], agg_c3["std"], agg_c1["p95"]], dtype=float)
                f_c[tid] = vc
                v_dual = np.r_[sr_feats_map[tid], vc]
                f_dual[tid] = v_dual
                f_dual_dsi[tid] = np.r_[
                    v_dual,
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_mean"]))),
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_max"]))),
                ]
        fold_cross_scores.append(s_c)
        fold_cross_feats.append(f_c)
        fold_dual_feats.append(f_dual)
        fold_dual_dsi_feats.append(f_dual_dsi)

    res_cross = evaluate_outer_5fold(SPLITS_PATH, META_CSV, fold_cross_scores, fold_cross_feats)
    res_dual = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [sr_scores_p95] * 5, fold_dual_feats)
    res_dual_dsi = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [sr_scores_p95] * 5, fold_dual_dsi_feats)

    def _print_block(tag, res_obj):
        print(f"\n--- {tag} ---")
        for v, vd in res_obj["summary"].items():
            m = vd["all_primary"]
            m75 = vd["geometry_matched"]
            w = vd["supplementary"]["worn"]["mean_flagged_rate"] * 100
            dep = vd["supplementary"]["deposit"]["mean_flagged_rate"] * 100
            print(
                f"  [{v:6s}] CLEAN-84: BalAcc={m['balanced_accuracy']*100:5.2f}% | MF1={m['macro_f1']*100:5.2f}% | "
                f"Rec={m['recall']*100:5.1f}% | FPR={m['fpr']*100:5.1f}% | AUC={m['roc_auc']:.3f} | PR={m['pr_auc']:.3f} || "
                f"MATCH-75: BalAcc={m75['balanced_accuracy']*100:5.2f}% MF1={m75['macro_f1']*100:5.2f}% || worn={w:3.0f}% dep={dep:3.0f}%"
            )

    _print_block(f"{args.exp_name} :: SELF-REFERENCE PATCHCORE (zero training labels!)", res_sr)
    _print_block(f"{args.exp_name} :: CROSS-TOOL BOUNDARY PATCHCORE", res_cross)
    _print_block(f"{args.exp_name} :: DUAL-BANK (SR + CROSS) V3", res_dual)
    _print_block(f"{args.exp_name} :: DUAL-BANK + DSI V3", res_dual_dsi)

    return {
        "exp_name": args.exp_name,
        "config": vars(args),
        "primary_recon_latent": res_sr,
        "cross_tool_patchcore": res_cross["summary"],
        "dual_bank_v3": res_dual["summary"]["V3"],
        "primary_plus_dsi_v3": res_dual_dsi["summary"]["V3"],
    }


# ---------------------------------------------------------------------------
# Track B2: Per-Tool Huber-Robust Periodic Neural Field (2D Cutting Head)
# ---------------------------------------------------------------------------

class PeriodicSilhouetteField(nn.Module):
    """
    Maps M-periodic angular Fourier features [cos(k*M*theta), sin(k*M*theta)] (k=1..H)
    to a 2D cutting-head mask (128x128). Because the input is strictly 360/M-periodic,
    it CANNOT represent a 1-tooth fracture when trained with robust Huber/L1 loss!
    """

    def __init__(self, n_harmonics: int = 6):
        super().__init__()
        self.n_harmonics = n_harmonics
        in_d = 2 * n_harmonics
        self.fc = nn.Sequential(
            nn.Linear(in_d, 128), nn.SiLU(True),
            nn.Linear(128, 64 * 8 * 8), nn.SiLU(True),
        )
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 16
            nn.Conv2d(64, 48, 3, padding=1), nn.SiLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 32
            nn.Conv2d(48, 32, 3, padding=1), nn.SiLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 64
            nn.Conv2d(32, 16, 3, padding=1), nn.SiLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 128
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, fourier_feat: torch.Tensor) -> torch.Tensor:
        h = self.fc(fourier_feat).view(-1, 64, 8, 8)
        return self.dec(h)


def make_periodic_features(angles_deg: np.ndarray, order_M: int, n_harmonics: int = 6) -> np.ndarray:
    rad = np.deg2rad(angles_deg * float(order_M))
    feats = []
    for k in range(1, n_harmonics + 1):
        feats.append(np.cos(k * rad))
        feats.append(np.sin(k * rad))
    return np.stack(feats, axis=1).astype(np.float32)


def run_periodic_nf(args, splits: dict, meta: pd.DataFrame, qa: pd.DataFrame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.exp_name}] Track B2 Per-Tool Huber-Robust Periodic Neural Field | device={device}", flush=True)

    d256 = np.load(os.path.join(ROOT, "data/colab_pack/crops_256_packbits.npz"))
    tids_all = [str(t) for t in d256["tool_ids"]]
    starts, ends = d256["starts"], d256["ends"]
    pb_all, ang_all = d256["packbits"], d256["angles"]

    s_p95, f_map, f_dsi_map = {}, {}, {}
    t0 = time.time()

    for i, tid in enumerate(tids_all):
        fl = int(meta.loc[tid, "flute_number"])
        # Use flutes as strict periodic order M (for paired 4/6/8-flute, test both fl and fl//2?
        # Using fl tests strict N-fold symmetry; taking min median error over divisors of fl >= 2 handles 2+2!)
        pb = pb_all[int(starts[i]):int(ends[i]):4]  # ~90 frames
        angs = ang_all[int(starts[i]):int(ends[i]):4]
        masks_256 = np.unpackbits(pb, axis=2).astype(np.float32)  # (K, 256, 256)
        # Focus strictly on lower cutting head: rows 112..256 resized to 128x128!
        head_t = F.interpolate(
            torch.from_numpy(masks_256[:, 112:, :]).unsqueeze(1).to(device),
            size=(128, 128),
            mode="nearest",
        )  # (K, 1, 128, 128)
        head_area = head_t.sum(dim=(1, 2, 3)).clamp(min=50.0)

        # Evaluate order M = fl (and if paired even >= 4, also compare M=2 or fl//2; take M=fl for strict fracture catch!)
        # Actually, remember paired 2+2 fractured tools like tool009 had BOTH opposite flutes broken -> M=fl catches them!
        M = max(2, fl)
        ff = torch.from_numpy(make_periodic_features(angs, M, n_harmonics=6)).to(device)

        set_seed(args.seed)
        model = PeriodicSilhouetteField(n_harmonics=6).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=4e-3)

        # Robust Huber/L1 training on sigmoid probs -> intact flutes outvote 1 broken flute!
        for _ in range(args.epochs):
            opt.zero_grad(set_to_none=True)
            logits = model(ff)
            probs = torch.sigmoid(logits)
            # L1 loss is robust to 1-flute outlier (median estimator instead of mean!)
            loss = F.l1_loss(probs, head_t) + 0.15 * F.binary_cross_entropy_with_logits(logits, head_t)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(ff))
            resid = (head_t - probs).abs()  # (K, 1, 128, 128)
            # Relative residual normalized by head area
            e_l1 = (resid.sum(dim=(1, 2, 3)) / head_area).cpu().numpy()
            # Localized 7x7 patch max residual (pinpoints localized tooth chips!)
            pm = F.avg_pool2d(resid, kernel_size=7, stride=2).amax(dim=(1, 2, 3)).cpu().numpy()
            # Tip-bottom 48 rows L1
            e_tip = resid[:, :, 80:, :].mean(dim=(1, 2, 3)).cpu().numpy()

        agg_l1 = aggregate_frame_scores(e_l1)
        agg_pm = aggregate_frame_scores(pm)
        agg_tip = aggregate_frame_scores(e_tip)

        # Primary score: P95 localized residual + area-normalized L1
        s_p95[tid] = float(0.6 * agg_l1["p95"] + 0.4 * agg_pm["p95"])
        v = np.array([
            agg_l1["mean"], agg_l1["p95"], agg_l1["max"], agg_l1["std"],
            agg_pm["mean"], agg_pm["p95"], agg_pm["max"],
            agg_tip["p95"], agg_tip["max"],
        ], dtype=float)
        f_map[tid] = v
        f_dsi_map[tid] = np.r_[
            v,
            np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_mean"]))),
            np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_max"]))),
        ]
        if (i + 1) % 25 == 0 or (i + 1) == len(tids_all):
            print(f"  [{i+1:3d}/{len(tids_all)}] {tid} (M={M}, {meta.loc[tid,'condition'][:4]}) score={s_p95[tid]:.4f} ({time.time()-t0:.1f}s)", flush=True)

    res = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_p95] * 5, [f_map] * 5)
    res_dsi = evaluate_outer_5fold(SPLITS_PATH, META_CSV, [s_p95] * 5, [f_dsi_map] * 5)

    print(f"\n================ SUMMARY: {args.exp_name} ================")
    for v, vd in res["summary"].items():
        m = vd["all_primary"]
        m75 = vd["geometry_matched"]
        print(
            f"  [{v:6s}] CLEAN-84: BalAcc={m['balanced_accuracy']*100:5.2f}% | MF1={m['macro_f1']*100:5.2f}% | "
            f"Rec={m['recall']*100:5.1f}% | FPR={m['fpr']*100:5.1f}% | AUC={m['roc_auc']:.3f} | PR={m['pr_auc']:.3f} || "
            f"MATCH-75: BalAcc={m75['balanced_accuracy']*100:5.2f}%"
        )
    md = res_dsi["summary"]["V3"]["all_primary"]
    print(
        f"  [V3+DSI] CLEAN-84: BalAcc={md['balanced_accuracy']*100:5.2f}% | MF1={md['macro_f1']*100:5.2f}% | "
        f"Rec={md['recall']*100:5.1f}% | FPR={md['fpr']*100:5.1f}% | AUC={md['roc_auc']:.3f}"
    )

    return {
        "exp_name": args.exp_name,
        "config": vars(args),
        "primary_recon_latent": res,
        "primary_plus_dsi_v3": res_dsi["summary"]["V3"],
    }


# ---------------------------------------------------------------------------
# Track H: Weakly-Supervised Gated Attention-MIL over Frozen DINOv2 Embeddings
# ---------------------------------------------------------------------------

class GatedAttentionMIL(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.SiLU(True),
            nn.Dropout(dropout),
        )
        self.att_V = nn.Linear(hid_dim, hid_dim // 2)
        self.att_U = nn.Linear(hid_dim, hid_dim // 2)
        self.att_w = nn.Linear(hid_dim // 2, 1)
        self.cls = nn.Linear(hid_dim, 1)

    def forward(self, bag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # bag: (K, in_dim) -> scalar logit, attention weights (K,)
        h = self.proj(bag)
        a = self.att_w(torch.tanh(self.att_V(h)) * torch.sigmoid(self.att_U(h))).squeeze(-1)
        alpha = F.softmax(a, dim=0)
        z_bag = torch.sum(alpha.unsqueeze(-1) * h, dim=0)
        logit = self.cls(z_bag).squeeze(-1)
        return logit, alpha


def _extract_embeddings_on_the_fly(backbone_name: str, img_size: int, eval_stride: int, all_tids: list, device: torch.device) -> dict:
    """Fast standalone global embedding extractor when emb cache is not on disk."""
    import timm
    is_vit = "vit" in backbone_name.lower() or "dinov2" in backbone_name.lower()
    in_size = 518 if ("dinov2" in backbone_name.lower() and img_size >= 500) else img_size
    if is_vit:
        backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, img_size=in_size).to(device).eval()
    else:
        backbone = timm.create_model(backbone_name, pretrained=True, features_only=True, out_indices=(2, 3)).to(device).eval()

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    t0 = time.time()
    embs = {}
    with torch.no_grad():
        for idx_t, tid in enumerate(all_tids, 1):
            frames, _ = load_tool_frames_512(tid, stride=eval_stride)
            n_k = len(frames)
            imgs = np.empty((n_k, 3, in_size, in_size), dtype=np.float32)
            for k in range(n_k):
                imgs[k], _ = mask_to_3ch_geom_and_bnd(frames[k], in_size)
            g_list = []
            bs = 16 if in_size >= 512 else 64
            for b0 in range(0, n_k, bs):
                xb = torch.from_numpy(imgs[b0:b0 + bs]).to(device)
                xb = (xb - mean_t) / std_t
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    _, g_emb = extract_backbone_patch_maps(backbone, is_vit, xb)
                g_list.append(g_emb.float().cpu().numpy())
            embs[tid] = np.concatenate(g_list, axis=0).astype(np.float32)
            if idx_t % 25 == 0 or idx_t == len(all_tids):
                print(f"  [MIL Emb Extract {idx_t:3d}/{len(all_tids)}] {tid} ({time.time() - t0:.1f}s)", flush=True)
    return embs


def run_attention_mil(args, splits: dict, meta: pd.DataFrame, qa: pd.DataFrame):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_tids = meta.index.tolist()
    emb_path = os.path.join(ROOT, f"data/processed/emb_{args.emb_source}.npz")
    if os.path.exists(emb_path):
        print(f"[{args.exp_name}] Track H Gated Attention-MIL loading cached {emb_path} | device={device}", flush=True)
        emb_npz = np.load(emb_path)
        embs = {tid: emb_npz[tid].astype(np.float32) for tid in all_tids}
    else:
        print(f"[{args.exp_name}] Cache not found; extracting embeddings on-the-fly with {args.backbone} @ {args.img_size}px (stride={args.eval_stride})...", flush=True)
        embs = _extract_embeddings_on_the_fly(args.backbone, args.img_size, args.eval_stride, all_tids, device)
        os.makedirs(os.path.dirname(emb_path), exist_ok=True)
        np.savez_compressed(emb_path, **embs)
        print(f"Saved frame embeddings cache -> {emb_path}", flush=True)
    in_dim = next(iter(embs.values())).shape[1]

    # Note: Attention-MIL is supervised at the tool level on the outer-dev set
    # (ae_train_normal + val_normal vs val_fractured) with inner validation threshold calibration!
    fold_probs = []
    fold_feats_pure = []
    fold_feats_dsi = []

    for fold_obj in splits["folds"]:
        fidx = fold_obj["fold"]
        set_seed(args.seed + fidx)

        # Fit strictly on ae_train_normal + 75% of val_fractured; hold out val_normal + 25% val_fractured for early stopping & V2/V3!
        dev_n_train = fold_obj["ae_train_normal"]
        dev_n_val = fold_obj["val_normal"]
        rng = np.random.default_rng(100 + fidx)
        vf = list(fold_obj["val_fractured"])
        rng.shuffle(vf)
        n_vf_val = max(8, len(vf) // 4)
        dev_f_val = vf[:n_vf_val]
        dev_f_train = vf[n_vf_val:]

        # Standardize embeddings strictly on outer-dev training tools
        tr_all_emb = np.vstack([embs[t] for t in dev_n_train + dev_f_train])
        mu = tr_all_emb.mean(axis=0, keepdims=True)
        sd = tr_all_emb.std(axis=0, keepdims=True) + 1e-5

        def get_bag(tid: str) -> torch.Tensor:
            x = (embs[tid] - mu) / sd
            # Append per-frame deviation from this tool's own mean embedding! (Captures angular anomalies!)
            x_dev = x - x.mean(axis=0, keepdims=True)
            return torch.from_numpy(np.hstack([x, x_dev])).float().to(device)

        model = GatedAttentionMIL(in_dim=in_dim * 2, hid_dim=128, dropout=0.3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
        pos_weight = torch.tensor([len(dev_n_train) / max(1, len(dev_f_train))], dtype=torch.float32, device=device)

        best_auc = -1.0
        best_state = None
        train_items = [(t, 0.0) for t in dev_n_train] + [(t, 1.0) for t in dev_f_train]
        val_items = [(t, 0.0) for t in dev_n_val] + [(t, 1.0) for t in dev_f_val]

        for ep in range(1, args.epochs + 1):
            model.train()
            rng.shuffle(train_items)
            for tid, y in train_items:
                opt.zero_grad(set_to_none=True)
                bag = get_bag(tid)
                # Random bag subsampling (instance dropout) for regularization
                if bag.shape[0] > 32:
                    idx = torch.randperm(bag.shape[0], device=device)[:max(32, int(0.75 * bag.shape[0]))]
                    bag = bag[idx]
                logit, _ = model(bag)
                yt = torch.tensor([y], dtype=torch.float32, device=device)
                loss = F.binary_cross_entropy_with_logits(logit.reshape(1), yt, pos_weight=pos_weight)
                loss.backward()
                opt.step()

            if ep % 3 == 0 or ep == args.epochs:
                model.eval()
                with torch.no_grad():
                    vp = np.array([torch.sigmoid(model(get_bag(t))[0]).item() for t, _ in val_items])
                    vy = np.array([int(y) for _, y in val_items])
                    auc = roc_auc_score_np(vy, vp)
                if auc >= best_auc:
                    best_auc = auc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        s_fold, f_pure_fold, f_dsi_fold = {}, {}, {}
        with torch.no_grad():
            for tid in all_tids:
                logit, alpha = model(get_bag(tid))
                p = float(torch.sigmoid(logit).item())
                s_fold[tid] = p
                a_np = alpha.cpu().numpy()
                att_max = float(np.max(a_np))
                att_std = float(np.std(a_np))
                f_pure_fold[tid] = np.array([float(logit.item()), p, att_max, att_std], dtype=float)
                f_dsi_fold[tid] = np.array([
                    float(logit.item()), p, att_max,
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_mean"]))),
                    np.log1p(max(0.0, float(qa.loc[tid, "dsi_b10_max"]))),
                ], dtype=float)
        fold_probs.append(s_fold)
        fold_feats_pure.append(f_pure_fold)
        fold_feats_dsi.append(f_dsi_fold)
        print(f"  Fold {fidx} done (best inner-val AUC={best_auc:.3f})", flush=True)

    res_pure = evaluate_outer_5fold(SPLITS_PATH, META_CSV, fold_probs, fold_feats_pure)
    res_dsi = evaluate_outer_5fold(SPLITS_PATH, META_CSV, fold_probs, fold_feats_dsi)
    print(f"\n================ SUMMARY: {args.exp_name} ================")
    for v, vd in res_pure["summary"].items():
        m = vd["all_primary"]
        m75 = vd["geometry_matched"]
        sup = vd["supplementary"]
        print(
            f"  [{v:6s}] CLEAN-84: BalAcc={m['balanced_accuracy']*100:5.2f}% | MF1={m['macro_f1']*100:5.2f}% | "
            f"Rec={m['recall']*100:5.1f}% | FPR={m['fpr']*100:5.1f}% | AUC={m['roc_auc']:.3f} | PR={m['pr_auc']:.3f} || "
            f"MATCH-75: BalAcc={m75['balanced_accuracy']*100:5.2f}% || worn={sup['worn']['mean_flagged_rate']*100:3.0f}% dep={sup['deposit']['mean_flagged_rate']*100:3.0f}%"
        )
    md = res_dsi["summary"]["V3"]["all_primary"]
    md75 = res_dsi["summary"]["V3"]["geometry_matched"]
    print(
        f"  [V3+DSI] CLEAN-84: BalAcc={md['balanced_accuracy']*100:5.2f}% | MF1={md['macro_f1']*100:5.2f}% | "
        f"Rec={md['recall']*100:5.1f}% | FPR={md['fpr']*100:5.1f}% | AUC={md['roc_auc']:.3f} | PR={md['pr_auc']:.3f} || "
        f"MATCH-75: BalAcc={md75['balanced_accuracy']*100:5.2f}%"
    )
    return {
        "exp_name": args.exp_name,
        "config": vars(args),
        "primary_recon_latent": res_pure,
        "primary_plus_dsi_v3": res_dsi["summary"]["V3"],
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--track", required=True, choices=["sr_patchcore", "periodic_nf", "attention_mil"])
    p.add_argument("--exp_name", required=True)
    p.add_argument("--backbone", default="vit_base_patch14_dinov2.lvd142m")
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--eval_stride", type=int, default=4)
    p.add_argument("--min_ang_sep", type=float, default=30.0)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--save_emb_cache", action="store_true")
    p.add_argument("--emb_source", default="exp19_trackD_sr_patchcore_dinov2_518")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    meta = pd.read_csv(META_CSV).set_index("tool_id")
    qa = pd.read_csv(QA_CSV).set_index("tool_id")

    if args.track == "sr_patchcore":
        payload = run_sr_patchcore(args, splits, meta, qa)
    elif args.track == "periodic_nf":
        payload = run_periodic_nf(args, splits, meta, qa)
    elif args.track == "attention_mil":
        payload = run_attention_mil(args, splits, meta, qa)
    else:
        raise ValueError(args.track)

    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.exp_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved result -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
