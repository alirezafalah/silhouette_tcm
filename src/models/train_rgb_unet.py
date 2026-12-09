#!/usr/bin/env python3
"""
Section 2.2 Control Experiment from ali_sil_v0_en_AM.pdf:
RGB-to-Mask Segmentation U-Net trained exclusively on intact (new/used) tools.

Downloads raw RGB TIFF zips on-demand from Hugging Face (alirezafalah/ELTE-TCM-46k),
applies the exact per-tool tilt angle (applied_per_tool_rotations.json) and the
exact uniform cutting-head square crop box from data/processed/per_tool_256/<tid>.npz,
samples stride frames (e.g., 36 frames/tool = every 10 deg to keep disk/time fast),
trains a U-Net strictly on ae_train_normal per outer fold, and evaluates segmentation
reconstruction error e_seg = l_rec(M_ik, M_hat_seg_ik) via src/eval/protocol.py.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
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
from src.models.architectures import bce_dice_loss_per_sample


def rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def crop_rgb_zeropad(img: np.ndarray, x0: int, y0: int, size: int) -> np.ndarray:
    h, w, c = img.shape
    out = np.zeros((size, size, c), dtype=img.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + size), min(h, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy0 - y0 + (sy1 - sy0), sx0 - x0:sx0 - x0 + (sx1 - sx0)] = img[sy0:sy1, sx0:sx1]
    return out


def parse_angle(name: str) -> float:
    m = re.search(r"([0-9]+\.?[0-9]*)_degrees", os.path.basename(name))
    return float(m.group(1)) if m else -1.0


def prepare_rgb_cache(
    tool_ids: List[str],
    cache_dir: str,
    n_frames_per_tool: int = 36,
    img_size: int = 256,
):
    """Download each tool's RGB zip from HF, crop N evenly spaced frames aligned with masks, and cache as compact .npz."""
    from huggingface_hub import hf_hub_download

    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(ROOT, "data/raw/applied_per_tool_rotations.json"), "r", encoding="utf-8") as f:
        rots = json.load(f)

    for idx_t, tid in enumerate(tool_ids, 1):
        out_npz = os.path.join(cache_dir, f"{tid}_rgb{img_size}.npz")
        if os.path.exists(out_npz):
            continue
        m_npz = np.load(os.path.join(ROOT, f"data/processed/per_tool_256/{tid}.npz"))
        m_angs = m_npz["angles"]
        m_pb = m_npz["packbits"]
        crop_x0, crop_y0, crop_size = [int(v) for v in m_npz["crop_box"]]
        rot_deg = float(rots[tid]["rotation_deg"])

        pick = np.linspace(0, len(m_angs) - 1, min(n_frames_per_tool, len(m_angs)), dtype=int)
        target_angs = m_angs[pick]

        zip_path = hf_hub_download(
            repo_id="alirezafalah/ELTE-TCM-46k",
            repo_type="dataset",
            filename=f"images/{tid}.zip",
        )
        rgbs, masks, angs_out = [], [], []
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.namelist() if m.lower().endswith((".tiff", ".tif", ".png", ".jpg"))]
            m_ang_list = [(parse_angle(m), m) for m in members]
            m_ang_list = [x for x in m_ang_list if x[0] >= 0]
            avail_angs = np.array([x[0] for x in m_ang_list])

            for k_mask, ta in zip(pick, target_angs):
                j = int(np.argmin(np.abs(avail_angs - ta)))
                raw_bytes = zf.read(m_ang_list[j][1])
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb_rot = rotate_image(rgb, rot_deg)
                crop = crop_rgb_zeropad(rgb_rot, crop_x0, crop_y0, crop_size)
                crop_rs = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)
                mask_256 = np.unpackbits(m_pb[k_mask], axis=1)
                if img_size != 256:
                    mask_256 = cv2.resize(mask_256, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
                rgbs.append(crop_rs)
                masks.append(mask_256.astype(np.uint8))
                angs_out.append(float(ta))

        np.savez_compressed(
            out_npz,
            rgb=np.stack(rgbs, axis=0),
            mask=np.stack(masks, axis=0),
            angles=np.array(angs_out, dtype=np.float32),
        )
        # Clean HF cache zip if disk is tight
        try:
            os.remove(zip_path)
        except OSError:
            pass
        print(f"  Cached RGB [{idx_t}/{len(tool_ids)}] {tid}: {len(rgbs)} frames -> {out_npz}", flush=True)


class DoubleConv(nn.Module):
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.SiLU(True),
            nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.SiLU(True),
        )

    def forward(self, x):
        return self.net(x)


class SimpleUNet(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        self.e1 = DoubleConv(3, base)
        self.e2 = DoubleConv(base, base * 2)
        self.e3 = DoubleConv(base * 2, base * 4)
        self.e4 = DoubleConv(base * 4, base * 8)
        self.bot = DoubleConv(base * 8, base * 8)
        self.d4 = DoubleConv(base * 16, base * 4)
        self.d3 = DoubleConv(base * 8, base * 2)
        self.d2 = DoubleConv(base * 4, base)
        self.d1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.max_pool2d(s1, 2))
        s3 = self.e3(F.max_pool2d(s2, 2))
        s4 = self.e4(F.max_pool2d(s3, 2))
        b = self.bot(F.max_pool2d(s4, 2))
        u4 = self.d4(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), s4], dim=1))
        u3 = self.d3(torch.cat([F.interpolate(u4, scale_factor=2, mode="bilinear", align_corners=False), s3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, scale_factor=2, mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False), s1], dim=1))
        return self.head(u1)


class RGBMaskDataset(Dataset):
    def __init__(self, cache_dir: str, tool_ids: List[str], img_size: int = 256, hflip: bool = False):
        self.rgbs, self.masks = [], []
        self.hflip = hflip
        for tid in tool_ids:
            d = np.load(os.path.join(cache_dir, f"{tid}_rgb{img_size}.npz"))
            self.rgbs.append(d["rgb"])
            self.masks.append(d["mask"])
        self.rgbs = np.concatenate(self.rgbs, axis=0)
        self.masks = np.concatenate(self.masks, axis=0)

    def __len__(self):
        return len(self.rgbs)

    def __getitem__(self, idx):
        x = self.rgbs[idx].astype(np.float32) / 255.0
        y = self.masks[idx].astype(np.float32)
        if self.hflip and np.random.rand() < 0.5:
            x = np.ascontiguousarray(x[:, ::-1, :])
            y = np.ascontiguousarray(y[:, ::-1])
        x = torch.from_numpy(x).permute(2, 0, 1)
        y = torch.from_numpy(y).unsqueeze(0)
        return x, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_name", default="exp20_control_rgb_to_mask_unet256")
    p.add_argument("--cache_dir", default=os.path.join(ROOT, "data/processed/rgb_256_cache"))
    p.add_argument("--n_frames", type=int, default=36)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--prepare_only", action="store_true")
    args = p.parse_args()

    meta_csv = os.path.join(ROOT, "data/raw/tool_condition_summary.csv")
    splits_path = os.path.join(ROOT, "splits/outer_5fold_v2_clean84.json")
    meta = pd.read_csv(meta_csv).set_index("tool_id")
    qa = pd.read_csv(os.path.join(ROOT, "qa/tool_qa_summary.csv")).set_index("tool_id")
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    all_tids = meta.index.tolist()
    prepare_rgb_cache(all_tids, args.cache_dir, n_frames_per_tool=args.n_frames, img_size=args.img_size)
    if args.prepare_only:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_scores, fold_feats = [], []
    for fold_obj in splits["folds"]:
        fidx = fold_obj["fold"]
        torch.manual_seed(42 + fidx)
        tr_ds = RGBMaskDataset(args.cache_dir, fold_obj["ae_train_normal"], args.img_size, hflip=True)
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
        model = SimpleUNet(base=32).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        model.train()
        for ep in range(1, args.epochs + 1):
            for x, y in tr_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x)
                    loss = bce_dice_loss_per_sample(logits, y, lam=0.5).mean()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

        model.eval()
        s_map, f_map = {}, {}
        with torch.no_grad():
            for tid in all_tids:
                ds = RGBMaskDataset(args.cache_dir, [tid], args.img_size, hflip=False)
                dl = DataLoader(ds, batch_size=64, shuffle=False)
                errs = []
                for x, y in dl:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    e = bce_dice_loss_per_sample(logits, y, lam=0.5)
                    errs.append(e.cpu().numpy())
                agg = aggregate_frame_scores(np.concatenate(errs))
                s_map[tid] = agg["p95"]
                f_map[tid] = np.array([
                    agg["mean"], agg["p95"], agg["max"], agg["std"],
                    float(qa.loc[tid, "dsi_b10_max"]),
                ], dtype=float)
        fold_scores.append(s_map)
        fold_feats.append(f_map)
        print(f"RGB->Mask U-Net Fold {fidx} done.")

    res = evaluate_outer_5fold(splits_path, meta_csv, fold_scores, fold_feats)
    out = os.path.join(ROOT, f"results/{args.exp_name}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"exp_name": args.exp_name, "config": vars(args), "primary_recon_latent": res}, f, indent=2)
    print("Saved RGB->Mask U-Net control results ->", out)


if __name__ == "__main__":
    main()
