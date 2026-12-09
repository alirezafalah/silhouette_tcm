#!/usr/bin/env python3
"""
PyTorch architectures and boundary/cutting-head loss functions for:
- Track A: Silhouette Convolutional Autoencoder & Masked/Denoising AE (ali_sil_v0_en_AM.pdf)
- Track B: Cross-Angle / Periodic Multi-View Silhouette Reconstruction AE
- Track C: Circular-Padded 2D Rotational Sinogram Autoencoder

Design constraint from ali_sil_v0_en_AM.pdf Section 2.1:
- Limited bottleneck capacity; NO unrestricted U-Net skip connections so the
  network cannot trivially copy fractured irregularities from input to output.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Numerically stable losses (BCE + Soft Dice + Boundary / Tip-weighted)
# ---------------------------------------------------------------------------

def silhouette_boundary_weight(
    target: torch.Tensor,
    boundary_radius: int = 5,
    boundary_boost: float = 8.0,
    tip_boost: float = 2.0,
    tip_start_frac: float = 0.55,
) -> torch.Tensor:
    """
    Compute spatial pixel weight map emphasizing:
    1. Silhouette boundary band (morphological gradient: dilate - erode on GPU).
    2. Lower cutting-head / tip region (rows >= tip_start_frac * H).
    Strictly deterministic from input mask geometry (zero test-label dependence).
    """
    k = 2 * boundary_radius + 1
    dil = F.max_pool2d(target, kernel_size=k, stride=1, padding=boundary_radius)
    ero = -F.max_pool2d(-target, kernel_size=k, stride=1, padding=boundary_radius)
    band = (dil - ero).clamp(0.0, 1.0)

    w = torch.ones_like(target) + (boundary_boost - 1.0) * band

    if tip_boost > 1.0:
        h = target.shape[-2]
        y0 = int(round(tip_start_frac * h))
        tip_mask = torch.zeros_like(target)
        tip_mask[:, :, y0:, :] = 1.0
        w = w * (1.0 + (tip_boost - 1.0) * tip_mask)
    return w


def bce_dice_loss_per_sample(
    logits: torch.Tensor,
    target: torch.Tensor,
    lam: float = 0.5,
    eps: float = 1e-6,
    use_boundary_weight: bool = False,
    boundary_radius: int = 5,
    boundary_boost: float = 8.0,
    tip_boost: float = 2.0,
) -> torch.Tensor:
    """
    Returns per-sample reconstruction loss of shape (B,):
      l_rec = lam * l_BCE + (1 - lam) * (1 - SoftDice)
    Supports both standard uniform loss (Eq. 4-6) and boundary/tip-weighted loss (Sec 3).
    """
    bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probs = torch.sigmoid(logits)

    if use_boundary_weight:
        w = silhouette_boundary_weight(
            target,
            boundary_radius=boundary_radius,
            boundary_boost=boundary_boost,
            tip_boost=tip_boost,
        )
        bce = (bce_map * w).sum(dim=(1, 2, 3)) / (w.sum(dim=(1, 2, 3)) + eps)
        # Weighted soft Dice on boundary/tip-weighted foreground
        inter = (w * target * probs).sum(dim=(1, 2, 3))
        denom = (w * target).sum(dim=(1, 2, 3)) + (w * probs).sum(dim=(1, 2, 3))
        dice = (2.0 * inter + eps) / (denom + eps)
    else:
        bce = bce_map.mean(dim=(1, 2, 3))
        inter = (target * probs).sum(dim=(1, 2, 3))
        denom = target.sum(dim=(1, 2, 3)) + probs.sum(dim=(1, 2, 3))
        dice = (2.0 * inter + eps) / (denom + eps)

    return lam * bce + (1.0 - lam) * (1.0 - dice)


def compute_frame_error_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    lam: float = 0.5,
    boundary_radius: int = 5,
) -> dict[str, torch.Tensor]:
    """Compute multiple complementary frame-level anomaly scores simultaneously on GPU."""
    probs = torch.sigmoid(logits)
    resid = (target - probs).abs()  # (B, 1, H, W)
    h = target.shape[-2]
    y_tip = int(round(0.55 * h))

    # 1. Standard BCE+Dice (Eq. 6)
    e_std = bce_dice_loss_per_sample(logits, target, lam=lam, use_boundary_weight=False)
    # 2. Boundary + tip weighted BCE+Dice (Sec 3)
    e_bnd = bce_dice_loss_per_sample(
        logits, target, lam=lam, use_boundary_weight=True,
        boundary_radius=boundary_radius, boundary_boost=8.0, tip_boost=2.0,
    )
    # 3. Tip-only residual mean & localized 9x9 patch max (catches tiny corner chips!)
    resid_tip = resid[:, :, y_tip:, :]
    e_tip_l1 = resid_tip.mean(dim=(1, 2, 3))
    patch_map = F.avg_pool2d(resid_tip, kernel_size=9, stride=2, padding=0)
    e_tip_patch_max = patch_map.amax(dim=(1, 2, 3))
    # 4. Boundary-only L1 residual in tip region
    k = 2 * boundary_radius + 1
    dil = F.max_pool2d(target, kernel_size=k, stride=1, padding=boundary_radius)
    ero = -F.max_pool2d(-target, kernel_size=k, stride=1, padding=boundary_radius)
    band_tip = (dil - ero).clamp(0.0, 1.0)[:, :, y_tip:, :]
    e_tip_bnd_l1 = (resid_tip * band_tip).sum(dim=(1, 2, 3)) / (band_tip.sum(dim=(1, 2, 3)) + 1e-6)

    return {
        "e_std": e_std,
        "e_bnd": e_bnd,
        "e_tip_l1": e_tip_l1,
        "e_tip_patch_max": e_tip_patch_max,
        "e_tip_bnd_l1": e_tip_bnd_l1,
    }


# ---------------------------------------------------------------------------
# Synthetic Tooth-Chip / Boundary Corruption for Denoising / Masked AE (Sec 2.1)
# ---------------------------------------------------------------------------

def corrupt_silhouette_batch(
    masks: torch.Tensor,
    p_corrupt: float = 0.75,
    max_patches: int = 3,
    min_frac: float = 0.04,
    max_frac: float = 0.16,
) -> torch.Tensor:
    """
    Corrupt intact normal silhouettes during training by randomly masking out
    small rectangular/circular patches (biased toward the cutting-head boundary
    and tip) or adding small synthetic protrusions. Forces the AE to learn
    intact edge priors rather than identity copying.
    """
    if p_corrupt <= 0.0:
        return masks
    out = masks.clone()
    b, _, h, w = out.shape
    device = out.device
    for i in range(b):
        if torch.rand(1, device=device).item() > p_corrupt:
            continue
        n_p = int(torch.randint(1, max_patches + 1, (1,), device=device).item())
        for _ in range(n_p):
            ph = int(torch.randint(max(4, int(min_frac * h)), max(6, int(max_frac * h)), (1,), device=device).item())
            pw = int(torch.randint(max(4, int(min_frac * w)), max(6, int(max_frac * w)), (1,), device=device).item())
            # Bias 70% of cutouts to lower cutting-head half
            if torch.rand(1, device=device).item() < 0.7:
                y0 = int(torch.randint(h // 2, max(h // 2 + 1, h - ph), (1,), device=device).item())
            else:
                y0 = int(torch.randint(0, max(1, h - ph), (1,), device=device).item())
            x0 = int(torch.randint(0, max(1, w - pw), (1,), device=device).item())
            # 80% erase (simulating fracture/chip), 20% flip (simulating BUE/protrusion)
            if torch.rand(1, device=device).item() < 0.8:
                out[i, :, y0:y0 + ph, x0:x0 + pw] = 0.0
            else:
                out[i, :, y0:y0 + ph, x0:x0 + pw] = 1.0 - out[i, :, y0:y0 + ph, x0:x0 + pw]
    return out


# ---------------------------------------------------------------------------
# Track A & B: Strictly Bottlenecked Convolutional Autoencoder (256 or 512)
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SilhouetteConvAE(nn.Module):
    """
    Strictly bottlenecked Convolutional Autoencoder (no skip connections).
    Supports img_size=256 (5 downsamples -> 8x8) or img_size=512 (6 downsamples -> 8x8),
    and arbitrary in_channels (1 for Track A single-frame; 2-4 for Track B cross-angle).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        img_size: int = 256,
        base_ch: int = 32,
        latent_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert img_size in (128, 256, 512), f"Unsupported img_size={img_size}"
        self.img_size = img_size
        self.latent_dim = latent_dim

        # Downsample to 8x8 spatial feature map
        n_down = {128: 4, 256: 5, 512: 6}[img_size]
        ch_mults = [1, 2, 4, 8, 8, 8][:n_down]

        enc_layers = []
        c_prev = in_channels
        for m in ch_mults:
            c_next = base_ch * m
            enc_layers.append(ConvBlock(c_prev, c_next, stride=2))
            c_prev = c_next
        self.encoder = nn.Sequential(*enc_layers)
        self.feat_ch = c_prev
        self.feat_hw = 8

        self.to_latent = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(self.feat_ch * self.feat_hw * self.feat_hw, latent_dim),
        )
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, self.feat_ch * self.feat_hw * self.feat_hw),
            nn.SiLU(inplace=True),
        )

        dec_layers = []
        rev_mults = list(reversed(ch_mults))
        for i in range(len(rev_mults)):
            c_in = base_ch * rev_mults[i]
            c_out = base_ch * rev_mults[i + 1] if i + 1 < len(rev_mults) else base_ch
            dec_layers.append(UpBlock(c_in, c_out))
        self.decoder = nn.Sequential(*dec_layers)
        self.head = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.to_latent(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z).view(-1, self.feat_ch, self.feat_hw, self.feat_hw)
        h = self.decoder(h)
        return self.head(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        logits = self.decode(z)
        return logits, z


# ---------------------------------------------------------------------------
# Track C: Circular-Padded 2D Rotational Sinogram Autoencoder (whole tool!)
# ---------------------------------------------------------------------------

class CircPadConv2d(nn.Module):
    """Circular padding along angular axis (H=theta), zero/replicate padding along spatial axis (W=y)."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        self.pad = kernel_size // 2
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=kernel_size, stride=stride, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad W with replicate, H (angle) with circular!
        x = F.pad(x, (self.pad, self.pad, 0, 0), mode="replicate")
        x = F.pad(x, (0, 0, self.pad, self.pad), mode="circular")
        return self.conv(x)


class SinogramConvAE(nn.Module):
    """
    2D Rotational Sinogram Autoencoder operating on a tool's full 360-deg map:
    input shape (B, C=5, H=180 angles, W=128 vertical/tip bins).
    Uses circular padding along the angular axis so 358 deg wraps seamlessly to 0 deg.
    """

    def __init__(self, in_channels: int = 5, base_ch: int = 24, latent_dim: int = 48):
        super().__init__()
        # 180x128 -> 90x64 -> 45x32 -> 15x16 -> 5x8 (exact integer downsampling!)
        self.enc1 = nn.Sequential(CircPadConv2d(in_channels, base_ch, 3, 2), nn.BatchNorm2d(base_ch), nn.SiLU(True))
        self.enc2 = nn.Sequential(CircPadConv2d(base_ch, base_ch * 2, 3, 2), nn.BatchNorm2d(base_ch * 2), nn.SiLU(True))
        self.enc3 = nn.Sequential(CircPadConv2d(base_ch * 2, base_ch * 4, 3, 2), nn.BatchNorm2d(base_ch * 4), nn.SiLU(True))
        self.enc4 = nn.Sequential(CircPadConv2d(base_ch * 4, base_ch * 4, 3, 2), nn.BatchNorm2d(base_ch * 4), nn.SiLU(True))
        self.pool = nn.AdaptiveAvgPool2d((6, 8))
        self.to_z = nn.Linear(base_ch * 4 * 6 * 8, latent_dim)
        self.from_z = nn.Sequential(nn.Linear(latent_dim, base_ch * 4 * 6 * 8), nn.SiLU(True))
        self.base_ch = base_ch

        self.dec = nn.Sequential(
            nn.Upsample(size=(15, 16), mode="bilinear", align_corners=False),
            CircPadConv2d(base_ch * 4, base_ch * 4, 3, 1), nn.BatchNorm2d(base_ch * 4), nn.SiLU(True),
            nn.Upsample(size=(45, 32), mode="bilinear", align_corners=False),
            CircPadConv2d(base_ch * 4, base_ch * 2, 3, 1), nn.BatchNorm2d(base_ch * 2), nn.SiLU(True),
            nn.Upsample(size=(90, 64), mode="bilinear", align_corners=False),
            CircPadConv2d(base_ch * 2, base_ch, 3, 1), nn.BatchNorm2d(base_ch), nn.SiLU(True),
            nn.Upsample(size=(180, 128), mode="bilinear", align_corners=False),
            CircPadConv2d(base_ch, base_ch, 3, 1), nn.BatchNorm2d(base_ch), nn.SiLU(True),
            nn.Conv2d(base_ch, in_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc4(self.enc3(self.enc2(self.enc1(x))))
        h = self.pool(h)
        z = self.to_z(h.flatten(1))
        hd = self.from_z(z).view(-1, self.base_ch * 4, 6, 8)
        recon = self.dec(hd)
        return recon, z


# ---------------------------------------------------------------------------
# Track G: Circular 1D Blue-Curve Masked-Window Inpainting ConvAE (360 deg)
# ---------------------------------------------------------------------------

class CircConv1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 5, stride: int = 1):
        super().__init__()
        self.pad = k // 2
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=k, stride=stride, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, self.pad), mode="circular"))


class BlueCurve1DMaskedAE(nn.Module):
    """
    Circular 1D Convolutional Autoencoder operating on a tool's full 360-deg
    centerline-stabilized rotational signals: (B, C=3, L=360) -> [right_b10, left_b10, whole_roi]
    plus a 1-channel binary mask indicator (input C=4).
    """

    def __init__(self, in_channels: int = 4, out_channels: int = 3, base_ch: int = 32, latent_dim: int = 48):
        super().__init__()
        # 360 -> 180 -> 90 -> 45 -> 15
        self.enc = nn.Sequential(
            CircConv1d(in_channels, base_ch, 7, 2), nn.BatchNorm1d(base_ch), nn.SiLU(True),
            CircConv1d(base_ch, base_ch * 2, 5, 2), nn.BatchNorm1d(base_ch * 2), nn.SiLU(True),
            CircConv1d(base_ch * 2, base_ch * 4, 5, 2), nn.BatchNorm1d(base_ch * 4), nn.SiLU(True),
            CircConv1d(base_ch * 4, base_ch * 4, 3, 3), nn.BatchNorm1d(base_ch * 4), nn.SiLU(True),
        )
        self.base_ch = base_ch
        self.to_z = nn.Linear(base_ch * 4 * 15, latent_dim)
        self.from_z = nn.Sequential(nn.Linear(latent_dim, base_ch * 4 * 15), nn.SiLU(True))
        self.dec = nn.Sequential(
            nn.Upsample(size=45, mode="linear", align_corners=False),
            CircConv1d(base_ch * 4, base_ch * 4, 3, 1), nn.BatchNorm1d(base_ch * 4), nn.SiLU(True),
            nn.Upsample(size=90, mode="linear", align_corners=False),
            CircConv1d(base_ch * 4, base_ch * 2, 5, 1), nn.BatchNorm1d(base_ch * 2), nn.SiLU(True),
            nn.Upsample(size=180, mode="linear", align_corners=False),
            CircConv1d(base_ch * 2, base_ch, 5, 1), nn.BatchNorm1d(base_ch), nn.SiLU(True),
            nn.Upsample(size=360, mode="linear", align_corners=False),
            CircConv1d(base_ch, base_ch, 7, 1), nn.BatchNorm1d(base_ch), nn.SiLU(True),
            nn.Conv1d(base_ch, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        z = self.to_z(h.flatten(1))
        hd = self.from_z(z).view(-1, self.base_ch * 4, 15)
        return self.dec(hd), z
