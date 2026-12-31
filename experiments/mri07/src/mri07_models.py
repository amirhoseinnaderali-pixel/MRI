"""MRI07 Multi-Task Spatial-Attention Backbones, Label-Free Masked SSL & Anti-Shortcut Augmentations."""
from __future__ import annotations
import io
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import timm

from mri07_data import CANON_SIDE, MASK_SIDE

BACKBONE_SPECS: Dict[str, str] = {
    "conv_tiny": "convnextv2_tiny.fcmae_ft_in22k_in1k",
    "eff_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "swin_t": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
    "damae_conv": "convnextv2_tiny.fcmae_ft_in22k_in1k",
    "raw_control": "tf_efficientnetv2_s.in21k_ft_in1k",
}

INPUT_SIDE: int = 224


def apply_eval_condition(img_u8: np.ndarray, condition: str) -> np.ndarray:
    """Deterministic robustness stress conditions applied inside cranial support."""
    if condition == "clean":
        return img_u8
    fg = img_u8 > 0
    x = img_u8.astype(np.float32)
    if condition == "contrast_low":
        med = float(np.median(x[fg])) if fg.any() else 128.0
        out = np.where(fg, med + 0.65 * (x - med), 0.0)
        return np.clip(out, 0, 255).astype(np.uint8)
    if condition == "contrast_high":
        med = float(np.median(x[fg])) if fg.any() else 128.0
        out = np.where(fg, med + 1.35 * (x - med), 0.0)
        return np.clip(out, 0, 255).astype(np.uint8)
    if condition == "blur":
        pil = Image.fromarray(img_u8).filter(ImageFilter.GaussianBlur(radius=1.25))
        return np.where(fg, np.asarray(pil), 0).astype(np.uint8)
    if condition == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(img_u8).save(buf, format="JPEG", quality=45)
        dec = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"))
        return np.where(fg, dec, 0).astype(np.uint8)
    if condition == "low_resolution":
        small = Image.fromarray(img_u8).resize((112, 112), Image.Resampling.BILINEAR)
        up = np.asarray(small.resize((CANON_SIDE, CANON_SIDE), Image.Resampling.BICUBIC))
        return np.where(fg, up, 0).astype(np.uint8)
    if condition == "noise":
        # Deterministic per-image seeded Rician-like magnitude noise
        rng = np.random.default_rng(int(img_u8.sum()) % (2**31 - 1))
        noisy = np.sqrt((x + rng.normal(0.0, 9.0, x.shape)) ** 2 + rng.normal(0.0, 9.0, x.shape) ** 2)
        return np.where(fg, np.clip(noisy, 0, 255), 0).astype(np.uint8)
    if condition == "rotation":
        rot = Image.fromarray(img_u8).rotate(10.0, resample=Image.Resampling.BICUBIC, fillcolor=0)
        return np.asarray(rot, dtype=np.uint8)
    raise ValueError(f"Unknown condition: {condition}")


def apply_anti_shortcut_train_aug(
    img_u8: np.ndarray,
    mask_u8: np.ndarray,
    rng: np.random.Generator,
    harmonize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Training augmentation engineered to erase Figshare-vs-Br35H/SARTAJ domain signatures:
      - Random resolution equalization (112..224 -> 256) so 512px sharpness cannot identify positives
      - Random in-memory JPEG quantization (Q=45..95) so PNG vs JPEG compression ringing is equalized
      - Random gamma/intensity jitter strictly inside cranial mask + horizontal flip + mild rotation
    """
    fg = img_u8 > 0
    out = img_u8.copy()
    m = mask_u8.copy()

    if rng.random() < 0.5:
        out = np.fliplr(out).copy()
        m = np.fliplr(m).copy()
        fg = np.fliplr(fg)

    if rng.random() < 0.65:
        angle = float(rng.uniform(-14.0, 14.0))
        out = np.asarray(Image.fromarray(out).rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=0))
        fg = np.asarray(Image.fromarray(fg.astype(np.uint8) * 255).rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)) > 127
        m = (np.asarray(Image.fromarray(m * 255).rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)) > 127).astype(np.uint8)

    if harmonize:
        # Equalize native spatial bandwidth across sources
        if rng.random() < 0.70:
            res = int(rng.integers(112, 224))
            low = Image.fromarray(out).resize((res, res), Image.Resampling.BILINEAR)
            out = np.asarray(low.resize((CANON_SIDE, CANON_SIDE), Image.Resampling.BICUBIC))
        # Equalize lossless PNG vs lossy JPEG compression artifacts
        if rng.random() < 0.65:
            q = int(rng.integers(45, 96))
            buf = io.BytesIO()
            Image.fromarray(out).save(buf, format="JPEG", quality=q)
            out = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"))
        # Intra-cranial gamma / contrast perturbation
        if rng.random() < 0.75 and fg.any():
            gamma = float(rng.uniform(0.72, 1.38))
            xf = np.clip(out.astype(np.float32) / 255.0, 0.0, 1.0) ** gamma
            scale = float(rng.uniform(0.88, 1.12))
            out = np.clip(xf * scale * 255.0, 0, 255).astype(np.uint8)

    out = np.where(fg, out, 0).astype(np.uint8)
    return out, m


def contralateral_lesion_inpaint(img_u8: np.ndarray, mask_64: np.ndarray) -> np.ndarray:
    """
    Falsification Experiment E2: Counterfactual lesion occlusion.
    Replaces ground-truth tumor mask region with mirror-reflected contralateral brain parenchyma
    blended with smooth feathering inside the cranial mask.
    """
    from scipy import ndimage
    full_mask = np.asarray(
        Image.fromarray((mask_64 > 0).astype(np.uint8) * 255).resize((CANON_SIDE, CANON_SIDE), Image.Resampling.NEAREST)
    ) > 127
    if not full_mask.any():
        return img_u8
    dilated = ndimage.binary_dilation(full_mask, structure=np.ones((9, 9)))
    alpha = ndimage.gaussian_filter(dilated.astype(np.float32), sigma=3.5)
    alpha = np.clip(alpha / max(float(alpha.max()), 1e-4), 0.0, 1.0)
    mirrored = np.fliplr(img_u8).astype(np.float32)
    fg = img_u8 > 0
    # Fallback to median intracranial intensity if contralateral side is background/tumor
    med_fg = float(np.median(img_u8[fg])) if fg.any() else 110.0
    fill = np.where(mirrored > 5.0, mirrored, med_fg)
    blended = (1.0 - alpha) * img_u8.astype(np.float32) + alpha * fill
    return np.where(fg, np.clip(blended, 0, 255), 0).astype(np.uint8)


class MultiTaskSpatialMRIModel(nn.Module):
    """
    Unified 2D MRI Backbone with:
      1) Auxiliary spatial tumor-localization decoder (64x64) trained ONLY where valid spatial supervision exists
         (never dropping unmasked tumor slices from classification!)
      2) Soft spatial-attention pooling + global pooled representation + contralateral asymmetry difference cue
      3) Optional masked-patch reconstruction head for label-free Domain-Adaptive MAE SSL pretraining (`damae_conv`)
    """
    def __init__(self, arch_key: str, pretrained: bool = True, cache_dir: Optional[Path] = None):
        super().__init__()
        timm_name = BACKBONE_SPECS[arch_key]
        kwargs = dict(pretrained=pretrained, num_classes=0, in_chans=3)
        if cache_dir is not None:
            os.environ.setdefault("HF_HOME", str(cache_dir))
            os.environ.setdefault("TORCH_HOME", str(cache_dir))
        self.arch_key = arch_key
        self.is_swin = "swin" in timm_name
        self.backbone = timm.create_model(timm_name, **kwargs)
        feat_dim = self.backbone.num_features
        self.feat_dim = feat_dim

        # Lightweight spatial decoder from 7x7 -> 64x64 for auxiliary tumor localization & pointing-game map
        self.seg_decoder = nn.Sequential(
            nn.Conv2d(feat_dim, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Upsample(size=(28, 28), mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Upsample(size=(MASK_SIDE, MASK_SIDE), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        # Spatial attention gate + contralateral hemisphere asymmetry projection
        self.spatial_attn = nn.Conv2d(feat_dim, 1, kernel_size=1)
        self.embedding_proj = nn.Sequential(
            nn.Linear(feat_dim * 3, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Linear(384, 4)

        # Label-free SSL masked reconstruction head (7x7 -> 224x224 grayscale)
        self.ssl_recon_head = nn.Sequential(
            nn.Conv2d(feat_dim, 192, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(192, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Upsample(size=(INPUT_SIDE, INPUT_SIDE), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward_spatial_map(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone.forward_features(x)
        if f.ndim == 4 and self.is_swin and f.shape[-1] == self.feat_dim:
            # Swin outputs BHWC in timm
            f = f.permute(0, 3, 1, 2).contiguous()
        elif f.ndim == 3:
            b, n, c = f.shape
            h = int(math.isqrt(n))
            f = f[:, : h * h, :].transpose(1, 2).reshape(b, c, h, h).contiguous()
        return f

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        fmap = self.forward_spatial_map(x)  # (B, C, H, W)
        gap = fmap.mean(dim=(2, 3))

        attn_logits = self.spatial_attn(fmap)  # (B, 1, H, W)
        attn_weights = torch.softmax(attn_logits.flatten(2), dim=-1).view_as(attn_logits)
        attn_pool = (fmap * attn_weights).sum(dim=(2, 3))

        # Contralateral hemisphere asymmetry representation: |F(x, y) - F(W - x, y)|
        asym_map = torch.abs(fmap - torch.flip(fmap, dims=[3]))
        asym_pool = asym_map.mean(dim=(2, 3))

        emb = self.embedding_proj(torch.cat([gap, attn_pool, asym_pool], dim=1))
        logits = self.classifier(emb)
        seg_logits = self.seg_decoder(fmap).squeeze(1)  # (B, 64, 64)
        return dict(logits=logits, seg_logits=seg_logits, embedding=emb, attn_map=attn_logits.squeeze(1))

    def forward_ssl_masked_recon(self, x: torch.Tensor, mask_ratio: float = 0.55) -> torch.Tensor:
        """Label-free Masked Parenchymal Autoencoding inside cranial foreground."""
        b, _, h, w = x.shape
        patch = 16
        gh, gw = h // patch, w // patch
        rand_grid = torch.rand((b, 1, gh, gw), device=x.device) < mask_ratio
        pixel_mask = F.interpolate(rand_grid.float(), size=(h, w), mode="nearest")
        fg = (x[:, :1] > -1.9).float()  # cranial support in normalized coordinates
        target_mask = pixel_mask * fg
        x_masked = x * (1.0 - pixel_mask)
        fmap = self.forward_spatial_map(x_masked)
        pred = self.ssl_recon_head(fmap)
        denom = target_mask.sum().clamp_min(1.0)
        loss = (F.l1_loss(pred, x[:, :1], reduction="none") * target_mask).sum() / denom
        return loss


def prepare_batch_tensor(imgs_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Resize 256->224, replicate single-channel luminance to 3 channels, normalize to [-2, +2]."""
    t = torch.from_numpy(imgs_u8).to(device=device, dtype=torch.float32).unsqueeze(1) / 255.0
    if t.shape[-1] != INPUT_SIDE:
        t = F.interpolate(t, size=(INPUT_SIDE, INPUT_SIDE), mode="bilinear", align_corners=False)
    t = (t - 0.45) / 0.225
    return t.expand(-1, 3, -1, -1).contiguous()


def multitask_safety_loss(
    outputs: Dict[str, torch.Tensor],
    y: torch.Tensor,
    mask_target: torch.Tensor,
    has_spatial_gt: torch.Tensor,
    sample_weights: torch.Tensor,
    fn_penalty_weight: float = 0.75,
    seg_loss_weight: float = 0.35,
) -> torch.Tensor:
    """
    Composite objective:
      1) Domain-reweighted 4-class Cross-Entropy (with mild label smoothing 0.03)
      2) Asymmetric False-Negative-Averse Binary Tumor Loss (penalizes missed tumors 3.5x over false alarms)
      3) Masked Dice + BCE Localization Loss computed ONLY on slices with verified mask supervision
         (balanced so unmasked non-512 tumors remain at full weight in classification!)
    """
    logits = outputs["logits"]
    ce_per = F.cross_entropy(logits, y, reduction="none", label_smoothing=0.03)
    loss_ce = (ce_per * sample_weights).mean()

    # Numerically stable binary tumor log-odds from 4-class logits: logsumexp(0..2) - logit(3)
    tumor_logit = torch.logsumexp(logits[:, :3], dim=1) - logits[:, 3]
    is_tumor = (y != 3).float()
    pos_weight = torch.tensor(3.5, device=logits.device, dtype=logits.dtype)
    bce_bin = F.binary_cross_entropy_with_logits(tumor_logit, is_tumor, pos_weight=pos_weight, reduction="none")
    loss_bin = (bce_bin * sample_weights).mean()

    total = loss_ce + fn_penalty_weight * loss_bin

    if has_spatial_gt.any():
        s_logits = outputs["seg_logits"][has_spatial_gt]
        s_target = mask_target[has_spatial_gt].float()
        bce_seg = F.binary_cross_entropy_with_logits(s_logits, s_target)
        probs = torch.sigmoid(s_logits)
        inter = (probs * s_target).sum(dim=(1, 2))
        denom = probs.sum(dim=(1, 2)) + s_target.sum(dim=(1, 2)) + 1.0
        dice_loss = 1.0 - ((2.0 * inter + 1.0) / denom).mean()
        total = total + seg_loss_weight * (0.5 * bce_seg + 0.5 * dice_loss)

    return total
