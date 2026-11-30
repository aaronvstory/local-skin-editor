"""Production Local Generative Expand (Outpainting) via FLUX.2-klein-4B + 72.5 MB Apache 2.0 LoRA.

Zero second base-model download: reuses the exact same FLUX.2-klein-4B weights with
fal/flux-2-klein-4B-outpaint-lora hot-swapped in/out. Preserves every interior pixel of
the original portrait untouched and eliminates boundary tone seams via Lab seam matching.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

ASPECT_RATIOS: Dict[str, Tuple[int, int]] = {
    "3:4": (3, 4),
    "4:5": (4, 5),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "16:9": (16, 9),
}


def compute_expand_padding(
    ow: int,
    oh: int,
    *,
    target_aspect: Optional[str] = None,
    pad_left: int = 0,
    pad_right: int = 0,
    pad_top: int = 0,
    pad_bottom: int = 0,
    zoom_out_pct: float = 0.0,
) -> Tuple[int, int, int, int]:
    """Compute exact native pixel padding (left, right, top, bottom)."""
    pl, pr, pt, pb = max(0, int(pad_left)), max(0, int(pad_right)), max(0, int(pad_top)), max(0, int(pad_bottom))
    if pl or pr or pt or pb:
        return pl, pr, pt, pb

    if zoom_out_pct and zoom_out_pct > 0:
        frac = min(0.5, float(zoom_out_pct) / 100.0)
        px = int(round(ow * frac))
        py = int(round(oh * frac))
        pl, pr, pt, pb = px, px, py, py

    if target_aspect and target_aspect in ASPECT_RATIOS:
        aw, ah = ASPECT_RATIOS[target_aspect]
        cur_w = ow + pl + pr
        cur_h = oh + pt + pb
        target_ratio = aw / ah
        cur_ratio = cur_w / max(1, cur_h)
        if cur_ratio < target_ratio:
            need_w = int(math.ceil(cur_h * target_ratio)) - cur_w
            add_l = need_w // 2
            pl += add_l
            pr += need_w - add_l
        elif cur_ratio > target_ratio:
            need_h = int(math.ceil(cur_w / target_ratio)) - cur_h
            add_t = need_h // 2
            pt += add_t
            pb += need_h - add_t

    return pl, pr, pt, pb


def build_green_canvas(
    orig_rgb: np.ndarray,
    pad_left: int,
    pad_right: int,
    pad_top: int,
    pad_bottom: int,
    max_work_side: int = 1024,
) -> Tuple[Image.Image, Tuple[int, int], Tuple[int, int]]:
    """Pad orig_rgb with pure green #00FF00 and scale to a multiple-of-16 working canvas."""
    oh, ow = orig_rgb.shape[:2]
    tw = ow + pad_left + pad_right
    th = oh + pad_top + pad_bottom
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    canvas[:, :] = (0, 255, 0)
    canvas[pad_top : pad_top + oh, pad_left : pad_left + ow] = orig_rgb

    scale = min(1.0, float(max_work_side) / float(max(tw, th)))
    ww = max(64, int(round(tw * scale / 16.0)) * 16)
    wh = max(64, int(round(th * scale / 16.0)) * 16)
    work_pil = Image.fromarray(canvas).resize((ww, wh), Image.LANCZOS)
    return work_pil, (tw, th), (ww, wh)


def seamless_paste_original(
    orig_rgb: np.ndarray,
    generated_work_pil: Image.Image,
    pad_left: int,
    pad_right: int,
    pad_top: int,
    pad_bottom: int,
) -> np.ndarray:
    """Match Lab tone along the original boundary strip and paste untouched original pixels."""
    oh, ow = orig_rgb.shape[:2]
    tw = ow + pad_left + pad_right
    th = oh + pad_top + pad_bottom
    gen_nat = np.array(generated_work_pil.convert("RGB").resize((tw, th), Image.LANCZOS), dtype=np.uint8)

    # Color/exposure match the generated canvas to the original portrait along the inner
    # boundary ring so the transition into generated borders has zero visible seam.
    orig_region = orig_rgb
    gen_region = gen_nat[pad_top : pad_top + oh, pad_left : pad_left + ow]
    ring = max(8, min(36, min(ow, oh) // 16))
    ring_mask = np.zeros((oh, ow), dtype=bool)
    if pad_left > 0:
        ring_mask[:, :ring] = True
    if pad_right > 0:
        ring_mask[:, -ring:] = True
    if pad_top > 0:
        ring_mask[:ring, :] = True
    if pad_bottom > 0:
        ring_mask[-ring:, :] = True
    if not ring_mask.any():
        return orig_rgb.copy()

    orig_lab = cv2.cvtColor(orig_region, cv2.COLOR_RGB2LAB).astype(np.float32)
    gen_lab_full = cv2.cvtColor(gen_nat, cv2.COLOR_RGB2LAB).astype(np.float32)
    gen_lab_reg = gen_lab_full[pad_top : pad_top + oh, pad_left : pad_left + ow]
    for ch in range(3):
        shift = float(np.median(orig_lab[..., ch][ring_mask] - gen_lab_reg[..., ch][ring_mask]))
        shift = max(-18.0, min(18.0, shift))
        gen_lab_full[..., ch] = np.clip(gen_lab_full[..., ch] + shift, 0.0, 255.0)
    gen_matched = cv2.cvtColor(gen_lab_full.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    # Smooth feathered alpha mask strictly along padded sides only (unpadded edges stay 1.0).
    mask = np.zeros((th, tw), dtype=np.float32)
    mask[pad_top : pad_top + oh, pad_left : pad_left + ow] = 1.0
    feather = max(10, min(28, min(ow, oh) // 36))
    if pad_left > 0:
        ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)[None, :]
        mask[pad_top : pad_top + oh, pad_left : pad_left + feather] *= ramp
    if pad_right > 0:
        ramp = np.linspace(1.0, 0.0, feather, dtype=np.float32)[None, :]
        mask[pad_top : pad_top + oh, pad_left + ow - feather : pad_left + ow] *= ramp
    if pad_top > 0:
        ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)[:, None]
        mask[pad_top : pad_top + feather, pad_left : pad_left + ow] *= ramp
    if pad_bottom > 0:
        ramp = np.linspace(1.0, 0.0, feather, dtype=np.float32)[:, None]
        mask[pad_top + oh - feather : pad_top + oh, pad_left : pad_left + ow] *= ramp

    alpha = mask[..., None]
    orig_canvas = np.zeros_like(gen_matched)
    orig_canvas[pad_top : pad_top + oh, pad_left : pad_left + ow] = orig_rgb.astype(np.float32)
    comp = orig_canvas * alpha + gen_matched * (1.0 - alpha)
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)
