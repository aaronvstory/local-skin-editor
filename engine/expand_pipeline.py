"""Production Local Generative Expand (Outpainting) via FLUX.2-klein-4B + 72.5 MB Apache 2.0 LoRA.

Zero second base-model download: reuses the exact same FLUX.2-klein-4B weights with
fal/flux-2-klein-4B-outpaint-lora hot-swapped in/out. Preserves every interior pixel of
the original portrait untouched and hides the border with a local Lab tone match, an upscale-sized feather and grain matching.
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


MAX_TONE_SHIFT = 25.0
FEATHER_WORK_PX = 10.0


def _outside_distance(th: int, tw: int, pl: int, pt: int, ow: int, oh: int) -> np.ndarray:
    """Pixel distance from the original rectangle (0 inside it)."""
    ys = np.arange(th, dtype=np.float32)[:, None]
    xs = np.arange(tw, dtype=np.float32)[None, :]
    dy = np.maximum(np.maximum(pt - ys, ys - (pt + oh - 1)), 0.0)
    dx = np.maximum(np.maximum(pl - xs, xs - (pl + ow - 1)), 0.0)
    return np.sqrt(dx * dx + dy * dy)


def _grain_std(img: np.ndarray) -> np.ndarray:
    """Per-channel noise level of fine detail (image minus a light blur). MAD, so edges and
    hair do not count as grain."""
    f = img.astype(np.float32)
    hp = (f - cv2.GaussianBlur(f, (0, 0), 1.2)).reshape(-1, 3)
    return 1.4826 * np.median(np.abs(hp - np.median(hp, axis=0)), axis=0)


def _match_grain(orig_rgb: np.ndarray, gen: np.ndarray, seed: int = 0) -> np.ndarray:
    """Add the photo's missing sensor grain to the softer upscaled generation."""
    missing = np.sqrt(np.maximum(_grain_std(orig_rgb) ** 2 - _grain_std(gen) ** 2, 0.0))
    if float(missing.max()) < 0.5:
        return gen
    noise = np.random.default_rng(seed).standard_normal(gen.shape[:2]).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.6)[..., None]
    noise /= max(1e-6, float(noise.std()))
    return np.clip(gen + noise * missing[None, None, :], 0.0, 255.0)


def seamless_paste_original(
    orig_rgb: np.ndarray,
    generated_work_pil: Image.Image,
    pad_left: int,
    pad_right: int,
    pad_top: int,
    pad_bottom: int,
) -> np.ndarray:
    """Paste the untouched original over the generated canvas without a visible border.

    Three fixes for the seam: a local Lab tone match that varies along each edge, a feather
    sized to how far the work canvas was upscaled, and sensor grain added to the softer
    generated border. Pixels more than one feather inside the original stay exact.
    """
    oh, ow = orig_rgb.shape[:2]
    tw = ow + pad_left + pad_right
    th = oh + pad_top + pad_bottom
    if not (pad_left or pad_right or pad_top or pad_bottom):
        return orig_rgb.copy()
    work_w, work_h = generated_work_pil.size
    upscale = max(tw / max(1, work_w), th / max(1, work_h), 1.0)
    gen_nat = np.array(generated_work_pil.convert("RGB").resize((tw, th), Image.LANCZOS), dtype=np.uint8)

    # Tone field: blurred (orig - generated) inside the original, so content detail drops out
    # and only colour/exposure drift remains. It varies along each edge, unlike one global shift.
    orig_lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gen_lab = cv2.cvtColor(gen_nat, cv2.COLOR_RGB2LAB).astype(np.float32)
    gen_reg = gen_lab[pad_top : pad_top + oh, pad_left : pad_left + ow]
    sigma = max(6.0, min(ow, oh) / 40.0)
    diff = cv2.GaussianBlur(orig_lab - gen_reg, (0, 0), sigma)
    diff = np.clip(diff, -MAX_TONE_SHIFT, MAX_TONE_SHIFT)
    base = np.median(diff.reshape(-1, 3), axis=0)
    field = cv2.copyMakeBorder(diff, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE)
    # Full local match at the edge, easing to the global shift further out.
    reach = max(48.0, 0.15 * min(ow, oh))
    w = np.exp(-_outside_distance(th, tw, pad_left, pad_top, ow, oh) / reach)[..., None]
    gen_lab = np.clip(gen_lab + base + (field - base) * w, 0.0, 255.0)
    gen_matched = cv2.cvtColor(gen_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    # The generated border is upscaled from the work canvas, so it is softer than the photo.
    # A feather a few work pixels wide spreads that sharpness change instead of a hard line.
    feather = int(round(max(12.0, upscale * FEATHER_WORK_PX)))
    feather = max(2, min(feather, min(ow, oh) // 6))
    ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)  # smoothstep
    mask = np.ones((oh, ow), dtype=np.float32)
    if pad_left > 0:
        mask[:, :feather] *= ramp[None, :]
    if pad_right > 0:
        mask[:, ow - feather :] *= ramp[::-1][None, :]
    if pad_top > 0:
        mask[:feather, :] *= ramp[:, None]
    if pad_bottom > 0:
        mask[oh - feather :, :] *= ramp[::-1][:, None]

    gen_matched = _match_grain(orig_rgb, gen_matched)

    comp = gen_matched.copy()
    inner = comp[pad_top : pad_top + oh, pad_left : pad_left + ow]
    a = mask[..., None]
    comp[pad_top : pad_top + oh, pad_left : pad_left + ow] = orig_rgb.astype(np.float32) * a + inner * (1.0 - a)
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)
