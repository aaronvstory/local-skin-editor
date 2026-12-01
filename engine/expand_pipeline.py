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


# Lab (OpenCV uint8 scale) limits on the tone match: L may drift more than colour.
TONE_LIMIT = np.array([25.0, 15.0, 15.0], dtype=np.float32)
FEATHER_WORK_PX = 10.0
TONE_FIELD_SIDE = 256  # the tone field is low-frequency: build it with the original at ~256 px
EDGE_INSET_PX = 2  # skip the field rows next to the edge: green padding bleeds into them


def _outside_distance(th: int, tw: int, pl: int, pt: int, ow: int, oh: int) -> np.ndarray:
    """Pixel distance from the original rectangle (0 inside it)."""
    ys = np.arange(th, dtype=np.float32)[:, None]
    xs = np.arange(tw, dtype=np.float32)[None, :]
    dy = np.maximum(np.maximum(pt - ys, ys - (pt + oh - 1)), 0.0)
    dx = np.maximum(np.maximum(pl - xs, xs - (pl + ow - 1)), 0.0)
    return np.sqrt(dx * dx + dy * dy)


def _tone_field(
    orig_rgb: np.ndarray, gen_nat: np.ndarray, pl: int, pr: int, pt: int, pb: int
) -> np.ndarray:
    """Lab shift for the whole canvas that makes the generation match the original's tone.

    Built at low resolution (only colour/exposure drift matters, never detail): the blurred
    (orig - generated) difference inside the original, matched locally at each edge and
    easing to the global median further out. Returned at full canvas size, float32.
    """
    oh, ow = orig_rgb.shape[:2]
    th, tw = gen_nat.shape[:2]
    s = min(1.0, TONE_FIELD_SIDE / float(min(ow, oh)))
    sw, sh = max(1, round(ow * s)), max(1, round(oh * s))
    spl, spr, spt, spb = (round(v * s) for v in (pl, pr, pt, pb))
    area = cv2.INTER_AREA
    o_lab = cv2.cvtColor(cv2.resize(orig_rgb, (sw, sh), interpolation=area), cv2.COLOR_RGB2LAB)
    g_reg = gen_nat[pt : pt + oh, pl : pl + ow]
    g_lab = cv2.cvtColor(cv2.resize(g_reg, (sw, sh), interpolation=area), cv2.COLOR_RGB2LAB)
    # Clip before blurring so a shifted object or a green-bleed pixel cannot smear a streak.
    diff = np.clip(o_lab.astype(np.float32) - g_lab.astype(np.float32), -TONE_LIMIT, TONE_LIMIT)
    diff = cv2.GaussianBlur(diff, (0, 0), max(1.0, min(sw, sh) / 40.0))
    base = np.median(diff.reshape(-1, 3), axis=0)
    # Sample the edge a couple of pixels in, then replicate that row/column outward.
    k = min(EDGE_INSET_PX, (min(sw, sh) - 1) // 2)
    it, ib = (k if spt else 0), (k if spb else 0)
    il, ir = (k if spl else 0), (k if spr else 0)
    core = diff[it : sh - ib, il : sw - ir]
    field = cv2.copyMakeBorder(core, spt + it, spb + ib, spl + il, spr + ir, cv2.BORDER_REPLICATE)
    fh, fw = field.shape[:2]
    reach = max(48.0, 0.15 * min(ow, oh)) * s
    w = np.exp(-_outside_distance(fh, fw, spl, spt, sw, sh) / reach)[..., None]
    field = base + (field - base) * w
    return cv2.resize(field, (tw, th), interpolation=cv2.INTER_LINEAR)


def _grain_std(hp: np.ndarray) -> np.ndarray:
    """Per-channel noise level from high-pass samples (N, 3). MAD, so edges and hair do not
    count as grain."""
    return 1.4826 * np.median(np.abs(hp - np.median(hp, axis=0)), axis=0)


def _high_pass(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), 1.2)


def _add_grain(gen: np.ndarray, orig_rgb: np.ndarray, outside: np.ndarray, seed: int = 0) -> None:
    """Add the photo's missing sensor grain to the softer upscaled generation, in place.
    Measures the generation's grain on the visible border only (`outside`, subsampled)."""
    step = 3
    o_hp = _high_pass(orig_rgb)[::step, ::step].reshape(-1, 3)
    g_hp = _high_pass(gen)[::step, ::step][outside[::step, ::step]]
    if g_hp.size == 0:
        return
    missing = np.sqrt(np.maximum(_grain_std(o_hp) ** 2 - _grain_std(g_hp) ** 2, 0.0))
    if float(missing.max()) < 0.5:
        return
    noise = np.random.default_rng(seed).standard_normal(gen.shape[:2], dtype=np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.6)
    noise /= max(1e-6, float(noise.std()))
    for c in range(3):
        gen[..., c] += noise * float(missing[c])


def _feather_mask(oh: int, ow: int, feather: int, pl: int, pr: int, pt: int, pb: int) -> np.ndarray:
    """Alpha for the original: 1 inside, smoothstep to 0 across `feather` px on padded sides."""
    mask = np.ones((oh, ow), dtype=np.float32)
    if feather < 2:
        return mask
    ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    if pl > 0:
        mask[:, :feather] *= ramp[None, :]
    if pr > 0:
        mask[:, ow - feather :] *= ramp[::-1][None, :]
    if pt > 0:
        mask[:feather, :] *= ramp[:, None]
    if pb > 0:
        mask[oh - feather :, :] *= ramp[::-1][:, None]
    return mask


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
    generated border. Pixels more than one feather inside the original stay exact, and
    sides without padding are never feathered.
    """
    if min(pad_left, pad_right, pad_top, pad_bottom) < 0:
        raise ValueError("Padding values must be non-negative.")
    oh, ow = orig_rgb.shape[:2]
    tw = ow + pad_left + pad_right
    th = oh + pad_top + pad_bottom
    if not (pad_left or pad_right or pad_top or pad_bottom):
        return orig_rgb.copy()
    work_w, work_h = generated_work_pil.size
    upscale = max(tw / max(1, work_w), th / max(1, work_h), 1.0)
    gen_nat = np.array(generated_work_pil.convert("RGB").resize((tw, th), Image.LANCZOS), dtype=np.uint8)

    field = _tone_field(orig_rgb, gen_nat, pad_left, pad_right, pad_top, pad_bottom)
    gen_lab = cv2.cvtColor(gen_nat, cv2.COLOR_RGB2LAB).astype(np.float32)
    del gen_nat
    gen_lab += field
    del field
    np.clip(np.rint(gen_lab, out=gen_lab), 0.0, 255.0, out=gen_lab)
    gen = cv2.cvtColor(gen_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    del gen_lab

    outside = np.ones((th, tw), dtype=bool)
    outside[pad_top : pad_top + oh, pad_left : pad_left + ow] = False
    _add_grain(gen, orig_rgb, outside)

    # The generated border is upscaled from the work canvas, so it is softer than the photo.
    # A feather a few work pixels wide spreads that sharpness change instead of a hard line.
    feather = int(round(max(12.0, upscale * FEATHER_WORK_PX)))
    feather = min(feather, min(ow, oh) // 12)
    a = _feather_mask(oh, ow, feather, pad_left, pad_right, pad_top, pad_bottom)[..., None]
    inner = gen[pad_top : pad_top + oh, pad_left : pad_left + ow]
    inner *= 1.0 - a
    inner += orig_rgb.astype(np.float32) * a
    np.clip(np.rint(gen, out=gen), 0, 255, out=gen)
    return gen.astype(np.uint8)
