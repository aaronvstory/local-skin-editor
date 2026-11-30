"""Generate custom studio app icons (.ico, .png, favicon) + measured render sheet."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent


def render_master_icon(size: int = 1024) -> Image.Image:
    """Render a sculpted editorial darkroom aperture & split-skin emblem at high res."""
    # Supersample 2x for razor-sharp anti-aliased geometry.
    S = size * 2
    y, x = np.mgrid[0:S, 0:S].astype(np.float32)
    cx = cy = (S - 1) / 2.0
    nx = (x - cx) / (S * 0.5)
    ny = (y - cy) / (S * 0.5)

    # 1. Squircle mask (macOS / modern Windows 11 superellipse).
    pad = 0.055
    sx = np.abs(nx) / (1.0 - pad)
    sy = np.abs(ny) / (1.0 - pad)
    squircle_d = (sx**4.6 + sy**4.6) ** (1.0 / 4.6)
    alpha_mask = np.clip((1.0 - squircle_d) * (S * 0.16), 0.0, 1.0)

    # 2. Rich obsidian-bronze studio lighting gradient (warm top-left studio key light).
    rad = np.sqrt((nx + 0.22) ** 2 + (ny + 0.28) ** 2)
    bg_r = np.clip(32.0 - 15.0 * rad + 10.0 * np.exp(-rad * 2.2), 11, 44)
    bg_g = np.clip(30.0 - 14.0 * rad + 8.0 * np.exp(-rad * 2.2), 11, 40)
    bg_b = np.clip(28.0 - 13.0 * rad + 5.0 * np.exp(-rad * 2.2), 10, 36)

    # Subtle outer warm-champagne bevel rim on the squircle edge.
    rim = np.exp(-((squircle_d - 0.985) / 0.013) ** 2) * (0.65 - 0.35 * ny)
    bg_r = np.clip(bg_r + rim * 95.0, 0, 255)
    bg_g = np.clip(bg_g + rim * 76.0, 0, 255)
    bg_b = np.clip(bg_b + rim * 48.0, 0, 255)

    # 3. Sculpted central darkroom lens well (recessed circular optical bezel).
    r = np.sqrt(nx**2 + ny**2)
    angle = np.arctan2(ny, nx)  # -pi .. pi

    # Subtle warm ambient glow behind the optical ring.
    glow = np.exp(-((r - 0.46) / 0.19) ** 2) * 0.32
    bg_r = np.clip(bg_r + glow * 190.0, 0, 255)
    bg_g = np.clip(bg_g + glow * 130.0, 0, 255)
    bg_b = np.clip(bg_b + glow * 58.0, 0, 255)

    # Inner recessed lens cavity.
    cavity = np.clip((0.55 - r) * 35.0, 0.0, 1.0)
    cav_r = 12.0 + 14.0 * np.exp(-((nx + 0.18) ** 2 + (ny + 0.22) ** 2) * 4.5)
    cav_g = 11.5 + 11.0 * np.exp(-((nx + 0.18) ** 2 + (ny + 0.22) ** 2) * 4.5)
    cav_b = 11.0 + 8.0 * np.exp(-((nx + 0.18) ** 2 + (ny + 0.22) ** 2) * 4.5)
    bg_r = bg_r * (1.0 - cavity) + cav_r * cavity
    bg_g = bg_g * (1.0 - cavity) + cav_g * cavity
    bg_b = bg_b * (1.0 - cavity) + cav_b * cavity

    # 4. Split-curtain dual optical ring:
    # Left half: cool alabaster ivory (original/reference precision)
    # Right half: warm brushed champagne-amber (enhanced authentic skin)
    ring_outer = 0.575
    ring_inner = 0.415
    ring_m = np.clip((ring_outer - r) * 140.0, 0.0, 1.0) * np.clip((r - ring_inner) * 140.0, 0.0, 1.0)
    # Crisp vertical split gap at x=0 (before/after signature notch!).
    split_gap = np.clip((np.abs(nx) - 0.024) * 160.0, 0.0, 1.0)
    ring_m = ring_m * split_gap

    # Metallic directional sheen along the ring.
    sheen = 0.78 + 0.22 * np.cos(angle + 0.85)
    is_right = (nx >= 0).astype(np.float32)

    # Left arc: sculpted warm alabaster / platinum.
    l_r, l_g, l_b = 236.0 * sheen, 232.0 * sheen, 224.0 * sheen
    # Right arc: brushed champagne gold / amber.
    r_r, r_g, r_b = 236.0 * sheen, 178.0 * sheen, 96.0 * sheen

    ring_r = l_r * (1.0 - is_right) + r_r * is_right
    ring_g = l_g * (1.0 - is_right) + r_g * is_right
    ring_b = l_b * (1.0 - is_right) + r_b * is_right

    bg_r = bg_r * (1.0 - ring_m) + ring_r * ring_m
    bg_g = bg_g * (1.0 - ring_m) + ring_g * ring_m
    bg_b = bg_b * (1.0 - ring_m) + ring_b * ring_m

    # 5. Inner floating precision split line + central specular aperture jewel.
    line_m = (
        np.clip((0.011 - np.abs(nx)) * 220.0, 0.0, 1.0)
        * np.clip((0.66 - np.abs(ny)) * 80.0, 0.0, 1.0)
    )
    bg_r = bg_r * (1.0 - line_m * 0.92) + 245.0 * (line_m * 0.92)
    bg_g = bg_g * (1.0 - line_m * 0.92) + 241.0 * (line_m * 0.92)
    bg_b = bg_b * (1.0 - line_m * 0.92) + 232.0 * (line_m * 0.92)

    # Central optical core disc + warm specular crescent.
    core_m = np.clip((0.18 - r) * 140.0, 0.0, 1.0)
    core_ring = np.clip((0.18 - r) * 140.0, 0.0, 1.0) * np.clip((r - 0.12) * 140.0, 0.0, 1.0)
    dot_m = np.clip((0.072 - r) * 160.0, 0.0, 1.0)

    # Dark smoked core
    bg_r = bg_r * (1.0 - core_m) + 20.0 * core_m
    bg_g = bg_g * (1.0 - core_m) + 19.0 * core_m
    bg_b = bg_b * (1.0 - core_m) + 18.0 * core_m

    # Champagne inner aperture ring
    bg_r = bg_r * (1.0 - core_ring) + 228.0 * core_ring
    bg_g = bg_g * (1.0 - core_ring) + 174.0 * core_ring
    bg_b = bg_b * (1.0 - core_ring) + 94.0 * core_ring

    # Crisp ivory center focal point
    bg_r = bg_r * (1.0 - dot_m) + 246.0 * dot_m
    bg_g = bg_g * (1.0 - dot_m) + 242.0 * dot_m
    bg_b = bg_b * (1.0 - dot_m) + 234.0 * dot_m

    rgba = np.stack(
        [
            np.clip(bg_r, 0, 255).astype(np.uint8),
            np.clip(bg_g, 0, 255).astype(np.uint8),
            np.clip(bg_b, 0, 255).astype(np.uint8),
            np.clip(alpha_mask * 255.0, 0, 255).astype(np.uint8),
        ],
        axis=-1,
    )
    img = Image.fromarray(rgba, mode="RGBA")
    return img.resize((size, size), Image.Resampling.LANCZOS)


def main() -> int:
    assets_dir = ROOT / "electron" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = ROOT / "web" / "public"
    pub_dir.mkdir(parents=True, exist_ok=True)

    master = render_master_icon(1024)
    png_path = assets_dir / "icon.png"
    ico_path = assets_dir / "icon.ico"
    fav_path = pub_dir / "favicon.png"

    master.save(png_path, format="PNG")
    master.resize((64, 64), Image.Resampling.LANCZOS).save(fav_path, format="PNG")
    master.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )

    # Measured render check across real drawn sizes + 4x sheet.
    sheet = Image.new("RGBA", (620, 310), (14, 14, 13, 255))
    sheet.paste(master.resize((256, 256), Image.Resampling.LANCZOS), (24, 27), master.resize((256, 256), Image.Resampling.LANCZOS))
    x_off = 312
    for sz in (128, 64, 32, 16):
        im = master.resize((sz, sz), Image.Resampling.LANCZOS)
        arr = np.asarray(im)
        opaque = arr[..., 3] > 20
        ink_frac = float(opaque.mean())
        lum_std = float(arr[..., :3][opaque].std())
        assert 0.50 < ink_frac < 0.98, f"Bad ink spread at {sz}px: {ink_frac}"
        assert lum_std > 28.0, f"Low interior contrast at {sz}px: {lum_std}"
        print(f"ICON {sz}x{sz}: ink={ink_frac:.3f} interior_std={lum_std:.1f} OK")
        sheet.paste(im, (x_off, 27), im)
        # 4x nearest view for small sizes
        if sz <= 32:
            z = im.resize((sz * 4, sz * 4), Image.Resampling.NEAREST)
            sheet.paste(z, (x_off, 165), z)
        x_off += max(sz + 18, 72)

    check_path = assets_dir / "_icon_render_check.png"
    sheet.save(check_path, format="PNG")
    print(f"Wrote {ico_path}, {png_path}, {fav_path}, {check_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
