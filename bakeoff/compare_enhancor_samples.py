"""Interactive Visual Comparison Studio: Original vs Enhancor Official vs Local Models.

Runs cached local engines on enhancor-samples/source.jpg and builds a polished,
self-contained interactive showcase at bakeoff/enhancor_head_to_head.html with:
- Hero Enhancor-V4-style draggable BEFORE / AFTER split-curtain
- One-click LEFT / RIGHT model pills + Mode (Standard/Heavy) + Strength toggles
- Instant Face / 200% Cheek Pores / 200% Eye & Lip Edge view modes inside the slider
- Clean metrics table (speed, VRAM, identity %, $0 cost) and click-to-compare gallery
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None

import cv2
import numpy as np

from bakeoff.run_bakeoff import (
    ALL_ENGINES,
    CLASS_ID,
    DEFAULT_LOCKED,
    BiSeNetParser,
    FaceAnalyzer,
    compute_square_crop,
    ecc_align,
    img_to_data_uri,
    recomposite_native,
    strength_for,
    verify_f_volume,
    working_size,
)

SAMPLES_DIR = ROOT_DIR / "enhancor-samples"
SAMPLES_OUT = ROOT_DIR / "bakeoff" / "samples_out"
REPORT_OUT = ROOT_DIR / "bakeoff" / "enhancor_head_to_head.html"
ENTRIES_JSON = SAMPLES_OUT / "entries.json"

FRIENDLY_ENGINE_NAMES = {
    "realvisxl": "RealVisXL V5.0",
    "flux2_klein": "FLUX.2 klein 4B",
    "z_image_turbo": "Z-Image Turbo",
    "flux1_dev_realskin": "FLUX.1-dev + RealSkin v2",
}


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def _detect_kps(rgb: np.ndarray, analyzer: FaceAnalyzer) -> np.ndarray:
    """Detect 5-point facial landmarks in native pixel coordinates of *rgb*."""
    h, w = rgb.shape[:2]
    scale = 1.0
    det = rgb
    if max(h, w) > 2000:
        scale = 1920.0 / max(h, w)
        det = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    faces = analyzer.app.get(cv2.cvtColor(det, cv2.COLOR_RGB2BGR))
    if not faces:
        raise RuntimeError("No face detected for landmark alignment.")
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    return (f.kps / scale).astype(np.float32)


def _fit_similarity_umeyama(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Exact least-squares 4-DOF similarity transform (scale + rotation + shift)
    across all 5 facial landmarks (no points dropped)."""
    src = src_pts.astype(np.float64)
    dst = dst_pts.astype(np.float64)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    var_s = float(np.sum(cs ** 2) / len(src))
    if var_s < 1e-9:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    cov = (cd.T @ cs) / len(src)
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1.0
    R = U @ np.diag(d) @ Vt
    scale = float(np.sum(S * d) / var_s)
    t = mu_d - scale * (R @ mu_s)
    M = np.zeros((2, 3), dtype=np.float32)
    M[:, :2] = (scale * R).astype(np.float32)
    M[:, 2] = t.astype(np.float32)
    return M


def _measure_landmark_err(rgb: np.ndarray, orig_kps: np.ndarray, analyzer: FaceAnalyzer) -> float:
    try:
        pk = _detect_kps(rgb, analyzer)
        return float(np.hypot(pk[:, 0] - orig_kps[:, 0], pk[:, 1] - orig_kps[:, 1]).max())
    except Exception:
        return -1.0


def _align_reference_to_source(
    ref_rgb: np.ndarray,
    orig_full: np.ndarray,
    orig_kps: np.ndarray,
    crop_box,
    analyzer: FaceAnalyzer,
) -> tuple[np.ndarray, float]:
    """Warp *ref_rgb* (any resolution/crop/aspect) into *orig_full*'s exact
    pixel coordinates using 5-point Umeyama similarity + guarded ECC polish.
    Returns (aligned_rgb, max_landmark_error_px)."""
    ih, iw = orig_full.shape[:2]
    ref_kps = _detect_kps(ref_rgb, analyzer)

    # Step 1: exact 4-DOF least-squares similarity across all 5 landmarks.
    M_use = _fit_similarity_umeyama(ref_kps, orig_kps)
    rh, rw = ref_rgb.shape[:2]
    src_for_warp = ref_rgb
    if max(rh, rw) > max(ih, iw) * 2:
        ds = (max(ih, iw) * 2.0) / max(rh, rw)
        src_for_warp = cv2.resize(
            ref_rgb, (int(round(rw * ds)), int(round(rh * ds))), interpolation=cv2.INTER_AREA
        )
        M_use = M_use.copy()
        M_use[:, :2] /= ds
    aligned = cv2.warpAffine(
        src_for_warp,
        M_use,
        (iw, ih),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    err1 = _measure_landmark_err(aligned, orig_kps, analyzer)

    # Step 2: guarded sub-pixel ECC polish (keep ONLY if it improves landmark alignment).
    x1, y1, x2, y2 = crop_box
    g_o = cv2.GaussianBlur(
        cv2.cvtColor(orig_full[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 3.0
    )
    g_r = cv2.GaussianBlur(
        cv2.cvtColor(aligned[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 3.0
    )
    warp = np.eye(2, 3, dtype=np.float32)
    best_img = aligned
    best_err = err1
    try:
        cc, warp = cv2.findTransformECC(
            g_o, g_r, warp, cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 3
        )
        shift = float(np.hypot(warp[0, 2], warp[1, 2]))
        if cc >= 0.88 and shift <= 4.0:
            R = warp[:, :2]
            t = warp[:, 2]
            p0 = np.array([x1, y1], dtype=np.float32)
            t_full = t + p0 - R @ p0
            warp_full = np.hstack([R, t_full.reshape(2, 1)]).astype(np.float32)
            cand = cv2.warpAffine(
                aligned,
                warp_full,
                (iw, ih),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            err2 = _measure_landmark_err(cand, orig_kps, analyzer)
            if err2 >= 0 and (best_err < 0 or err2 <= best_err):
                best_img = cand
                best_err = err2
    except cv2.error:
        pass

    return best_img, round(best_err, 2)


def _compute_zoom_boxes(
    crop_box,
    orig_kps: np.ndarray,
    labels_o_work: np.ndarray,
) -> Dict[str, tuple[int, int, int]]:
    """Compute fixed (bx1, by1, side) single-region crop boxes in face-crop coordinates
    once from source.jpg so every model gets 100% identical un-spliced zoom framing."""
    x1, y1, x2, y2 = crop_box
    nat_w, nat_h = x2 - x1, y2 - y1
    kps_local = orig_kps - np.array([[x1, y1]], dtype=np.float32)

    def _clamped_box(cx: float, cy: float, frac: float) -> tuple[int, int, int]:
        side = max(112, int(round(min(nat_w, nat_h) * frac)))
        bx1 = int(round(max(0, min(cx - side / 2.0, nat_w - side))))
        by1 = int(round(max(0, min(cy - side / 2.0, nat_h - side))))
        return (bx1, by1, side)

    # 1. Cheek skin & pores (between left eye and left mouth corner, shifted slightly outward).
    le = kps_local[0]
    lm = kps_local[3]
    cheek_cx = float(le[0] - (kps_local[2][0] - le[0]) * 0.25)
    cheek_cy = float(le[1] * 0.45 + lm[1] * 0.55)
    # 2. Eye & brow detail (centered on viewer-left eye + brow).
    eye_cx = float(le[0])
    eye_cy = float(le[1] - nat_h * 0.02)
    # 3. Lips & chin detail (centered cleanly on mouth midpoint).
    rm = kps_local[4]
    lip_cx = float((lm[0] + rm[0]) * 0.5)
    lip_cy = float((lm[1] + rm[1]) * 0.5 + nat_h * 0.01)

    return {
        "cheek": _clamped_box(cheek_cx, cheek_cy, 0.27),
        "eye": _clamped_box(eye_cx, eye_cy, 0.27),
        "lip": _clamped_box(lip_cx, lip_cy, 0.27),
    }


def _slice_zoom_crops(
    rgb_u8: np.ndarray,
    crop_box,
    zoom_boxes: Dict[str, tuple[int, int, int]],
) -> Dict[str, np.ndarray]:
    x1, y1, x2, y2 = crop_box
    face_rgb = rgb_u8[y1:y2, x1:x2]
    out: Dict[str, np.ndarray] = {}
    for name, (bx1, by1, side) in zoom_boxes.items():
        patch = face_rgb[by1 : by1 + side, bx1 : bx1 + side]
        out[name] = cv2.resize(patch, (320, 320), interpolation=cv2.INTER_CUBIC)
    return out


def _make_entry(
    entry_id: str,
    group: str,
    engine_key: str,
    label: str,
    short_label: str,
    mode: str,
    realism: float,
    warm_s: float,
    vram_mib: float,
    recomp_ms: float,
    rgb_native: np.ndarray,
    orig_full: np.ndarray,
    orig_kps: np.ndarray,
    crop_box,
    zoom_boxes: Dict[str, tuple[int, int, int]],
    analyzer: FaceAnalyzer,
    native_dims: str,
    align_to_source: bool = False,
) -> Dict[str, Any]:
    ih, iw = orig_full.shape[:2]
    align_err = 0.0
    if align_to_source:
        aligned_ref, align_err = _align_reference_to_source(
            rgb_native, orig_full, orig_kps, crop_box, analyzer
        )
    elif rgb_native.shape[:2] != (ih, iw):
        aligned_ref = cv2.resize(rgb_native, (iw, ih), interpolation=cv2.INTER_AREA)
        align_err = round(_measure_landmark_err(aligned_ref, orig_kps, analyzer), 2)
    else:
        aligned_ref = rgb_native
        align_err = round(_measure_landmark_err(aligned_ref, orig_kps, analyzer), 2)
    x1, y1, x2, y2 = crop_box
    sim = analyzer.identity_similarity(orig_full, aligned_ref)
    crops = _slice_zoom_crops(aligned_ref, crop_box, zoom_boxes)
    face_crop = aligned_ref[y1:y2, x1:x2]
    return {
        "id": entry_id,
        "group": group,
        "engine_key": engine_key,
        "label": label,
        "short_label": short_label,
        "mode": mode,
        "realism": realism,
        "warm_s": warm_s,
        "vram_mib": vram_mib,
        "recomp_ms": recomp_ms,
        "identity_cos": sim,
        "align_err_px": align_err,
        "native_dims": native_dims,
        "face_uri": img_to_data_uri(face_crop, max_dim=880, fmt="JPEG", quality=90),
        "full_uri": img_to_data_uri(aligned_ref, max_dim=880, fmt="JPEG", quality=88),
        "cheek_uri": img_to_data_uri(crops["cheek"], fmt="JPEG", quality=94),
        "eye_uri": img_to_data_uri(crops["eye"], fmt="JPEG", quality=94),
        "lip_uri": img_to_data_uri(crops["lip"], fmt="JPEG", quality=94),
    }


def build_html(entries: List[Dict[str, Any]], source_dims: str, out_path: Path) -> None:
    entries_json = json.dumps(entries)

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Local Skin Editor · Model Comparison Studio</title>
<style>
  :root {{
    --bg:#09090b; --surface:#121216; --card:#18181d; --border:#27272f;
    --text:#f4f4f5; --dim:#a1a1aa; --blue:#2563eb; --blue-hi:#3b82f6;
    --green:#16a34a; --amber:#d97706;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text); font-family:Segoe UI, system-ui, -apple-system, sans-serif; }}
  .topbar {{ position:sticky; top:0; z-index:20; background:rgba(12,12,15,0.92); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); padding:12px 24px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }}
  .brand {{ display:flex; align-items:center; gap:10px; font-weight:700; font-size:16px; }}
  .brand .dot {{ width:10px; height:10px; border-radius:50%; background:var(--blue-hi); box-shadow:0 0 10px var(--blue-hi); }}
  .pill-meta {{ font-size:12px; color:var(--dim); background:var(--card); border:1px solid var(--border); padding:5px 10px; border-radius:99px; white-space:nowrap; }}
  .wrap {{ max-width:1360px; margin:0 auto; padding:20px 24px 48px; }}
  .studio {{ display:grid; grid-template-columns:340px 1fr; gap:18px; align-items:start; }}
  @media (max-width: 980px) {{ .studio {{ grid-template-columns:1fr; }} }}
  .panel {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:16px; display:flex; flex-direction:column; gap:14px; }}
  .sec-title {{ font-size:11px; text-transform:uppercase; letter-spacing:0.08em; color:var(--dim); font-weight:700; margin-bottom:6px; }}
  .btn-stack {{ display:flex; flex-direction:column; gap:6px; }}
  .pick-btn {{ width:100%; text-align:left; background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:9px 11px; font-size:13px; cursor:pointer; display:flex; justify-content:space-between; align-items:center; gap:8px; transition:border-color 0.15s, background 0.15s; }}
  .pick-btn:hover {{ border-color:#52525b; background:#1f1f26; }}
  .pick-btn.active-left {{ border-color:#60a5fa; background:#172554; }}
  .pick-btn.active-right {{ border-color:#22c55e; background:#14532d; }}
  .pick-btn.active-ref {{ border-color:#f59e0b; background:#451a03; }}
  .tag-mini {{ font-size:10px; padding:2px 6px; border-radius:99px; font-weight:700; white-space:nowrap; background:#27272f; color:var(--dim); }}
  .active-left .tag-mini {{ background:#2563eb; color:#fff; }}
  .active-right .tag-mini {{ background:#16a34a; color:#fff; }}
  .active-ref .tag-mini {{ background:#d97706; color:#fff; }}
  .seg {{ display:flex; gap:6px; flex-wrap:wrap; }}
  .seg button {{ flex:1 1 auto; background:var(--card); color:var(--dim); border:1px solid var(--border); border-radius:8px; padding:7px 10px; font-size:12px; font-weight:600; cursor:pointer; white-space:nowrap; }}
  .seg button.active {{ background:var(--blue); color:#fff; border-color:var(--blue-hi); }}
  .stage-card {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:16px; display:flex; flex-direction:column; gap:12px; }}
  .stage-bar {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }}
  .stage-wrap {{ display:flex; justify-content:center; align-items:center; background:#070709; border:1px solid var(--border); border-radius:12px; padding:10px; }}
  .stage {{ position:relative; width:min(760px, 100%); aspect-ratio:1/1; overflow:hidden; border-radius:8px; user-select:none; cursor:ew-resize; background:#09090b; }}
  .stage.portrait {{ aspect-ratio:9/16; width:min(460px, 100%); }}
  .stage img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; pointer-events:none; }}
  #rightWrap {{ position:absolute; inset:0; overflow:hidden; clip-path:inset(0 0 0 50%); }}
  #divider {{ position:absolute; top:0; bottom:0; left:50%; width:2px; background:#fff; box-shadow:0 0 8px rgba(0,0,0,0.8); transform:translateX(-1px); pointer-events:none; }}
  #knob {{ position:absolute; top:50%; left:50%; width:42px; height:42px; border-radius:50%; background:#fff; color:#111; font-weight:800; font-size:14px; display:flex; align-items:center; justify-content:center; transform:translate(-50%,-50%); box-shadow:0 4px 16px rgba(0,0,0,0.65); pointer-events:none; }}
  .pill {{ position:absolute; top:12px; padding:5px 11px; border-radius:8px; background:rgba(9,9,11,0.82); border:1px solid rgba(255,255,255,0.14); font-size:12px; font-weight:600; pointer-events:none; backdrop-filter:blur(6px); }}
  .pill.left {{ left:12px; color:#93c5fd; }}
  .pill.right {{ right:12px; color:#86efac; }}
  .hint {{ position:absolute; bottom:12px; left:50%; transform:translateX(-50%); padding:5px 12px; border-radius:99px; background:rgba(9,9,11,0.78); color:#d4d4d8; font-size:12px; pointer-events:none; white-space:nowrap; }}
  .metrics-row {{ display:flex; flex-wrap:wrap; gap:10px; }}
  .mcard {{ flex:1 1 180px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }}
  .mcard .k {{ font-size:11px; color:var(--dim); }}
  .mcard .v {{ font-size:15px; font-weight:700; margin-top:2px; }}
  .gallery-sec {{ margin-top:24px; }}
  .gallery {{ display:flex; flex-wrap:wrap; gap:12px; margin-top:10px; }}
  .gcard {{ flex:1 1 285px; max-width:335px; background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:10px; display:flex; flex-direction:column; gap:7px; }}
  .gcard.ref {{ border-color:#92400e; }}
  .gcard.local {{ border-color:#166534; }}
  .gcard.orig {{ border-color:#1d4ed8; }}
  .gtag {{ font-size:12px; font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .gcard img.thumb {{ width:100%; border-radius:6px; cursor:pointer; display:block; }}
  .gcrops {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:5px; }}
  .gcrop-box {{ position:relative; border-radius:5px; overflow:hidden; border:1px solid var(--border); cursor:pointer; background:#09090b; }}
  .gcrop-box img {{ width:100%; display:block; aspect-ratio:1/1; object-fit:cover; }}
  .gcrop-cap {{ position:absolute; left:4px; bottom:4px; font-size:10px; font-weight:700; padding:1px 5px; border-radius:4px; background:rgba(9,9,11,0.78); color:#e4e4e7; pointer-events:none; }}
  .gmeta {{ font-size:11px; color:var(--dim); }}
  .gacts {{ display:flex; gap:6px; }}
  .gacts button {{ flex:1; background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 8px; font-size:12px; font-weight:600; cursor:pointer; }}
  .gacts button:hover {{ background:#27272f; }}
</style></head><body>

<div class="topbar">
  <div class="brand"><span class="dot"></span> Local Skin Editor · Side-by-Side Comparison Studio</div>
  <div class="pill-meta">Source: enhancor-samples/source.jpg ({html.escape(source_dims)}) · Local runs cost $0</div>
</div>

<div class="wrap">
  <div class="studio">
    <div class="panel">
      <div>
        <div class="sec-title">1. Left Side (Baseline to compare against)</div>
        <div class="btn-stack" id="leftList"></div>
      </div>

      <div>
        <div class="sec-title">2. Right Side (Model to inspect)</div>
        <div class="btn-stack" id="rightList"></div>
      </div>

      <div>
        <div class="sec-title">3. Local Model Mode &amp; Strength</div>
        <div class="seg" id="modeSeg">
          <button class="active" onclick="setMode('standard', this)">Standard (Identity)</button>
          <button onclick="setMode('heavy', this)">Heavy (Stronger)</button>
        </div>
        <div class="seg" style="margin-top:6px;" id="realSeg">
          <button class="active" onclick="setRealism(1.3, this)">Realism 1.3 (Balanced)</button>
          <button onclick="setRealism(3.0, this)">Realism 3.0 (Detailed)</button>
        </div>
      </div>

      <div>
        <div class="sec-title">4. Zoom View inside Slider</div>
        <div class="seg" id="viewSeg">
          <button class="active" onclick="setView('face_uri', false, this)">Face Close-Up</button>
          <button onclick="setView('cheek_uri', false, this)">200% Cheek</button>
          <button onclick="setView('eye_uri', false, this)">200% Eye</button>
          <button onclick="setView('lip_uri', false, this)">200% Lips</button>
          <button onclick="setView('full_uri', true, this)">Full 9:16</button>
        </div>
      </div>
    </div>

    <div class="stage-card">
      <div class="stage-bar">
        <strong id="compareTitle">Comparing...</strong>
        <div class="seg" style="flex:0 0 auto;">
          <button onclick="swapSides()">Swap Left / Right</button>
          <button onclick="setSplit(50)">Center 50%</button>
        </div>
      </div>

      <div class="stage-wrap">
        <div class="stage" id="stage">
          <img id="imgLeft" alt="Before"/>
          <div id="rightWrap"><img id="imgRight" alt="After"/></div>
          <div id="divider"></div>
          <div id="knob">&lt; &gt;</div>
          <div class="pill left" id="pillLeft">LEFT</div>
          <div class="pill right" id="pillRight">RIGHT</div>
          <div class="hint">Drag left and right to compare</div>
        </div>
      </div>

      <div class="metrics-row" id="metricsRow"></div>
    </div>
  </div>

  <div class="gallery-sec">
    <div class="sec-title">All Rendered Outputs (Click any image to load on RIGHT)</div>
    <div class="gallery" id="gallery"></div>
  </div>
</div>

<script>
const ENTRIES = {entries_json};
const BY_ID = Object.fromEntries(ENTRIES.map(e => [e.id, e]));

let leftId = "original";
let rightModelKey = null;
let rightExactId = null;
let mode = "standard";
let realism = 1.3;
let viewKey = "face_uri";
let splitPct = 50;

const localEngines = [...new Set(ENTRIES.filter(e => e.group === "LOCAL").map(e => e.engine_key))];
const officialRefs = ENTRIES.filter(e => e.group === "ENHANCOR OFFICIAL");

if (localEngines.length > 0) {{
  rightModelKey = localEngines[0];
}} else if (officialRefs.length > 0) {{
  rightExactId = officialRefs[0].id;
}} else {{
  rightExactId = "original";
}}

function resolveRight() {{
  if (rightExactId && BY_ID[rightExactId]) return BY_ID[rightExactId];
  const exact = ENTRIES.find(e => e.group === "LOCAL" && e.engine_key === rightModelKey && e.mode === mode && Math.abs(e.realism - realism) < 0.05);
  if (exact) return exact;
  return ENTRIES.find(e => e.group === "LOCAL" && e.engine_key === rightModelKey) || ENTRIES[0];
}}

function setSplit(pct) {{
  splitPct = Math.max(0, Math.min(100, pct));
  document.getElementById("rightWrap").style.clipPath = `inset(0 0 0 ${{splitPct}}%)`;
  document.getElementById("divider").style.left = `${{splitPct}}%`;
  document.getElementById("knob").style.left = `${{splitPct}}%`;
}}

function renderSidebar() {{
  const leftList = document.getElementById("leftList");
  const leftItems = [
    BY_ID["original"],
    ...officialRefs,
    ...localEngines.map(k => ENTRIES.find(e => e.group === "LOCAL" && e.engine_key === k && e.mode === mode && Math.abs(e.realism - realism) < 0.05) || ENTRIES.find(e => e.engine_key === k))
  ].filter(Boolean);

  leftList.innerHTML = leftItems.map(e => {{
    const active = e.id === leftId ? "active-left" : "";
    const tag = e.group === "ORIGINAL" ? "ORIGINAL" : (e.group === "ENHANCOR OFFICIAL" ? "PAID REF" : "LOCAL $0");
    return `<button class="pick-btn ${{active}}" onclick="pickLeft('${{e.id}}')"><span>${{e.short_label}}</span><span class="tag-mini">${{tag}}</span></button>`;
  }}).join("");

  const rightList = document.getElementById("rightList");
  const curRight = resolveRight();
  const rightBtns = [];
  for (const k of localEngines) {{
    const sample = ENTRIES.find(e => e.group === "LOCAL" && e.engine_key === k && e.mode === mode && Math.abs(e.realism - realism) < 0.05) || ENTRIES.find(e => e.engine_key === k);
    const active = (!rightExactId && rightModelKey === k) ? "active-right" : "";
    rightBtns.push(`<button class="pick-btn ${{active}}" onclick="pickRightModel('${{k}}')"><span>${{sample.short_label}}</span><span class="tag-mini">${{sample.warm_s}}s · $0</span></button>`);
  }}
  for (const ref of officialRefs) {{
    const active = (rightExactId === ref.id) ? "active-ref" : "";
    rightBtns.push(`<button class="pick-btn ${{active}}" onclick="pickRightExact('${{ref.id}}')"><span>${{ref.short_label}}</span><span class="tag-mini">PAID REF</span></button>`);
  }}
  rightList.innerHTML = rightBtns.join("");
}}

function renderStage() {{
  const l = BY_ID[leftId] || ENTRIES[0];
  const r = resolveRight();
  document.getElementById("imgLeft").src = l[viewKey];
  document.getElementById("imgRight").src = r[viewKey];
  document.getElementById("pillLeft").textContent = `LEFT · ${{l.label}}`;
  document.getElementById("pillRight").textContent = `RIGHT · ${{r.label}}`;
  document.getElementById("compareTitle").textContent = `${{l.short_label}}  vs  ${{r.label}}`;

  const simPct = v => v == null ? "n/a" : `${{(v * 100).toFixed(1)}}%`;
  document.getElementById("metricsRow").innerHTML = `
    <div class="mcard"><div class="k">RIGHT Speed</div><div class="v">${{r.warm_s > 0 ? r.warm_s + "s local" : "Cloud / Ref"}}</div></div>
    <div class="mcard"><div class="k">RIGHT Peak VRAM</div><div class="v">${{r.vram_mib > 0 ? (r.vram_mib/1024).toFixed(1) + " GB" : "n/a"}}</div></div>
    <div class="mcard"><div class="k">Identity Match (RIGHT vs Original)</div><div class="v">${{simPct(r.identity_cos)}}</div></div>
    <div class="mcard"><div class="k">RIGHT Native Resolution</div><div class="v">${{r.native_dims}}</div></div>
  `;
}}

function renderGallery() {{
  const gal = document.getElementById("gallery");
  gal.innerHTML = ENTRIES.map(e => {{
    const cls = e.group === "ORIGINAL" ? "gcard orig" : (e.group === "ENHANCOR OFFICIAL" ? "gcard ref" : "gcard local");
    const sim = e.identity_cos == null ? "n/a" : `${{(e.identity_cos * 100).toFixed(1)}}%`;
    const speed = e.warm_s > 0 ? `${{e.warm_s}}s · ${{(e.vram_mib/1024).toFixed(1)}}GB · $0` : e.group;
    return `<div class="${{cls}}">
      <div class="gtag" title="${{e.label}}">${{e.label}}</div>
      <img class="thumb" src="${{e.face_uri}}" onclick="pickRightExact('${{e.id}}')" title="Load on RIGHT"/>
      <div class="gcrops">
        <div class="gcrop-box" onclick="pickRightExact('${{e.id}}'); setView('cheek_uri', false, document.querySelectorAll('#viewSeg button')[1])" title="200% cheek skin"><img src="${{e.cheek_uri}}" alt="Cheek"/><span class="gcrop-cap">Cheek</span></div>
        <div class="gcrop-box" onclick="pickRightExact('${{e.id}}'); setView('eye_uri', false, document.querySelectorAll('#viewSeg button')[2])" title="200% eye and brow"><img src="${{e.eye_uri}}" alt="Eye"/><span class="gcrop-cap">Eye</span></div>
        <div class="gcrop-box" onclick="pickRightExact('${{e.id}}'); setView('lip_uri', false, document.querySelectorAll('#viewSeg button')[3])" title="200% lips and chin"><img src="${{e.lip_uri}}" alt="Lips"/><span class="gcrop-cap">Lips</span></div>
      </div>
      <div class="gmeta">${{speed}} · ID ${{sim}} · ${{e.native_dims}}</div>
      <div class="gacts">
        <button onclick="pickLeft('${{e.id}}')">Set LEFT</button>
        <button onclick="pickRightExact('${{e.id}}')">Set RIGHT</button>
      </div>
    </div>`;
  }}).join("");
}}

function pickLeft(id) {{ leftId = id; renderSidebar(); renderStage(); window.scrollTo({{top:0, behavior:"smooth"}}); }}
function pickRightModel(key) {{ rightModelKey = key; rightExactId = null; renderSidebar(); renderStage(); }}
function pickRightExact(id) {{ rightExactId = id; renderSidebar(); renderStage(); window.scrollTo({{top:0, behavior:"smooth"}}); }}
function setMode(m, btn) {{
  mode = m; rightExactId = null;
  document.querySelectorAll("#modeSeg button").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderSidebar(); renderStage();
}}
function setRealism(r, btn) {{
  realism = r; rightExactId = null;
  document.querySelectorAll("#realSeg button").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderSidebar(); renderStage();
}}
function setView(key, isPortrait, btn) {{
  viewKey = key;
  document.getElementById("stage").classList.toggle("portrait", isPortrait);
  document.querySelectorAll("#viewSeg button").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  renderStage();
}}
function swapSides() {{
  const r = resolveRight();
  const oldL = leftId;
  leftId = r.id;
  rightExactId = oldL;
  renderSidebar(); renderStage();
}}

const stage = document.getElementById("stage");
let dragging = false;
function updateFromEvent(e) {{
  const rect = stage.getBoundingClientRect();
  const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
  setSplit((x / rect.width) * 100);
}}
stage.addEventListener("mousedown", e => {{ dragging = true; updateFromEvent(e); }});
window.addEventListener("mousemove", e => {{ if (dragging) updateFromEvent(e); }});
window.addEventListener("mouseup", () => dragging = false);
stage.addEventListener("touchstart", e => {{ dragging = true; updateFromEvent(e); }});
stage.addEventListener("touchmove", e => {{ if (dragging) updateFromEvent(e); }});
stage.addEventListener("touchend", () => dragging = false);

renderSidebar();
renderStage();
renderGallery();
setSplit(50);
</script>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    print(f"[studio] Wrote Comparison Studio -> {out_path} ({out_path.stat().st_size // 1024} KB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=list(ALL_ENGINES.keys()))
    ap.add_argument("--realisms", nargs="+", type=float, default=[1.3, 3.0])
    ap.add_argument("--modes", nargs="+", default=["standard", "heavy"])
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()

    verify_f_volume()
    SAMPLES_OUT.mkdir(parents=True, exist_ok=True)
    source_path = SAMPLES_DIR / "source.jpg"
    if not source_path.is_file():
        print(f"ERROR: Missing {source_path}", file=sys.stderr)
        return 2

    parser = BiSeNetParser()
    analyzer = FaceAnalyzer()
    orig_full = _load_rgb(source_path)
    ih, iw = orig_full.shape[:2]
    fbox = analyzer.detect_face_box(orig_full, parser)
    if fbox is None:
        print("ERROR: No face detected in source.jpg", file=sys.stderr)
        return 2

    crop_box = compute_square_crop(iw, ih, fbox, factor=1.65)
    orig_kps = _detect_kps(orig_full, analyzer)
    x1, y1, x2, y2 = crop_box
    S = working_size(x2 - x1)
    o_work_u8 = cv2.resize(orig_full[y1:y2, x1:x2], (S, S), interpolation=cv2.INTER_LANCZOS4)
    o_work_f32 = o_work_u8.astype(np.float32)
    labels_o = parser.parse(o_work_u8)
    zoom_boxes = _compute_zoom_boxes(crop_box, orig_kps, labels_o)
    pil_crop = Image.fromarray(o_work_u8)

    prev_entries: Dict[str, Dict[str, Any]] = {}
    if ENTRIES_JSON.is_file():
        try:
            for item in json.loads(ENTRIES_JSON.read_text(encoding="utf-8")):
                prev_entries[item["id"]] = item
        except Exception:
            pass
    entries_by_id: Dict[str, Dict[str, Any]] = {}

    entries_by_id["original"] = _make_entry(
        "original", "ORIGINAL", "original", "Original (source.jpg)", "Original (source.jpg)",
        "", 0.0, 0.0, 0.0, 0.0, orig_full, orig_full, orig_kps, crop_box, zoom_boxes, analyzer, f"{iw}x{ih}",
    )

    for p in sorted(SAMPLES_DIR.iterdir()):
        if not p.is_file() or p.name.lower() == "source.jpg":
            continue
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        eid = f"enhancor_{p.name}"
        print(f"[studio] Aligning Enhancor Official sample: {p.name}", flush=True)
        ref_rgb = _load_rgb(p)
        rh, rw = ref_rgb.shape[:2]
        ent = _make_entry(
            eid, "ENHANCOR OFFICIAL", "enhancor_official",
            f"Enhancor Official · {p.name}", f"Enhancor: {p.name}",
            "", 0.0, 0.0, 0.0, 0.0, ref_rgb, orig_full, orig_kps, crop_box, zoom_boxes, analyzer, f"{rw}x{rh}",
            align_to_source=True,
        )
        print(f"[studio] Aligned {p.name}: max_landmark_err={ent['align_err_px']}px, cos={ent['identity_cos']}", flush=True)
        entries_by_id[eid] = ent

    # Refresh all cached local PNGs already on disk so every entry gets clean crops + verified alignment.
    for ekey in ALL_ENGINES.keys():
        fname = FRIENDLY_ENGINE_NAMES.get(ekey, ekey)
        for mode in ("standard", "heavy"):
            for realism in (0.5, 1.3, 3.0):
                rk = f"{mode}_r{realism}"
                out_png = SAMPLES_OUT / f"source_{ekey}_{rk}_t0.37.png"
                if not out_png.is_file():
                    continue
                eid = f"local_{ekey}_{rk}"
                prev = prev_entries.get(eid, {})
                out_u8 = _load_rgb(out_png)
                ent = _make_entry(
                    eid, "LOCAL", ekey,
                    f"{fname} · {mode.title()} r={realism}", fname,
                    mode, realism,
                    float(prev.get("warm_s", 0.0)),
                    float(prev.get("vram_mib", 0.0)),
                    float(prev.get("recomp_ms", 0.0)),
                    out_u8, orig_full, orig_kps, crop_box, zoom_boxes, analyzer, f"{iw}x{ih}",
                )
                print(f"[studio] Verified cached {eid}: max_landmark_err={ent['align_err_px']}px, cos={ent['identity_cos']}", flush=True)
                entries_by_id[eid] = ent

    if not args.skip_gpu:
        import torch

        for ekey in args.engines:
            if ekey not in ALL_ENGINES:
                continue
            eng = ALL_ENGINES[ekey]()
            fname = FRIENDLY_ENGINE_NAMES.get(ekey, eng.label)
            print(f"\n[studio] Loading local model: {fname}", flush=True)
            try:
                eng.load()
            except Exception as exc:
                print(f"[studio] Skip {ekey} (load failed): {exc}", flush=True)
                continue
            try:
                for mode in args.modes:
                    for realism in args.realisms:
                        rk = f"{mode}_r{realism}"
                        st = strength_for(realism, mode)
                        t0 = time.perf_counter()
                        if torch.cuda.is_available():
                            torch.cuda.reset_peak_memory_stats()
                        diff_pil = eng.diffuse(pil_crop, st, realism, mode, seed=42)
                        diff_u8 = np.array(diff_pil.convert("RGB"))
                        if diff_u8.shape[:2] != (S, S):
                            diff_u8 = cv2.resize(diff_u8, (S, S), interpolation=cv2.INTER_LANCZOS4)
                        warm_s = round(time.perf_counter() - t0, 1)
                        vram = round(torch.cuda.max_memory_allocated() / (1024**2), 0) if torch.cuda.is_available() else 0
                        aligned_f32, al = ecc_align(o_work_f32, diff_u8.astype(np.float32))
                        labels_e = parser.parse(np.clip(aligned_f32, 0, 255).astype(np.uint8))
                        out_u8, recomp_ms = recomposite_native(
                            orig_full, crop_box, o_work_f32, aligned_f32,
                            labels_o, labels_e, texture=0.37, mode=mode, locked_names=DEFAULT_LOCKED,
                        )
                        out_png = SAMPLES_OUT / f"source_{ekey}_{rk}_t0.37.png"
                        Image.fromarray(out_u8).save(out_png)
                        eid = f"local_{ekey}_{rk}"
                        entries_by_id[eid] = _make_entry(
                            eid, "LOCAL", ekey,
                            f"{fname} · {mode.title()} r={realism}", fname,
                            mode, realism, warm_s, vram, recomp_ms,
                            out_u8, orig_full, orig_kps, crop_box, zoom_boxes, analyzer, f"{iw}x{ih}",
                        )
                        print(f"[studio] {ekey} {rk}: {warm_s}s, {vram:.0f}MiB, align={al}", flush=True)
            except Exception as exc:
                print(f"[studio] {ekey} error: {exc}\n{traceback.format_exc()[-500:]}", flush=True)
            finally:
                eng.unload()

    # Deterministic clean ordering: Original -> Enhancor Official -> Local engines.
    order_rank = {"ORIGINAL": 0, "ENHANCOR OFFICIAL": 1, "LOCAL": 2}
    ordered = sorted(entries_by_id.values(), key=lambda e: (order_rank.get(e["group"], 9), e["id"]))
    ENTRIES_JSON.write_text(json.dumps(ordered), encoding="utf-8")
    build_html(ordered, f"{iw}x{ih}", REPORT_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
