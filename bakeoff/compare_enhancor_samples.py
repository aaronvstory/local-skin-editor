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
    RESULTS_DIR,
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
from bakeoff.studio_template import render_showcase_html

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
    render_showcase_html(entries, source_dims, RESULTS_DIR, out_path)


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
