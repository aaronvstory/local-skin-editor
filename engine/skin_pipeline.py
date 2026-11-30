"""Production skin editing pipeline: BiSeNet 19-class parse, ECC align, 3-band paste-back."""

from __future__ import annotations

import base64
import io
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from engine.downloader import ensure_bisenet_weights

# 19-class CelebAMask-HQ / BiSeNet class names (exposed to UI Keep-Unchanged grid).
BISENET_CLASSES: List[Dict[str, Any]] = [
    {"id": 0, "key": "background", "label": "Background", "default_locked": True},
    {"id": 1, "key": "skin", "label": "Face Skin", "default_locked": False},
    {"id": 2, "key": "l_brow", "label": "Left Eyebrow", "default_locked": True},
    {"id": 3, "key": "r_brow", "label": "Right Eyebrow", "default_locked": True},
    {"id": 4, "key": "l_eye", "label": "Left Eye", "default_locked": True},
    {"id": 5, "key": "r_eye", "label": "Right Eye", "default_locked": True},
    {"id": 6, "key": "eye_g", "label": "Glasses", "default_locked": True},
    {"id": 7, "key": "l_ear", "label": "Left Ear", "default_locked": False},
    {"id": 8, "key": "r_ear", "label": "Right Ear", "default_locked": False},
    {"id": 9, "key": "ear_r", "label": "Earrings", "default_locked": True},
    {"id": 10, "key": "nose", "label": "Nose", "default_locked": False},
    {"id": 11, "key": "mouth", "label": "Teeth / Mouth", "default_locked": True},
    {"id": 12, "key": "u_lip", "label": "Upper Lip", "default_locked": True},
    {"id": 13, "key": "l_lip", "label": "Lower Lip", "default_locked": True},
    {"id": 14, "key": "neck", "label": "Neck Skin", "default_locked": False},
    {"id": 15, "key": "neck_l", "label": "Necklace", "default_locked": True},
    {"id": 16, "key": "cloth", "label": "Clothing", "default_locked": True},
    {"id": 17, "key": "hair", "label": "Hair", "default_locked": True},
    {"id": 18, "key": "hat", "label": "Hat", "default_locked": True},
]

CLASS_ID: Dict[str, int] = {c["key"]: int(c["id"]) for c in BISENET_CLASSES}
DEFAULT_LOCKED: Set[str] = {c["key"] for c in BISENET_CLASSES if c["default_locked"]}


def decode_b64_rgb(data_uri_or_b64: str) -> np.ndarray:
    raw = data_uri_or_b64.split(",", 1)[1] if "," in data_uri_or_b64 else data_uri_or_b64
    blob = base64.b64decode(raw)
    with Image.open(io.BytesIO(blob)) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def encode_rgb_uri(rgb_u8: np.ndarray, max_dim: Optional[int] = None, fmt: str = "JPEG", quality: int = 92) -> str:
    im = Image.fromarray(rgb_u8)
    if max_dim and max(im.size) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        im.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        im.save(buf, format="JPEG", quality=quality, subsampling=0)
        mime = "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


class BiSeNetParser:
    def __init__(self) -> None:
        self._sess = None
        self._in_name = ""

    def _ensure(self) -> None:
        if self._sess is not None:
            return
        import onnxruntime as ort

        model_p = ensure_bisenet_weights()
        providers = ["CPUExecutionProvider"]
        self._sess = ort.InferenceSession(str(model_p), providers=providers)
        self._in_name = self._sess.get_inputs()[0].name

    def parse(self, rgb_u8: np.ndarray) -> np.ndarray:
        self._ensure()
        assert self._sess is not None
        h, w = rgb_u8.shape[:2]
        inp = cv2.resize(rgb_u8, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((inp - mean) / std).transpose(2, 0, 1)[None, ...]
        out = self._sess.run(None, {self._in_name: inp})[0][0]
        labels_512 = np.argmax(out, axis=0).astype(np.uint8)
        if (h, w) == (512, 512):
            return labels_512
        return cv2.resize(labels_512, (w, h), interpolation=cv2.INTER_NEAREST)


class FaceLocator:
    """Lazy InsightFace detector + identity cosine scorer, with BiSeNet fallback."""

    def __init__(self) -> None:
        self._app = None
        self._failed = False

    def _ensure(self) -> None:
        if self._app is not None or self._failed:
            return
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(640, 640))
            self._app = app
        except Exception:
            self._failed = True

    def detect(self, rgb_u8: np.ndarray, parser: BiSeNetParser) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
        self._ensure()
        h, w = rgb_u8.shape[:2]
        if self._app is not None:
            scale = 1.0
            det = rgb_u8
            if max(h, w) > 1920:
                scale = 1920.0 / max(h, w)
                det = cv2.resize(rgb_u8, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
            faces = self._app.get(cv2.cvtColor(det, cv2.COLOR_RGB2BGR))
            if faces:
                f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                bx1, by1, bx2, by2 = [int(round(v / scale)) for v in f.bbox]
                kps = (f.kps / scale).astype(np.float32) if getattr(f, "kps", None) is not None else None
                return (max(0, bx1), max(0, by1), min(w, bx2), min(h, by2)), kps
        # Fallback: derive bounding box from BiSeNet skin+nose+eyes mask.
        labels = parser.parse(rgb_u8)
        m = np.isin(labels, [1, 2, 3, 4, 5, 10, 12, 13])
        ys, xs = np.where(m)
        if len(xs) < 100:
            return None, None
        return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), None

    def identity_similarity(self, rgb_a: np.ndarray, rgb_b: np.ndarray) -> Optional[float]:
        self._ensure()
        if self._app is None:
            return None
        try:
            fa = self._app.get(cv2.cvtColor(rgb_a, cv2.COLOR_RGB2BGR))
            fb = self._app.get(cv2.cvtColor(rgb_b, cv2.COLOR_RGB2BGR))
            if not fa or not fb:
                return None
            ea = max(fa, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])).normed_embedding
            eb = max(fb, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])).normed_embedding
            return round(float(np.dot(ea, eb)), 4)
        except Exception:
            return None


def compute_square_crop(iw: int, ih: int, fbox: Tuple[int, int, int, int], factor: float = 1.65) -> Tuple[int, int, int, int]:
    fx1, fy1, fx2, fy2 = fbox
    cx = (fx1 + fx2) / 2.0
    cy = (fy1 + fy2) / 2.0
    side = int(round(max(fx2 - fx1, fy2 - fy1) * factor))
    side = max(128, min(side, iw, ih))
    x1 = int(round(max(0.0, min(cx - side / 2.0, iw - side))))
    y1 = int(round(max(0.0, min(cy - side / 2.0, ih - side))))
    return (x1, y1, x1 + side, y1 + side)


def working_size(crop_side: int) -> int:
    return 1024 if crop_side >= 768 else 768


def strength_for(realism: float, mode: str) -> float:
    r = max(0.5, min(3.0, float(realism)))
    base = 0.14 + (r - 0.5) * 0.08
    return min(0.55, base * (1.25 if mode == "heavy" else 1.0))


def ecc_align(orig_f32: np.ndarray, edit_f32: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    g_o = cv2.GaussianBlur(cv2.cvtColor(orig_f32.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2.5)
    g_e = cv2.GaussianBlur(cv2.cvtColor(edit_f32.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2.5)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(
            g_o, g_e, warp, cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4), None, 3
        )
        dx, dy = float(warp[0, 2]), float(warp[1, 2])
        if cc >= 0.85 and np.hypot(dx, dy) <= 12.0:
            aligned = cv2.warpAffine(
                edit_f32, warp, (orig_f32.shape[1], orig_f32.shape[0]),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
            )
            return aligned, {"applied": True, "dx": round(dx, 3), "dy": round(dy, 3), "cc": round(float(cc), 4)}
    except cv2.error:
        pass
    return edit_f32, {"applied": False, "dx": 0.0, "dy": 0.0, "cc": 0.0}


def recomposite_native(
    orig_full: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    o_work_f32: np.ndarray,
    e_work_f32: np.ndarray,
    labels_o: np.ndarray,
    labels_e: np.ndarray,
    texture: float = 0.37,
    mode: str = "standard",
    locked_names: Optional[Iterable[str]] = None,
) -> Tuple[np.ndarray, float]:
    """3-band native-resolution paste-back with dual-parse lock mask.

    Invariant: texture <= 0.0 returns a bit-identical copy of orig_full.
    """
    t0 = time.perf_counter()
    tex = max(0.0, min(1.0, float(texture)))
    if tex <= 1e-9:
        return orig_full.copy(), round((time.perf_counter() - t0) * 1000.0, 1)

    locked_set = set(locked_names) if locked_names is not None else DEFAULT_LOCKED
    locked_ids = [CLASS_ID[k] for k in locked_set if k in CLASS_ID]
    lock_mask = np.isin(labels_o, locked_ids) | np.isin(labels_e, locked_ids)
    # Soft feather so lock boundaries (eyes/brows/lips/hair) transition smoothly.
    allow_u8 = (~lock_mask).astype(np.uint8) * 255
    allow_u8 = cv2.erode(allow_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    allow_f32 = cv2.GaussianBlur(allow_u8.astype(np.float32) / 255.0, (0, 0), 4.0)

    # Zero-border taper inside crop box so crop edge never shows a seam.
    s_h, s_w = allow_f32.shape
    border = max(12, int(round(min(s_h, s_w) * 0.04)))
    taper = np.ones((s_h, s_w), dtype=np.float32)
    taper[:border, :] *= np.linspace(0, 1, border, dtype=np.float32)[:, None]
    taper[-border:, :] *= np.linspace(1, 0, border, dtype=np.float32)[:, None]
    taper[:, :border] *= np.linspace(0, 1, border, dtype=np.float32)[None, :]
    taper[:, -border:] *= np.linspace(1, 0, border, dtype=np.float32)[None, :]
    alpha_work = (allow_f32 * taper)[..., None]

    # 3-band decomposition (exact Phase 0 bake-off winner: ~96.5% identity match).
    # Macro (> sM) stays 100% locked to original; only micro pores + controlled meso transfer.
    s_max = max(s_h, s_w)
    sm = max(1.5, 0.003 * s_max)
    sM = max(4.0, 0.012 * s_max)
    g_o_sm = cv2.GaussianBlur(o_work_f32, (0, 0), sm)
    g_e_sm = cv2.GaussianBlur(e_work_f32, (0, 0), sm)
    g_o_sM = cv2.GaussianBlur(o_work_f32, (0, 0), sM)
    g_e_sM = cv2.GaussianBlur(e_work_f32, (0, 0), sM)

    micro_o = o_work_f32 - g_o_sm
    micro_e = e_work_f32 - g_e_sm
    meso_o = g_o_sm - g_o_sM
    meso_e = g_e_sm - g_e_sM

    t0_ref = 0.37
    a = min(1.0, tex / t0_ref)
    g = 1.0 if tex <= t0_ref else 1.0 + 0.5 * (tex - t0_ref) / (1.0 - t0_ref)
    w_meso = 0.35 if mode == "heavy" else 0.12
    delta_work = a * (w_meso * (meso_e - meso_o) + (g * micro_e - micro_o))
    delta_work = np.clip(delta_work, -90.0, 90.0) * alpha_work

    x1, y1, x2, y2 = crop_box
    nat_w, nat_h = x2 - x1, y2 - y1
    delta_nat = cv2.resize(delta_work, (nat_w, nat_h), interpolation=cv2.INTER_CUBIC)
    out = orig_full.copy()
    patch = orig_full[y1:y2, x1:x2].astype(np.float32) + delta_nat
    out[y1:y2, x1:x2] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
    return out, round((time.perf_counter() - t0) * 1000.0, 1)


def compute_zoom_boxes(
    crop_box: Tuple[int, int, int, int],
    orig_kps: Optional[np.ndarray],
    labels_o_work: np.ndarray,
) -> Dict[str, Tuple[int, int, int]]:
    x1, y1, x2, y2 = crop_box
    nat_w, nat_h = x2 - x1, y2 - y1

    def _box(cx: float, cy: float, frac: float = 0.27) -> Tuple[int, int, int]:
        side = max(96, int(round(min(nat_w, nat_h) * frac)))
        bx1 = int(round(max(0, min(cx - side / 2.0, nat_w - side))))
        by1 = int(round(max(0, min(cy - side / 2.0, nat_h - side))))
        return (bx1, by1, side)

    if orig_kps is not None and len(orig_kps) >= 5:
        kl = orig_kps - np.array([[x1, y1]], dtype=np.float32)
        le, nose, lm, rm = kl[0], kl[2], kl[3], kl[4]
        return {
            "cheek": _box(float(le[0] - (nose[0] - le[0]) * 0.25), float(le[1] * 0.45 + lm[1] * 0.55)),
            "eye": _box(float(le[0]), float(le[1] - nat_h * 0.02)),
            "lip": _box(float((lm[0] + rm[0]) * 0.5), float((lm[1] + rm[1]) * 0.5 + nat_h * 0.01)),
        }
    return {
        "cheek": _box(nat_w * 0.35, nat_h * 0.56),
        "eye": _box(nat_w * 0.39, nat_h * 0.42),
        "lip": _box(nat_w * 0.50, nat_h * 0.68),
    }


def slice_zoom_crops(rgb_u8: np.ndarray, crop_box: Tuple[int, int, int, int], boxes: Dict[str, Tuple[int, int, int]]) -> Dict[str, np.ndarray]:
    x1, y1, x2, y2 = crop_box
    face = rgb_u8[y1:y2, x1:x2]
    return {
        k: cv2.resize(face[by1 : by1 + side, bx1 : bx1 + side], (320, 320), interpolation=cv2.INTER_CUBIC)
        for k, (bx1, by1, side) in boxes.items()
    }


def render_class_highlight_overlay(
    orig_full: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    labels_o: np.ndarray,
    class_key: str,
) -> np.ndarray:
    """Return a translucent mask overlay image showing one BiSeNet region on the face crop."""
    x1, y1, x2, y2 = crop_box
    face = orig_full[y1:y2, x1:x2].copy()
    cid = CLASS_ID.get(class_key, -1)
    if cid < 0:
        return face
    m = cv2.resize((labels_o == cid).astype(np.uint8), (face.shape[1], face.shape[0]), interpolation=cv2.INTER_NEAREST)
    tint = face.astype(np.float32)
    mask_b = m > 0
    tint[mask_b] = tint[mask_b] * 0.55 + np.array([223.0, 169.0, 88.0], dtype=np.float32) * 0.45
    return np.clip(tint, 0, 255).astype(np.uint8)
