"""Phase 0 Stage A bake-off for Local Skin Editor (100% local, zero cloud APIs).

Implements the exact Section 4 pipeline from docs/local-skin-editor-final-plan.md:
1. Face detection & 1.65x square crop
2. Working size S (1024..1536, multiple of 16)
3. BiSeNet ResNet18 ONNX parse on original crop (19 CelebAMask-HQ classes)
4. Full-crop img2img diffusion across 4 candidate local engines
5. Bounded ECC alignment (clamped 0.4% of S)
6. BiSeNet parse on aligned diffused crop
7. Cached recomposite (Texture 0.20, 0.37, 0.70 from cache at zero GPU cost)
8. Union locked mask + 0.5% S dilation + border falloff + 1.0% S feather + re-zero
9. 3-band delta (micro + meso; macro untouched)
10. Native-resolution delta paste-back (INTER_CUBIC delta, INTER_LINEAR mask)

Outputs a self-contained HTML report at F:/claude/local-enhancor/bakeoff/report.html.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import html
import io
import json
import math
import os
import shutil
import ssl
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce F: storage BEFORE importing huggingface_hub / diffusers / torch.
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
HF_CACHE_DIR = ROOT_DIR / "hf_cache"
TMP_DIR = ROOT_DIR / ".tmp"
OUT_DIR = ROOT_DIR / "bakeoff" / "out"
RESULTS_DIR = ROOT_DIR / "bakeoff" / "results"

for _d in (MODELS_DIR, HF_CACHE_DIR, TMP_DIR, OUT_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
# Default to plain HTTP streaming (real .incomplete HTTP Range resume on disk)
# because hf-xet throws away multi-GB in-memory buffers on transient CAS errors.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
if os.environ.get("HF_HUB_DISABLE_XET") != "1":
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TMP"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)

import cv2
import numpy as np
from PIL import Image, ImageOps


def verify_f_volume() -> None:
    """Abort loudly if models or HF_HOME resolve to C:."""
    for label, path in (("models", MODELS_DIR), ("HF_HOME", HF_CACHE_DIR)):
        real = os.path.realpath(str(path))
        drive = os.path.splitdrive(real)[0].upper()
        if drive != "F:":
            raise RuntimeError(
                f"Storage check failed: {label} resolved to {real!r} (expected F:)."
            )
        free_gb = shutil.disk_usage(real).free / (1024**3)
        if free_gb < 15.0:
            raise RuntimeError(
                f"Storage check failed: {real} has only {free_gb:.1f} GB free."
            )


def disk_and_temp_snapshot() -> Dict[str, Any]:
    c_free = shutil.disk_usage("C:/").free / (1024**3)
    f_free = shutil.disk_usage("F:/").free / (1024**3)
    sys_temp = Path(os.environ.get("LOCALAPPDATA", "C:/Users/Public")) / "Temp"
    temp_count = len(list(sys_temp.iterdir())) if sys_temp.is_dir() else -1
    return {
        "c_free_gb": round(c_free, 2),
        "f_free_gb": round(f_free, 2),
        "sys_temp_entries": temp_count,
    }


# ── Dataset loader (local JSON or folder, never hardcoded personal paths) ──

DEFAULT_FACES_FILE = ROOT_DIR / "bakeoff" / "faces.local.json"


def load_faces(faces_file: Path, faces_dir: Optional[Path], max_faces: int) -> List[Tuple[str, str]]:
    if faces_dir and faces_dir.is_dir():
        imgs = sorted(
            p for p in faces_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        )[:max_faces]
        return [(f"face_{i + 1:02d}", str(p)) for i, p in enumerate(imgs)]
    if faces_file.is_file():
        raw = json.loads(faces_file.read_text(encoding="utf-8"))
        out: List[Tuple[str, str]] = []
        for idx, entry in enumerate(raw[:max_faces]):
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                fid, path = str(entry[0]), str(entry[1])
            else:
                fid, path = f"face_{idx + 1:02d}", str(entry)
            if os.path.isfile(path):
                out.append((fid, path))
        return out
    return []

PROMPT_SKIN = (
    "raw unretouched portrait photo, natural skin micro-texture, visible pores, "
    "fine vellus hair, subtle skin imperfections"
)
NEG_PROMPT_SDXL = (
    "smooth skin, plastic skin, airbrushed, waxy, CGI, 3d render, porcelain, "
    "beauty filter, over-sharpened"
)

# ── BiSeNet ResNet18 ONNX Face Parser (19 CelebAMask-HQ classes) ────────────

BISENET_URL = (
    "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx"
)
BISENET_PATH = MODELS_DIR / "face_parsing" / "resnet18.onnx"

CLASS_NAMES = [
    "background",  # 0
    "skin",        # 1
    "l_brow",      # 2
    "r_brow",      # 3
    "l_eye",       # 4
    "r_eye",       # 5
    "eye_g",       # 6
    "l_ear",       # 7
    "r_ear",       # 8
    "ear_r",       # 9
    "nose",        # 10
    "mouth",       # 11
    "u_lip",       # 12
    "l_lip",       # 13
    "neck",        # 14
    "neck_l",      # 15
    "cloth",       # 16
    "hair",        # 17
    "hat",         # 18
]
CLASS_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
DEFAULT_LOCKED = {"mouth", "u_lip", "l_lip", "l_eye", "r_eye"}


def ensure_bisenet() -> Path:
    BISENET_PATH.parent.mkdir(parents=True, exist_ok=True)
    if BISENET_PATH.is_file() and BISENET_PATH.stat().st_size > 40_000_000:
        return BISENET_PATH
    part = BISENET_PATH.with_suffix(".onnx.part")
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(certifi.where())
    except Exception:
        pass
    print(f"[download] BiSeNet ResNet18 ONNX -> {BISENET_PATH}", flush=True)
    req = urllib.request.Request(BISENET_URL, headers={"User-Agent": "local-enhancor/0.1"})
    with urllib.request.urlopen(req, context=ctx, timeout=120) as resp, open(part, "wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)
    os.replace(part, BISENET_PATH)
    sha = hashlib.sha256(BISENET_PATH.read_bytes()).hexdigest()
    print(f"[download] BiSeNet ready ({BISENET_PATH.stat().st_size} bytes, sha256={sha})", flush=True)
    return BISENET_PATH


class BiSeNetParser:
    def __init__(self) -> None:
        import onnxruntime as ort

        path = ensure_bisenet()
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def parse(self, rgb_u8: np.ndarray) -> np.ndarray:
        h, w = rgb_u8.shape[:2]
        resized = cv2.resize(rgb_u8, (512, 512), interpolation=cv2.INTER_LINEAR)
        x = resized.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]
        x = (x - self.mean) / self.std
        out = self.session.run(None, {self.input_name: x})[0]
        labels_512 = np.argmax(out[0], axis=0).astype(np.uint8)
        return cv2.resize(labels_512, (w, h), interpolation=cv2.INTER_NEAREST)


# ── Face detector + Identity scorer (InsightFace buffalo_sc / buffalo_l) ────

class FaceAnalyzer:
    def __init__(self) -> None:
        self.app = None
        try:
            from insightface.app import FaceAnalysis

            # Reuse existing ~/.insightface models if present, else buffalo_sc.
            ins_root = os.environ.get("INSIGHTFACE_HOME") or str(Path.home() / ".insightface")
            pack = "buffalo_sc"
            if (Path(ins_root) / "models" / "buffalo_l").is_dir():
                pack = "buffalo_l"
            self.app = FaceAnalysis(
                name=pack,
                root=ins_root,
                providers=["CPUExecutionProvider"],
                allowed_modules=["detection", "recognition"],
            )
            self.app.prepare(ctx_id=-1, det_size=(640, 640))
            print(f"[face] InsightFace loaded ({pack})", flush=True)
        except Exception as exc:
            print(f"[face] InsightFace unavailable ({exc}); using BiSeNet/OpenCV fallback", flush=True)

    def detect_face_box(self, rgb_u8: np.ndarray, parser: BiSeNetParser) -> Optional[Tuple[int, int, int, int]]:
        if self.app is not None:
            bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            faces = self.app.get(bgr)
            if faces:
                best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                x1, y1, x2, y2 = [int(round(v)) for v in best.bbox]
                return (x1, y1, x2, y2)
        # Fallback: OpenCV Haar cascade, then BiSeNet skin/nose/eyes union.
        labels = parser.parse(rgb_u8)
        face_mask = np.isin(labels, [1, 2, 3, 4, 5, 10, 11, 12, 13]).astype(np.uint8)
        ys, xs = np.where(face_mask > 0)
        if len(xs) < 100:
            return None
        return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    def identity_similarity(self, rgb_a: np.ndarray, rgb_b: np.ndarray) -> Optional[float]:
        if self.app is None:
            return None
        try:
            fa = self.app.get(cv2.cvtColor(rgb_a, cv2.COLOR_RGB2BGR))
            fb = self.app.get(cv2.cvtColor(rgb_b, cv2.COLOR_RGB2BGR))
            if not fa or not fb:
                return None
            ea = max(fa, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).normed_embedding
            eb = max(fb, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).normed_embedding
            cos = float(np.dot(ea, eb))
            return round(cos, 4)
        except Exception:
            return None


# ── Exact Section 4 Core Math (Crop, ECC Align, Mask, 3-Band Delta) ─────────

def compute_square_crop(
    img_w: int, img_h: int, face_box: Tuple[int, int, int, int], factor: float = 1.65
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = face_box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = int(round(max(bw, bh) * factor))
    side = min(side, img_w, img_h)
    half = side / 2.0
    cx1 = int(round(cx - half))
    cy1 = int(round(cy - half))
    cx1 = max(0, min(cx1, img_w - side))
    cy1 = max(0, min(cy1, img_h - side))
    return (cx1, cy1, cx1 + side, cy1 + side)


def working_size(native_side: int) -> int:
    if native_side <= 1024:
        return 1024
    s = min(native_side, 1536)
    return max(512, (s // 16) * 16)


def ecc_align(orig_f32: np.ndarray, diff_f32: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Bounded ECC alignment (clamped to 0.4% of S). Falls back to identity."""
    h, w = orig_f32.shape[:2]
    max_shift = 0.004 * max(h, w)
    g_o = cv2.cvtColor(np.clip(orig_f32, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_e = cv2.cvtColor(np.clip(diff_f32, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Low-pass grayscale so new high-frequency pores do not confuse ECC.
    sigma = max(1.5, 0.004 * max(h, w))
    g_o = cv2.GaussianBlur(g_o, (0, 0), sigma)
    g_e = cv2.GaussianBlur(g_e, (0, 0), sigma)

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    try:
        cc, warp = cv2.findTransformECC(
            g_o, g_e, warp, cv2.MOTION_EUCLIDEAN, criteria, None, 3
        )
    except cv2.error:
        return diff_f32, {"applied": False, "reason": "ecc_error", "dx": 0.0, "dy": 0.0, "cc": 0.0}

    dx = float(warp[0, 2])
    dy = float(warp[1, 2])
    shift = math.hypot(dx, dy)
    if cc < 0.85 or shift > max_shift:
        return diff_f32, {
            "applied": False,
            "reason": f"clamped_or_low_cc(shift={shift:.2f}px,max={max_shift:.2f}px,cc={cc:.3f})",
            "dx": round(dx, 3),
            "dy": round(dy, 3),
            "cc": round(float(cc), 4),
        }
    aligned = cv2.warpAffine(
        diff_f32,
        warp,
        (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return aligned.astype(np.float32), {
        "applied": True,
        "dx": round(dx, 3),
        "dy": round(dy, 3),
        "cc": round(float(cc), 4),
    }


def build_edit_mask(
    labels_o: np.ndarray,
    labels_e: np.ndarray,
    locked_names: set,
) -> np.ndarray:
    """Section 4 Step 8: union locked -> 0.5% S dilate -> border falloff -> 1.0% S feather -> re-zero."""
    h, w = labels_o.shape[:2]
    S = max(h, w)
    locked_ids = [CLASS_ID[n] for n in locked_names if n in CLASS_ID]
    locked = np.isin(labels_o, locked_ids) | np.isin(labels_e, locked_ids)
    dilate_px = max(1, int(round(0.005 * S)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    locked_dilated = cv2.dilate(locked.astype(np.uint8), kernel, iterations=1) > 0

    mask = (~locked_dilated).astype(np.float32)

    # Border falloff reaching exactly 0 at crop edge.
    edge_px = max(4, int(round(0.03 * S)))
    y_ramp = np.minimum(np.arange(h, dtype=np.float32), np.arange(h - 1, -1, -1, dtype=np.float32))
    x_ramp = np.minimum(np.arange(w, dtype=np.float32), np.arange(w - 1, -1, -1, dtype=np.float32))
    border = np.minimum(1.0, y_ramp[:, None] / edge_px) * np.minimum(1.0, x_ramp[None, :] / edge_px)
    mask = mask * border

    feather_sigma = max(1.0, 0.010 * S)
    mask = cv2.GaussianBlur(mask, (0, 0), feather_sigma)

    # Force dilated locked area and exact crop edge back to 0.
    mask[locked_dilated] = 0.0
    mask[0, :] = 0.0
    mask[-1, :] = 0.0
    mask[:, 0] = 0.0
    mask[:, -1] = 0.0
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def recomposite_native(
    orig_full_u8: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    o_work_f32: np.ndarray,
    e_aligned_f32: np.ndarray,
    labels_o: np.ndarray,
    labels_e: np.ndarray,
    texture: float,
    mode: str,
    locked_names: set,
) -> Tuple[np.ndarray, float]:
    """Section 4 Steps 8-10: 3-band delta + native-resolution paste-back."""
    t0_ms = time.perf_counter()
    S = max(o_work_f32.shape[:2])
    sm = 0.003 * S
    sM = 0.012 * S

    g_o_sm = cv2.GaussianBlur(o_work_f32, (0, 0), sm)
    g_e_sm = cv2.GaussianBlur(e_aligned_f32, (0, 0), sm)
    g_o_sM = cv2.GaussianBlur(o_work_f32, (0, 0), sM)
    g_e_sM = cv2.GaussianBlur(e_aligned_f32, (0, 0), sM)

    micro_o = o_work_f32 - g_o_sm
    micro_e = e_aligned_f32 - g_e_sm
    meso_o = g_o_sm - g_o_sM
    meso_e = g_e_sm - g_e_sM

    t0 = 0.37
    t = float(np.clip(texture, 0.0, 1.0))
    a = min(1.0, t / t0)
    g = 1.0 if t <= t0 else 1.0 + 0.5 * (t - t0) / (1.0 - t0)
    w_meso = 0.35 if mode == "heavy" else 0.12

    delta_work = a * (w_meso * (meso_e - meso_o) + (g * micro_e - micro_o))
    mask_work = build_edit_mask(labels_o, labels_e, locked_names)

    x1, y1, x2, y2 = crop_box
    nat_w, nat_h = x2 - x1, y2 - y1
    delta_nat = cv2.resize(delta_work, (nat_w, nat_h), interpolation=cv2.INTER_CUBIC)
    mask_nat = np.clip(
        cv2.resize(mask_work, (nat_w, nat_h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0
    )

    out_full = orig_full_u8.copy()
    orig_crop = orig_full_u8[y1:y2, x1:x2].astype(np.float32)
    blended = np.clip(np.round(orig_crop + mask_nat[..., None] * delta_nat), 0, 255).astype(np.uint8)
    out_full[y1:y2, x1:x2] = blended
    elapsed_ms = (time.perf_counter() - t0_ms) * 1000.0
    return out_full, round(elapsed_ms, 1)


def strength_for(realism: float, mode: str) -> float:
    return float(np.clip(0.10 + 0.10 * realism + (0.08 if mode == "heavy" else 0.0), 0.10, 0.55))


# ── Diffusion Engine Adapters (lazy torch) ──────────────────────────────────

class BaseEngine:
    key: str = ""
    label: str = ""
    license_note: str = ""

    def load(self) -> float:
        raise NotImplementedError

    def diffuse(self, pil_crop: Image.Image, strength: float, realism: float, mode: str, seed: int) -> Image.Image:
        raise NotImplementedError

    def unload(self) -> None:
        import torch

        if hasattr(self, "pipe"):
            del self.pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


class RealVisXLEngine(BaseEngine):
    key = "realvisxl"
    label = "1. RealVisXL V5.0 (SDXL FP16)"
    license_note = "OpenRAIL++-M (ungated, Mac MPS capable)"

    def load(self) -> float:
        import torch
        from diffusers import StableDiffusionXLImg2ImgPipeline

        t0 = time.perf_counter()
        self.pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            "SG161222/RealVisXL_V5.0",
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        ).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        return round(time.perf_counter() - t0, 2)

    def diffuse(self, pil_crop: Image.Image, strength: float, realism: float, mode: str, seed: int) -> Image.Image:
        import torch

        gen = torch.Generator(device="cuda").manual_seed(seed)
        steps = max(20, int(round(30 / max(strength, 0.15))) if strength < 0.25 else 30)
        steps = min(steps, 50)
        out = self.pipe(
            prompt=PROMPT_SKIN,
            negative_prompt=NEG_PROMPT_SDXL,
            image=pil_crop,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=5.0,
            generator=gen,
        ).images[0]
        return out


class Flux2KleinEngine(BaseEngine):
    key = "flux2_klein"
    label = "2. FLUX.2 klein 4B (Apache 2.0)"
    license_note = "Apache 2.0 (~13 GB VRAM, 4-step editing-native)"

    def load(self) -> float:
        import torch
        from diffusers import Flux2KleinPipeline

        t0 = time.perf_counter()
        self.pipe = Flux2KleinPipeline.from_pretrained(
            "black-forest-labs/FLUX.2-klein-4B",
            torch_dtype=torch.bfloat16,
        )
        self.pipe.enable_model_cpu_offload()
        self.pipe.set_progress_bar_config(disable=True)
        return round(time.perf_counter() - t0, 2)

    def diffuse(self, pil_crop: Image.Image, strength: float, realism: float, mode: str, seed: int) -> Image.Image:
        import torch

        gen = torch.Generator(device="cuda").manual_seed(seed)
        # Flux2KleinPipeline is conditioning-based (4-step distilled, no denoise strength arg).
        intensity_phrase = (
            "subtle, light" if realism <= 0.6 else ("balanced, natural" if realism <= 1.8 else "strong, highly detailed")
        )
        mode_phrase = "pronounced pores and realistic micro-texture" if mode == "heavy" else "subtle pores keeping identity identical"
        edit_prompt = (
            f"Keep the exact same person, pose, lighting, and framing. "
            f"Apply {intensity_phrase} real skin texture with {mode_phrase}: {PROMPT_SKIN}."
        )
        w, h = pil_crop.size
        out = self.pipe(
            prompt=edit_prompt,
            image=[pil_crop],
            width=w,
            height=h,
            num_inference_steps=4,
            guidance_scale=1.0,
            generator=gen,
        ).images[0]
        return out


class ZImageTurboEngine(BaseEngine):
    key = "z_image_turbo"
    label = "3. Z-Image Turbo 8-bit (Apache 2.0)"
    license_note = "Apache 2.0 (8-bit BnB, ceil(8/strength) steps)"

    def load(self) -> float:
        import torch
        from diffusers import BitsAndBytesConfig, ZImageImg2ImgPipeline, ZImageTransformer2DModel

        t0 = time.perf_counter()
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
        transformer = ZImageTransformer2DModel.from_pretrained(
            "Tongyi-MAI/Z-Image-Turbo",
            subfolder="transformer",
            quantization_config=qcfg,
            torch_dtype=torch.bfloat16,
        )
        self.pipe = ZImageImg2ImgPipeline.from_pretrained(
            "Tongyi-MAI/Z-Image-Turbo",
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        )
        self.pipe.enable_model_cpu_offload()
        self.pipe.set_progress_bar_config(disable=True)
        return round(time.perf_counter() - t0, 2)

    def diffuse(self, pil_crop: Image.Image, strength: float, realism: float, mode: str, seed: int) -> Image.Image:
        import torch

        gen = torch.Generator(device="cuda").manual_seed(seed)
        steps = max(4, math.ceil(8.0 / max(strength, 0.10)))
        out = self.pipe(
            prompt=PROMPT_SKIN,
            image=pil_crop,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=0.0,
            generator=gen,
        ).images[0]
        return out


class Flux1DevRealSkinEngine(BaseEngine):
    key = "flux1_dev_realskin"
    label = "4. FLUX.1-dev GGUF Q8_0 + FluxRealSkin v2 LoRA"
    license_note = "Non-commercial FLUX.1-dev (ungated GGUF + schnell VAE/encoders)"

    def load(self) -> float:
        import torch
        from diffusers import FluxImg2ImgPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
        from huggingface_hub import hf_hub_download

        t0 = time.perf_counter()
        gguf_path = hf_hub_download(
            repo_id="city96/FLUX.1-dev-gguf",
            filename="flux1-dev-Q8_0.gguf",
        )
        lora_path = hf_hub_download(
            repo_id="tungmtp/flux_skin_lora",
            filename="fluxRealSkin-V2.safetensors",
        )
        # Freepik/flux.1-lite-8B-alpha is ungated and carries the identical FLUX.1
        # VAE, CLIP-L, T5-XXL, tokenizers, and FlowMatch scheduler.
        transformer = FluxTransformer2DModel.from_single_file(
            gguf_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            torch_dtype=torch.bfloat16,
        )
        self.pipe = FluxImg2ImgPipeline.from_pretrained(
            "Freepik/flux.1-lite-8B-alpha",
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        )
        self.pipe.enable_model_cpu_offload()
        self.pipe.vae.enable_tiling()
        self.lora_loaded = False
        self.lora_error = ""
        try:
            self.pipe.load_lora_weights(lora_path, adapter_name="realskin")
            self.pipe.set_adapters(["realskin"], adapter_weights=[0.6])
            self.lora_loaded = True
        except Exception as exc:
            self.lora_error = str(exc)
            print(f"[flux1] WARNING: LoRA load on GGUF failed: {exc}", flush=True)
        self.pipe.set_progress_bar_config(disable=True)
        return round(time.perf_counter() - t0, 2)

    def diffuse(self, pil_crop: Image.Image, strength: float, realism: float, mode: str, seed: int) -> Image.Image:
        import torch

        if getattr(self, "lora_loaded", False):
            self.pipe.set_adapters(["realskin"], adapter_weights=[0.75 if mode == "heavy" else 0.60])
        gen = torch.Generator(device="cuda").manual_seed(seed)
        w, h = pil_crop.size
        out = self.pipe(
            prompt=PROMPT_SKIN,
            image=pil_crop,
            width=w,
            height=h,
            strength=strength,
            num_inference_steps=28,
            guidance_scale=3.5,
            generator=gen,
        ).images[0]
        return out


ALL_ENGINES = {
    "realvisxl": RealVisXLEngine,
    "flux2_klein": Flux2KleinEngine,
    "z_image_turbo": ZImageTurboEngine,
    "flux1_dev_realskin": Flux1DevRealSkinEngine,
}


# ── Crop helpers for HTML report ────────────────────────────────────────────

def img_to_data_uri(rgb_u8: np.ndarray, max_dim: Optional[int] = None, fmt: str = "JPEG", quality: int = 90) -> str:
    pil = Image.fromarray(rgb_u8)
    if max_dim and max(pil.size) > max_dim:
        pil.thumbnail((max_dim, max_dim), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        pil.save(buf, format="PNG")
        mime = "image/png"
    else:
        pil.save(buf, format="JPEG", quality=quality, subsampling=0)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def compute_three_zoom_boxes(
    crop_box: Tuple[int, int, int, int],
    labels_o_work: np.ndarray,
) -> Dict[str, Tuple[int, int, int]]:
    """Compute fixed (bx1, by1, side) single-region boxes in face-crop space once per face
    so Original and every engine get 100% identical un-spliced Cheek / Eye / Lips crops."""
    x1, y1, x2, y2 = crop_box
    nat_w, nat_h = x2 - x1, y2 - y1
    labels_nat = cv2.resize(labels_o_work, (nat_w, nat_h), interpolation=cv2.INTER_NEAREST)

    def _box(mask: np.ndarray, fb_cx: float, fb_cy: float, frac: float = 0.27) -> Tuple[int, int, int]:
        side = max(96, int(round(min(nat_w, nat_h) * frac)))
        ys, xs = np.where(mask)
        if len(xs) > 15:
            cx, cy = int(np.median(xs)), int(np.median(ys))
        else:
            cx, cy = int(nat_w * fb_cx), int(nat_h * fb_cy)
        bx1 = max(0, min(cx - side // 2, nat_w - side))
        by1 = max(0, min(cy - side // 2, nat_h - side))
        return (bx1, by1, side)

    skin_mask = labels_nat == CLASS_ID["skin"]
    l_eye_m = labels_nat == CLASS_ID["l_eye"]
    r_eye_m = labels_nat == CLASS_ID["r_eye"]
    # Pick the viewer-left eye cleanly (smaller median X) so crop centers on one real eye.
    lx = np.where(l_eye_m)[1]
    rx = np.where(r_eye_m)[1]
    if len(lx) > 15 and len(rx) > 15:
        eye_mask = l_eye_m if np.median(lx) < np.median(rx) else r_eye_m
    else:
        eye_mask = l_eye_m | r_eye_m

    lip_mask = np.isin(labels_nat, [CLASS_ID["mouth"], CLASS_ID["u_lip"], CLASS_ID["l_lip"]])
    eye_ys = np.where(l_eye_m | r_eye_m)[0]
    lip_ys = np.where(lip_mask)[0]
    cheek_mask = np.zeros_like(skin_mask)
    if len(eye_ys) > 0 and len(lip_ys) > 0:
        y_top = int(np.percentile(eye_ys, 90))
        y_bot = int(np.percentile(lip_ys, 50))
        cheek_mask[y_top:max(y_top + 10, y_bot), : nat_w // 2] = skin_mask[
            y_top:max(y_top + 10, y_bot), : nat_w // 2
        ]

    return {
        "cheek": _box(cheek_mask, 0.35, 0.56, frac=0.26),
        "eye": _box(eye_mask, 0.39, 0.42, frac=0.26),
        "lip": _box(lip_mask, 0.50, 0.68, frac=0.26),
    }


def slice_three_zoom_crops(
    rgb_u8: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    boxes: Dict[str, Tuple[int, int, int]],
) -> Dict[str, np.ndarray]:
    x1, y1, x2, y2 = crop_box
    face_rgb = rgb_u8[y1:y2, x1:x2]
    out: Dict[str, np.ndarray] = {}
    for k, (bx1, by1, side) in boxes.items():
        patch = face_rgb[by1 : by1 + side, bx1 : bx1 + side]
        out[k] = cv2.resize(patch, (256, 256), interpolation=cv2.INTER_CUBIC)
    return out


def extract_zoom_crops(
    rgb_u8: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    labels_o_work: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (cheek_200pct, eye_lip_200pct) crops from native output."""
    x1, y1, x2, y2 = crop_box
    nat_w, nat_h = x2 - x1, y2 - y1
    labels_nat = cv2.resize(labels_o_work, (nat_w, nat_h), interpolation=cv2.INTER_NEAREST)
    face_rgb = rgb_u8[y1:y2, x1:x2]

    def _box_around(mask: np.ndarray, fallback_cy: float, fallback_cx: float, frac: float = 0.28) -> np.ndarray:
        side = max(96, int(round(min(nat_w, nat_h) * frac)))
        ys, xs = np.where(mask)
        if len(xs) > 20:
            cx, cy = int(np.median(xs)), int(np.median(ys))
        else:
            cx, cy = int(nat_w * fallback_cx), int(nat_h * fallback_cy)
        bx1 = max(0, min(cx - side // 2, nat_w - side))
        by1 = max(0, min(cy - side // 2, nat_h - side))
        patch = face_rgb[by1 : by1 + side, bx1 : bx1 + side]
        return cv2.resize(patch, (256, 256), interpolation=cv2.INTER_NEAREST)

    # Cheek: skin pixels in lower-middle right/left side of face.
    skin_mask = labels_nat == CLASS_ID["skin"]
    eye_ys = np.where(np.isin(labels_nat, [CLASS_ID["l_eye"], CLASS_ID["r_eye"]]))[0]
    lip_ys = np.where(np.isin(labels_nat, [CLASS_ID["u_lip"], CLASS_ID["l_lip"]]))[0]
    cheek_mask = np.zeros_like(skin_mask)
    if len(eye_ys) > 0 and len(lip_ys) > 0:
        y_top = int(np.percentile(eye_ys, 90))
        y_bot = int(np.percentile(lip_ys, 50))
        cheek_mask[y_top:max(y_top + 10, y_bot), : nat_w // 2] = skin_mask[
            y_top:max(y_top + 10, y_bot), : nat_w // 2
        ]
    cheek_crop = _box_around(cheek_mask, 0.56, 0.35, frac=0.25)

    # Eye + lip edge crop: stack eye band (256x128) + lip band (256x128).
    eye_mask = np.isin(labels_nat, [CLASS_ID["l_eye"], CLASS_ID["r_eye"]])
    lip_mask = np.isin(labels_nat, [CLASS_ID["mouth"], CLASS_ID["u_lip"], CLASS_ID["l_lip"]])
    eye_sq = _box_around(eye_mask, 0.42, 0.50, frac=0.28)
    lip_sq = _box_around(lip_mask, 0.68, 0.50, frac=0.28)
    edge_crop = np.vstack([eye_sq[64:192, :], lip_sq[64:192, :]])
    return cheek_crop, edge_crop


# ── Main Bake-Off Runner ────────────────────────────────────────────────────

def run_engine(
    engine_key: str,
    faces: List[Tuple[str, str]],
    parser: BiSeNetParser,
    analyzer: FaceAnalyzer,
    realisms: List[float],
    modes: List[str],
    textures: List[float],
) -> Dict[str, Any]:
    import torch

    cls = ALL_ENGINES[engine_key]
    eng = cls()
    record: Dict[str, Any] = {
        "engine_key": engine_key,
        "label": eng.label,
        "license_note": eng.license_note,
        "status": "ok",
        "error": "",
        "cold_load_s": 0.0,
        "peak_vram_mib": 0.0,
        "lora_error": "",
        "faces": {},
    }

    print(f"\n=== [{engine_key}] Loading {eng.label} ===", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    last_exc: Optional[Exception] = None
    for attempt in range(1, 6):
        try:
            record["cold_load_s"] = eng.load()
            record["lora_error"] = getattr(eng, "lora_error", "")
            print(f"=== [{engine_key}] Loaded in {record['cold_load_s']}s ===", flush=True)
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            transient = any(
                k in msg.lower()
                for k in (
                    "decoding response body",
                    "incomplete",
                    "connection",
                    "timeout",
                    "chunked",
                    "cas client",
                    "temporarily",
                    "502",
                    "503",
                    "504",
                )
            )
            if transient and attempt < 5:
                wait_s = 5 * attempt
                print(
                    f"[retry] [{engine_key}] Transient download/load error (attempt {attempt}/5): {exc}. "
                    f"Resuming in {wait_s}s...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            break
    if last_exc is not None:
        record["status"] = "load_failed"
        record["error"] = f"{type(last_exc).__name__}: {last_exc}\n{traceback.format_exc()[-800:]}"
        print(f"!!! [{engine_key}] Load failed: {last_exc}", flush=True)
        return record

    try:
        total_passes = len(faces) * len(modes) * len(realisms)
        done_passes = 0
        for face_idx, (face_id, img_path) in enumerate(faces):
            with Image.open(img_path) as im:
                rgb_u8 = np.array(ImageOps.exif_transpose(im).convert("RGB"))
            ih, iw = rgb_u8.shape[:2]
            fbox = analyzer.detect_face_box(rgb_u8, parser)
            if fbox is None:
                print(f"[{engine_key}] {face_id}: no face detected, skipping", flush=True)
                continue
            crop_box = compute_square_crop(iw, ih, fbox, factor=1.65)
            x1, y1, x2, y2 = crop_box
            nat_side = x2 - x1
            S = working_size(nat_side)
            orig_crop_u8 = rgb_u8[y1:y2, x1:x2]
            o_work_u8 = cv2.resize(orig_crop_u8, (S, S), interpolation=cv2.INTER_LANCZOS4)
            o_work_f32 = o_work_u8.astype(np.float32)
            labels_o = parser.parse(o_work_u8)
            pil_crop = Image.fromarray(o_work_u8)

            face_rec: Dict[str, Any] = {
                "size": [iw, ih],
                "crop_box": list(crop_box),
                "S": S,
                "runs": {},
                "texture_sweep": {},
            }

            for mode in modes:
                for realism in realisms:
                    run_key = f"{mode}_r{realism}"
                    strength = strength_for(realism, mode)
                    t_start = time.perf_counter()
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    try:
                        diff_pil = eng.diffuse(pil_crop, strength, realism, mode, seed=42)
                        diff_u8 = np.array(diff_pil.convert("RGB"))
                        if diff_u8.shape[:2] != (S, S):
                            diff_u8 = cv2.resize(diff_u8, (S, S), interpolation=cv2.INTER_LANCZOS4)
                        diff_f32 = diff_u8.astype(np.float32)
                        warm_s = round(time.perf_counter() - t_start, 2)
                        vram_mib = (
                            round(torch.cuda.max_memory_allocated() / (1024**2), 1)
                            if torch.cuda.is_available()
                            else 0.0
                        )
                        record["peak_vram_mib"] = max(record["peak_vram_mib"], vram_mib)

                        aligned_f32, align_info = ecc_align(o_work_f32, diff_f32)
                        labels_e = parser.parse(np.clip(aligned_f32, 0, 255).astype(np.uint8))

                        # Default texture 0.37 render
                        out_u8, recomp_ms = recomposite_native(
                            rgb_u8, crop_box, o_work_f32, aligned_f32,
                            labels_o, labels_e, texture=0.37, mode=mode, locked_names=DEFAULT_LOCKED,
                        )
                        # Verify t=0 bit-identical invariant on first run
                        if face_idx == 0 and run_key == "standard_r1.3":
                            out_zero, _ = recomposite_native(
                                rgb_u8, crop_box, o_work_f32, aligned_f32,
                                labels_o, labels_e, texture=0.0, mode=mode, locked_names=DEFAULT_LOCKED,
                            )
                            assert np.array_equal(out_zero, rgb_u8), "Invariant broken: t=0 must be bit-identical"

                        sim = analyzer.identity_similarity(rgb_u8, out_u8)
                        out_file = OUT_DIR / f"{face_id}_{engine_key}_{run_key}_t0.37.png"
                        Image.fromarray(out_u8).save(out_file)

                        cheek_u8, edge_u8 = extract_zoom_crops(out_u8, crop_box, labels_o)
                        face_rec["runs"][run_key] = {
                            "mode": mode,
                            "realism": realism,
                            "strength": round(strength, 3),
                            "warm_s": warm_s,
                            "vram_mib": vram_mib,
                            "recomp_ms": recomp_ms,
                            "identity_cos": sim,
                            "align": align_info,
                            "out_file": str(out_file),
                            "thumb_uri": img_to_data_uri(out_u8[y1:y2, x1:x2], max_dim=360),
                            "cheek_uri": img_to_data_uri(cheek_u8, fmt="PNG"),
                            "edge_uri": img_to_data_uri(edge_u8, fmt="PNG"),
                        }
                        done_passes += 1
                        print(
                            f"[progress] {engine_key} {done_passes}/{total_passes} {face_id} {run_key}",
                            flush=True,
                        )
                        print(
                            f"[{engine_key}] {face_id} {run_key}: {warm_s}s, VRAM={vram_mib}MiB, "
                            f"recomp={recomp_ms}ms, sim={sim}, align={align_info}",
                            flush=True,
                        )

                        # Free cached texture sweep (0.20, 0.37, 0.70) on flagship Standard r1.3
                        if mode == "standard" and abs(realism - 1.3) < 1e-6:
                            for tex in textures:
                                tex_u8, tex_ms = recomposite_native(
                                    rgb_u8, crop_box, o_work_f32, aligned_f32,
                                    labels_o, labels_e, texture=tex, mode=mode, locked_names=DEFAULT_LOCKED,
                                )
                                t_cheek, _ = extract_zoom_crops(tex_u8, crop_box, labels_o)
                                face_rec["texture_sweep"][str(tex)] = {
                                    "recomp_ms": tex_ms,
                                    "cheek_uri": img_to_data_uri(t_cheek, fmt="PNG"),
                                    "thumb_uri": img_to_data_uri(tex_u8[y1:y2, x1:x2], max_dim=300),
                                }
                    except Exception as exc:
                        face_rec["runs"][run_key] = {
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                        print(f"!!! [{engine_key}] {face_id} {run_key} FAILED: {exc}", flush=True)

            record["faces"][face_id] = face_rec
    finally:
        eng.unload()

    return record


def build_html_report(
    faces: List[Tuple[str, str]],
    parser: BiSeNetParser,
    analyzer: FaceAnalyzer,
    engine_records: List[Dict[str, Any]],
    snap_before: Dict[str, Any],
    snap_after: Dict[str, Any],
    report_path: Path,
) -> None:
    # Build original baselines and shared per-face crop boxes (un-spliced Cheek / Eye / Lips)
    originals: Dict[str, Dict[str, Any]] = {}
    for face_id, img_path in faces:
        with Image.open(img_path) as im:
            rgb_u8 = np.array(ImageOps.exif_transpose(im).convert("RGB"))
        ih, iw = rgb_u8.shape[:2]
        fbox = analyzer.detect_face_box(rgb_u8, parser)
        if fbox is None:
            continue
        crop_box = compute_square_crop(iw, ih, fbox, factor=1.65)
        x1, y1, x2, y2 = crop_box
        S = working_size(x2 - x1)
        o_work_u8 = cv2.resize(rgb_u8[y1:y2, x1:x2], (S, S), interpolation=cv2.INTER_LANCZOS4)
        labels_o = parser.parse(o_work_u8)
        zboxes = compute_three_zoom_boxes(crop_box, labels_o)
        zcrops = slice_three_zoom_crops(rgb_u8, crop_box, zboxes)
        originals[face_id] = {
            "crop_box": crop_box,
            "zboxes": zboxes,
            "thumb_uri": img_to_data_uri(rgb_u8[y1:y2, x1:x2], max_dim=360, fmt="JPEG", quality=90),
            "cheek_uri": img_to_data_uri(zcrops["cheek"], fmt="JPEG", quality=92),
            "eye_uri": img_to_data_uri(zcrops["eye"], fmt="JPEG", quality=92),
            "lip_uri": img_to_data_uri(zcrops["lip"], fmt="JPEG", quality=92),
            "dims": f"{iw}x{ih} (crop {x2-x1}px -> S={S})",
        }

    # Summary rows
    summary_rows = []
    for rec in engine_records:
        warms, sims, recomps = [], [], []
        for fdata in rec.get("faces", {}).values():
            for rdata in fdata.get("runs", {}).values():
                if "warm_s" in rdata:
                    warms.append(rdata["warm_s"])
                if rdata.get("identity_cos") is not None:
                    sims.append(rdata["identity_cos"])
                if "recomp_ms" in rdata:
                    recomps.append(rdata["recomp_ms"])
        avg_warm = f"{sum(warms)/len(warms):.2f}s" if warms else "n/a"
        avg_sim = f"{sum(sims)/len(sims):.4f}" if sims else "n/a"
        avg_recomp = f"{sum(recomps)/len(recomps):.0f}ms" if recomps else "n/a"
        notes = rec.get("error") or rec.get("lora_error") or "OK"
        summary_rows.append(
            f"<tr><td><b>{html.escape(rec['label'])}</b></td>"
            f"<td>{html.escape(rec['license_note'])}</td>"
            f"<td>{rec['status']}</td>"
            f"<td>{rec['cold_load_s']}s</td>"
            f"<td>{avg_warm}</td>"
            f"<td>{avg_recomp}</td>"
            f"<td>{rec['peak_vram_mib']:.0f} MiB</td>"
            f"<td>{avg_sim}</td>"
            f"<td class='note'>{html.escape(str(notes)[:160])}</td></tr>"
        )

    # Per-face comparison sections
    face_sections = []
    run_keys = ["standard_r0.5", "standard_r1.3", "standard_r3.0", "heavy_r0.5", "heavy_r1.3", "heavy_r3.0"]
    for face_id, _ in faces:
        if face_id not in originals:
            continue
        orig = originals[face_id]
        blocks = []
        for rk in run_keys:
            cards = [
                f"<div class='card orig'><div class='tag'>ORIGINAL ({orig['dims']})</div>"
                f"<img class='full' src='{orig['thumb_uri']}'/>"
                f"<div class='crops'>"
                f"<div class='cbox'><img src='{orig['cheek_uri']}' title='200% cheek'/><span>Cheek</span></div>"
                f"<div class='cbox'><img src='{orig['eye_uri']}' title='200% eye'/><span>Eye</span></div>"
                f"<div class='cbox'><img src='{orig['lip_uri']}' title='200% lips'/><span>Lips</span></div>"
                f"</div>"
                f"<div class='meta'>Reference · 200% cheek, eye, and lips</div></div>"
            ]
            for rec in engine_records:
                rdata = rec.get("faces", {}).get(face_id, {}).get("runs", {}).get(rk)
                if not rdata or "error" in rdata:
                    err = (rdata or {}).get("error") or rec.get("error") or "not run"
                    cards.append(
                        f"<div class='card fail'><div class='tag'>{html.escape(rec['label'])}</div>"
                        f"<div class='err'>{html.escape(str(err)[:240])}</div></div>"
                    )
                    continue
                al = rdata.get("align", {})
                al_txt = f"dx={al.get('dx')},dy={al.get('dy')}" if al.get("applied") else "id"
                c_uri = rdata["cheek_uri"]
                e_uri = rdata.get("eye_uri")
                l_uri = rdata.get("lip_uri")
                out_p = Path(rdata.get("out_file", ""))
                if out_p.is_file():
                    with Image.open(out_p) as oim:
                        out_rgb = np.array(oim.convert("RGB"))
                    zc = slice_three_zoom_crops(out_rgb, orig["crop_box"], orig["zboxes"])
                    c_uri = img_to_data_uri(zc["cheek"], fmt="JPEG", quality=92)
                    e_uri = img_to_data_uri(zc["eye"], fmt="JPEG", quality=92)
                    l_uri = img_to_data_uri(zc["lip"], fmt="JPEG", quality=92)
                if e_uri and l_uri:
                    crops_html = (
                        f"<div class='crops'>"
                        f"<div class='cbox'><img src='{c_uri}' title='200% cheek'/><span>Cheek</span></div>"
                        f"<div class='cbox'><img src='{e_uri}' title='200% eye'/><span>Eye</span></div>"
                        f"<div class='cbox'><img src='{l_uri}' title='200% lips'/><span>Lips</span></div>"
                        f"</div>"
                    )
                else:
                    crops_html = (
                        f"<div class='crops two'>"
                        f"<div class='cbox'><img src='{c_uri}' title='200% cheek'/><span>Cheek</span></div>"
                        f"<div class='cbox'><img src='{rdata['edge_uri']}' title='200% detail'/><span>Detail</span></div>"
                        f"</div>"
                    )
                cards.append(
                    f"<div class='card'><div class='tag'>{html.escape(rec['label'])}</div>"
                    f"<img class='full' src='{rdata['thumb_uri']}'/>"
                    f"{crops_html}"
                    f"<div class='meta'>{rdata['warm_s']}s · {rdata['vram_mib']:.0f}MiB · "
                    f"cos={rdata['identity_cos']} · align={al_txt} · str={rdata['strength']}</div></div>"
                )
            blocks.append(
                f"<div class='run-block' data-run='{rk}'>"
                f"<h4>Setting: <code>{rk}</code> (texture=0.37)</h4>"
                f"<div class='grid'>{''.join(cards)}</div></div>"
            )

        # Cached texture sweep block (Standard r1.3, t = 0.20 / 0.37 / 0.70)
        tex_cards = []
        for rec in engine_records:
            tsweep = rec.get("faces", {}).get(face_id, {}).get("texture_sweep", {})
            if not tsweep:
                continue
            imgs = []
            for t_str in ("0.2", "0.37", "0.7"):
                td = tsweep.get(t_str)
                if td:
                    imgs.append(
                        f"<div class='tcell'><div>t={t_str} ({td['recomp_ms']}ms)</div>"
                        f"<img src='{td['cheek_uri']}'/></div>"
                    )
            tex_cards.append(
                f"<div class='card'><div class='tag'>{html.escape(rec['label'])} (cached texture sweep)</div>"
                f"<div class='trow'>{''.join(imgs)}</div></div>"
            )

        face_sections.append(
            f"<section class='face-sec' id='{face_id}'>"
            f"<h2>{face_id} <span class='sub'>{orig['dims']}</span></h2>"
            f"{''.join(blocks)}"
            f"<div class='run-block' data-run='texture_sweep'><h4>Cached Texture Sweep (Standard r1.3 · zero GPU re-run)</h4>"
            f"<div class='grid'>{''.join(tex_cards)}</div></div>"
            f"</section>"
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Phase 0 Bake-Off: Local Skin Editor</title>
<style>
  body {{ margin: 0; padding: 20px; background: #0b0b0e; color: #e4e4e7; font-family: Segoe UI, system-ui, sans-serif; }}
  h1, h2, h4 {{ margin: 0 0 10px 0; }}
  .sub {{ color: #9ca3af; font-weight: normal; font-size: 14px; }}
  .bar {{ position: sticky; top: 0; background: #141418; border: 1px solid #27272a; padding: 10px 14px; border-radius: 8px; display: flex; gap: 10px; flex-wrap: wrap; align-items: center; z-index: 10; margin-bottom: 18px; }}
  .bar button {{ background: #27272a; color: #f4f4f5; border: 1px solid #3f3f46; border-radius: 6px; padding: 6px 10px; cursor: pointer; font-size: 13px; }}
  .bar button.active {{ background: #2563eb; border-color: #3b82f6; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px; background: #141418; border: 1px solid #27272a; font-size: 13px; }}
  th, td {{ border: 1px solid #27272a; padding: 8px 10px; text-align: left; }}
  th {{ background: #1c1c22; }}
  .note {{ max-width: 260px; font-size: 12px; color: #a1a1aa; }}
  .face-sec {{ margin-bottom: 36px; border-top: 2px solid #27272a; padding-top: 18px; }}
  .grid {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }}
  .card {{ flex: 1 1 285px; max-width: 340px; background: #141418; border: 1px solid #27272a; border-radius: 8px; padding: 8px; }}
  .card.orig {{ border-color: #3b82f6; }}
  .card.fail {{ border-color: #7f1d1d; }}
  .tag {{ font-size: 12px; font-weight: 600; margin-bottom: 6px; color: #f4f4f5; }}
  img.full {{ width: 100%; border-radius: 4px; display: block; }}
  .crops {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; margin-top: 6px; }}
  .crops.two {{ grid-template-columns: 1fr 1fr; }}
  .cbox {{ position: relative; border-radius: 3px; overflow: hidden; border: 1px solid #27272a; background: #09090b; }}
  .cbox img {{ width: 100%; display: block; aspect-ratio: 1 / 1; object-fit: cover; }}
  .cbox span {{ position: absolute; left: 3px; bottom: 3px; font-size: 10px; font-weight: 700; padding: 1px 4px; border-radius: 3px; background: rgba(9,9,11,0.78); color: #e4e4e7; }}
  .meta {{ font-size: 11px; color: #a1a1aa; margin-top: 6px; }}
  .err {{ font-size: 12px; color: #fca5a5; white-space: pre-wrap; }}
  .trow {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }}
  .tcell {{ font-size: 11px; color: #d4d4d8; text-align: center; }}
  .tcell img {{ width: 100%; border-radius: 3px; margin-top: 3px; }}
  .disk {{ font-size: 12px; color: #a1a1aa; margin-bottom: 14px; }}
</style></head><body>
<h1>Phase 0 Bake-Off: Local Skin Editor (100% Local, $0)</h1>
<div class="disk">
  Disk check — Before: C: {snap_before['c_free_gb']} GB free, F: {snap_before['f_free_gb']} GB free, %TEMP% entries: {snap_before['sys_temp_entries']} |
  After: C: {snap_after['c_free_gb']} GB free, F: {snap_after['f_free_gb']} GB free, %TEMP% entries: {snap_after['sys_temp_entries']}
</div>
<table>
  <thead><tr><th>Engine</th><th>License</th><th>Status</th><th>Cold Load</th><th>Avg Warm</th><th>Avg Recomp</th><th>Peak VRAM</th><th>Avg Identity (cos)</th><th>Notes</th></tr></thead>
  <tbody>{''.join(summary_rows)}</tbody>
</table>
<div class="bar">
  <span>Filter setting:</span>
  <button class="active" onclick="showRun('standard_r1.3', this)">Standard r=1.3 (default)</button>
  <button onclick="showRun('standard_r0.5', this)">Standard r=0.5</button>
  <button onclick="showRun('standard_r3.0', this)">Standard r=3.0</button>
  <button onclick="showRun('heavy_r0.5', this)">Heavy r=0.5</button>
  <button onclick="showRun('heavy_r1.3', this)">Heavy r=1.3</button>
  <button onclick="showRun('heavy_r3.0', this)">Heavy r=3.0</button>
  <button onclick="showRun('texture_sweep', this)">Texture Sweep (0.2/0.37/0.7)</button>
  <button onclick="showRun('all', this)">Show All</button>
</div>
{''.join(face_sections)}
<script>
function showRun(key, btn) {{
  document.querySelectorAll('.bar button').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  document.querySelectorAll('.run-block').forEach(el => {{
    el.style.display = (key === 'all' || el.dataset.run === key) ? 'block' : 'none';
  }});
}}
showRun('standard_r1.3', document.querySelector('.bar button.active'));
</script>
</body></html>"""
    report_path.write_text(doc, encoding="utf-8")
    print(f"\n[report] Wrote self-contained HTML report -> {report_path} ({report_path.stat().st_size // 1024} KB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=list(ALL_ENGINES.keys()))
    ap.add_argument("--max-faces", type=int, default=6)
    ap.add_argument("--faces-file", type=Path, default=DEFAULT_FACES_FILE)
    ap.add_argument("--faces-dir", type=Path, default=None)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    verify_f_volume()
    snap_before = disk_and_temp_snapshot()
    faces = load_faces(args.faces_file, args.faces_dir, args.max_faces)
    if not faces:
        print("ERROR: No bake-off faces found. Provide --faces-dir or bakeoff/faces.local.json.", file=sys.stderr)
        return 2
    print(f"[bakeoff] Selected {len(faces)} faces. Snapshot before: {snap_before}", flush=True)

    parser = BiSeNetParser()
    analyzer = FaceAnalyzer()
    realisms = [0.5, 1.3, 3.0]
    modes = ["standard", "heavy"]
    textures = [0.2, 0.37, 0.7]

    records: List[Dict[str, Any]] = []
    for ekey in args.engines:
        res_file = RESULTS_DIR / f"{ekey}.json"
        if args.report_only:
            if res_file.is_file():
                records.append(json.loads(res_file.read_text(encoding="utf-8")))
            continue
        rec = run_engine(ekey, faces, parser, analyzer, realisms, modes, textures)
        if rec.get("status") == "ok" or not res_file.is_file():
            res_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        records.append(rec)

    # Always include all saved engines in report.html so single-engine runs
    # never wipe earlier completed engines from the report.
    combined: List[Dict[str, Any]] = []
    for ekey in ALL_ENGINES:
        rf = RESULTS_DIR / f"{ekey}.json"
        if rf.is_file():
            combined.append(json.loads(rf.read_text(encoding="utf-8")))
    snap_after = disk_and_temp_snapshot()
    report_path = ROOT_DIR / "bakeoff" / "report.html"
    build_html_report(faces, parser, analyzer, combined or records, snap_before, snap_after, report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
