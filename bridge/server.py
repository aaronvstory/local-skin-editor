"""Local GPU WebSocket + HTTP Bridge for Local Skin Editor WebApp.

Runs on 127.0.0.1:8742 with CORS + Chrome Private Network Access headers so both:
- Hosted Vercel WebApp (https://local-skin-editor-showcase.vercel.app)
- Local offline HTML (Local-Skin-Editor-Comparison.html or http://127.0.0.1:8742)
can run local GPU skin synthesis ($0, zero cloud upload), live ~270ms texture
recompositing, and 5-point landmark auto-alignment on the user's own RTX GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Keep all caches on F: (or repo root) and disable flaky Xet by default.
os.environ.setdefault("HF_HOME", str(ROOT_DIR / "hf_cache"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(ROOT_DIR / "hf_cache" / "hub"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
tok_file = ROOT_DIR / "hf_cache" / "token"
if tok_file.is_file() and not os.environ.get("HF_TOKEN"):
    t = tok_file.read_text(encoding="utf-8").strip()
    if t:
        os.environ["HF_TOKEN"] = t

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from bakeoff.compare_enhancor_samples import (
    FRIENDLY_ENGINE_NAMES,
    _align_reference_to_source,
    _compute_zoom_boxes,
    _detect_kps,
    _measure_landmark_err,
    _slice_zoom_crops,
)
from bakeoff.run_bakeoff import (
    ALL_ENGINES,
    DEFAULT_LOCKED,
    BiSeNetParser,
    FaceAnalyzer,
    compute_square_crop,
    ecc_align,
    img_to_data_uri,
    recomposite_native,
    strength_for,
    working_size,
)

Image.MAX_IMAGE_PIXELS = None

ALLOWED_ORIGIN_PREFIXES = (
    "https://local-skin-editor-showcase.vercel.app",
    "https://local-skin-editor-showcase-",
    "http://127.0.0.1",
    "http://localhost",
)


def _origin_allowed(origin: Optional[str]) -> Optional[str]:
    if not origin:
        return None
    if origin == "null":
        return "null"
    for pref in ALLOWED_ORIGIN_PREFIXES:
        if origin.startswith(pref):
            return origin
    return None


def _decode_b64_rgb(data_uri_or_b64: str) -> np.ndarray:
    raw = data_uri_or_b64.split(",", 1)[1] if "," in data_uri_or_b64 else data_uri_or_b64
    blob = base64.b64decode(raw)
    with Image.open(io.BytesIO(blob)) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def _gpu_info() -> Dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            used_mib = round((total_b - free_b) / (1024**2))
            total_mib = round(total_b / (1024**2))
            return {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "vram_used_mib": used_mib,
                "vram_total_mib": total_mib,
            }
    except Exception:
        pass
    return {"available": False, "name": "CPU / MPS", "vram_used_mib": 0, "vram_total_mib": 0}


class BridgeState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.parser: Optional[BiSeNetParser] = None
        self.analyzer: Optional[FaceAnalyzer] = None
        self.loaded_engine_key: Optional[str] = None
        self.loaded_engine: Any = None
        self.jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.busy: bool = False
        self.ws_clients: Set[WebSocket] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    def ensure_face_models(self) -> None:
        if self.parser is None:
            self.parser = BiSeNetParser()
        if self.analyzer is None:
            self.analyzer = FaceAnalyzer()

    def ensure_engine(self, engine_key: str) -> Any:
        if engine_key not in ALL_ENGINES:
            raise ValueError(f"Unknown engine: {engine_key}")
        if self.loaded_engine_key == engine_key and self.loaded_engine is not None:
            return self.loaded_engine
        self.unload_engine()
        eng = ALL_ENGINES[engine_key]()
        eng.load()
        self.loaded_engine_key = engine_key
        self.loaded_engine = eng
        return eng

    def unload_engine(self) -> None:
        if self.loaded_engine is not None:
            try:
                self.loaded_engine.unload()
            except Exception:
                pass
        self.loaded_engine = None
        self.loaded_engine_key = None

    def put_job(self, job_id: str, payload: Dict[str, Any]) -> None:
        self.jobs[job_id] = payload
        self.jobs.move_to_end(job_id)
        while len(self.jobs) > 6:
            self.jobs.popitem(last=False)

    def broadcast_sync(self, msg: Dict[str, Any]) -> None:
        if not self.loop or not self.ws_clients:
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(msg), self.loop)

    async def _broadcast(self, msg: Dict[str, Any]) -> None:
        dead = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)


STATE = BridgeState()
app = FastAPI(title="Local Skin Editor GPU Bridge", version="1.0.0")


@app.on_event("startup")
async def _on_startup() -> None:
    STATE.loop = asyncio.get_running_loop()


@app.middleware("http")
async def pna_cors_middleware(request: Request, call_next):
    origin = request.headers.get("origin")
    allow_origin = _origin_allowed(origin)
    if request.method == "OPTIONS":
        resp = Response(status_code=204)
    else:
        resp = await call_next(request)
    if allow_origin:
        resp.headers["Access-Control-Allow-Origin"] = allow_origin
        resp.headers["Vary"] = "Origin"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


class EnhanceRequest(BaseModel):
    image_b64: str
    engine: str = "flux2_klein"
    mode: str = "standard"
    realism: float = Field(default=1.3, ge=0.5, le=3.0)
    texture: float = Field(default=0.37, ge=0.0, le=1.0)
    seed: int = 42
    label: str = "Custom Upload"


class RecompositeRequest(BaseModel):
    job_id: str
    texture: float = Field(default=0.37, ge=0.0, le=1.0)
    locked: Optional[List[str]] = None


class AlignPairRequest(BaseModel):
    source_b64: str
    target_b64: str


@app.get("/")
def serve_showcase():
    html_p = ROOT_DIR / "bakeoff" / "Local-Skin-Editor-Comparison.html"
    if html_p.is_file():
        return FileResponse(html_p)
    return JSONResponse({"status": "ok", "message": "Local Skin Editor GPU Bridge running."})


@app.get("/v1/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": "1.0.0",
        "busy": STATE.busy,
        "loaded_engine": STATE.loaded_engine_key,
        "gpu": _gpu_info(),
        "engines": [
            {"key": k, "label": FRIENDLY_ENGINE_NAMES.get(k, k)}
            for k in ("flux2_klein", "flux1_dev_realskin", "realvisxl", "z_image_turbo")
        ],
    }


@app.post("/v1/unload")
def unload() -> Dict[str, Any]:
    with STATE.lock:
        STATE.unload_engine()
    return {"status": "unloaded", "gpu": _gpu_info()}


@app.websocket("/v1/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    STATE.ws_clients.add(ws)
    try:
        await ws.send_json({"type": "hello", "health": health()})
        while True:
            _ = await ws.receive_text()
    except WebSocketDisconnect:
        STATE.ws_clients.discard(ws)
    except Exception:
        STATE.ws_clients.discard(ws)


def _run_enhance_sync(req: EnhanceRequest, job_id: str) -> Dict[str, Any]:
    import torch

    def emit(stage: str, pct: int, detail: str) -> None:
        STATE.broadcast_sync(
            {"type": "progress", "job_id": job_id, "stage": stage, "pct": pct, "detail": detail}
        )

    with STATE.lock:
        STATE.busy = True
        try:
            emit("parsing", 10, "Detecting face and 19-class skin mask...")
            STATE.ensure_face_models()
            assert STATE.parser is not None and STATE.analyzer is not None
            orig_full = _decode_b64_rgb(req.image_b64)
            ih, iw = orig_full.shape[:2]
            fbox = STATE.analyzer.detect_face_box(orig_full, STATE.parser)
            if fbox is None:
                raise HTTPException(status_code=400, detail="No face detected in uploaded image.")

            crop_box = compute_square_crop(iw, ih, fbox, factor=1.65)
            orig_kps = _detect_kps(orig_full, STATE.analyzer)
            x1, y1, x2, y2 = crop_box
            S = working_size(x2 - x1)
            o_work_u8 = cv2.resize(orig_full[y1:y2, x1:x2], (S, S), interpolation=cv2.INTER_LANCZOS4)
            o_work_f32 = o_work_u8.astype(np.float32)
            labels_o = STATE.parser.parse(o_work_u8)
            zoom_boxes = _compute_zoom_boxes(crop_box, orig_kps, labels_o)
            pil_crop = Image.fromarray(o_work_u8)

            fname = FRIENDLY_ENGINE_NAMES.get(req.engine, req.engine)
            if STATE.loaded_engine_key != req.engine:
                emit("loading", 25, f"Loading {fname} into VRAM...")
            eng = STATE.ensure_engine(req.engine)

            emit("diffusing", 50, f"Running {fname} ({req.mode} r={req.realism}) on local GPU...")
            st = strength_for(req.realism, req.mode)
            t0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            diff_pil = eng.diffuse(pil_crop, st, req.realism, req.mode, seed=req.seed)
            diff_u8 = np.array(diff_pil.convert("RGB"))
            if diff_u8.shape[:2] != (S, S):
                diff_u8 = cv2.resize(diff_u8, (S, S), interpolation=cv2.INTER_LANCZOS4)
            warm_s = round(time.perf_counter() - t0, 1)
            vram_mib = (
                round(torch.cuda.max_memory_allocated() / (1024**2), 0)
                if torch.cuda.is_available()
                else 0.0
            )

            emit("aligning", 82, "Sub-pixel ECC align + dual-parse lock mask...")
            aligned_f32, _al = ecc_align(o_work_f32, diff_u8.astype(np.float32))
            labels_e = STATE.parser.parse(np.clip(aligned_f32, 0, 255).astype(np.uint8))

            emit("compositing", 92, "3-band native resolution paste-back...")
            out_u8, recomp_ms = recomposite_native(
                orig_full,
                crop_box,
                o_work_f32,
                aligned_f32,
                labels_o,
                labels_e,
                texture=req.texture,
                mode=req.mode,
                locked_names=DEFAULT_LOCKED,
            )

            STATE.put_job(
                job_id,
                {
                    "orig_full": orig_full,
                    "crop_box": crop_box,
                    "o_work_f32": o_work_f32,
                    "aligned_f32": aligned_f32,
                    "labels_o": labels_o,
                    "labels_e": labels_e,
                    "zoom_boxes": zoom_boxes,
                    "orig_kps": orig_kps,
                    "mode": req.mode,
                    "engine": req.engine,
                },
            )

            sim = STATE.analyzer.identity_similarity(orig_full, out_u8)
            align_err = round(_measure_landmark_err(out_u8, orig_kps, STATE.analyzer), 2)
            out_crops = _slice_zoom_crops(out_u8, crop_box, zoom_boxes)
            orig_crops = _slice_zoom_crops(orig_full, crop_box, zoom_boxes)

            emit("done", 100, f"Done in {warm_s}s ({vram_mib / 1024:.1f} GB VRAM, $0)")
            return {
                "job_id": job_id,
                "engine": req.engine,
                "engine_label": fname,
                "mode": req.mode,
                "realism": req.realism,
                "texture": req.texture,
                "warm_s": warm_s,
                "vram_mib": vram_mib,
                "recomp_ms": recomp_ms,
                "identity_cos": sim,
                "align_err_px": align_err,
                "native_dims": f"{iw}x{ih}",
                "face_uri": img_to_data_uri(out_u8[y1:y2, x1:x2], max_dim=880, fmt="JPEG", quality=92),
                "full_uri": img_to_data_uri(out_u8, max_dim=1400, fmt="JPEG", quality=92),
                "cheek_uri": img_to_data_uri(out_crops["cheek"], fmt="JPEG", quality=94),
                "eye_uri": img_to_data_uri(out_crops["eye"], fmt="JPEG", quality=94),
                "lip_uri": img_to_data_uri(out_crops["lip"], fmt="JPEG", quality=94),
                "orig_face_uri": img_to_data_uri(orig_full[y1:y2, x1:x2], max_dim=880, fmt="JPEG", quality=92),
                "orig_full_uri": img_to_data_uri(orig_full, max_dim=1400, fmt="JPEG", quality=92),
                "orig_cheek_uri": img_to_data_uri(orig_crops["cheek"], fmt="JPEG", quality=94),
                "orig_eye_uri": img_to_data_uri(orig_crops["eye"], fmt="JPEG", quality=94),
                "orig_lip_uri": img_to_data_uri(orig_crops["lip"], fmt="JPEG", quality=94),
            }
        except HTTPException:
            raise
        except Exception as exc:
            emit("error", 0, f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            STATE.busy = False


@app.post("/v1/enhance")
async def enhance(req: EnhanceRequest) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    return await asyncio.to_thread(_run_enhance_sync, req, job_id)


def _run_recomposite_sync(req: RecompositeRequest) -> Dict[str, Any]:
    with STATE.lock:
        job = STATE.jobs.get(req.job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job expired or not found.")
        locked = set(req.locked) if req.locked is not None else DEFAULT_LOCKED
        out_u8, recomp_ms = recomposite_native(
            job["orig_full"],
            job["crop_box"],
            job["o_work_f32"],
            job["aligned_f32"],
            job["labels_o"],
            job["labels_e"],
            texture=req.texture,
            mode=job["mode"],
            locked_names=locked,
        )
        x1, y1, x2, y2 = job["crop_box"]
        out_crops = _slice_zoom_crops(out_u8, job["crop_box"], job["zoom_boxes"])
        return {
            "job_id": req.job_id,
            "texture": req.texture,
            "recomp_ms": recomp_ms,
            "face_uri": img_to_data_uri(out_u8[y1:y2, x1:x2], max_dim=880, fmt="JPEG", quality=92),
            "full_uri": img_to_data_uri(out_u8, max_dim=1400, fmt="JPEG", quality=92),
            "cheek_uri": img_to_data_uri(out_crops["cheek"], fmt="JPEG", quality=94),
            "eye_uri": img_to_data_uri(out_crops["eye"], fmt="JPEG", quality=94),
            "lip_uri": img_to_data_uri(out_crops["lip"], fmt="JPEG", quality=94),
        }


@app.post("/v1/recomposite")
async def recomposite(req: RecompositeRequest) -> Dict[str, Any]:
    return await asyncio.to_thread(_run_recomposite_sync, req)


def _run_align_pair_sync(req: AlignPairRequest) -> Dict[str, Any]:
    with STATE.lock:
        STATE.ensure_face_models()
        assert STATE.parser is not None and STATE.analyzer is not None
        orig_full = _decode_b64_rgb(req.source_b64)
        target_rgb = _decode_b64_rgb(req.target_b64)
        ih, iw = orig_full.shape[:2]
        fbox = STATE.analyzer.detect_face_box(orig_full, STATE.parser)
        if fbox is None:
            raise HTTPException(status_code=400, detail="No face detected in source image.")
        crop_box = compute_square_crop(iw, ih, fbox, factor=1.65)
        orig_kps = _detect_kps(orig_full, STATE.analyzer)
        x1, y1, x2, y2 = crop_box
        S = working_size(x2 - x1)
        o_work_u8 = cv2.resize(orig_full[y1:y2, x1:x2], (S, S), interpolation=cv2.INTER_LANCZOS4)
        labels_o = STATE.parser.parse(o_work_u8)
        zoom_boxes = _compute_zoom_boxes(crop_box, orig_kps, labels_o)

        aligned_ref, err_px = _align_reference_to_source(
            target_rgb, orig_full, orig_kps, crop_box, STATE.analyzer
        )
        sim = STATE.analyzer.identity_similarity(orig_full, aligned_ref)
        crops = _slice_zoom_crops(aligned_ref, crop_box, zoom_boxes)
        return {
            "align_err_px": err_px,
            "identity_cos": sim,
            "native_dims": f"{target_rgb.shape[1]}x{target_rgb.shape[0]}",
            "face_uri": img_to_data_uri(aligned_ref[y1:y2, x1:x2], max_dim=880, fmt="JPEG", quality=92),
            "full_uri": img_to_data_uri(aligned_ref, max_dim=1400, fmt="JPEG", quality=90),
            "cheek_uri": img_to_data_uri(crops["cheek"], fmt="JPEG", quality=94),
            "eye_uri": img_to_data_uri(crops["eye"], fmt="JPEG", quality=94),
            "lip_uri": img_to_data_uri(crops["lip"], fmt="JPEG", quality=94),
        }


@app.post("/v1/align-pair")
async def align_pair(req: AlignPairRequest) -> Dict[str, Any]:
    return await asyncio.to_thread(_run_align_pair_sync, req)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8742)
    args = ap.parse_args()
    import uvicorn

    print(f"[bridge] Local Skin Editor GPU Bridge listening on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
