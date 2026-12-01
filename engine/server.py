"""Production on-demand FastAPI + WebSocket server for Local Skin Editor & Generative Expand.

Key guarantees:
- ZERO models loaded on startup (RAM < 120 MB, VRAM = 0 MiB until user runs a job).
- Automatic idle VRAM unload (default 300s) + instant POST /v1/unload.
- Real byte/file progress for on-demand first-use downloads (used by Electron & selfie-gen-ultimate).
- Serves web/dist static UI at / when built.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import signal
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.settings import configure_hf_env, detect_device_info, disk_stats

configure_hf_env()

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from engine.downloader import ModelDownloadManager, ensure_bisenet_weights
from engine.expand_pipeline import (
    ASPECT_RATIOS,
    build_green_canvas,
    compute_expand_padding,
    seamless_paste_original,
)
from engine.loras import import_local_lora, list_loras
from engine.prompts_store import (
    load_prompts,
    reset_prompt_slots,
    resolve_wildcards,
    save_prompt_slot,
)
from engine.registry import (
    ENGINE_CLASSES,
    EXPAND_PROMPT_DEFAULT,
    PORTRAIT_ASPECTS,
    BaseSkinEngine,
    delete_model_cache,
    get_model_spec,
    is_repo_installed,
    list_models_status,
    register_custom_model,
)
from engine.skin_pipeline import (
    BISENET_CLASSES,
    DEFAULT_LOCKED,
    BiSeNetParser,
    FaceLocator,
    compute_square_crop,
    compute_zoom_boxes,
    decode_b64_rgb,
    ecc_align,
    encode_rgb_uri,
    recomposite_native,
    render_class_highlight_overlay,
    slice_zoom_crops,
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


class EngineRuntime:
    def __init__(self, idle_unload_s: int = 300) -> None:
        self.lock = threading.Lock()
        self.idle_unload_s = max(30, int(idle_unload_s))
        self.last_used_ts: float = 0.0
        self.parser: Optional[BiSeNetParser] = None
        self.locator: Optional[FaceLocator] = None
        self.loaded_key: Optional[str] = None
        self.loaded_engine: Optional[BaseSkinEngine] = None
        self.busy: bool = False
        self.jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.ws_clients: Set[WebSocket] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.downloader = ModelDownloadManager(emit_cb=self.broadcast_sync)
        self._stop_reaper = threading.Event()
        self._reaper_thread: Optional[threading.Thread] = None

    def start_reaper(self) -> None:
        if self._reaper_thread is not None:
            return
        self._stop_reaper.clear()

        def _reap() -> None:
            while not self._stop_reaper.wait(15.0):
                with self.lock:
                    if (
                        self.loaded_engine is not None
                        and not self.busy
                        and self.last_used_ts > 0
                        and (time.monotonic() - self.last_used_ts) >= self.idle_unload_s
                    ):
                        print(f"[engine] Idle {self.idle_unload_s}s reached; unloading {self.loaded_key} to free VRAM.", flush=True)
                        self.unload_locked()

        self._reaper_thread = threading.Thread(target=_reap, daemon=True)
        self._reaper_thread.start()

    def stop_reaper(self) -> None:
        self._stop_reaper.set()
        with self.lock:
            self.unload_locked()

    def ensure_face_tools_locked(self) -> Tuple[BiSeNetParser, FaceLocator]:
        if self.parser is None:
            ensure_bisenet_weights()
            self.parser = BiSeNetParser()
        if self.locator is None:
            self.locator = FaceLocator()
        return self.parser, self.locator

    def ensure_engine_locked(self, key: str, emit_cb=None) -> BaseSkinEngine:
        if key not in ENGINE_CLASSES:
            raise HTTPException(status_code=400, detail=f"Unknown engine: {key}")
        if self.loaded_key == key and self.loaded_engine is not None:
            self.last_used_ts = time.monotonic()
            return self.loaded_engine
        self.unload_locked()
        eng = ENGINE_CLASSES[key]()
        eng.load(progress_cb=emit_cb)
        self.loaded_key = key
        self.loaded_engine = eng
        self.last_used_ts = time.monotonic()
        return eng

    def unload_locked(self) -> None:
        if self.loaded_engine is not None:
            try:
                self.loaded_engine.unload()
            except Exception:
                pass
        self.loaded_engine = None
        self.loaded_key = None
        self.last_used_ts = 0.0

    def put_job_locked(self, job_id: str, payload: Dict[str, Any]) -> None:
        self.jobs[job_id] = payload
        self.jobs.move_to_end(job_id)
        while len(self.jobs) > 8:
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


RUNTIME = EngineRuntime(idle_unload_s=int(os.environ.get("LOCAL_SKIN_IDLE_UNLOAD", "300")))
API_TOKEN = os.environ.get("LOCAL_SKIN_TOKEN", "").strip()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    RUNTIME.loop = asyncio.get_running_loop()
    RUNTIME.start_reaper()
    try:
        yield
    finally:
        RUNTIME.stop_reaper()


app = FastAPI(title="Local Skin Editor Engine", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def cors_pna_and_auth(request: Request, call_next):
    origin = request.headers.get("origin")
    allow_origin = _origin_allowed(origin)
    if request.method == "OPTIONS":
        resp = Response(status_code=204)
    else:
        if API_TOKEN and request.url.path.startswith("/v1/") and request.url.path != "/v1/health":
            hdr = request.headers.get("x-local-skin-token", "")
            if hdr != API_TOKEN:
                return JSONResponse({"detail": "Invalid token"}, status_code=401)
        resp = await call_next(request)
    if allow_origin:
        resp.headers["Access-Control-Allow-Origin"] = allow_origin
        resp.headers["Vary"] = "Origin"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Local-Skin-Token"
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


class DownloadReq(BaseModel):
    model_key: str = "flux2_klein"
    include_expand_lora: bool = True


class RegisterModelReq(BaseModel):
    repo_id: str
    label: str = ""
    pipeline_type: str = "flux2_klein"
    est_gb: float = 8.0
    license: str = "Open Weights"
    description: str = ""


class DeleteCacheReq(BaseModel):
    model_key: str


class SkinEnhanceReq(BaseModel):
    image_b64: str
    engine: str = "flux2_klein"
    mode: str = "standard"
    realism: float = Field(default=1.3, ge=0.5, le=3.0)
    texture: float = Field(default=0.37, ge=0.0, le=1.0)
    seed: int = 42
    steps: Optional[int] = Field(default=None, ge=2, le=40)
    sigma_lie_enabled: bool = True
    sigma_lie_factor: float = Field(default=-0.05, ge=-0.15, le=0.10)
    id_guidance_enabled: bool = True
    id_guidance_strength: float = Field(default=0.25, ge=0.0, le=0.65)
    id_guidance_end: float = Field(default=0.75, ge=0.25, le=0.95)
    lora_id: Optional[str] = None
    lora_scale: float = Field(default=0.75, ge=0.0, le=1.5)
    locked: Optional[List[str]] = None
    output_format: str = "PNG"


class LoraImportReq(BaseModel):
    path: str


class RecompositeReq(BaseModel):
    job_id: str
    texture: float = Field(default=0.37, ge=0.0, le=1.0)
    locked: Optional[List[str]] = None


class MaskPreviewReq(BaseModel):
    job_id: str
    class_key: str


class ExpandReq(BaseModel):
    image_b64: str
    engine: str = "flux2_klein"
    target_aspect: Optional[str] = "3:4"
    pad_left: int = 0
    pad_right: int = 0
    pad_top: int = 0
    pad_bottom: int = 0
    zoom_out_pct: float = 0.0
    prompt: str = EXPAND_PROMPT_DEFAULT
    seed: int = 42
    lora_scale: float = Field(default=1.1, ge=0.4, le=1.6)


class PromptSaveReq(BaseModel):
    kind: str  # "portrait" | "edit"
    slot: int = Field(ge=1, le=10)
    title: str = ""
    prompt: str = ""


class PromptResetReq(BaseModel):
    kind: str  # "portrait" | "edit"
    slot: Optional[int] = Field(default=None, ge=1, le=10)


class PortraitGenReq(BaseModel):
    image_b64: Optional[str] = None
    prompt: str
    aspect: str = "3:4"
    width: Optional[int] = Field(default=None, ge=512, le=1408)
    height: Optional[int] = Field(default=None, ge=512, le=1408)
    steps: int = Field(default=4, ge=2, le=40)
    seed: int = -1
    engine: str = "flux2_klein"
    sigma_lie_enabled: bool = False
    sigma_lie_factor: float = Field(default=-0.04, ge=-0.15, le=0.10)
    lora_id: Optional[str] = None
    lora_scale: float = Field(default=0.75, ge=0.0, le=1.5)
    output_format: str = "PNG"


class EditReq(BaseModel):
    image_b64: str
    ref_image_b64: Optional[str] = None
    prompt: str
    steps: int = Field(default=4, ge=2, le=40)
    seed: int = -1
    max_side: int = Field(default=1024, ge=512, le=1408)
    engine: str = "flux2_klein"
    sigma_lie_enabled: bool = True
    sigma_lie_factor: float = Field(default=-0.04, ge=-0.15, le=0.10)
    id_guidance_enabled: bool = False
    id_guidance_strength: float = Field(default=0.20, ge=0.0, le=0.65)
    id_guidance_end: float = Field(default=0.75, ge=0.25, le=0.95)
    lora_id: Optional[str] = None
    lora_scale: float = Field(default=0.75, ge=0.0, le=1.5)
    output_format: str = "PNG"


@app.get("/v1/health")
def health() -> Dict[str, Any]:
    idle_rem = None
    if RUNTIME.loaded_engine is not None and RUNTIME.last_used_ts > 0 and not RUNTIME.busy:
        idle_rem = max(0, int(round(RUNTIME.idle_unload_s - (time.monotonic() - RUNTIME.last_used_ts))))
    demo_path = ROOT_DIR / "enhancor-samples" / "source.jpg"
    return {
        "status": "ok",
        "version": "1.4.3",
        "busy": RUNTIME.busy,
        "loaded_engine": RUNTIME.loaded_key,
        "idle_unload_s": RUNTIME.idle_unload_s,
        "idle_remaining_s": idle_rem,
        "gpu": detect_device_info(),
        "storage": disk_stats(),
        "demo_available": demo_path.is_file(),
        "download": RUNTIME.downloader.status(),
        "classes": BISENET_CLASSES,
        "expand_aspects": list(ASPECT_RATIOS.keys()),
        "portrait_aspects": list(PORTRAIT_ASPECTS.keys()),
    }


@app.get("/v1/demo-portrait")
def demo_portrait() -> Dict[str, Any]:
    demo_path = ROOT_DIR / "enhancor-samples" / "source.jpg"
    if not demo_path.is_file():
        raise HTTPException(status_code=404, detail="No local demo portrait available.")
    import base64

    b64 = base64.b64encode(demo_path.read_bytes()).decode("ascii")
    return {
        "available": True,
        "name": "demo_portrait.jpg",
        "uri": f"data:image/jpeg;base64,{b64}",
    }


@app.get("/v1/models")
def get_models() -> Dict[str, Any]:
    return {
        "models": list_models_status(),
        "loras": list_loras(),
        "loaded_engine": RUNTIME.loaded_key,
        "download": RUNTIME.downloader.status(),
    }


@app.get("/v1/loras")
def get_loras() -> Dict[str, Any]:
    return {"loras": list_loras()}


@app.post("/v1/loras/import")
def api_import_lora(req: LoraImportReq) -> Dict[str, Any]:
    try:
        item = import_local_lora(req.path)
        return {"status": "imported", "lora": item, "loras": list_loras()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/models/download")
def start_download(req: DownloadReq) -> Dict[str, Any]:
    try:
        return RUNTIME.downloader.start(req.model_key, include_expand_lora=req.include_expand_lora)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/models/register")
def register_model(req: RegisterModelReq) -> Dict[str, Any]:
    try:
        entry = register_custom_model(
            repo_id=req.repo_id,
            label=req.label,
            pipeline_type=req.pipeline_type,
            est_gb=req.est_gb,
            license_name=req.license,
            description=req.description,
        )
        return {"status": "registered", "entry": entry, "models": list_models_status()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/models/delete-cache")
def remove_model_cache(req: DeleteCacheReq) -> Dict[str, Any]:
    if RUNTIME.busy:
        raise HTTPException(status_code=409, detail="Cannot delete cache while a GPU job is running.")
    if RUNTIME.downloader.status().get("state") == "downloading":
        raise HTTPException(status_code=409, detail="Pause or finish the active download first.")
    with RUNTIME.lock:
        if RUNTIME.loaded_key == req.model_key:
            RUNTIME.unload_locked()
        try:
            res = delete_model_cache(req.model_key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {**res, "models": list_models_status(), "storage": disk_stats()}


@app.get("/v1/models/download/status")
def download_status() -> Dict[str, Any]:
    return RUNTIME.downloader.status()


@app.post("/v1/models/download/cancel")
def cancel_download() -> Dict[str, Any]:
    return RUNTIME.downloader.cancel()


@app.post("/v1/unload")
def unload_vram() -> Dict[str, Any]:
    with RUNTIME.lock:
        RUNTIME.unload_locked()
    return {"status": "unloaded", "gpu": detect_device_info()}


@app.post("/v1/shutdown")
def shutdown_server() -> Dict[str, Any]:
    def _bye() -> None:
        time.sleep(0.25)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_bye, daemon=True).start()
    return {"status": "shutting_down"}


@app.websocket("/v1/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    RUNTIME.ws_clients.add(ws)
    try:
        await ws.send_json({"type": "hello", "health": health(), "models": list_models_status()})
        while True:
            _ = await ws.receive_text()
    except (WebSocketDisconnect, Exception):
        RUNTIME.ws_clients.discard(ws)


def _run_skin_sync(req: SkinEnhanceReq, job_id: str) -> Dict[str, Any]:
    def emit(stage: str, pct: int, detail: str) -> None:
        RUNTIME.broadcast_sync(
            {"type": "progress", "job_id": job_id, "stage": stage, "pct": pct, "detail": detail}
        )

    spec = get_model_spec(req.engine)
    if spec is None:
        raise HTTPException(status_code=400, detail=f"Unknown engine: {req.engine}")
    if not is_repo_installed(spec.repo_id):
        raise HTTPException(
            status_code=409,
            detail=f"MODEL_NOT_INSTALLED:{req.engine}",
        )

    with RUNTIME.lock:
        RUNTIME.busy = True
        try:
            emit("parsing", 10, "Detecting face and 19-class skin mask...")
            parser, locator = RUNTIME.ensure_face_tools_locked()
            orig_full = decode_b64_rgb(req.image_b64)
            ih, iw = orig_full.shape[:2]
            fbox, orig_kps = locator.detect(orig_full, parser)
            if fbox is None:
                raise HTTPException(status_code=400, detail="No face detected in image.")

            crop_box = compute_square_crop(iw, ih, fbox, factor=1.65)
            x1, y1, x2, y2 = crop_box
            S = working_size(x2 - x1)
            o_work_u8 = cv2.resize(orig_full[y1:y2, x1:x2], (S, S), interpolation=cv2.INTER_LANCZOS4)
            o_work_f32 = o_work_u8.astype(np.float32)
            labels_o = parser.parse(o_work_u8)
            zoom_boxes = compute_zoom_boxes(crop_box, orig_kps, labels_o)
            pil_crop = Image.fromarray(o_work_u8)

            eng = RUNTIME.ensure_engine_locked(req.engine, emit_cb=emit)

            def _step(cur: int, tot: int) -> None:
                pct = 35 + int(round(45.0 * cur / max(1, tot)))
                emit("diffusing", pct, f"Synthesizing natural skin ({spec.label}: step {cur}/{tot})...")

            emit("diffusing", 35, f"Running {spec.label} on local GPU...")
            st = strength_for(req.realism, req.mode)
            t0 = time.perf_counter()
            diff_pil = eng.diffuse_skin(
                pil_crop,
                st,
                req.realism,
                req.mode,
                seed=req.seed,
                step_cb=_step,
                sigma_lie_enabled=req.sigma_lie_enabled,
                sigma_lie_factor=req.sigma_lie_factor,
                id_guidance_enabled=req.id_guidance_enabled,
                id_guidance_strength=req.id_guidance_strength,
                id_guidance_end=req.id_guidance_end,
                lora_id=req.lora_id,
                lora_scale=req.lora_scale,
                steps=req.steps,
            )
            diff_u8 = np.array(diff_pil.convert("RGB"))
            if diff_u8.shape[:2] != (S, S):
                diff_u8 = cv2.resize(diff_u8, (S, S), interpolation=cv2.INTER_LANCZOS4)
            warm_s = round(time.perf_counter() - t0, 1)

            emit("aligning", 84, "Sub-pixel ECC alignment and dual-parse lock mask...")
            aligned_f32, al = ecc_align(o_work_f32, diff_u8.astype(np.float32))
            labels_e = parser.parse(np.clip(aligned_f32, 0, 255).astype(np.uint8))

            emit("compositing", 92, "3-band native resolution paste-back...")
            locked = set(req.locked) if req.locked is not None else DEFAULT_LOCKED
            out_u8, recomp_ms = recomposite_native(
                orig_full, crop_box, o_work_f32, aligned_f32,
                labels_o, labels_e, texture=req.texture, mode=req.mode, locked_names=locked,
            )

            RUNTIME.put_job_locked(
                job_id,
                {
                    "orig_full": orig_full,
                    "crop_box": crop_box,
                    "o_work_f32": o_work_f32,
                    "aligned_f32": aligned_f32,
                    "labels_o": labels_o,
                    "labels_e": labels_e,
                    "zoom_boxes": zoom_boxes,
                    "mode": req.mode,
                    "engine": req.engine,
                },
            )
            RUNTIME.last_used_ts = time.monotonic()

            sim = locator.identity_similarity(orig_full, out_u8)
            out_crops = slice_zoom_crops(out_u8, crop_box, zoom_boxes)
            orig_crops = slice_zoom_crops(orig_full, crop_box, zoom_boxes)
            gpu_now = detect_device_info()

            emit("done", 100, f"Done in {warm_s}s ($0 local)")
            fmt = "PNG" if req.output_format.upper() == "PNG" else "JPEG"
            return {
                "job_id": job_id,
                "engine": req.engine,
                "engine_label": spec.label,
                "mode": req.mode,
                "realism": req.realism,
                "texture": req.texture,
                "sigma_lie_enabled": req.sigma_lie_enabled,
                "sigma_lie_factor": req.sigma_lie_factor,
                "id_guidance_enabled": req.id_guidance_enabled,
                "id_guidance_strength": req.id_guidance_strength,
                "lora_id": req.lora_id,
                "locked": sorted(locked),
                "warm_s": warm_s,
                "recomp_ms": recomp_ms,
                "vram_used_mib": gpu_now.get("vram_used_mib", 0),
                "identity_cos": sim,
                "align": al,
                "native_dims": f"{iw}x{ih}",
                "face_uri": encode_rgb_uri(out_u8[y1:y2, x1:x2], max_dim=1024, fmt="JPEG", quality=93),
                "full_uri": encode_rgb_uri(out_u8, max_dim=None, fmt=fmt, quality=95),
                "cheek_uri": encode_rgb_uri(out_crops["cheek"], fmt="JPEG", quality=94),
                "eye_uri": encode_rgb_uri(out_crops["eye"], fmt="JPEG", quality=94),
                "lip_uri": encode_rgb_uri(out_crops["lip"], fmt="JPEG", quality=94),
                "orig_face_uri": encode_rgb_uri(orig_full[y1:y2, x1:x2], max_dim=1024, fmt="JPEG", quality=93),
                "orig_full_uri": encode_rgb_uri(orig_full, max_dim=1600, fmt="JPEG", quality=92),
                "orig_cheek_uri": encode_rgb_uri(orig_crops["cheek"], fmt="JPEG", quality=94),
                "orig_eye_uri": encode_rgb_uri(orig_crops["eye"], fmt="JPEG", quality=94),
                "orig_lip_uri": encode_rgb_uri(orig_crops["lip"], fmt="JPEG", quality=94),
            }
        except HTTPException:
            raise
        except Exception as exc:
            emit("error", 0, f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            RUNTIME.busy = False


@app.post("/v1/skin/enhance")
async def skin_enhance(req: SkinEnhanceReq) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    return await asyncio.to_thread(_run_skin_sync, req, job_id)


def _run_recomposite_sync(req: RecompositeReq) -> Dict[str, Any]:
    with RUNTIME.lock:
        job = RUNTIME.jobs.get(req.job_id)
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
        out_crops = slice_zoom_crops(out_u8, job["crop_box"], job["zoom_boxes"])
        return {
            "job_id": req.job_id,
            "texture": req.texture,
            "locked": sorted(locked),
            "recomp_ms": recomp_ms,
            "face_uri": encode_rgb_uri(out_u8[y1:y2, x1:x2], max_dim=1024, fmt="JPEG", quality=93),
            "full_uri": encode_rgb_uri(out_u8, max_dim=None, fmt="PNG"),
            "cheek_uri": encode_rgb_uri(out_crops["cheek"], fmt="JPEG", quality=94),
            "eye_uri": encode_rgb_uri(out_crops["eye"], fmt="JPEG", quality=94),
            "lip_uri": encode_rgb_uri(out_crops["lip"], fmt="JPEG", quality=94),
        }


@app.post("/v1/skin/recomposite")
async def skin_recomposite(req: RecompositeReq) -> Dict[str, Any]:
    return await asyncio.to_thread(_run_recomposite_sync, req)


@app.post("/v1/skin/mask-preview")
async def skin_mask_preview(req: MaskPreviewReq) -> Dict[str, Any]:
    with RUNTIME.lock:
        job = RUNTIME.jobs.get(req.job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        ov = render_class_highlight_overlay(job["orig_full"], job["crop_box"], job["labels_o"], req.class_key)
        return {"overlay_uri": encode_rgb_uri(ov, max_dim=768, fmt="JPEG", quality=88)}


def _run_expand_sync(req: ExpandReq, job_id: str) -> Dict[str, Any]:
    def emit(stage: str, pct: int, detail: str) -> None:
        RUNTIME.broadcast_sync(
            {"type": "progress", "job_id": job_id, "stage": stage, "pct": pct, "detail": detail}
        )

    spec = get_model_spec(req.engine)
    if spec is None or not spec.supports_expand:
        raise HTTPException(status_code=400, detail=f"Engine {req.engine} does not support local expand.")
    if not is_repo_installed(spec.repo_id):
        raise HTTPException(status_code=409, detail=f"MODEL_NOT_INSTALLED:{req.engine}")
    lora_sp = get_model_spec("flux2_klein_outpaint")
    if lora_sp and not is_repo_installed(lora_sp.repo_id, filename=lora_sp.filename, min_bytes=10_000_000):
        raise HTTPException(status_code=409, detail="MODEL_NOT_INSTALLED:flux2_klein_outpaint")

    with RUNTIME.lock:
        RUNTIME.busy = True
        try:
            emit("preparing", 12, "Building expanded canvas...")
            orig_rgb = decode_b64_rgb(req.image_b64)
            oh, ow = orig_rgb.shape[:2]
            pl, pr, pt, pb = compute_expand_padding(
                ow, oh,
                target_aspect=req.target_aspect,
                pad_left=req.pad_left,
                pad_right=req.pad_right,
                pad_top=req.pad_top,
                pad_bottom=req.pad_bottom,
                zoom_out_pct=req.zoom_out_pct,
            )
            if (pl + pr + pt + pb) == 0:
                return {
                    "job_id": job_id,
                    "warm_s": 0.0,
                    "orig_dims": f"{ow}x{oh}",
                    "out_dims": f"{ow}x{oh}",
                    "padding": {"left": 0, "right": 0, "top": 0, "bottom": 0},
                    "full_uri": encode_rgb_uri(orig_rgb, max_dim=None, fmt="PNG"),
                    "before_canvas_uri": encode_rgb_uri(orig_rgb, max_dim=1024, fmt="JPEG", quality=90),
                }

            work_in, (tw, th), _ws = build_green_canvas(orig_rgb, pl, pr, pt, pb, max_work_side=1024)
            eng = RUNTIME.ensure_engine_locked(req.engine, emit_cb=emit)

            def _step(cur: int, tot: int) -> None:
                pct = 30 + int(round(55.0 * cur / max(1, tot)))
                emit("diffusing", pct, f"Generating expanded borders (step {cur}/{tot})...")

            emit("diffusing", 30, "Running FLUX.2 klein Outpaint LoRA ($0 local)...")
            t0 = time.perf_counter()
            gen_work = eng.diffuse_expand(
                work_in, prompt=req.prompt, seed=req.seed, lora_scale=req.lora_scale, step_cb=_step
            )
            warm_s = round(time.perf_counter() - t0, 1)

            emit("compositing", 92, "Color-matching border seam and pasting original pixels...")
            comp_u8 = seamless_paste_original(orig_rgb, gen_work, pl, pr, pt, pb)
            RUNTIME.last_used_ts = time.monotonic()

            # Build neutral-padded Before canvas of exact output aspect for slider comparison.
            before_canvas = np.full((th, tw, 3), 18, dtype=np.uint8)
            before_canvas[pt : pt + oh, pl : pl + ow] = orig_rgb

            emit("done", 100, f"Expanded to {tw}x{th} in {warm_s}s ($0 local)")
            return {
                "job_id": job_id,
                "engine": req.engine,
                "warm_s": warm_s,
                "orig_dims": f"{ow}x{oh}",
                "out_dims": f"{tw}x{th}",
                "padding": {"left": pl, "right": pr, "top": pt, "bottom": pb},
                "full_uri": encode_rgb_uri(comp_u8, max_dim=None, fmt="PNG"),
                "preview_uri": encode_rgb_uri(comp_u8, max_dim=1200, fmt="JPEG", quality=93),
                "before_canvas_uri": encode_rgb_uri(before_canvas, max_dim=1200, fmt="JPEG", quality=90),
            }
        except HTTPException:
            raise
        except Exception as exc:
            emit("error", 0, f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            RUNTIME.busy = False


@app.post("/v1/expand")
async def local_expand(req: ExpandReq) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    return await asyncio.to_thread(_run_expand_sync, req, job_id)


@app.get("/v1/prompts")
def get_prompts() -> Dict[str, Any]:
    return load_prompts()


@app.post("/v1/prompts/save")
def save_prompt(req: PromptSaveReq) -> Dict[str, Any]:
    try:
        return save_prompt_slot(
            kind=req.kind, slot=req.slot, title=req.title, prompt=req.prompt
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/prompts/reset")
def reset_prompt(req: PromptResetReq) -> Dict[str, Any]:
    try:
        return reset_prompt_slots(kind=req.kind, slot=req.slot)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _best_effort_id_sim(orig_rgb: np.ndarray, out_rgb: np.ndarray) -> Optional[float]:
    try:
        _parser, locator = RUNTIME.ensure_face_tools_locked()
        return locator.identity_similarity(orig_rgb, out_rgb)
    except Exception:
        return None


def _run_portrait_sync(req: PortraitGenReq, job_id: str) -> Dict[str, Any]:
    def emit(stage: str, pct: int, detail: str) -> None:
        RUNTIME.broadcast_sync(
            {"type": "progress", "job_id": job_id, "stage": stage, "pct": pct, "detail": detail}
        )

    spec = get_model_spec(req.engine)
    if spec is None or not spec.supports_portrait:
        raise HTTPException(
            status_code=400,
            detail=f"Engine {req.engine} does not support local portrait generation.",
        )
    if not is_repo_installed(spec.repo_id):
        raise HTTPException(status_code=409, detail=f"MODEL_NOT_INSTALLED:{req.engine}")

    eff_seed = int(req.seed) if int(req.seed) >= 0 else random.randint(1, 2_147_483_000)
    resolved_prompt, picks = resolve_wildcards(req.prompt, eff_seed)
    if not resolved_prompt:
        raise HTTPException(status_code=400, detail="Portrait prompt cannot be empty.")

    if req.width and req.height:
        tw, th = int(req.width), int(req.height)
    else:
        tw, th = PORTRAIT_ASPECTS.get(req.aspect, PORTRAIT_ASPECTS["3:4"])

    with RUNTIME.lock:
        RUNTIME.busy = True
        try:
            ref_rgb: Optional[np.ndarray] = None
            ref_pil: Optional[Image.Image] = None
            if req.image_b64:
                emit("preparing", 10, "Preparing reference portrait...")
                ref_rgb = decode_b64_rgb(req.image_b64)
                ref_pil = Image.fromarray(ref_rgb)

            eng = RUNTIME.ensure_engine_locked(req.engine, emit_cb=emit)

            def _step(cur: int, tot: int) -> None:
                pct = 28 + int(round(62.0 * cur / max(1, tot)))
                mode_lbl = "Ref-to-Portrait" if ref_pil is not None else "Text-to-Portrait"
                emit("diffusing", pct, f"{mode_lbl} ({spec.label}: step {cur}/{tot})...")

            emit("diffusing", 28, f"Running {spec.label} portrait generation ($0 local)...")
            t0 = time.perf_counter()
            out_pil = eng.diffuse_portrait(
                ref_pil=ref_pil,
                prompt=resolved_prompt,
                width=tw,
                height=th,
                steps=req.steps,
                seed=eff_seed,
                step_cb=_step,
                sigma_lie_enabled=req.sigma_lie_enabled,
                sigma_lie_factor=req.sigma_lie_factor,
                lora_id=req.lora_id,
                lora_scale=req.lora_scale,
            )
            out_u8 = np.array(out_pil.convert("RGB"))
            warm_s = round(time.perf_counter() - t0, 1)
            RUNTIME.last_used_ts = time.monotonic()

            emit("scoring", 94, "Measuring facial identity match...")
            sim = _best_effort_id_sim(ref_rgb, out_u8) if ref_rgb is not None else None
            gpu_now = detect_device_info()
            oh, ow = out_u8.shape[:2]
            fmt = "PNG" if req.output_format.upper() == "PNG" else "JPEG"

            emit("done", 100, f"Generated {ow}x{oh} portrait in {warm_s}s ($0 local)")
            return {
                "job_id": job_id,
                "engine": req.engine,
                "engine_label": spec.label,
                "mode": "ref_to_portrait" if ref_pil is not None else "text_to_portrait",
                "seed": eff_seed,
                "steps": req.steps,
                "aspect": req.aspect,
                "warm_s": warm_s,
                "dims": f"{ow}x{oh}",
                "vram_used_mib": gpu_now.get("vram_used_mib", 0),
                "identity_cos": sim,
                "resolved_prompt": resolved_prompt,
                "wildcard_picks": picks,
                "full_uri": encode_rgb_uri(out_u8, max_dim=None, fmt=fmt, quality=95),
                "preview_uri": encode_rgb_uri(out_u8, max_dim=1200, fmt="JPEG", quality=93),
                "ref_uri": encode_rgb_uri(ref_rgb, max_dim=1200, fmt="JPEG", quality=92) if ref_rgb is not None else None,
            }
        except HTTPException:
            raise
        except Exception as exc:
            emit("error", 0, f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            RUNTIME.busy = False


@app.post("/v1/portrait/generate")
async def local_portrait_generate(req: PortraitGenReq) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    return await asyncio.to_thread(_run_portrait_sync, req, job_id)


def _run_edit_sync(req: EditReq, job_id: str) -> Dict[str, Any]:
    def emit(stage: str, pct: int, detail: str) -> None:
        RUNTIME.broadcast_sync(
            {"type": "progress", "job_id": job_id, "stage": stage, "pct": pct, "detail": detail}
        )

    spec = get_model_spec(req.engine)
    if spec is None or not spec.supports_edit:
        raise HTTPException(
            status_code=400,
            detail=f"Engine {req.engine} does not support local AI editing.",
        )
    if not is_repo_installed(spec.repo_id):
        raise HTTPException(status_code=409, detail=f"MODEL_NOT_INSTALLED:{req.engine}")

    eff_seed = int(req.seed) if int(req.seed) >= 0 else random.randint(1, 2_147_483_000)
    resolved_prompt, picks = resolve_wildcards(req.prompt, eff_seed)
    if not resolved_prompt:
        raise HTTPException(status_code=400, detail="Edit instruction prompt cannot be empty.")

    with RUNTIME.lock:
        RUNTIME.busy = True
        try:
            emit("preparing", 10, "Decoding source image for local AI edit...")
            src_rgb = decode_b64_rgb(req.image_b64)
            sh, sw = src_rgb.shape[:2]
            src_pil = Image.fromarray(src_rgb)
            ref2_pil: Optional[Image.Image] = None
            if req.ref_image_b64:
                ref2_rgb = decode_b64_rgb(req.ref_image_b64)
                ref2_pil = Image.fromarray(ref2_rgb)

            eng = RUNTIME.ensure_engine_locked(req.engine, emit_cb=emit)

            def _step(cur: int, tot: int) -> None:
                pct = 28 + int(round(62.0 * cur / max(1, tot)))
                emit("diffusing", pct, f"Editing image ({spec.label}: step {cur}/{tot})...")

            emit("diffusing", 28, f"Running {spec.label} instruction edit ($0 local)...")
            t0 = time.perf_counter()
            out_pil = eng.diffuse_edit(
                src_pil=src_pil,
                prompt=resolved_prompt,
                ref2_pil=ref2_pil,
                steps=req.steps,
                seed=eff_seed,
                max_side=req.max_side,
                step_cb=_step,
                sigma_lie_enabled=req.sigma_lie_enabled,
                sigma_lie_factor=req.sigma_lie_factor,
                id_guidance_enabled=req.id_guidance_enabled,
                id_guidance_strength=req.id_guidance_strength,
                id_guidance_end=req.id_guidance_end,
                lora_id=req.lora_id,
                lora_scale=req.lora_scale,
            )
            out_u8 = np.array(out_pil.convert("RGB"))
            warm_s = round(time.perf_counter() - t0, 1)
            RUNTIME.last_used_ts = time.monotonic()

            emit("scoring", 94, "Measuring facial identity preservation...")
            sim = _best_effort_id_sim(src_rgb, out_u8)
            gpu_now = detect_device_info()
            oh, ow = out_u8.shape[:2]
            fmt = "PNG" if req.output_format.upper() == "PNG" else "JPEG"

            emit("done", 100, f"Edited {ow}x{oh} image in {warm_s}s ($0 local)")
            return {
                "job_id": job_id,
                "engine": req.engine,
                "engine_label": spec.label,
                "seed": eff_seed,
                "steps": req.steps,
                "warm_s": warm_s,
                "orig_dims": f"{sw}x{sh}",
                "out_dims": f"{ow}x{oh}",
                "vram_used_mib": gpu_now.get("vram_used_mib", 0),
                "identity_cos": sim,
                "resolved_prompt": resolved_prompt,
                "wildcard_picks": picks,
                "full_uri": encode_rgb_uri(out_u8, max_dim=None, fmt=fmt, quality=95),
                "preview_uri": encode_rgb_uri(out_u8, max_dim=1200, fmt="JPEG", quality=93),
                "orig_uri": encode_rgb_uri(src_rgb, max_dim=1200, fmt="JPEG", quality=92),
            }
        except HTTPException:
            raise
        except Exception as exc:
            emit("error", 0, f"{type(exc).__name__}: {exc}")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            RUNTIME.busy = False


@app.post("/v1/edit")
async def local_edit(req: EditReq) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    return await asyncio.to_thread(_run_edit_sync, req, job_id)


# Serve built React studio UI if present (supports both repo web/dist and packaged resources/web).
WEB_DIST = ROOT_DIR / "web" / "dist"
if not (WEB_DIST / "index.html").is_file() and (ROOT_DIR / "web" / "index.html").is_file():
    WEB_DIST = ROOT_DIR / "web"
if (WEB_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIST / "assets")), name="assets")


@app.get("/")
def serve_root():
    idx = WEB_DIST / "index.html"
    if idx.is_file():
        return FileResponse(idx)
    fallback = ROOT_DIR / "bakeoff" / "Local-Skin-Editor-Comparison.html"
    if fallback.is_file():
        return FileResponse(fallback)
    return JSONResponse({"status": "ok", "service": "Local Skin Editor Engine"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8742)
    ap.add_argument("--idle-unload", type=int, default=300)
    args = ap.parse_args()
    RUNTIME.idle_unload_s = max(30, int(args.idle_unload))
    import uvicorn

    print(f"[engine] Local Skin Editor Engine ready on http://{args.host}:{args.port} (0 MiB VRAM until first run)", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
