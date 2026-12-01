"""Pluggable model registry for Local Skin Editor and Local Generative Expand.

Default and recommended model: FLUX.2 klein 4B (Apache 2.0, 4 steps, 9.2 GB VRAM)
plus its 72.5 MB Apache 2.0 Outpaint LoRA for Local Generative Expand.
New models can be registered with register_model() without changing UI or API code.
"""

from __future__ import annotations

import gc
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PIL import Image

from engine.settings import configure_hf_env, data_home, detect_device_info


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    repo_id: str
    role: str  # "skin" | "expand_lora"
    license: str
    est_gb: float
    recommended: bool = False
    default: bool = False
    parent_key: Optional[str] = None
    filename: Optional[str] = None
    supports_expand: bool = False
    vram_gb_est: float = 9.5
    mac_16gb_fit: str = "Yes"
    description: str = ""
    steps: int = 4
    identity_cos_est: Optional[float] = None
    eta_4090_s: str = "~9s"
    eta_4080_s: str = "~13s"
    eta_m1_pro_s: str = "~45s"
    best_for: str = ""
    capabilities: List[str] = field(default_factory=list)
    pipeline_type: str = "flux2_klein"
    custom: bool = False
    extra_repos: List[str] = field(default_factory=list)


SKIN_PROMPTS = {
    "standard": (
        "Close-up candid raw photograph of the exact same person, natural matte human skin "
        "with subtle authentic pores, fine micro-texture, natural peach fuzz, soft natural lighting, "
        "unchanged eyes eyebrows lips hair and expression, unretouched 35mm camera look"
    ),
    "heavy": (
        "Ultra-detailed unretouched documentary portrait photograph of the exact same person, "
        "pronounced realistic skin pores, natural skin grain, authentic micro-imperfections, "
        "fine facial texture, matte real-camera finish, unchanged facial identity"
    ),
}

EXPAND_PROMPT_DEFAULT = "Fill the green spaces according to the image"

PORTRAIT_ASPECTS: Dict[str, tuple[int, int]] = {
    "3:4": (832, 1104),
    "4:5": (896, 1120),
    "9:16": (720, 1280),
    "1:1": (1024, 1024),
    "4:3": (1104, 832),
    "16:9": (1280, 720),
}


def _snap16(val: int, lo: int = 512, hi: int = 1408) -> int:
    v = max(lo, min(hi, int(round(val / 16.0) * 16)))
    return v


def fit_work_dims(w: int, h: int, max_side: int = 1024) -> tuple[int, int]:
    """Scale (w, h) to fit max_side preserving aspect ratio, snapped to multiples of 16."""
    if w <= 0 or h <= 0:
        return (832, 1104)
    scale = min(1.0, float(max_side) / float(max(w, h)))
    return (_snap16(int(round(w * scale))), _snap16(int(round(h * scale))))


def _repo_cache_dir(repo_id: str) -> Path:
    hf_home = configure_hf_env()
    return hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"


def repo_cached_bytes(repo_id: str) -> int:
    cdir = _repo_cache_dir(repo_id)
    if not cdir.exists():
        return 0
    total = 0
    blobs = cdir / "blobs"
    if blobs.is_dir():
        for f in blobs.iterdir():
            if f.is_file():
                try:
                    total += f.stat().st_size
                except OSError:
                    pass
    return total


def is_repo_installed(repo_id: str, filename: Optional[str] = None, min_bytes: int = 50_000_000) -> bool:
    cdir = _repo_cache_dir(repo_id)
    snaps = cdir / "snapshots"
    if not snaps.is_dir():
        return False
    if filename:
        for snap in snaps.iterdir():
            if (snap / filename).exists():
                return True
        return False
    # Diffusers repo is installed once a snapshot has model_index.json + safetensors blobs.
    has_index = False
    for snap in snaps.iterdir():
        if (snap / "model_index.json").exists():
            has_index = True
            break
    if not has_index:
        return False
    return repo_cached_bytes(repo_id) >= min_bytes


class BaseSkinEngine:
    spec: ModelSpec

    def __init__(self) -> None:
        self.pipe: Any = None
        self.outpaint_lora_loaded: bool = False
        self.outpaint_lora_active: bool = False

    def load(self, progress_cb: Optional[Callable[[str, int, str], None]] = None) -> None:
        raise NotImplementedError

    def diffuse_skin(
        self,
        crop_pil: Image.Image,
        strength: float,
        realism: float,
        mode: str,
        seed: int = 42,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        raise NotImplementedError

    def diffuse_expand(
        self,
        green_canvas_pil: Image.Image,
        prompt: str = EXPAND_PROMPT_DEFAULT,
        seed: int = 42,
        lora_scale: float = 1.1,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        raise NotImplementedError("This engine does not support local generative expand.")

    def diffuse_portrait(
        self,
        ref_pil: Optional[Image.Image],
        prompt: str,
        width: int = 832,
        height: int = 1104,
        steps: int = 4,
        seed: int = 42,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        raise NotImplementedError("This engine does not support local portrait generation.")

    def diffuse_edit(
        self,
        src_pil: Image.Image,
        prompt: str,
        ref2_pil: Optional[Image.Image] = None,
        steps: int = 4,
        seed: int = 42,
        max_side: int = 1024,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        raise NotImplementedError("This engine does not support local AI image editing.")

    def unload(self) -> None:
        self.pipe = None
        self.outpaint_lora_loaded = False
        self.outpaint_lora_active = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass


class Flux2KleinEngine(BaseSkinEngine):
    spec = ModelSpec(
        key="flux2_klein",
        label="FLUX.2 klein 4B",
        repo_id="black-forest-labs/FLUX.2-klein-4B",
        role="skin",
        license="Apache 2.0",
        est_gb=15.3,
        recommended=True,
        default=True,
        supports_expand=True,
        vram_gb_est=9.2,
        mac_16gb_fit="Yes (4-step offload)",
        steps=4,
        identity_cos_est=96.5,
        eta_4090_s="~9s",
        eta_4080_s="~13s",
        eta_m1_pro_s="~38-55s",
        best_for="Portrait Gen, AI Edit, Natural Skin Pores & Expand",
        capabilities=["Portrait Gen", "AI Edit", "Skin Realism", "Generative Expand"],
        pipeline_type="flux2_klein",
        description="4-step editing-native FLUX.2 model (Apache 2.0). Powers Reference-to-Portrait selfies, AI instruction edits, natural skin pores, and 72.5 MB Generative Expand.",
    )

    OUTPAINT_LORA_REPO = "fal/flux-2-klein-4B-outpaint-lora"
    OUTPAINT_LORA_FILE = "flux-outpaint-lora.safetensors"

    def load(self, progress_cb: Optional[Callable[[str, int, str], None]] = None) -> None:
        import torch
        from diffusers import Flux2KleinPipeline

        configure_hf_env()
        dev = detect_device_info()
        if progress_cb:
            progress_cb("loading", 25, f"Loading FLUX.2 klein 4B on {dev['name']}...")

        dtype = torch.bfloat16 if dev["backend"] in ("cuda", "mps") else torch.float32
        self.pipe = Flux2KleinPipeline.from_pretrained(self.spec.repo_id, dtype=dtype)
        if dev["backend"] == "cuda":
            self.pipe.enable_model_cpu_offload()
        elif dev["backend"] == "mps":
            # Keep peak unified RAM comfortably under 16 GB on M1/M2/M3 Pro Macs.
            if dev.get("vram_total_mib", 0) <= 20000:
                self.pipe.enable_sequential_cpu_offload(device="mps")
            else:
                self.pipe.to("mps")
        else:
            self.pipe.to("cpu")

    def _set_outpaint_mode(self, enable: bool, lora_scale: float = 1.1) -> None:
        if self.pipe is None:
            return
        if enable:
            if not self.outpaint_lora_loaded:
                configure_hf_env()
                self.pipe.load_lora_weights(
                    self.OUTPAINT_LORA_REPO,
                    weight_name=self.OUTPAINT_LORA_FILE,
                    adapter_name="outpaint",
                )
                self.outpaint_lora_loaded = True
            self.pipe.set_adapters(["outpaint"], adapter_weights=[float(lora_scale)])
            self.outpaint_lora_active = True
        else:
            if self.outpaint_lora_loaded and self.outpaint_lora_active:
                self.pipe.disable_lora()
                self.outpaint_lora_active = False

    def _make_generator(self, seed: int):
        import torch

        dev = detect_device_info()["backend"]
        gen_dev = "cuda" if dev == "cuda" else "cpu"
        return torch.Generator(device=gen_dev).manual_seed(int(seed))

    def diffuse_skin(
        self,
        crop_pil: Image.Image,
        strength: float,
        realism: float,
        mode: str,
        seed: int = 42,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        assert self.pipe is not None
        self._set_outpaint_mode(False)
        w, h = crop_pil.size
        steps = 4
        intensity_phrase = (
            "subtle, light"
            if realism <= 0.6
            else ("balanced, natural" if realism <= 1.8 else "strong, highly detailed")
        )
        mode_phrase = (
            "pronounced pores and realistic micro-texture"
            if mode == "heavy"
            else "subtle pores keeping identity identical"
        )
        base_prompt = SKIN_PROMPTS.get(mode, SKIN_PROMPTS["standard"])
        prompt = (
            f"Keep the exact same person, pose, lighting, and framing. "
            f"Apply {intensity_phrase} real skin texture with {mode_phrase}: {base_prompt}."
        )

        def _cb(_pipe, step_idx, _t, kwargs):
            if step_cb:
                step_cb(step_idx + 1, steps)
            return kwargs

        out = self.pipe(
            image=[crop_pil],
            prompt=prompt,
            width=w,
            height=h,
            num_inference_steps=steps,
            guidance_scale=1.0,
            generator=self._make_generator(seed),
            callback_on_step_end=_cb if step_cb else None,
        ).images[0]
        return out

    def diffuse_expand(
        self,
        green_canvas_pil: Image.Image,
        prompt: str = EXPAND_PROMPT_DEFAULT,
        seed: int = 42,
        lora_scale: float = 1.1,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        assert self.pipe is not None
        self._set_outpaint_mode(True, lora_scale=lora_scale)
        w, h = green_canvas_pil.size
        steps = 4
        eff_prompt = (prompt or "").strip() or EXPAND_PROMPT_DEFAULT
        if "green" not in eff_prompt.lower():
            eff_prompt = f"{EXPAND_PROMPT_DEFAULT}. {eff_prompt}"

        def _cb(_pipe, step_idx, _t, kwargs):
            if step_cb:
                step_cb(step_idx + 1, steps)
            return kwargs

        out = self.pipe(
            image=green_canvas_pil,
            prompt=eff_prompt,
            width=w,
            height=h,
            num_inference_steps=steps,
            guidance_scale=1.0,
            generator=self._make_generator(seed),
            callback_on_step_end=_cb if step_cb else None,
        ).images[0]
        return out

    def _fit_conditioning_pil(self, pil_img: Image.Image, max_side: int = 1024) -> Image.Image:
        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        if max(w, h) <= max_side:
            return rgb
        nw, nh = fit_work_dims(w, h, max_side=max_side)
        return rgb.resize((nw, nh), Image.LANCZOS)

    def diffuse_portrait(
        self,
        ref_pil: Optional[Image.Image],
        prompt: str,
        width: int = 832,
        height: int = 1104,
        steps: int = 4,
        seed: int = 42,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        assert self.pipe is not None
        self._set_outpaint_mode(False)
        eff_steps = max(2, min(8, int(steps)))
        w = _snap16(width, lo=512, hi=1408)
        h = _snap16(height, lo=512, hi=1408)
        eff_prompt = (prompt or "").strip() or (
            "Candid raw front-facing smartphone selfie of the exact same person, "
            "natural skin texture with visible pores, deep depth of field, no bokeh."
        )

        def _cb(_pipe, step_idx, _t, kwargs):
            if step_cb:
                step_cb(step_idx + 1, eff_steps)
            return kwargs

        call_kwargs: Dict[str, Any] = {
            "prompt": eff_prompt,
            "width": w,
            "height": h,
            "num_inference_steps": eff_steps,
            "guidance_scale": 1.0,
            "generator": self._make_generator(seed),
            "callback_on_step_end": _cb if step_cb else None,
        }
        if ref_pil is not None:
            call_kwargs["image"] = [self._fit_conditioning_pil(ref_pil, max_side=1024)]
        return self.pipe(**call_kwargs).images[0]

    def diffuse_edit(
        self,
        src_pil: Image.Image,
        prompt: str,
        ref2_pil: Optional[Image.Image] = None,
        steps: int = 4,
        seed: int = 42,
        max_side: int = 1024,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        assert self.pipe is not None
        self._set_outpaint_mode(False)
        eff_steps = max(2, min(8, int(steps)))
        cond_src = self._fit_conditioning_pil(src_pil, max_side=max_side)
        w, h = fit_work_dims(cond_src.width, cond_src.height, max_side=max_side)
        images = [cond_src]
        if ref2_pil is not None:
            images.append(self._fit_conditioning_pil(ref2_pil, max_side=max_side))
        eff_prompt = (prompt or "").strip()
        if not eff_prompt:
            raise ValueError("Edit prompt is required.")

        def _cb(_pipe, step_idx, _t, kwargs):
            if step_cb:
                step_cb(step_idx + 1, eff_steps)
            return kwargs

        return self.pipe(
            image=images,
            prompt=eff_prompt,
            width=w,
            height=h,
            num_inference_steps=eff_steps,
            guidance_scale=1.0,
            generator=self._make_generator(seed),
            callback_on_step_end=_cb if step_cb else None,
        ).images[0]


class RealVisXLEngine(BaseSkinEngine):
    spec = ModelSpec(
        key="realvisxl",
        label="RealVisXL V5.0 (Optional SDXL)",
        repo_id="SG161222/RealVisXL_V5.0",
        role="skin",
        license="OpenRAIL++-M",
        est_gb=6.5,
        recommended=False,
        default=False,
        supports_expand=False,
        vram_gb_est=10.5,
        mac_16gb_fit="Yes (native MPS)",
        steps=20,
        identity_cos_est=96.1,
        eta_4090_s="~12s",
        eta_4080_s="~17s",
        eta_m1_pro_s="~45-60s",
        best_for="Smaller 6.5 GB disk footprint",
        capabilities=["Skin Realism", "Live Texture"],
        pipeline_type="sdxl_img2img",
        description="Optional lightweight SDXL fallback (~6.5 GB). Softer cheek pores than FLUX.2 klein 4B.",
    )

    def load(self, progress_cb: Optional[Callable[[str, int, str], None]] = None) -> None:
        import torch
        from diffusers import AutoPipelineForImage2Image

        configure_hf_env()
        dev = detect_device_info()
        dtype = torch.float16 if dev["backend"] in ("cuda", "mps") else torch.float32
        self.pipe = AutoPipelineForImage2Image.from_pretrained(
            self.spec.repo_id, dtype=dtype, variant="fp16" if dtype == torch.float16 else None
        )
        if dev["backend"] == "cuda":
            self.pipe.to("cuda")
        elif dev["backend"] == "mps":
            self.pipe.to("mps")

    def diffuse_skin(
        self,
        crop_pil: Image.Image,
        strength: float,
        realism: float,
        mode: str,
        seed: int = 42,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        import torch

        assert self.pipe is not None
        steps = 20
        prompt = SKIN_PROMPTS.get(mode, SKIN_PROMPTS["standard"])
        dev = detect_device_info()["backend"]
        gen = torch.Generator(device="cuda" if dev == "cuda" else "cpu").manual_seed(int(seed))

        def _cb(_pipe, step_idx, _t, kwargs):
            if step_cb:
                step_cb(step_idx + 1, steps)
            return kwargs

        return self.pipe(
            prompt=prompt,
            negative_prompt="plastic skin, airbrushed, smooth cgi, deformed eyes, altered face",
            image=crop_pil,
            strength=float(strength),
            num_inference_steps=steps,
            guidance_scale=4.5,
            generator=gen,
            callback_on_step_end=_cb if step_cb else None,
        ).images[0]


OUTPAINT_LORA_SPEC = ModelSpec(
    key="flux2_klein_outpaint",
    label="FLUX.2 Klein Generative Expand LoRA",
    repo_id="fal/flux-2-klein-4B-outpaint-lora",
    filename="flux-outpaint-lora.safetensors",
    role="expand_lora",
    license="Apache 2.0",
    est_gb=0.07,
    recommended=True,
    default=True,
    parent_key="flux2_klein",
    supports_expand=True,
    vram_gb_est=0.1,
    mac_16gb_fit="Yes (72.5 MB LoRA)",
    steps=4,
    identity_cos_est=None,
    eta_4090_s="~7s",
    eta_4080_s="~10s",
    eta_m1_pro_s="~35-50s",
    best_for="Seamless 3:4 / 9:16 / 16:9 local border generation",
    capabilities=["Generative Expand", "Native Pixel Lock"],
    pipeline_type="flux2_klein_lora",
    description="72.5 MB Apache 2.0 outpainting LoRA by fal.ai. Reuses FLUX.2 klein 4B for seamless 3:4 / 9:16 generative expand.",
)


ENGINE_CLASSES: Dict[str, type[BaseSkinEngine]] = {
    Flux2KleinEngine.spec.key: Flux2KleinEngine,
    RealVisXLEngine.spec.key: RealVisXLEngine,
}

AUX_MODELS: Dict[str, ModelSpec] = {
    OUTPAINT_LORA_SPEC.key: OUTPAINT_LORA_SPEC,
}

_CUSTOM_MODELS_FILE = "custom_models.json"
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}/[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
_KEY_CLEAN_RE = re.compile(r"[^a-z0-9_]+")


def register_engine(cls: type[BaseSkinEngine]) -> None:
    """Register an additional skin engine dynamically for future extensibility."""
    ENGINE_CLASSES[cls.spec.key] = cls


def _custom_models_path() -> Path:
    return data_home() / _CUSTOM_MODELS_FILE


def _make_custom_engine_class(spec: ModelSpec) -> type[BaseSkinEngine]:
    base_cls = Flux2KleinEngine if spec.pipeline_type == "flux2_klein" else RealVisXLEngine
    return type(f"Custom_{spec.key}_Engine", (base_cls,), {"spec": spec})


def _load_custom_entries() -> List[Dict[str, Any]]:
    p = _custom_models_path()
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_custom_entries(entries: List[Dict[str, Any]]) -> None:
    p = _custom_models_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def load_custom_models() -> None:
    """Load persisted user-added Hugging Face models into ENGINE_CLASSES."""
    for item in _load_custom_entries():
        try:
            key = str(item["key"])
            if key in ("flux2_klein", "realvisxl", "flux2_klein_outpaint"):
                continue
            ptype = str(item.get("pipeline_type") or "sdxl_img2img")
            if ptype not in ("flux2_klein", "sdxl_img2img"):
                ptype = "sdxl_img2img"
            sp = ModelSpec(
                key=key,
                label=str(item.get("label") or key),
                repo_id=str(item["repo_id"]),
                role="skin",
                license=str(item.get("license") or "Custom"),
                est_gb=float(item.get("est_gb") or 8.0),
                recommended=False,
                default=False,
                supports_expand=(ptype == "flux2_klein"),
                vram_gb_est=9.5 if ptype == "flux2_klein" else 10.5,
                mac_16gb_fit="Yes (offload)" if ptype == "flux2_klein" else "Yes (native MPS)",
                steps=4 if ptype == "flux2_klein" else 20,
                eta_4090_s="~9-12s",
                eta_4080_s="~14-18s",
                eta_m1_pro_s="~45-65s",
                best_for="User-added Hugging Face model",
                capabilities=["Skin Realism", "Live Texture"] + (["Generative Expand"] if ptype == "flux2_klein" else []),
                pipeline_type=ptype,
                custom=True,
                description=str(item.get("description") or f"Custom {ptype} model from {item['repo_id']}."),
            )
            ENGINE_CLASSES[key] = _make_custom_engine_class(sp)
        except Exception:
            continue


def register_custom_model(
    *,
    repo_id: str,
    label: str = "",
    pipeline_type: str = "flux2_klein",
    est_gb: float = 8.0,
    license_name: str = "Open Weights",
    description: str = "",
) -> Dict[str, Any]:
    """Validate, register, and persist a custom Hugging Face Diffusers model."""
    repo_clean = repo_id.strip()
    if not _REPO_ID_RE.match(repo_clean):
        raise ValueError("Invalid Hugging Face repo_id. Expected format: owner/model-name")
    ptype = pipeline_type.strip().lower()
    if ptype not in ("flux2_klein", "sdxl_img2img"):
        raise ValueError("pipeline_type must be 'flux2_klein' or 'sdxl_img2img'")
    base_key = _KEY_CLEAN_RE.sub("_", repo_clean.split("/")[-1].lower()).strip("_")[:32] or "custom_model"
    key = f"custom_{base_key}"
    lbl = label.strip() or repo_clean.split("/")[-1]
    entry = {
        "key": key,
        "label": lbl,
        "repo_id": repo_clean,
        "pipeline_type": ptype,
        "est_gb": max(0.2, min(100.0, round(float(est_gb), 1))),
        "license": license_name.strip() or "Open Weights",
        "description": description.strip() or f"Custom {ptype} model ({repo_clean}).",
    }
    entries = [e for e in _load_custom_entries() if e.get("key") != key]
    entries.append(entry)
    _save_custom_entries(entries)
    load_custom_models()
    return entry


def delete_model_cache(key: str) -> Dict[str, Any]:
    """Delete cached HF weights for key (strictly inside hf_cache/hub) and unregister if custom."""
    spec = get_model_spec(key)
    if spec is None:
        raise ValueError(f"Unknown model key: {key}")
    cdir = _repo_cache_dir(spec.repo_id).resolve()
    hub_root = (configure_hf_env() / "hub").resolve()
    freed_b = 0
    if cdir.parent == hub_root and cdir.exists():
        freed_b = repo_cached_bytes(spec.repo_id)
        shutil.rmtree(cdir, ignore_errors=True)
    if spec.custom:
        ENGINE_CLASSES.pop(key, None)
        entries = [e for e in _load_custom_entries() if e.get("key") != key]
        _save_custom_entries(entries)
    return {"key": key, "freed_gb": round(freed_b / (1024**3), 2), "removed_entry": spec.custom}


def get_model_spec(key: str) -> Optional[ModelSpec]:
    if key in ENGINE_CLASSES:
        return ENGINE_CLASSES[key].spec
    return AUX_MODELS.get(key)


def list_models_status() -> List[Dict[str, Any]]:
    """Return all registered models with live installed/cached size status and specs."""
    specs: List[ModelSpec] = [cls.spec for cls in ENGINE_CLASSES.values()] + list(AUX_MODELS.values())
    rows: List[Dict[str, Any]] = []
    for sp in specs:
        min_b = 10_000_000 if sp.filename else 500_000_000
        cached_b = repo_cached_bytes(sp.repo_id)
        installed = is_repo_installed(sp.repo_id, filename=sp.filename, min_bytes=min_b)
        rows.append(
            {
                "key": sp.key,
                "label": sp.label,
                "repo_id": sp.repo_id,
                "role": sp.role,
                "license": sp.license,
                "est_gb": sp.est_gb,
                "cached_gb": round(cached_b / (1024**3), 2),
                "installed": installed,
                "recommended": sp.recommended,
                "default": sp.default,
                "parent_key": sp.parent_key,
                "supports_expand": sp.supports_expand,
                "vram_gb_est": sp.vram_gb_est,
                "mac_16gb_fit": sp.mac_16gb_fit,
                "steps": sp.steps,
                "identity_cos_est": sp.identity_cos_est,
                "eta_4090_s": sp.eta_4090_s,
                "eta_4080_s": sp.eta_4080_s,
                "eta_m1_pro_s": sp.eta_m1_pro_s,
                "best_for": sp.best_for,
                "capabilities": list(sp.capabilities),
                "pipeline_type": sp.pipeline_type,
                "custom": sp.custom,
                "description": sp.description,
            }
        )
    return rows


load_custom_models()
