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

from engine.guidance import prepare_flux2_id_guidance, sigma_lie_context
from engine.loras import resolve_lora_spec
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
    supports_portrait: bool = False
    supports_edit: bool = False
    supports_sigma_lie: bool = False
    supports_id_guidance: bool = False
    vram_gb_est: float = 9.5
    mac_16gb_fit: str = "Yes"
    description: str = ""
    steps: int = 4
    default_guidance_scale: float = 1.0
    identity_cos_est: Optional[float] = None
    eta_4090_s: str = "~9s"
    eta_4080_s: str = "~13s"
    eta_m1_pro_s: str = "~45s"
    best_for: str = ""
    capabilities: List[str] = field(default_factory=list)
    pipeline_type: str = "flux2_klein"
    custom: bool = False
    extra_repos: List[str] = field(default_factory=list)
    ignore_patterns: List[str] = field(default_factory=list)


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
    # Diffusers repo is installed once a snapshot has model_index.json or transformer/config.json + safetensors blobs.
    has_index = False
    for snap in snaps.iterdir():
        if (snap / "model_index.json").exists() or (snap / "transformer" / "config.json").exists():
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
        self._loaded_loras: Dict[str, str] = {}
        self._active_lora_adapter: Optional[str] = None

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
        sigma_lie_enabled: bool = True,
        sigma_lie_factor: float = -0.05,
        id_guidance_enabled: bool = True,
        id_guidance_strength: float = 0.25,
        id_guidance_end: float = 0.75,
        lora_id: Optional[str] = None,
        lora_scale: float = 0.75,
        steps: Optional[int] = None,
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
        sigma_lie_enabled: bool = False,
        sigma_lie_factor: float = -0.04,
        lora_id: Optional[str] = None,
        lora_scale: float = 0.75,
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
        sigma_lie_enabled: bool = True,
        sigma_lie_factor: float = -0.04,
        id_guidance_enabled: bool = False,
        id_guidance_strength: float = 0.20,
        id_guidance_end: float = 0.75,
        lora_id: Optional[str] = None,
        lora_scale: float = 0.75,
    ) -> Image.Image:
        raise NotImplementedError("This engine does not support local AI image editing.")

    def unload(self) -> None:
        self.pipe = None
        self.outpaint_lora_loaded = False
        self.outpaint_lora_active = False
        self._loaded_loras = {}
        self._active_lora_adapter = None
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


def _configure_mps_safe_pipeline(pipe: Any, dev: Dict[str, Any]) -> None:
    """Configure diffusers pipeline safely on Apple Silicon MPS without exceeding unified memory.

    Avoids enable_sequential_cpu_offload (which causes MPSGraph thrash/Watchdog crashes on macOS)
    and avoids .to('mps') on <=36 GB Macs (which pins all 15+ GB weights + activations at once).
    """
    import torch

    try:
        if hasattr(pipe, "vae") and pipe.vae is not None:
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
    except Exception:
        pass
    try:
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("auto")
    except Exception:
        pass

    total_mib = int(dev.get("vram_total_mib", 0) or 0)
    if total_mib <= 36000:
        try:
            pipe.enable_model_cpu_offload(device="mps")
        except Exception:
            pipe.to("cpu")
    else:
        pipe.to("mps")
    try:
        gc.collect()
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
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
        supports_portrait=True,
        supports_edit=True,
        supports_sigma_lie=True,
        supports_id_guidance=True,
        vram_gb_est=9.2,
        mac_16gb_fit="Yes (4-step offload)",
        steps=4,
        default_guidance_scale=1.0,
        identity_cos_est=96.5,
        eta_4090_s="~9s",
        eta_4080_s="~13s",
        eta_m1_pro_s="~38-55s",
        best_for="Fast Portrait Gen, AI Edit, Natural Skin Pores & Expand",
        capabilities=["Portrait Gen", "AI Edit", "Skin Realism", "Generative Expand", "Sigma-Lie", "ID Lock"],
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
            progress_cb("loading", 25, f"Loading {self.spec.label} on {dev['name']}...")

        dtype = torch.bfloat16 if dev["backend"] in ("cuda", "mps") else torch.float32
        self.pipe = Flux2KleinPipeline.from_pretrained(
            self.spec.repo_id, dtype=dtype, low_cpu_mem_usage=True
        )
        if dev["backend"] == "cuda":
            self.pipe.enable_model_cpu_offload()
        elif dev["backend"] == "mps":
            _configure_mps_safe_pipeline(self.pipe, dev)
        else:
            self.pipe.to("cpu")

    def _apply_lora(self, lora_id: Optional[str], lora_scale: float = 0.75) -> None:
        if self.pipe is None:
            return
        if not lora_id or lora_id in ("none", "off"):
            if self._active_lora_adapter is not None or self.outpaint_lora_active:
                try:
                    self.pipe.disable_lora()
                except Exception:
                    pass
                self._active_lora_adapter = None
                self.outpaint_lora_active = False
            return

        info = resolve_lora_spec(lora_id)
        if info is None:
            return
        adapter_name = _KEY_CLEAN_RE.sub("_", info["id"])[:40] or "custom_lora"
        if adapter_name not in self._loaded_loras:
            configure_hf_env()
            if info["source"] == "local":
                p = Path(info["path"])
                self.pipe.load_lora_weights(
                    str(p.parent),
                    weight_name=p.name,
                    adapter_name=adapter_name,
                )
            else:
                self.pipe.load_lora_weights(
                    info["repo_id"],
                    weight_name=info["filename"],
                    adapter_name=adapter_name,
                )
            self._loaded_loras[adapter_name] = info["id"]
        try:
            self.pipe.enable_lora()
        except Exception:
            pass
        self.pipe.set_adapters([adapter_name], adapter_weights=[float(lora_scale)])
        self._active_lora_adapter = adapter_name
        self.outpaint_lora_active = False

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
            try:
                self.pipe.enable_lora()
            except Exception:
                pass
            self.pipe.set_adapters(["outpaint"], adapter_weights=[float(lora_scale)])
            self.outpaint_lora_active = True
            self._active_lora_adapter = "outpaint"
        else:
            if self.outpaint_lora_active or self._active_lora_adapter == "outpaint":
                try:
                    self.pipe.disable_lora()
                except Exception:
                    pass
                self.outpaint_lora_active = False
                if self._active_lora_adapter == "outpaint":
                    self._active_lora_adapter = None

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
        sigma_lie_enabled: bool = True,
        sigma_lie_factor: float = -0.05,
        id_guidance_enabled: bool = True,
        id_guidance_strength: float = 0.25,
        id_guidance_end: float = 0.75,
        lora_id: Optional[str] = None,
        lora_scale: float = 0.75,
        steps: Optional[int] = None,
    ) -> Image.Image:
        assert self.pipe is not None
        self._set_outpaint_mode(False)
        self._apply_lora(lora_id, lora_scale=lora_scale)
        w, h = crop_pil.size
        eff_steps = int(steps) if steps is not None else int(self.spec.steps)
        eff_steps = max(2, min(40, eff_steps))
        guidance_scale = float(self.spec.default_guidance_scale)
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

        gen = self._make_generator(seed)
        init_latents = None
        cb = None
        if id_guidance_enabled and float(id_guidance_strength) > 1e-6:
            init_latents, cb = prepare_flux2_id_guidance(
                self.pipe,
                ref_pil=crop_pil,
                width=w,
                height=h,
                generator=gen,
                strength=id_guidance_strength,
                end_pct=id_guidance_end,
                step_cb=step_cb,
            )
        elif step_cb is not None:
            def _cb(_pipe, step_idx, _t, kwargs):
                step_cb(step_idx + 1, eff_steps)
                return kwargs
            cb = _cb

        call_kwargs: Dict[str, Any] = {
            "image": [crop_pil],
            "prompt": prompt,
            "width": w,
            "height": h,
            "num_inference_steps": eff_steps,
            "guidance_scale": guidance_scale,
            "generator": gen,
        }
        if init_latents is not None:
            call_kwargs["latents"] = init_latents
        if cb is not None:
            call_kwargs["callback_on_step_end"] = cb
            call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

        with sigma_lie_context(
            self.pipe.transformer,
            enabled=sigma_lie_enabled,
            factor=sigma_lie_factor,
            start_pct=0.20,
            end_pct=0.80,
        ):
            out = self.pipe(**call_kwargs).images[0]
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
        sigma_lie_enabled: bool = False,
        sigma_lie_factor: float = -0.04,
        lora_id: Optional[str] = None,
        lora_scale: float = 0.75,
    ) -> Image.Image:
        assert self.pipe is not None
        self._set_outpaint_mode(False)
        self._apply_lora(lora_id, lora_scale=lora_scale)
        max_steps = 40 if self.spec.steps > 8 else 12
        eff_steps = max(2, min(max_steps, int(steps)))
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
            "guidance_scale": float(self.spec.default_guidance_scale),
            "generator": self._make_generator(seed),
            "callback_on_step_end": _cb if step_cb else None,
        }
        if ref_pil is not None:
            call_kwargs["image"] = [self._fit_conditioning_pil(ref_pil, max_side=1024)]
        with sigma_lie_context(
            self.pipe.transformer,
            enabled=sigma_lie_enabled,
            factor=sigma_lie_factor,
            start_pct=0.20,
            end_pct=0.80,
        ):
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
        sigma_lie_enabled: bool = True,
        sigma_lie_factor: float = -0.04,
        id_guidance_enabled: bool = False,
        id_guidance_strength: float = 0.20,
        id_guidance_end: float = 0.75,
        lora_id: Optional[str] = None,
        lora_scale: float = 0.75,
    ) -> Image.Image:
        assert self.pipe is not None
        self._set_outpaint_mode(False)
        self._apply_lora(lora_id, lora_scale=lora_scale)
        max_steps = 40 if self.spec.steps > 8 else 12
        eff_steps = max(2, min(max_steps, int(steps)))
        cond_src = self._fit_conditioning_pil(src_pil, max_side=max_side)
        w, h = fit_work_dims(cond_src.width, cond_src.height, max_side=max_side)
        images = [cond_src]
        if ref2_pil is not None:
            images.append(self._fit_conditioning_pil(ref2_pil, max_side=max_side))
        eff_prompt = (prompt or "").strip()
        if not eff_prompt:
            raise ValueError("Edit prompt is required.")

        gen = self._make_generator(seed)
        init_latents = None
        cb = None
        if id_guidance_enabled and float(id_guidance_strength) > 1e-6:
            init_latents, cb = prepare_flux2_id_guidance(
                self.pipe,
                ref_pil=cond_src,
                width=w,
                height=h,
                generator=gen,
                strength=id_guidance_strength,
                end_pct=id_guidance_end,
                step_cb=step_cb,
            )
        elif step_cb is not None:
            def _cb(_pipe, step_idx, _t, kwargs):
                step_cb(step_idx + 1, eff_steps)
                return kwargs
            cb = _cb

        call_kwargs: Dict[str, Any] = {
            "image": images,
            "prompt": eff_prompt,
            "width": w,
            "height": h,
            "num_inference_steps": eff_steps,
            "guidance_scale": float(self.spec.default_guidance_scale),
            "generator": gen,
        }
        if init_latents is not None:
            call_kwargs["latents"] = init_latents
        if cb is not None:
            call_kwargs["callback_on_step_end"] = cb
            call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

        with sigma_lie_context(
            self.pipe.transformer,
            enabled=sigma_lie_enabled,
            factor=sigma_lie_factor,
            start_pct=0.20,
            end_pct=0.80,
        ):
            return self.pipe(**call_kwargs).images[0]


class Flux2KleinBaseEngine(Flux2KleinEngine):
    spec = ModelSpec(
        key="flux2_klein_base",
        label="FLUX.2 klein Base 4B (Undistilled Skin v2)",
        repo_id="black-forest-labs/FLUX.2-klein-base-4B",
        role="skin",
        license="Apache 2.0",
        est_gb=7.2,
        recommended=True,
        default=False,
        parent_key="flux2_klein",
        supports_expand=False,
        supports_portrait=True,
        supports_edit=True,
        supports_sigma_lie=True,
        supports_id_guidance=True,
        vram_gb_est=9.4,
        mac_16gb_fit="Yes (24-step offload)",
        steps=24,
        default_guidance_scale=4.0,
        identity_cos_est=97.0,
        eta_4090_s="~26s",
        eta_4080_s="~38s",
        eta_m1_pro_s="~110s",
        best_for="Enhancor-grade Skin Realism with Sigma-Lie + Late-Release ID Lock",
        capabilities=["Skin Realism v2", "Sigma-Lie", "ID Lock", "Portrait Gen", "AI Edit"],
        pipeline_type="flux2_klein",
        ignore_patterns=["flux-2-klein-*.safetensors", "text_encoder/*", "vae/*", "tokenizer/*"],
        description="Undistilled 24-step FLUX.2 klein 4B (Apache 2.0). Reuses FLUX.2 klein 4B text encoder + VAE (only 7.2 GB transformer download!) for full Sigma-Lie + ID Lock headroom.",
    )

    def load(self, progress_cb: Optional[Callable[[str, int, str], None]] = None) -> None:
        import torch
        from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel

        configure_hf_env()
        dev = detect_device_info()
        if progress_cb:
            progress_cb("loading", 25, f"Loading {self.spec.label} on {dev['name']}...")
        dtype = torch.bfloat16 if dev["backend"] in ("cuda", "mps") else torch.float32
        if is_repo_installed("black-forest-labs/FLUX.2-klein-4B"):
            tf = Flux2Transformer2DModel.from_pretrained(
                self.spec.repo_id, subfolder="transformer", dtype=dtype, low_cpu_mem_usage=True
            )
            self.pipe = Flux2KleinPipeline.from_pretrained(
                "black-forest-labs/FLUX.2-klein-4B",
                transformer=tf,
                dtype=dtype,
                low_cpu_mem_usage=True,
                is_distilled=False,
            )
        else:
            self.pipe = Flux2KleinPipeline.from_pretrained(
                self.spec.repo_id, dtype=dtype, low_cpu_mem_usage=True
            )
        if dev["backend"] == "cuda":
            self.pipe.enable_model_cpu_offload()
        elif dev["backend"] == "mps":
            _configure_mps_safe_pipeline(self.pipe, dev)
        else:
            self.pipe.to("cpu")


class Flux2Klein9BEngine(Flux2KleinEngine):
    spec = ModelSpec(
        key="flux2_klein_9b",
        label="FLUX.2 klein 9B (8-bit High-Detail)",
        repo_id="unsloth/FLUX.2-klein-9B",
        role="skin",
        license="FLUX Non-Commercial",
        est_gb=32.3,
        recommended=False,
        default=False,
        supports_expand=False,
        supports_portrait=True,
        supports_edit=True,
        supports_sigma_lie=True,
        supports_id_guidance=True,
        vram_gb_est=10.5,
        mac_16gb_fit="No (32 GB+ Mac)",
        steps=4,
        default_guidance_scale=1.0,
        identity_cos_est=96.8,
        eta_4090_s="~18s",
        eta_4080_s="~24s",
        eta_m1_pro_s="N/A (Needs 32 GB)",
        best_for="Higher-capacity 9B Portrait Gen & Realism_Engine_V2 LoRA",
        capabilities=["Portrait Gen", "AI Edit", "Skin Realism", "Sigma-Lie", "ID Lock"],
        pipeline_type="flux2_klein",
        ignore_patterns=["flux-2-klein-*.safetensors"],
        description="9B FLUX.2 klein (non-commercial) with automatic 8-bit transformer + 4-bit text encoder so it runs cleanly inside 16 GB RTX 4080/4090 VRAM.",
    )

    def load(self, progress_cb: Optional[Callable[[str, int, str], None]] = None) -> None:
        import torch
        from diffusers import BitsAndBytesConfig as DiffBnB
        from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
        from transformers import AutoModelForCausalLM
        from transformers import BitsAndBytesConfig as TfBnB

        configure_hf_env()
        dev = detect_device_info()
        if progress_cb:
            progress_cb("loading", 25, f"Loading FLUX.2 klein 9B (8-bit/4-bit) on {dev['name']}...")

        if dev["backend"] == "cuda" and dev.get("vram_total_mib", 0) <= 26000:
            tf = Flux2Transformer2DModel.from_pretrained(
                self.spec.repo_id,
                subfolder="transformer",
                quantization_config=DiffBnB(load_in_8bit=True),
                dtype=torch.bfloat16,
            )
            te = AutoModelForCausalLM.from_pretrained(
                self.spec.repo_id,
                subfolder="text_encoder",
                quantization_config=TfBnB(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                ),
                dtype=torch.bfloat16,
            )
            self.pipe = Flux2KleinPipeline.from_pretrained(
                self.spec.repo_id,
                transformer=tf,
                text_encoder=te,
                dtype=torch.bfloat16,
            )
            self.pipe.enable_model_cpu_offload()
        else:
            super().load(progress_cb=progress_cb)


class QwenImage21TurboEngine(BaseSkinEngine):
    spec = ModelSpec(
        key="qwen_image_21_turbo",
        label="Qwen-Image-2.1-Turbo (8-step Ref Selfie)",
        repo_id="Qwen/Qwen-Image-2.1-Turbo",
        role="skin",
        license="Qwen Research",
        est_gb=30.3,
        recommended=False,
        default=False,
        supports_expand=False,
        supports_portrait=True,
        supports_edit=True,
        supports_sigma_lie=False,
        supports_id_guidance=False,
        vram_gb_est=13.5,
        mac_16gb_fit="No (32 GB+ Mac)",
        steps=8,
        default_guidance_scale=1.0,
        identity_cos_est=95.0,
        eta_4090_s="~16s",
        eta_4080_s="~24s",
        eta_m1_pro_s="N/A (Needs 32 GB)",
        best_for="Vision-LLM conditioned Portrait Gen & Multi-Ref AI Edit",
        capabilities=["Portrait Gen", "AI Edit", "Skin Realism"],
        pipeline_type="qwen_image_21",
        description="Qwen-Image-2.1-Turbo (8 steps, Qwen3-VL vision encoder, Research license). Loads 4-bit text encoder + BF16 transformer for 16 GB RTX GPUs.",
    )

    def load(self, progress_cb: Optional[Callable[[str, int, str], None]] = None) -> None:
        import torch
        from diffusers import QwenImage21Pipeline
        from transformers import AutoModelForImageTextToText
        from transformers import BitsAndBytesConfig as TfBnB

        configure_hf_env()
        dev = detect_device_info()
        if progress_cb:
            progress_cb("loading", 25, f"Loading Qwen-Image-2.1-Turbo on {dev['name']}...")

        if dev["backend"] == "cuda":
            te = AutoModelForImageTextToText.from_pretrained(
                self.spec.repo_id,
                subfolder="text_encoder",
                quantization_config=TfBnB(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                ),
                dtype=torch.bfloat16,
            )
            self.pipe = QwenImage21Pipeline.from_pretrained(
                self.spec.repo_id,
                text_encoder=te,
                dtype=torch.bfloat16,
            )
            self.pipe.enable_model_cpu_offload()
        else:
            dtype = torch.bfloat16 if dev["backend"] == "mps" else torch.float32
            self.pipe = QwenImage21Pipeline.from_pretrained(
                self.spec.repo_id, dtype=dtype, low_cpu_mem_usage=True
            )
            if dev["backend"] == "mps":
                _configure_mps_safe_pipeline(self.pipe, dev)
            else:
                self.pipe.to("cpu")

    def _make_generator(self, seed: int):
        import torch

        dev = detect_device_info()["backend"]
        return torch.Generator(device="cuda" if dev == "cuda" else "cpu").manual_seed(int(seed))

    def diffuse_portrait(
        self,
        ref_pil: Optional[Image.Image],
        prompt: str,
        width: int = 832,
        height: int = 1104,
        steps: int = 8,
        seed: int = 42,
        step_cb: Optional[Callable[[int, int], None]] = None,
        **_extra: Any,
    ) -> Image.Image:
        assert self.pipe is not None
        w = _snap16(width, lo=512, hi=1408)
        h = _snap16(height, lo=512, hi=1408)

        def _cb(_pipe, step_idx, _t, kwargs):
            if step_cb:
                step_cb(step_idx + 1, 8)
            return kwargs

        call_kwargs: Dict[str, Any] = {
            "prompt": (prompt or "").strip(),
            "width": w,
            "height": h,
            "true_cfg_scale": 1.0,
            "use_kv_cache": True,
            "generator": self._make_generator(seed),
            "callback_on_step_end": _cb if step_cb else None,
        }
        if ref_pil is not None:
            rgb = ref_pil.convert("RGB")
            rgb.thumbnail((1024, 1024), Image.LANCZOS)
            call_kwargs["image"] = [rgb]
        return self.pipe(**call_kwargs).images[0]

    def diffuse_edit(
        self,
        src_pil: Image.Image,
        prompt: str,
        ref2_pil: Optional[Image.Image] = None,
        steps: int = 8,
        seed: int = 42,
        max_side: int = 1024,
        step_cb: Optional[Callable[[int, int], None]] = None,
        **_extra: Any,
    ) -> Image.Image:
        assert self.pipe is not None
        rgb = src_pil.convert("RGB")
        w, h = fit_work_dims(rgb.width, rgb.height, max_side=max_side)
        imgs = [rgb.resize((w, h), Image.LANCZOS)]
        if ref2_pil is not None:
            r2 = ref2_pil.convert("RGB")
            r2.thumbnail((max_side, max_side), Image.LANCZOS)
            imgs.append(r2)

        def _cb(_pipe, step_idx, _t, kwargs):
            if step_cb:
                step_cb(step_idx + 1, 8)
            return kwargs

        return self.pipe(
            image=imgs,
            prompt=(prompt or "").strip(),
            width=w,
            height=h,
            true_cfg_scale=1.0,
            use_kv_cache=True,
            generator=self._make_generator(seed),
            callback_on_step_end=_cb if step_cb else None,
        ).images[0]

    def diffuse_skin(
        self,
        crop_pil: Image.Image,
        strength: float,
        realism: float,
        mode: str,
        seed: int = 42,
        step_cb: Optional[Callable[[int, int], None]] = None,
        **_extra: Any,
    ) -> Image.Image:
        base_prompt = SKIN_PROMPTS.get(mode, SKIN_PROMPTS["standard"])
        prompt = f"Keep the exact same person, pose, lighting, and framing. Apply authentic natural skin pores: {base_prompt}."
        return self.diffuse_edit(crop_pil, prompt=prompt, seed=seed, max_side=max(crop_pil.size), step_cb=step_cb)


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
    Flux2KleinBaseEngine.spec.key: Flux2KleinBaseEngine,
    Flux2Klein9BEngine.spec.key: Flux2Klein9BEngine,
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
            if key in (
                "flux2_klein",
                "flux2_klein_base",
                "flux2_klein_9b",
                "qwen_image_21_turbo",
                "realvisxl",
                "flux2_klein_outpaint",
            ):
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
                "supports_portrait": sp.supports_portrait,
                "supports_edit": sp.supports_edit,
                "supports_sigma_lie": sp.supports_sigma_lie,
                "supports_id_guidance": sp.supports_id_guidance,
                "vram_gb_est": sp.vram_gb_est,
                "mac_16gb_fit": sp.mac_16gb_fit,
                "steps": sp.steps,
                "default_guidance_scale": sp.default_guidance_scale,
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
