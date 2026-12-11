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


def skin_prompt(realism: float, mode: str) -> str:
    """Skin-texture edit prompt shared by the CUDA/MPS and MLX klein engines."""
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
    return (
        f"Keep the exact same person, pose, lighting, and framing. "
        f"Apply {intensity_phrase} real skin texture with {mode_phrase}: {base_prompt}."
    )


def expand_prompt(prompt: Optional[str]) -> str:
    """Outpaint prompt: the fal LoRA is trained on 'fill the green spaces', so always keep that cue."""
    eff = (prompt or "").strip() or EXPAND_PROMPT_DEFAULT
    return eff if "green" in eff.lower() else f"{EXPAND_PROMPT_DEFAULT}. {eff}"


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


def repo_cached_bytes(repo_id: str, *, include_incomplete: bool = True) -> int:
    cdir = _repo_cache_dir(repo_id)
    if not cdir.exists():
        return 0
    total = 0
    blobs = cdir / "blobs"
    if blobs.is_dir():
        for f in blobs.iterdir():
            if not f.is_file():
                continue
            if not include_incomplete and f.name.endswith(".incomplete"):
                continue
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


_SHARDED_WEIGHT_RE = re.compile(r"-\d+-of-\d+\.(?:safetensors|bin)$", re.IGNORECASE)


def _is_safe_nonempty_shard(comp_dir: Path, shard: str) -> bool:
    if not isinstance(shard, str) or not shard.strip():
        return False
    rel = Path(shard)
    if rel.is_absolute() or ".." in rel.parts:
        return False
    target = comp_dir / rel
    try:
        return target.is_file() and target.stat().st_size > 0
    except OSError:
        return False


def _component_weights_complete(comp_dir: Path) -> bool:
    if not comp_dir.is_dir() or not (comp_dir / "config.json").is_file():
        return False
    index_files = list(comp_dir.glob("*.safetensors.index.json")) + list(comp_dir.glob("*.bin.index.json"))
    if index_files:
        # A repo may include multiple variant indexes (e.g. fp16 + fp32); pass if any valid index is complete.
        for idx_path in index_files:
            try:
                data = json.loads(idx_path.read_text(encoding="utf-8"))
                wmap = data.get("weight_map") if isinstance(data, dict) else None
            except Exception:
                continue
            if not isinstance(wmap, dict) or not wmap:
                continue
            if all(_is_safe_nonempty_shard(comp_dir, shard) for shard in set(wmap.values())):
                return True
        return False
    # Exclude partial sharded files when no index file is present yet (shard 1 sorts before *.index.json).
    for p in comp_dir.iterdir():
        if p.suffix not in (".safetensors", ".bin") or _SHARDED_WEIGHT_RE.search(p.name):
            continue
        try:
            if p.is_file() and p.stat().st_size > 0:
                return True
        except OSError:
            continue
    return False


def _component_declared(val: Any) -> bool:
    if isinstance(val, list):
        return any(item is not None for item in val)
    return val is not None


def snapshot_is_complete(snap: Path) -> bool:
    """True only when a diffusers snapshot has all required model weight shards on disk."""
    if not snap.is_dir():
        return False
    idx_file = snap / "model_index.json"
    if not idx_file.is_file():
        return False
    try:
        idx = json.loads(idx_file.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(idx, dict):
        return False
    checked = 0
    for comp in ("transformer", "unet", "vae", "text_encoder", "text_encoder_2"):
        if not _component_declared(idx.get(comp)):
            continue
        checked += 1
        if not _component_weights_complete(snap / comp):
            return False
    return checked > 0


def is_repo_installed(repo_id: str, filename: Optional[str] = None, min_bytes: int = 50_000_000) -> bool:
    cdir = _repo_cache_dir(repo_id)
    snaps = cdir / "snapshots"
    if not snaps.is_dir():
        return False
    if filename:
        for snap in snaps.iterdir():
            target = snap / filename
            try:
                if target.is_file() and target.stat().st_size > 0:
                    return True
            except OSError:
                continue
        return False
    # Diffusers repo is installed only when a complete snapshot has all required shards + non-partial blobs.
    if not any(snapshot_is_complete(snap) for snap in snaps.iterdir()):
        return False
    return repo_cached_bytes(repo_id, include_incomplete=False) >= min_bytes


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
        supports_portrait=False,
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
        best_for="Natural Skin Pores, Generative Expand & AI Edit",
        capabilities=["Skin Realism", "Generative Expand", "AI Edit", "Sigma-Lie", "ID Lock"],
        pipeline_type="flux2_klein",
        # Skip the duplicate 7.4 GB single-file ComfyUI checkpoint and sample photos; diffusers & mflux only read the component subfolders.
        ignore_patterns=["flux-2-klein-4b.safetensors", "*.jpg", "*.jpeg", "*.png", "*.webp"],
        description="4-step editing-native FLUX.2 model (Apache 2.0). Powers natural skin pores, 72.5 MB Generative Expand, and AI instruction edits.",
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
        prompt = skin_prompt(realism, mode)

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
        eff_prompt = expand_prompt(prompt)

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
        **_extra: Any,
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
                "cached_bytes": cached_b,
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


# Last line on purpose: engine.mlx_klein subclasses Flux2KleinEngine and registers itself over
# flux2_klein on Apple Silicon. A plain module import also tolerates mlx_klein being imported first.
import engine.mlx_klein  # noqa: E402,F401
