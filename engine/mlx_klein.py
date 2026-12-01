"""FLUX.2 klein 4B on Apple Silicon through mflux (MLX), 4-bit quantized at load.

Why: PyTorch MPS runs klein-4B in bf16 (~16 GB with the text encoder), which does not fit
a 16 GB Mac next to ordinary apps. Measured on an M1 Pro 16 GB: PyTorch took 235 s or never
finished; MLX 4-bit took 60-109 s per job at 3.6-4.7 GB peak.

LoRAs are applied unbaked, each under its own role, and switched per job by setting scales.
Baking cost +6-7 GB of peak memory for no speed gain.
Sigma-Lie and ID Lock are PyTorch transformer hooks with no MLX port, so this engine
reports them unsupported (the UI hides them and says why).
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PIL import Image

from engine.registry import (
    Flux2KleinEngine,
    _snap16,
    expand_prompt,
    fit_work_dims,
    skin_prompt,
)
from engine.loras import resolve_lora_spec
from engine.settings import configure_hf_env, data_home

QUANTIZE_BITS = 4
MLX_CACHE_LIMIT_BYTES = 1000**3
OUTPAINT_ROLE = "outpaint"
MAC_BACKEND_ENV = "LOCAL_SKIN_MAC_BACKEND"  # "torch" forces the PyTorch MPS path

# Older PEFT/diffusers LoRA naming that mflux's FLUX.2 mapping does not list.
_LEGACY_LORA_KEY_PARTS = ((".lora.down.", ".lora_A."), (".lora.up.", ".lora_B."))


def mlx_backend_available() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    if os.environ.get(MAC_BACKEND_ENV, "").strip().lower() == "torch":
        return False
    try:
        import mflux  # noqa: F401
    except Exception:
        return False
    return True


def normalize_lora_keys(path: str, cache_dir: Path) -> str:
    """Return a LoRA path whose keys mflux can map.

    Some FLUX.2 LoRAs (e.g. lrzjason Consistance) mix `x.lora.down.weight` with `x.lora_A.weight`.
    diffusers loads both; mflux silently skips the dotted form (40 of 200 keys for Consistance).
    Rewrite those keys into a cached copy; files that need nothing are returned unchanged.
    """
    from safetensors import safe_open
    from safetensors.numpy import save_file

    with safe_open(path, "np") as f:
        keys = list(f.keys())
        if not any(old in k for k in keys for old, _ in _LEGACY_LORA_KEY_PARTS):
            return path
        tensors = {}
        for k in keys:
            new_k = k
            for old, new in _LEGACY_LORA_KEY_PARTS:
                new_k = new_k.replace(old, new)
            tensors[new_k] = f.get_tensor(k)
        metadata = f.metadata()
    digest = hashlib.sha256(f"{path}:{os.path.getsize(path)}:{os.path.getmtime(path)}".encode()).hexdigest()[:16]
    out = cache_dir / f"{Path(path).stem}.{digest}.mflux.safetensors"
    if not out.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        save_file(tensors, str(tmp), metadata=metadata)
        os.replace(tmp, out)
    return str(out)


def set_lora_scales(transformer: Any, active_role: Optional[str], scale: float) -> int:
    """Give the active role's LoRA layers `scale` and every other role 0. Returns layers touched."""
    from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear

    touched = 0
    for _name, module in transformer.named_modules():
        if isinstance(module, LoRALinear) and hasattr(module, "_mflux_lora_role"):
            module.scale = float(scale) if module._mflux_lora_role == active_role else 0.0
            touched += 1
    return touched


class _StepProgress:
    """mflux in-loop callback that forwards step progress to the engine's step_cb."""

    def __init__(self) -> None:
        self.step_cb: Optional[Callable[[int, int], None]] = None
        self.total = 0

    def call_in_loop(self, t: int, **_kwargs: Any) -> None:
        if self.step_cb is not None:
            self.step_cb(int(t) + 1, self.total)

    def call_after_loop(self, **_kwargs: Any) -> None:
        # Without this MLX keeps every freed buffer of the run cached (12-13 GB footprint measured).
        import mlx.core as mx

        gc.collect()
        mx.clear_cache()


class MlxKleinEngine(Flux2KleinEngine):
    spec = dataclasses.replace(
        Flux2KleinEngine.spec,
        label="FLUX.2 klein 4B (MLX 4-bit)",
        supports_sigma_lie=False,
        supports_id_guidance=False,
        mac_16gb_fit="Yes (MLX 4-bit, ~4-5 GB)",
        eta_m1_pro_s="~75-110s",
        capabilities=["Skin Realism", "Generative Expand", "AI Edit"],
        description=(
            "4-step FLUX.2 klein 4B on Apple Silicon via MLX, quantized to 4-bit at load "
            "(no extra download). Sigma-Lie and ID Lock need the CUDA engine."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self._roles: Dict[str, str] = {}  # role -> source path
        self._progress = _StepProgress()

    # ---- lifecycle -------------------------------------------------------------------------

    def load(self, progress_cb: Optional[Callable[[str, int, str], None]] = None) -> None:
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux2.variants import Flux2KleinEdit

        import mlx.core as mx

        configure_hf_env()
        if progress_cb:
            progress_cb("loading", 25, f"Loading {self.spec.label} (quantizing to {QUANTIZE_BITS}-bit)...")
        mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)  # same cap mflux's own --low-ram uses
        self.model = Flux2KleinEdit(
            model_config=ModelConfig.flux2_klein_4b(),
            quantize=QUANTIZE_BITS,
            bake_lora=False,
        )
        self.model.callbacks.register(self._progress)
        self.pipe = self.model  # server/base code treat a non-None pipe as "loaded"
        self._roles = {}

    def unload(self) -> None:
        self.model = None
        self._roles = {}
        super().unload()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass
        gc.collect()

    # ---- LoRAs -----------------------------------------------------------------------------

    def _lora_cache_dir(self) -> Path:
        return data_home() / "models" / "mflux_lora"

    def _ensure_role(self, role: str, path: str) -> None:
        if role in self._roles:
            return
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader
        from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping

        LoRALoader.load_and_apply_lora(
            lora_mapping=Flux2LoRAMapping.get_mapping(),
            transformer=self.model.transformer,
            lora_paths=[normalize_lora_keys(path, self._lora_cache_dir())],
            lora_scales=[0.0],
            role=role,
            bake_lora=False,
        )
        self._roles[role] = path

    def _activate(self, role: Optional[str], path: Optional[str], scale: float) -> None:
        if role is not None and path is not None:
            self._ensure_role(role, path)
        if self._roles:
            set_lora_scales(self.model.transformer, role, scale)

    def _outpaint_path(self) -> str:
        from huggingface_hub import hf_hub_download

        configure_hf_env()
        return hf_hub_download(self.OUTPAINT_LORA_REPO, filename=self.OUTPAINT_LORA_FILE)

    def _user_lora(self, lora_id: Optional[str]) -> tuple[Optional[str], Optional[str]]:
        if not lora_id or lora_id in ("none", "off"):
            return None, None
        info = resolve_lora_spec(lora_id)
        if info is None:
            return None, None
        if info["source"] == "local":
            return info["id"], str(info["path"])
        from huggingface_hub import hf_hub_download

        configure_hf_env()
        return info["id"], hf_hub_download(info["repo_id"], filename=info["filename"])

    # ---- generation ------------------------------------------------------------------------

    def _generate(
        self,
        images: List[Image.Image],
        prompt: str,
        width: int,
        height: int,
        steps: int,
        seed: int,
        step_cb: Optional[Callable[[int, int], None]],
    ) -> Image.Image:
        assert self.model is not None, "engine not loaded"
        self._progress.step_cb, self._progress.total = step_cb, steps
        tmp_root = data_home() / "tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
                paths = []
                for i, im in enumerate(images):
                    p = Path(tmp) / f"ref{i}.png"
                    im.convert("RGB").save(p)
                    paths.append(p)
                out = self.model.generate_image(
                    seed=int(seed),
                    prompt=prompt,
                    num_inference_steps=int(steps),
                    width=_snap16(width, lo=256, hi=2048),
                    height=_snap16(height, lo=256, hi=2048),
                    guidance=1.0,
                    image_paths=paths,
                )
        finally:
            self._progress.step_cb = None
        img = out.image.convert("RGB")
        # Callers composite against the input size; mflux snaps to multiples of 16.
        return img if img.size == (width, height) else img.resize((width, height), Image.LANCZOS)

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
        role, path = self._user_lora(lora_id)
        self._activate(role, path, lora_scale)
        eff_steps = max(2, min(40, int(steps) if steps is not None else int(self.spec.steps)))
        w, h = crop_pil.size
        return self._generate([crop_pil], skin_prompt(realism, mode), w, h, eff_steps, seed, step_cb)

    def diffuse_expand(
        self,
        green_canvas_pil: Image.Image,
        prompt: str = "",
        seed: int = 42,
        lora_scale: float = 1.1,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Image.Image:
        self._activate(OUTPAINT_ROLE, self._outpaint_path(), lora_scale)
        w, h = green_canvas_pil.size
        return self._generate([green_canvas_pil], expand_prompt(prompt), w, h, 4, seed, step_cb)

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
        eff_prompt = (prompt or "").strip()
        if not eff_prompt:
            raise ValueError("Edit prompt is required.")
        role, path = self._user_lora(lora_id)
        self._activate(role, path, lora_scale)
        cond_src = self._fit_conditioning_pil(src_pil, max_side=max_side)
        w, h = fit_work_dims(cond_src.width, cond_src.height, max_side=max_side)
        images = [cond_src]
        if ref2_pil is not None:
            images.append(self._fit_conditioning_pil(ref2_pil, max_side=max_side))
        eff_steps = max(2, min(12, int(steps)))
        return self._generate(images, eff_prompt, w, h, eff_steps, seed, step_cb)
