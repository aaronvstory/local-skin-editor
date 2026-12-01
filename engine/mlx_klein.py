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
    _repo_cache_dir,
    _snap16,
    expand_prompt,
    fit_work_dims,
    skin_prompt,
)
from engine.loras import resolve_lora_spec
from engine.settings import configure_hf_env, data_home

QUANTIZE_BITS = 4
MLX_CACHE_LIMIT_BYTES = 1000**3
MAX_RESIDENT_USER_LORAS = 3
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
        configure_hf_env()  # mflux reads HF_HUB_CACHE once, at import
        # Probe what the engine actually uses, so an mflux API change falls back to PyTorch.
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.common.lora.layer.linear_lokr_layer import LoKrLinear  # noqa: F401
        from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear  # noqa: F401
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader
        from mflux.models.flux2.variants import Flux2KleinEdit  # noqa: F401
        from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping  # noqa: F401

        ModelConfig.flux2_klein_4b()
        import inspect

        params = inspect.signature(LoRALoader.load_and_apply_lora).parameters
        return "role" in params and "bake_lora" in params
    except Exception:
        return False


def installed_snapshot(repo_id: str) -> Optional[str]:
    """Newest complete local snapshot of repo_id, so mflux uses what our downloader fetched
    instead of its own pinned revision (which would trigger a second 15 GB download)."""
    snaps = _repo_cache_dir(repo_id) / "snapshots"
    if not snaps.is_dir():
        return None
    ready = [d for d in snaps.iterdir() if (d / "transformer").is_dir() and (d / "text_encoder").is_dir()]
    return str(max(ready, key=lambda d: d.stat().st_mtime)) if ready else None


def _renamed_lora_key(key: str) -> str:
    for old, new in _LEGACY_LORA_KEY_PARTS:
        key = key.replace(old, new)
    return key


def normalize_lora_keys(path: str, cache_dir: Path) -> str:
    """Return a LoRA path whose keys mflux can map.

    Some FLUX.2 LoRAs (e.g. lrzjason Consistance) mix `x.lora.down.weight` with `x.lora_A.weight`.
    diffusers loads both; mflux silently skips the dotted form (40 of 200 keys for Consistance).
    Rewrite those keys into a cached copy; files that need nothing are returned unchanged.
    MLX reads and writes bf16 natively (numpy cannot), which these LoRAs use.
    """
    import mlx.core as mx
    from safetensors import safe_open

    with safe_open(path, "np") as f:  # header only: no tensor is read here
        keys = list(f.keys())
    if not any(old in k for k in keys for old, _ in _LEGACY_LORA_KEY_PARTS):
        return path
    digest = hashlib.sha256(f"{path}:{os.path.getsize(path)}:{os.path.getmtime(path)}".encode()).hexdigest()[:16]
    out = cache_dir / f"{Path(path).stem}.{digest}.mflux.safetensors"
    if out.is_file():
        return str(out)
    tensors, metadata = mx.load(path, return_metadata=True)
    renamed: Dict[str, Any] = {}
    for k, v in tensors.items():
        new_k = _renamed_lora_key(k)
        if new_k in renamed:
            raise ValueError(f"LoRA {Path(path).name}: keys collide after renaming ({new_k})")
        renamed[new_k] = v
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.{os.getpid()}.{os.urandom(4).hex()}.tmp.safetensors")
    try:
        mx.save_safetensors(str(tmp), renamed, metadata=metadata or {})
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return str(out)


def _role_layers(transformer: Any) -> List[Any]:
    from mflux.models.common.lora.layer.linear_lokr_layer import LoKrLinear
    from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear

    return [
        m
        for _name, m in transformer.named_modules()
        if isinstance(m, (LoRALinear, LoKrLinear)) and hasattr(m, "_mflux_lora_role")
    ]


def set_lora_scales(transformer: Any, active_role: Optional[str], scale: float) -> int:
    """Active role's layers get `scale` x their load-time base scale; every other role 0.

    The base scale (recorded right after loading at scale 1) carries LoKr's alpha factor,
    which mflux folds into `.scale` rather than the weights. Returns active layers touched.
    """
    active = 0
    for layer in _role_layers(transformer):
        if layer._mflux_lora_role == active_role:
            layer.scale = float(scale) * float(getattr(layer, "_lsk_base_scale", 1.0))
            active += 1
        else:
            layer.scale = 0.0
    return active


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
        vram_gb_est=4.7,
        mac_16gb_fit="Yes (MLX 4-bit, ~4-5 GB)",
        eta_m1_pro_s="~75-110s",
        capabilities=["Skin Realism", "Generative Expand", "AI Edit"],
        description=(
            "4-step FLUX.2 klein 4B on Apple Silicon via MLX, quantized to 4-bit at load "
            "(no extra download). Sigma-Lie and ID Lock need the PyTorch engine "
            "(CUDA, or LOCAL_SKIN_MAC_BACKEND=torch)."
        ),
    )

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self._roles: Dict[str, str] = {}  # role -> source path
        self._failed_roles: Dict[str, str] = {}  # role -> load error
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
            model_path=installed_snapshot(self.spec.repo_id),
            quantize=QUANTIZE_BITS,
            bake_lora=False,
        )
        self.model.callbacks.register(self._progress)
        self.pipe = self.model  # server/base code treat a non-None pipe as "loaded"
        self._roles = {}

    def unload(self) -> None:
        self.model = None
        self._roles = {}
        self._failed_roles = {}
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
        if role in self._failed_roles:
            raise RuntimeError(f"LoRA {role} failed to load earlier: {self._failed_roles[role]}")
        if role in self._roles:
            return
        user_roles = [r for r in self._roles if r != OUTPAINT_ROLE]
        if role != OUTPAINT_ROLE and len(user_roles) >= MAX_RESIDENT_USER_LORAS:
            # Unbaked LoRAs stay resident and run every step; start fresh rather than pile them up.
            self.unload()
            self.load()
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader
        from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping

        try:
            LoRALoader.load_and_apply_lora(
                lora_mapping=Flux2LoRAMapping.get_mapping(),
                transformer=self.model.transformer,
                lora_paths=[normalize_lora_keys(path, self._lora_cache_dir())],
                lora_scales=[1.0],
                role=role,
                bake_lora=False,
            )
        except Exception as exc:
            # mflux may have inserted some layers before raising; never retry onto them.
            self._failed_roles[role] = str(exc)
            raise
        layers = [m for m in _role_layers(self.model.transformer) if m._mflux_lora_role == role]
        if not layers:
            self._failed_roles[role] = "no layers matched this model"
            raise RuntimeError(f"LoRA {role} matched no FLUX.2 klein layers")
        for layer in layers:
            layer._lsk_base_scale = float(layer.scale)
        self._roles[role] = path

    def _activate(self, role: Optional[str], path: Optional[str], scale: float) -> None:
        if self.model is None:
            raise RuntimeError("MLX klein engine is not loaded")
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
            # A re-imported file keeps its id; key the role by mtime so new weights load.
            local = str(info["path"])
            return f"{info['id']}@{int(os.path.getmtime(local))}", local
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
                    width=_snap16(width, lo=64, hi=2048),
                    height=_snap16(height, lo=64, hi=2048),
                    guidance=1.0,
                    image_paths=paths,
                )
        finally:
            self._progress.step_cb = None
            import mlx.core as mx

            gc.collect()
            mx.clear_cache()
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


def _register_on_apple_silicon() -> None:
    from engine.registry import register_engine

    if mlx_backend_available():
        register_engine(MlxKleinEngine)


_register_on_apple_silicon()
