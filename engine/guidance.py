"""Inference-time detail and identity controls for FLUX.2 klein pipelines.

Implements two composable, zero-weight controls backed by research:
1. Sigma-Lie (Detail Daemon / Lying Sigma): temporarily lowers the timestep
   value seen by the transformer during mid-denoising steps while leaving the
   scheduler's real sigma schedule intact, encouraging high-frequency skin
   micro-texture instead of plastic smoothing.
2. Late-Release Identity Guidance: pulls the denoised latent trajectory gently
   toward the VAE-encoded reference latent during the structure-forming early
   and middle steps (0% .. end_pct), then releases completely for the final
   steps so pores and fine micro-detail render freely.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

from PIL import Image


def compute_sigma_lie_scale(
    t_norm: float,
    factor: float,
    start_pct: float = 0.20,
    end_pct: float = 0.80,
    fade_pct: float = 0.0,
) -> float:
    """Return multiplicative factor for normalized flow timestep t_norm in [0, 1].

    Flow-matching pipelines pass t_norm = timestep / 1000 descending from 1.0
    (pure noise) toward 0.0 (clean). Denoising progress is (1.0 - t_norm).
    Negative factor (e.g. -0.05) tells the model the image is slightly cleaner
    than it is, boosting micro-texture without altering the scheduler step.
    Optional fade_pct > 0 applies a Detail-Daemon linear taper at the window edges.
    """
    if abs(factor) < 1e-6:
        return 1.0
    progress = 1.0 - float(t_norm)
    lo = min(float(start_pct), float(end_pct))
    hi = max(float(start_pct), float(end_pct))
    if lo <= progress <= hi:
        weight = 1.0
        f = max(0.0, float(fade_pct))
        if f > 1e-6:
            d_lo = (progress - lo) / f
            d_hi = (hi - progress) / f
            weight = max(0.0, min(1.0, d_lo, d_hi))
        return max(0.5, min(1.5, 1.0 + float(factor) * weight))
    return 1.0


@contextmanager
def sigma_lie_context(
    transformer: Any,
    enabled: bool = True,
    factor: float = -0.05,
    start_pct: float = 0.20,
    end_pct: float = 0.80,
) -> Iterator[Dict[str, int]]:
    """Forward pre-hook that applies Sigma-Lie to transformer.forward(timestep=...)."""
    stats = {"calls": 0, "modified": 0}
    if not enabled or transformer is None or abs(float(factor)) < 1e-6:
        yield stats
        return

    def _pre_hook(_mod: Any, args: tuple, kwargs: dict):
        stats["calls"] += 1
        ts = kwargs.get("timestep")
        if ts is None:
            return None
        try:
            t_val = float(ts.detach().float().mean().item())
        except Exception:
            return None
        scale = compute_sigma_lie_scale(t_val, factor=factor, start_pct=start_pct, end_pct=end_pct)
        if abs(scale - 1.0) < 1e-6:
            return None
        stats["modified"] += 1
        new_kwargs = dict(kwargs)
        new_kwargs["timestep"] = (ts.float() * scale).clamp(min=1e-4, max=1.0).to(ts.dtype)
        return (args, new_kwargs)

    handle = transformer.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    try:
        yield stats
    finally:
        handle.remove()


def seeded_randn(shape: Tuple[int, ...], generator: Any, device: Any, dtype: Any) -> Any:
    """Sample on the generator's own device, then move. torch.randn refuses a CPU generator
    with device='mps', and the engines keep a CPU generator on MPS for reproducible seeds."""
    import torch

    gen_dev = generator.device if generator is not None else device
    return torch.randn(shape, generator=generator, device=gen_dev, dtype=dtype).to(device)


def prepare_flux2_id_guidance(
    pipe: Any,
    ref_pil: Image.Image,
    width: int,
    height: int,
    generator: Any,
    strength: float = 0.25,
    end_pct: float = 0.75,
    step_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Any, Callable[[Any, int, Any, Dict[str, Any]], Dict[str, Any]]]:
    """Encode reference image into packed FLUX.2 latent space and build step callback.

    Returns (initial_latents, callback_on_step_end). Pass initial_latents as
    `latents=` to `Flux2KleinPipeline.__call__` so the exact initial noise z_0
    is known when blending `(1 - sigma_next) * ref_latents + sigma_next * z_0`.
    """
    import torch

    dev = getattr(pipe, "_execution_device", None) or (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (
            torch.device("mps")
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else torch.device("cpu")
        )
    )
    vae_dtype = getattr(pipe.vae, "dtype", torch.bfloat16)
    tf_dtype = getattr(pipe.transformer, "dtype", vae_dtype)
    if str(tf_dtype) in ("torch.uint8", "torch.int8"):
        tf_dtype = torch.bfloat16

    lat_h = 2 * (int(height) // (pipe.vae_scale_factor * 2))
    lat_w = 2 * (int(width) // (pipe.vae_scale_factor * 2))
    num_channels = int(pipe.transformer.config.in_channels) // 4
    shape_4d = (1, num_channels * 4, lat_h // 2, lat_w // 2)
    init_latents_4d = seeded_randn(shape_4d, generator, dev, tf_dtype)
    z0_cpu = pipe._pack_latents(init_latents_4d).detach().cpu()

    ref_resized = ref_pil.convert("RGB")
    if ref_resized.size != (width, height):
        ref_resized = ref_resized.resize((width, height), Image.LANCZOS)
    ref_tensor = pipe.image_processor.preprocess(ref_resized, height=height, width=width)
    # Encode reference latent using the pipeline's native packed+BN-normalized encoder.
    # Ensure VAE is on execution device when model_cpu_offload is active.
    with torch.no_grad():
        ref_latents, _ = pipe.prepare_image_latents(
            images=[ref_tensor],
            batch_size=1,
            generator=generator,
            device=dev,
            dtype=vae_dtype,
        )
    ref_cpu = ref_latents.detach().cpu()

    eff_strength = max(0.0, min(0.85, float(strength)))
    eff_end = max(0.05, min(0.95, float(end_pct)))

    def _callback(pipe_obj: Any, step_idx: int, _t: Any, callback_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        sigmas = getattr(pipe_obj.scheduler, "sigmas", None)
        total = max(1, (len(sigmas) - 1) if sigmas is not None else int(getattr(pipe_obj, "_num_timesteps", 4) or 4))
        if step_cb is not None:
            step_cb(step_idx + 1, total)

        lat = callback_kwargs.get("latents")
        if lat is None or eff_strength <= 1e-6 or sigmas is None:
            return callback_kwargs

        frac = float(step_idx + 1) / float(total)
        if frac > eff_end:
            return callback_kwargs

        if tuple(ref_cpu.shape) != tuple(lat.shape):
            return callback_kwargs

        next_idx = min(step_idx + 1, len(sigmas) - 1)
        sigma_next = float(sigmas[next_idx].item()) if hasattr(sigmas[next_idx], "item") else float(sigmas[next_idx])
        # Smooth linear taper from full strength at step 1 down to 50% at end_pct, then 0 after end_pct.
        taper = 1.0 - 0.5 * (frac / eff_end)
        alpha = eff_strength * taper

        ref_dev = ref_cpu.to(device=lat.device, dtype=lat.dtype)
        z0_dev = z0_cpu.to(device=lat.device, dtype=lat.dtype)
        target_noisy = (1.0 - sigma_next) * ref_dev + sigma_next * z0_dev
        callback_kwargs["latents"] = ((1.0 - alpha) * lat + alpha * target_noisy).to(lat.dtype)
        return callback_kwargs

    return init_latents_4d, _callback
