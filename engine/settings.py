"""Cross-platform paths, device detection, and on-demand configuration."""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any, Dict

from engine.shared_models import default_shared_root, read_configured_root

ROOT_DIR = Path(__file__).resolve().parent.parent

_MANAGED_HF_HOMES: set[str] = set()
_MANAGED_HF_HUBS: set[str] = set()


def data_home() -> Path:
    """Resolve where model weights and caches live.

    Resolution order:
    1. Explicit LOCAL_SKIN_HOME override (tests and manual pins).
    2. Configured shared model root (SHARED_AI_MODELS_DIR or location.json).
    3. Default cross-app shared root if hf_cache or models already exists there.
    4. Legacy source checkout beside ROOT_DIR if hf_cache or models exists there.
    5. LOCAL_SKIN_USER_DATA override for installed desktop builds.
    6. Default cross-app shared root on fresh installs.
    """
    env_home = os.environ.get("LOCAL_SKIN_HOME", "").strip()
    if env_home and "\x00" not in env_home:
        p = Path(env_home).expanduser()
        return p if p.is_absolute() else p.resolve()
    configured = read_configured_root()
    if configured is not None:
        return configured
    shared = default_shared_root()
    if (shared / "hf_cache").exists() or (shared / "models").exists():
        return shared
    if (ROOT_DIR / "hf_cache").exists() or (ROOT_DIR / "models").exists():
        return ROOT_DIR
    user_data = os.environ.get("LOCAL_SKIN_USER_DATA", "").strip()
    if user_data and "\x00" not in user_data:
        ud = Path(user_data).expanduser()
        if (ud / "hf_cache").exists() or (ud / "models").exists():
            return ud
    return shared


def configure_hf_env() -> Path:
    """Pin Hugging Face cache to data_home() and prefer resumable Plain HTTP."""
    home = data_home()
    default_hf_home = home / "hf_cache"
    cur_home = os.environ.get("HF_HOME", "").strip()
    if cur_home and cur_home not in _MANAGED_HF_HOMES:
        hf_home = Path(cur_home).expanduser()
    else:
        hf_home = default_hf_home
        hf_home_str = str(hf_home)
        os.environ["HF_HOME"] = hf_home_str
        _MANAGED_HF_HOMES.add(hf_home_str)
    hf_hub = hf_home / "hub"
    hf_hub.mkdir(parents=True, exist_ok=True)
    hf_hub_str = str(hf_hub)
    cur_hub = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if not cur_hub or cur_hub in _MANAGED_HF_HUBS:
        os.environ["HUGGINGFACE_HUB_CACHE"] = hf_hub_str
        _MANAGED_HF_HUBS.add(hf_hub_str)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    tok_file = hf_home / "token"
    if tok_file.is_file() and not os.environ.get("HF_TOKEN"):
        tok = tok_file.read_text(encoding="utf-8").strip()
        if tok:
            os.environ["HF_TOKEN"] = tok
    return hf_home


def models_dir() -> Path:
    d = data_home() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bisenet_path() -> Path:
    return models_dir() / "face_parsing" / "resnet18.onnx"


def disk_stats() -> Dict[str, Any]:
    """Return free disk space on the model cache volume and BiSeNet status."""
    import shutil

    hf_home = configure_hf_env()
    try:
        usage = shutil.disk_usage(hf_home)
        free_gb = round(usage.free / (1024**3), 1)
        total_gb = round(usage.total / (1024**3), 1)
    except OSError:
        free_gb = 0.0
        total_gb = 0.0
    bp = bisenet_path()
    return {
        "cache_dir": str(hf_home),
        "disk_free_gb": free_gb,
        "disk_total_gb": total_gb,
        "bisenet_installed": bp.is_file() and bp.stat().st_size > 40_000_000,
    }


def _mps_used_mib(torch: Any) -> int:
    """Metal driver allocation in MiB; 0 if unavailable. Must never change the detected backend."""
    try:
        return round(torch.mps.driver_allocated_memory() / (1024**2))
    except Exception:
        return 0


def detect_device_info() -> Dict[str, Any]:
    """Detect CUDA (Windows/Linux), MPS (Apple Silicon macOS), or CPU cleanly."""
    sys_name = platform.system()
    info: Dict[str, Any] = {
        "platform": sys_name,
        "arch": platform.machine(),
        "backend": "cpu",
        "available": False,
        "name": "CPU",
        "vram_used_mib": 0,
        "vram_total_mib": 0,
    }
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            info.update(
                {
                    "backend": "cuda",
                    "available": True,
                    "name": torch.cuda.get_device_name(0),
                    "vram_used_mib": round((total_b - free_b) / (1024**2)),
                    "vram_total_mib": round(total_b / (1024**2)),
                }
            )
            return info
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            total_mib = 0
            if sys_name == "Darwin":
                try:
                    import subprocess

                    out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
                    total_mib = round(int(out) / (1024**2))
                except Exception:
                    total_mib = 16384
            info.update(
                {
                    "backend": "mps",
                    "available": True,
                    "name": f"Apple Silicon MPS ({platform.machine()})",
                    "vram_used_mib": _mps_used_mib(torch),
                    "vram_total_mib": total_mib,
                }
            )
            return info
    except Exception:
        pass
    return info
