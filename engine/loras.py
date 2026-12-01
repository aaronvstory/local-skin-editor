"""LoRA catalog & local .safetensors manager for Local Skin Studio.

Supports:
- Curated optional Hugging Face LoRAs (downloaded on demand when selected).
- Local user-imported .safetensors files stored in data_home()/loras/.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine.settings import configure_hf_env, data_home


@dataclass(frozen=True)
class BuiltinLoraSpec:
    id: str
    label: str
    repo_id: str
    filename: str
    compatible_models: tuple[str, ...]
    default_weight: float = 0.75
    est_mb: float = 150.0
    license: str = "Open Weights"
    description: str = ""


BUILTIN_LORAS: List[BuiltinLoraSpec] = [
    BuiltinLoraSpec(
        id="hf_realism_engine_v2_9b",
        label="Realism Engine V2 (Klein 9B)",
        repo_id="Keltezaa/flux2_klein_9B_Realism_Engine_V2",
        filename="Realism_Engine_V2.safetensors",
        compatible_models=("flux2_klein_9b",),
        default_weight=0.75,
        est_mb=1040.0,
        license="CC-BY-NC-ND-4.0",
        description="Photorealism skin & candid lighting LoRA for FLUX.2 klein 9B.",
    ),
    BuiltinLoraSpec(
        id="hf_portrait_klein_4b",
        label="Portrait Realism LoRA (Klein 4B)",
        repo_id="mberke11/portrait_lora_klein",
        filename="portrait_lora_klein_3.safetensors",
        compatible_models=("flux2_klein", "flux2_klein_base"),
        default_weight=0.70,
        est_mb=153.3,
        license="Open Weights",
        description="Portrait detail LoRA for FLUX.2 klein 4B / Base 4B.",
    ),
]


def loras_dir() -> Path:
    d = data_home() / "loras"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _hf_lora_installed(repo_id: str, filename: str) -> bool:
    hf_home = configure_hf_env()
    cdir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not cdir.is_dir():
        return False
    for snap in cdir.iterdir():
        if (snap / filename).exists():
            return True
    return False


def list_loras() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # Local .safetensors first so user-imported LoRAs are prominent
    ldir = loras_dir()
    for f in sorted(ldir.glob("*.safetensors")):
        try:
            mb = round(f.stat().st_size / (1024**2), 1)
        except OSError:
            mb = 0.0
        rows.append(
            {
                "id": f"local:{f.name}",
                "label": f.stem.replace("_", " "),
                "source": "local",
                "path": str(f),
                "filename": f.name,
                "compatible_models": ["flux2_klein", "flux2_klein_base", "flux2_klein_9b"],
                "default_weight": 0.75,
                "est_mb": mb,
                "installed": True,
                "license": "Local File",
                "description": f"Local LoRA ({f.name}, {mb} MB)",
            }
        )
    for sp in BUILTIN_LORAS:
        rows.append(
            {
                "id": sp.id,
                "label": sp.label,
                "source": "huggingface",
                "repo_id": sp.repo_id,
                "filename": sp.filename,
                "compatible_models": list(sp.compatible_models),
                "default_weight": sp.default_weight,
                "est_mb": sp.est_mb,
                "installed": _hf_lora_installed(sp.repo_id, sp.filename),
                "license": sp.license,
                "description": sp.description,
            }
        )
    return rows


def resolve_lora_spec(lora_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not lora_id or lora_id in ("none", "off"):
        return None
    clean = lora_id.strip()
    if clean.startswith("local:"):
        fname = Path(clean[6:]).name
        p = loras_dir() / fname
        if p.is_file():
            return {"id": clean, "source": "local", "path": str(p), "filename": fname}
        raise ValueError(f"Local LoRA not found: {fname}")
    # Direct filesystem path if it exists and is .safetensors
    p_direct = Path(clean)
    if p_direct.is_file() and p_direct.suffix.lower() == ".safetensors":
        return {"id": f"local:{p_direct.name}", "source": "local", "path": str(p_direct), "filename": p_direct.name}
    for sp in BUILTIN_LORAS:
        if sp.id == clean:
            return {
                "id": sp.id,
                "source": "huggingface",
                "repo_id": sp.repo_id,
                "filename": sp.filename,
            }
    raise ValueError(f"Unknown LoRA id: {lora_id}")


def import_local_lora(src_path: str) -> Dict[str, Any]:
    src = Path(src_path).expanduser().resolve()
    if not src.is_file():
        raise ValueError(f"LoRA file not found: {src_path}")
    if src.suffix.lower() != ".safetensors":
        raise ValueError("Only .safetensors LoRA files are supported.")
    dst = loras_dir() / src.name
    if src != dst:
        shutil.copy2(src, dst)
    mb = round(dst.stat().st_size / (1024**2), 1)
    return {
        "id": f"local:{dst.name}",
        "label": dst.stem.replace("_", " "),
        "source": "local",
        "path": str(dst),
        "filename": dst.name,
        "est_mb": mb,
        "installed": True,
    }
