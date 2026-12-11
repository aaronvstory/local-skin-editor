"""Unified cross-app shared AI model root resolution (stdlib-only).

Shared between Local Skin Editor, Morphic, and Selfie Gen Ultimate so all three
apps read and write one canonical model cache on macOS, Windows, and Linux.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

SHARED_DIR_NAME = "SharedAIModels"
SHARED_ROOT_ENV = "SHARED_AI_MODELS_DIR"


def _abs_env_path(name: str) -> Optional[Path]:
    raw = os.environ.get(name, "").strip()
    if not raw or "\x00" in raw:
        return None
    try:
        p = Path(raw).expanduser()
    except (OSError, ValueError, RuntimeError):
        return None
    return p if p.is_absolute() else None


def pointer_file() -> Path:
    """Return the per-user location.json pointer file path."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / SHARED_DIR_NAME / "location.json"
    if sys.platform == "win32":
        base = os.environ.get("APPDATA", "").strip()
        base_dir = Path(base).expanduser() if base else Path.home() / "AppData" / "Roaming"
        return base_dir / SHARED_DIR_NAME / "location.json"
    base_dir = _abs_env_path("XDG_CONFIG_HOME") or (Path.home() / ".config")
    return base_dir / SHARED_DIR_NAME / "location.json"


def default_shared_root() -> Path:
    """Return the OS-default cross-app shared model root directory."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / SHARED_DIR_NAME
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        base_dir = Path(base).expanduser() if base else Path.home() / "AppData" / "Local"
        return base_dir / SHARED_DIR_NAME
    base_dir = _abs_env_path("XDG_DATA_HOME") or (Path.home() / ".local" / "share")
    return base_dir / SHARED_DIR_NAME


def read_configured_root() -> Optional[Path]:
    """Return the explicitly configured shared root from env or location.json, else None."""
    env_val = os.environ.get(SHARED_ROOT_ENV, "").strip()
    if env_val and "\x00" not in env_val:
        try:
            p = Path(env_val).expanduser()
            return p if p.is_absolute() else p.resolve()
        except (OSError, ValueError, RuntimeError):
            pass
    ptr = pointer_file()
    try:
        if not ptr.is_file():
            return None
        raw = json.loads(ptr.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict):
            root = raw.get("root")
            if isinstance(root, str):
                cleaned = root.strip()
                if cleaned and "\x00" not in cleaned:
                    candidate = Path(cleaned).expanduser()
                    if candidate.is_absolute():
                        return candidate
    except (OSError, ValueError, RuntimeError):
        return None
    return None


def shared_models_root(*, create: bool = False) -> Path:
    """Return the active cross-app shared model root, optionally creating it."""
    root = read_configured_root() or default_shared_root()
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root
