"""Persistent editable prompt slots for Portrait Gen and AI Edit workspaces.

Pre-seeded with the real selfie & AI Studio prompts from selfie-gen-ultimate so users
can immediately run local FLUX.2 klein 4B generations and customize/save any slot.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engine.settings import data_home

_PROMPTS_FILE = "studio_prompts.json"
_WILDCARD_RE = re.compile(r"\{([^{}]*\|[^{}]*)\}")

# Generated from selfie-gen-ultimate by scripts/import_sgu_prompts.py, which bumps "rev" on any change.
_DEFAULTS = json.loads((Path(__file__).with_name("default_prompts.json")).read_text(encoding="utf-8"))
DEFAULTS_REV: int = _DEFAULTS["rev"]
DEFAULT_PORTRAIT_SLOTS: List[Dict[str, Any]] = _DEFAULTS["portrait_slots"]
DEFAULT_EDIT_SLOTS: List[Dict[str, Any]] = _DEFAULTS["edit_slots"]
_LEGACY_DEFAULT_SHA256 = frozenset(
    json.loads((Path(__file__).with_name("legacy_default_prompts.json")).read_text(encoding="utf-8"))["rev1_sha256"]
)
# Serialises read-migrate-write and slot saves; FastAPI runs sync routes in a threadpool.
_LOCK = threading.RLock()


def _prompts_path() -> Path:
    return data_home() / _PROMPTS_FILE


def _defaults_payload() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "portrait_slots": copy.deepcopy(DEFAULT_PORTRAIT_SLOTS),
        "edit_slots": copy.deepcopy(DEFAULT_EDIT_SLOTS),
    }


def _normalize_slot_list(
    raw: Any, defaults: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    by_slot: Dict[int, Dict[str, Any]] = {
        int(item["slot"]): copy.deepcopy(item) for item in defaults
    }
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                slot_num = int(item.get("slot", 0))
            except (TypeError, ValueError):
                continue
            if 1 <= slot_num <= 10:
                title = str(item.get("title") or f"Slot {slot_num}").strip()[:80]
                prompt = str(item.get("prompt") or "")
                entry: Dict[str, Any] = {
                    "slot": slot_num,
                    "title": title or f"Slot {slot_num}",
                    "prompt": prompt,
                }
                if item.get("edited"):
                    entry["edited"] = True
                by_slot[slot_num] = entry
    return [by_slot[i] for i in range(1, 11)]


def _slot_sha256(item: Dict[str, Any]) -> str:
    return hashlib.sha256(f"{item.get('title', '')}\n{item.get('prompt', '')}".encode("utf-8")).hexdigest()


def _is_user_edited(item: Dict[str, Any]) -> bool:
    # Files written before defaults_rev carry no "edited" flag; a slot that is not one of
    # the old shipped defaults was customised by the user.
    return bool(item.get("edited")) or _slot_sha256(item) not in _LEGACY_DEFAULT_SHA256


def _reseed_unedited(
    raw: Any, defaults: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Keep slots the user customised (flagged as edited); replace every other slot with the new defaults."""
    kept = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and _is_user_edited(item):
                kept.append({**item, "edited": True})
    return _normalize_slot_list(kept, defaults)


def _migrate(p: Path, raw: Dict[str, Any], rev: Any) -> Dict[str, List[Dict[str, Any]]]:
    backup = p.with_name(f"{_PROMPTS_FILE}.bak-rev{rev}")
    if not backup.exists():  # the first backup is the only pre-upgrade copy; never overwrite it
        shutil.copy2(p, backup)
    data = {
        "portrait_slots": _reseed_unedited(raw.get("portrait_slots"), DEFAULT_PORTRAIT_SLOTS),
        "edit_slots": _reseed_unedited(raw.get("edit_slots"), DEFAULT_EDIT_SLOTS),
    }
    save_prompts_payload(data)
    return data


def load_prompts() -> Dict[str, List[Dict[str, Any]]]:
    """Load persisted prompt slots, seeding from defaults on first access.

    When DEFAULTS_REV moves on, the old file is backed up and unedited slots are reseeded.
    """
    with _LOCK:
        return _load_prompts_locked()


def _load_prompts_locked() -> Dict[str, List[Dict[str, Any]]]:
    p = _prompts_path()
    if not p.is_file():
        data = _defaults_payload()
        save_prompts_payload(data)
        return data
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _defaults_payload()
        rev = raw.get("defaults_rev", 1)
        if not isinstance(rev, int) or isinstance(rev, bool):
            rev = 1  # hand-edited or corrupt; also keeps the backup filename safe
        if rev < DEFAULTS_REV:  # a newer file (opened by an older build) is left alone
            try:
                return _migrate(p, raw, rev)
            except OSError:
                pass  # backup or write failed: serve the user's slots unmigrated, write nothing
        return {
            "portrait_slots": _normalize_slot_list(
                raw.get("portrait_slots"), DEFAULT_PORTRAIT_SLOTS
            ),
            "edit_slots": _normalize_slot_list(
                raw.get("edit_slots"), DEFAULT_EDIT_SLOTS
            ),
        }
    except Exception:
        return _defaults_payload()


def save_prompts_payload(data: Dict[str, List[Dict[str, Any]]]) -> None:
    """Atomically persist studio_prompts.json to data_home()."""
    p = _prompts_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    payload = {**data, "defaults_rev": DEFAULTS_REV}
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def save_prompt_slot(
    *, kind: str, slot: int, title: str, prompt: str
) -> Dict[str, List[Dict[str, Any]]]:
    """Update one portrait or edit slot (1..10) and persist atomically."""
    if kind not in ("portrait", "edit"):
        raise ValueError("kind must be 'portrait' or 'edit'")
    slot_i = int(slot)
    if not (1 <= slot_i <= 10):
        raise ValueError("slot must be between 1 and 10")
    key = "portrait_slots" if kind == "portrait" else "edit_slots"
    defaults = DEFAULT_PORTRAIT_SLOTS if kind == "portrait" else DEFAULT_EDIT_SLOTS
    default_entry = next(d for d in defaults if d["slot"] == slot_i)
    clean_title = (title or "").strip()[:80] or f"Slot {slot_i}"
    clean_prompt = str(prompt or "")
    with _LOCK:
        data = load_prompts()
        for item in data[key]:
            if item["slot"] == slot_i:
                item["title"] = clean_title
                item["prompt"] = clean_prompt
                # Saving the default text unchanged must not opt the slot out of future updates.
                if (clean_title, clean_prompt) == (default_entry["title"], default_entry["prompt"]):
                    item.pop("edited", None)
                else:
                    item["edited"] = True
                break
        save_prompts_payload(data)
    return data


def reset_prompt_slots(
    *, kind: str, slot: Optional[int] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Reset one slot or all 10 slots of kind back to selfie-gen-ultimate defaults."""
    with _LOCK:
        return _reset_prompt_slots_locked(kind=kind, slot=slot)


def _reset_prompt_slots_locked(
    *, kind: str, slot: Optional[int] = None
) -> Dict[str, List[Dict[str, Any]]]:
    if kind not in ("portrait", "edit"):
        raise ValueError("kind must be 'portrait' or 'edit'")
    data = load_prompts()
    key = "portrait_slots" if kind == "portrait" else "edit_slots"
    defaults = DEFAULT_PORTRAIT_SLOTS if kind == "portrait" else DEFAULT_EDIT_SLOTS
    if slot is None:
        data[key] = copy.deepcopy(defaults)
    else:
        slot_i = int(slot)
        if not (1 <= slot_i <= 10):
            raise ValueError("slot must be between 1 and 10")
        default_entry = next(d for d in defaults if d["slot"] == slot_i)
        for idx, item in enumerate(data[key]):
            if item["slot"] == slot_i:
                data[key][idx] = copy.deepcopy(default_entry)
                break
    save_prompts_payload(data)
    return data


def resolve_wildcards(prompt: str, seed: int) -> Tuple[str, List[str]]:
    """Expand {a|b|c} wildcard groups deterministically from seed and clean #Image1 tags."""
    rng = random.Random(int(seed))
    picks: List[str] = []

    def _pick(match: re.Match[str]) -> str:
        opts = [part.strip() for part in match.group(1).split("|") if part.strip()]
        if not opts:
            return match.group(0)
        chosen = rng.choice(opts)
        picks.append(chosen)
        return chosen

    resolved = _WILDCARD_RE.sub(_pick, str(prompt or ""))
    resolved = resolved.replace("#Image1", "the reference photo")
    return resolved.strip(), picks
