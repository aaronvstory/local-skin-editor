"""Persistent editable prompt slots for Portrait Gen and AI Edit workspaces.

Pre-seeded with the real selfie & AI Studio prompts from selfie-gen-ultimate so users
can immediately run local FLUX.2 klein 4B generations and customize/save any slot.
"""

from __future__ import annotations

import copy
import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engine.settings import data_home

_PROMPTS_FILE = "studio_prompts.json"
_WILDCARD_RE = re.compile(r"\{([^{}]*\|[^{}]*)\}")

# Generated from selfie-gen-ultimate by scripts/import_sgu_prompts.py. Bump DEFAULTS_REV on re-import.
DEFAULTS_REV = 2
_DEFAULTS = json.loads((Path(__file__).with_name("default_prompts.json")).read_text(encoding="utf-8"))
DEFAULT_PORTRAIT_SLOTS: List[Dict[str, Any]] = _DEFAULTS["portrait_slots"]
DEFAULT_EDIT_SLOTS: List[Dict[str, Any]] = _DEFAULTS["edit_slots"]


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


def _reseed_unedited(
    raw: Any, defaults: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Keep slots the user saved themselves; replace every other slot with the new defaults."""
    kept = [item for item in raw if isinstance(item, dict) and item.get("edited")] if isinstance(raw, list) else []
    return _normalize_slot_list(kept, defaults)


def load_prompts() -> Dict[str, List[Dict[str, Any]]]:
    """Load persisted prompt slots, seeding from defaults on first access.

    When DEFAULTS_REV moves on, the old file is backed up and unedited slots are reseeded.
    """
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
        if rev != DEFAULTS_REV:
            shutil.copy2(p, p.with_name(f"{_PROMPTS_FILE}.bak-rev{rev}"))
            data = {
                "portrait_slots": _reseed_unedited(raw.get("portrait_slots"), DEFAULT_PORTRAIT_SLOTS),
                "edit_slots": _reseed_unedited(raw.get("edit_slots"), DEFAULT_EDIT_SLOTS),
            }
            save_prompts_payload(data)
            return data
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
    data = load_prompts()
    key = "portrait_slots" if kind == "portrait" else "edit_slots"
    clean_title = (title or "").strip()[:80] or f"Slot {slot_i}"
    for item in data[key]:
        if item["slot"] == slot_i:
            item["title"] = clean_title
            item["prompt"] = str(prompt or "")
            item["edited"] = True
            break
    save_prompts_payload(data)
    return data


def reset_prompt_slots(
    *, kind: str, slot: Optional[int] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Reset one slot or all 10 slots of kind back to selfie-gen-ultimate defaults."""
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
