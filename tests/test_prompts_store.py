"""Prompt slots follow selfie-gen-ultimate defaults; user-edited slots survive a defaults update."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine import prompts_store as ps


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / ps._PROMPTS_FILE
    monkeypatch.setattr(ps, "_prompts_path", lambda: path)
    return path


def test_defaults_come_from_selfie_gen_template():
    assert len(ps.DEFAULT_PORTRAIT_SLOTS) == 10 and len(ps.DEFAULT_EDIT_SLOTS) == 10
    assert all(s["prompt"] for s in ps.DEFAULT_PORTRAIT_SLOTS)
    assert ps.DEFAULT_EDIT_SLOTS[0]["title"] == "De-AI / Natural skin"


def test_old_rev_reseeds_unedited_slots_keeps_edited_and_backs_up(store: Path):
    old = {
        "portrait_slots": [
            {"slot": 1, "title": "Old default", "prompt": "stale"},
            {"slot": 2, "title": "Mine", "prompt": "my own prompt", "edited": True},
        ],
        "edit_slots": [{"slot": 1, "title": "Old edit", "prompt": "stale edit"}],
    }
    store.write_text(json.dumps(old), encoding="utf-8")

    data = ps.load_prompts()

    assert data["portrait_slots"][0]["prompt"] == ps.DEFAULT_PORTRAIT_SLOTS[0]["prompt"]
    assert data["portrait_slots"][1]["prompt"] == "my own prompt"
    assert data["edit_slots"][0]["prompt"] == ps.DEFAULT_EDIT_SLOTS[0]["prompt"]
    assert json.loads(store.read_text())["defaults_rev"] == ps.DEFAULTS_REV
    assert (store.parent / f"{ps._PROMPTS_FILE}.bak-rev1").is_file()


def test_saved_slot_is_marked_edited_and_survives_next_reseed(store: Path):
    ps.load_prompts()
    ps.save_prompt_slot(kind="portrait", slot=3, title="T", prompt="custom")
    raw = json.loads(store.read_text())
    raw["defaults_rev"] = ps.DEFAULTS_REV - 1
    store.write_text(json.dumps(raw), encoding="utf-8")

    data = ps.load_prompts()

    assert data["portrait_slots"][2]["prompt"] == "custom"
    assert data["portrait_slots"][2]["edited"] is True


def test_current_rev_file_is_left_alone(store: Path):
    ps.load_prompts()
    ps.save_prompt_slot(kind="edit", slot=9, title="Nine", prompt="p9")
    before = store.read_text()

    ps.load_prompts()

    assert store.read_text() == before
    assert not list(store.parent.glob("*.bak-rev*"))
