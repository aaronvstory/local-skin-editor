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
    assert len(ps.DEFAULT_EDIT_SLOTS) == 10
    assert not hasattr(ps, "DEFAULT_PORTRAIT_SLOTS")
    assert ps.DEFAULT_EDIT_SLOTS[0]["title"] == "De-AI / Natural skin"


def test_old_rev_reseeds_unedited_slots_keeps_edited_and_backs_up(store: Path):
    legacy = _legacy_default()
    old = {
        "portrait_slots": [{"slot": 1, "title": "Old", "prompt": "legacy portrait"}],
        "edit_slots": [
            {"slot": 1, "title": legacy["title"], "prompt": legacy["prompt"]},
            {"slot": 2, "title": "Mine", "prompt": "my own edit prompt", "edited": True},
        ],
    }
    store.write_text(json.dumps(old), encoding="utf-8")

    data = ps.load_prompts()

    assert "portrait_slots" not in data
    assert data["edit_slots"][0]["prompt"] == ps.DEFAULT_EDIT_SLOTS[0]["prompt"]
    assert data["edit_slots"][1]["prompt"] == "my own edit prompt"
    assert json.loads(store.read_text())["defaults_rev"] == ps.DEFAULTS_REV
    assert (store.parent / f"{ps._PROMPTS_FILE}.bak-rev1").is_file()


def test_saved_slot_is_marked_edited_and_survives_next_reseed(store: Path):
    ps.load_prompts()
    ps.save_prompt_slot(kind="edit", slot=3, title="T", prompt="custom")
    raw = json.loads(store.read_text())
    raw["defaults_rev"] = ps.DEFAULTS_REV - 1
    store.write_text(json.dumps(raw), encoding="utf-8")

    data = ps.load_prompts()

    assert "edited" not in data["edit_slots"][0]
    assert data["edit_slots"][2]["prompt"] == "custom"
    assert data["edit_slots"][2]["edited"] is True


def test_portrait_kind_rejected(store: Path):
    with pytest.raises(ValueError):
        ps.save_prompt_slot(kind="portrait", slot=1, title="T", prompt="p")
    with pytest.raises(ValueError):
        ps.reset_prompt_slots(kind="portrait", slot=1)


def test_current_rev_file_is_left_alone(store: Path):
    ps.load_prompts()
    ps.save_prompt_slot(kind="edit", slot=9, title="Nine", prompt="p9")
    before = store.read_text()

    ps.load_prompts()

    assert store.read_text() == before
    assert not list(store.parent.glob("*.bak-rev*"))


def _legacy_default() -> dict:
    """A rev-1 default edit slot exactly as builds before defaults_rev shipped it."""
    import subprocess

    old_src = subprocess.check_output(["git", "show", "d377bc2:engine/prompts_store.py"], text=True)
    ns: dict = {}
    start = old_src.index("DEFAULT_EDIT_SLOTS")
    end = old_src.index("\n\ndef _prompts_path", start)
    exec("from typing import Any, Dict, List\n" + old_src[start:end], ns)
    return ns["DEFAULT_EDIT_SLOTS"][0]


def test_rev1_custom_slot_without_flag_is_kept_and_untouched_legacy_default_reseeded(store: Path):
    legacy = _legacy_default()
    old = {
        "edit_slots": [
            {"slot": 1, "title": legacy["title"], "prompt": legacy["prompt"]},
            {"slot": 4, "title": "My tuned edit", "prompt": "hand written"},
        ]
    }
    store.write_text(json.dumps(old), encoding="utf-8")

    data = ps.load_prompts()

    assert data["edit_slots"][0]["prompt"] == ps.DEFAULT_EDIT_SLOTS[0]["prompt"]
    assert data["edit_slots"][3]["prompt"] == "hand written"
    assert data["edit_slots"][3]["edited"] is True


def test_existing_backup_is_never_overwritten(store: Path):
    backup = store.parent / f"{ps._PROMPTS_FILE}.bak-rev1"
    backup.write_text("ORIGINAL", encoding="utf-8")
    store.write_text(json.dumps({"edit_slots": []}), encoding="utf-8")

    ps.load_prompts()

    assert backup.read_text(encoding="utf-8") == "ORIGINAL"


def test_failed_backup_serves_old_slots_and_writes_nothing(store: Path, monkeypatch: pytest.MonkeyPatch):
    old = {"edit_slots": [{"slot": 4, "title": "Mine", "prompt": "keep me"}]}
    store.write_text(json.dumps(old), encoding="utf-8")
    before = store.read_text()

    def _fail(*_a, **_k):
        raise PermissionError("read-only")

    monkeypatch.setattr(ps.shutil, "copy2", _fail)
    data = ps.load_prompts()

    assert data["edit_slots"][3]["prompt"] == "keep me"
    assert store.read_text() == before


def test_non_int_rev_is_treated_as_rev1(store: Path):
    store.write_text(json.dumps({"defaults_rev": "../x", "edit_slots": []}), encoding="utf-8")

    ps.load_prompts()

    assert (store.parent / f"{ps._PROMPTS_FILE}.bak-rev1").is_file()


def test_saving_default_text_unchanged_does_not_pin_slot(store: Path):
    d = ps.DEFAULT_EDIT_SLOTS[0]
    ps.save_prompt_slot(kind="edit", slot=1, title="X", prompt="custom")

    data = ps.save_prompt_slot(kind="edit", slot=1, title=d["title"], prompt=d["prompt"])

    assert "edited" not in data["edit_slots"][0]


def test_packaged_engine_ships_every_json_the_engine_loads():
    root = Path(__file__).resolve().parents[1]
    pkg = json.loads((root / "electron" / "package.json").read_text(encoding="utf-8"))
    engine_res = next(r for r in pkg["build"]["extraResources"] if r["to"] == "engine")
    for name in (p.name for p in (root / "engine").glob("*.json")):
        assert name in engine_res["filter"], f"{name} is loaded by engine/ but not packaged"


def test_mps_readout_failure_never_changes_backend():
    from engine.settings import _mps_used_mib

    class _Boom:
        class mps:  # noqa: N801
            @staticmethod
            def driver_allocated_memory() -> int:
                raise RuntimeError("no driver")

    class _Ok:
        class mps:  # noqa: N801
            @staticmethod
            def driver_allocated_memory() -> int:
                return 3 * 1024**3

    assert _mps_used_mib(_Boom) == 0
    assert _mps_used_mib(_Ok) == 3072


def test_rev2_to_rev3_writes_new_backup_and_drops_portrait_slots(store: Path):
    bak1 = store.parent / f"{ps._PROMPTS_FILE}.bak-rev1"
    bak1.write_text("REV1_BACKUP", encoding="utf-8")
    rev2 = {
        "defaults_rev": 2,
        "portrait_slots": [{"slot": 1, "title": "My Portrait", "prompt": "keep in backup", "edited": True}],
        "edit_slots": [
            {"slot": 1, "title": "Stale Rev2 Default", "prompt": "unedited rev2 text"},
            {"slot": 2, "title": "Custom Edit", "prompt": "my v1.4.3 edit", "edited": True},
        ],
    }
    store.write_text(json.dumps(rev2), encoding="utf-8")

    data = ps.load_prompts()

    assert "portrait_slots" not in data
    assert data["edit_slots"][0]["prompt"] == ps.DEFAULT_EDIT_SLOTS[0]["prompt"]
    assert "edited" not in data["edit_slots"][0]
    assert data["edit_slots"][1]["prompt"] == "my v1.4.3 edit"
    assert data["edit_slots"][1]["edited"] is True
    assert len(data["edit_slots"]) == 10
    assert bak1.read_text(encoding="utf-8") == "REV1_BACKUP"
    bak2 = store.parent / f"{ps._PROMPTS_FILE}.bak-rev2"
    assert bak2.is_file()
    assert json.loads(bak2.read_text(encoding="utf-8"))["portrait_slots"][0]["prompt"] == "keep in backup"


def test_newer_rev_file_is_not_downgrade_reseeded(store: Path):
    newer = {"defaults_rev": ps.DEFAULTS_REV + 1, "edit_slots": [{"slot": 1, "title": "Future", "prompt": "from newer build"}]}
    store.write_text(json.dumps(newer), encoding="utf-8")

    data = ps.load_prompts()

    assert data["edit_slots"][0]["prompt"] == "from newer build"
    assert not list(store.parent.glob("*.bak-rev*"))
