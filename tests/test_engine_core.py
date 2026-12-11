"""Unit tests for engine core: registry extensibility, t=0 invariant, expand geometry, and API."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from engine.expand_pipeline import (
    build_green_canvas,
    compute_expand_padding,
    seamless_paste_original,
)
from engine.guidance import compute_sigma_lie_scale, sigma_lie_context
from engine.prompts_store import resolve_wildcards
from engine.registry import (
    BaseSkinEngine,
    ModelSpec,
    fit_work_dims,
    get_model_spec,
    list_models_status,
    register_engine,
)
from engine.server import app
from engine.skin_pipeline import recomposite_native


def test_t0_recomposite_is_bit_identical():
    rng = np.random.default_rng(7)
    orig = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    o_work = orig.astype(np.float32)
    e_work = np.clip(o_work + 40.0, 0, 255)
    labels = np.ones((256, 256), dtype=np.uint8)
    out, ms = recomposite_native(orig, (0, 0, 256, 256), o_work, e_work, labels, labels, texture=0.0)
    assert np.array_equal(out, orig)
    assert ms >= 0.0


def test_expand_padding_and_seamless_paste_preserves_interior():
    pl, pr, pt, pb = compute_expand_padding(1080, 1920, target_aspect="3:4")
    assert pl == 180 and pr == 180 and pt == 0 and pb == 0

    orig = np.full((200, 150, 3), 120, dtype=np.uint8)
    work_pil, (tw, th), (ww, wh) = build_green_canvas(orig, 30, 30, 0, 0, max_work_side=512)
    assert (tw, th) == (210, 200)
    assert ww % 16 == 0 and wh % 16 == 0
    assert work_pil.getpixel((0, 0))[1] > 200  # pure green border

    fake_gen = Image.fromarray(np.full((wh, ww, 3), 130, dtype=np.uint8))
    comp = seamless_paste_original(orig, fake_gen, 30, 30, 0, 0)
    assert comp.shape == (200, 210, 3)
    # Interior pixels stay exact original value 120.
    assert np.all(comp[40:160, 60:150] == 120)


def test_seamless_paste_matches_tone_per_edge():
    # The model brightened only the bottom of its output. One global shift (the old code,
    # dominated by the long side edges) left a step there; the local tone field must not.
    oh, ow, pad = 400, 300, 120
    orig = np.full((oh, ow, 3), 100, dtype=np.uint8)
    work_pil, (tw, th), (ww, wh) = build_green_canvas(orig, pad, pad, pad, pad, max_work_side=512)
    gen = np.full((wh, ww, 3), 100, dtype=np.uint8)
    gen[int(wh * 0.6) :] = 120
    comp = seamless_paste_original(orig, Image.fromarray(gen), pad, pad, pad, pad).astype(np.float32)

    y = pad + oh  # first generated row under the original
    xs = slice(pad + ow // 3, pad + 2 * ow // 3)
    assert abs(comp[y + 2, xs].mean() - comp[y - 40, xs].mean()) < 4.0
    assert np.all(comp[pad + 60 : pad + oh - 60, pad + 60 : pad + ow - 60] == 100)  # centre exact


def test_seamless_paste_unpadded_sides_feather_and_grain():
    rng = np.random.default_rng(0)
    orig = rng.integers(60, 200, (200, 150, 3), dtype=np.uint8)  # noisy, so grain matters

    # Left/right padding only: the top and bottom rows of the original must stay exact.
    smooth = Image.fromarray(np.full((200, 208, 3), 128, dtype=np.uint8))
    comp = seamless_paste_original(orig, smooth, 30, 30, 0, 0)
    assert np.array_equal(comp[0, 60:150], orig[0, 30:120])
    assert np.array_equal(comp[199, 60:150], orig[199, 30:120])
    # Grain: the flat generation gains texture in the border.
    assert comp[:, :20].astype(np.float32).std() > 5.0

    # Big upscale (tiny work canvas): the feather is wider than the old 10-28 px, and pixels
    # past it stay exact.
    big = rng.integers(60, 200, (600, 600, 3), dtype=np.uint8)
    tiny_work = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
    comp = seamless_paste_original(big, tiny_work, 0, 0, 0, 300)
    y_edge = 599  # last original row
    assert not np.array_equal(comp[y_edge - 30], big[y_edge - 30])  # inside the feather
    assert np.array_equal(comp[y_edge - 60], big[y_edge - 60])  # past it (feather = 50)
    assert np.array_equal(comp[0], big[0])  # top not padded


def test_seamless_paste_tiny_and_invalid_inputs():
    gen = Image.fromarray(np.full((32, 32, 3), 90, dtype=np.uint8))
    for oh, ow in ((1, 16), (2, 2), (6, 6), (16, 1)):
        orig = np.full((oh, ow, 3), 100, dtype=np.uint8)
        comp = seamless_paste_original(orig, gen, 3, 3, 3, 3)
        assert comp.shape == (oh + 6, ow + 6, 3)
        assert np.array_equal(comp[3 : 3 + oh, 3 : 3 + ow], orig)  # too small to feather
    with pytest.raises(ValueError):
        seamless_paste_original(np.zeros((8, 8, 3), np.uint8), gen, -1, 0, 0, 0)


def test_registry_is_extensible():
    class _DummyEngine(BaseSkinEngine):
        spec = ModelSpec(
            key="_test_dummy",
            label="Dummy Test Model",
            repo_id="org/dummy",
            role="skin",
            license="Apache 2.0",
            est_gb=1.0,
        )

    register_engine(_DummyEngine)
    assert get_model_spec("_test_dummy") is not None
    keys = {m["key"] for m in list_models_status()}
    assert "flux2_klein" in keys and "flux2_klein_outpaint" in keys and "_test_dummy" in keys


def test_fastapi_health_models_and_pna_cors():
    client = TestClient(app)
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pkg_ver = json.loads((root / "electron" / "package.json").read_text(encoding="utf-8"))["version"]
    build_ver = json.loads((root / "electron" / "build-info.json").read_text(encoding="utf-8"))["version"]
    assert body["version"] == pkg_ver == build_ver
    assert body["loaded_engine"] is None  # Zero preload on startup!
    assert len(body["classes"]) == 19

    m = client.get("/v1/models")
    assert m.status_code == 200
    rows = m.json()["models"]
    klein = next(row for row in rows if row["key"] == "flux2_klein")
    assert klein["default"] is True
    assert klein["eta_4090_s"] and klein["eta_m1_pro_s"] and klein["steps"] == 4
    assert "storage" in body and "disk_free_gb" in body["storage"]

    opt = client.options(
        "/v1/health",
        headers={
            "Origin": "https://local-skin-editor-showcase.vercel.app",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert opt.status_code == 204
    assert opt.headers.get("access-control-allow-private-network") == "true"


def test_custom_model_register_and_remove(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_SKIN_HOME", str(tmp_path))
    client = TestClient(app)

    bad = client.post("/v1/models/register", json={"repo_id": "../bad-path"})
    assert bad.status_code == 400

    ok = client.post(
        "/v1/models/register",
        json={
            "repo_id": "example-org/skin-tune-v2",
            "label": "Skin Tune v2",
            "pipeline_type": "flux2_klein",
            "est_gb": 12.5,
            "license": "Apache 2.0",
        },
    )
    assert ok.status_code == 200
    reg_key = ok.json()["entry"]["key"]
    assert any(row["key"] == reg_key and row["custom"] is True for row in ok.json()["models"])

    rem = client.post("/v1/models/delete-cache", json={"model_key": reg_key})
    assert rem.status_code == 200
    assert rem.json()["removed_entry"] is True
    assert not any(row["key"] == reg_key for row in rem.json()["models"])


def test_prompts_store_api_and_wildcards(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_SKIN_HOME", str(tmp_path))
    client = TestClient(app)

    r = client.get("/v1/prompts")
    assert r.status_code == 200
    body = r.json()
    assert "portrait_slots" not in body
    assert len(body["edit_slots"]) == 10
    assert "natural skin" in body["edit_slots"][0]["title"].lower()

    bad_kind = client.post(
        "/v1/prompts/save",
        json={"kind": "portrait", "slot": 1, "title": "Old", "prompt": "disallowed"},
    )
    assert bad_kind.status_code == 400
    assert client.post("/v1/prompts/reset", json={"kind": "portrait", "slot": 1}).status_code == 400
    assert client.post("/v1/prompts/reset", json={}).status_code == 422

    saved = client.post(
        "/v1/prompts/save",
        json={"kind": "edit", "slot": 2, "title": "Custom Kitchen", "prompt": "Wearing {red|blue} shirt in #Image1"},
    )
    assert saved.status_code == 200
    slot2 = next(s for s in saved.json()["edit_slots"] if s["slot"] == 2)
    assert slot2["title"] == "Custom Kitchen"
    assert "{red|blue}" in slot2["prompt"]

    reset = client.post("/v1/prompts/reset", json={"kind": "edit", "slot": 2})
    assert reset.status_code == 200
    slot2_reset = next(s for s in reset.json()["edit_slots"] if s["slot"] == 2)
    assert slot2_reset["title"] != "Custom Kitchen"

    resolved1, picks1 = resolve_wildcards("Edit #Image1 wearing {grey|navy} {hoodie|tee} with {json.eyes}", seed=123)
    resolved2, picks2 = resolve_wildcards("Edit #Image1 wearing {grey|navy} {hoodie|tee} with {json.eyes}", seed=123)
    assert resolved1 == resolved2 and picks1 == picks2
    assert len(picks1) == 2
    assert "the reference photo" in resolved1
    assert "{json.eyes}" in resolved1


def test_fit_work_dims_and_edit_validation():
    w, h = fit_work_dims(1080, 1920, max_side=1024)
    assert w % 16 == 0 and h % 16 == 0 and max(w, h) <= 1024
    client = TestClient(app)

    removed_port = client.post("/v1/portrait/generate", json={"prompt": "test", "engine": "flux2_klein"})
    assert removed_port.status_code == 404

    bad_eng = client.post("/v1/edit", json={"image_b64": "data:image/png;base64,AA==", "prompt": "test", "engine": "realvisxl"})
    assert bad_eng.status_code == 400

    for removed in ("flux2_klein_base", "flux2_klein_9b", "qwen_image_21_turbo"):
        assert client.post("/v1/skin/enhance", json={"image_b64": "data:image/png;base64,AA==", "engine": removed}).status_code == 400
        assert client.post("/v1/edit", json={"image_b64": "data:image/png;base64,AA==", "prompt": "x", "engine": removed}).status_code == 400
        assert client.post("/v1/models/download", json={"model_key": removed}).status_code == 400

    empty_prompt = client.post("/v1/edit", json={"image_b64": "data:image/png;base64,AA==", "prompt": "   "})
    assert empty_prompt.status_code == 400


def test_sigma_lie_scale_and_forward_hook():
    import torch

    # Outside [0.20, 0.80] progress -> scale == 1.0
    assert compute_sigma_lie_scale(0.95, factor=-0.05) == 1.0  # progress=0.05
    assert compute_sigma_lie_scale(0.10, factor=-0.05) == 1.0  # progress=0.90
    # Inside mid-schedule -> 0.95
    assert abs(compute_sigma_lie_scale(0.50, factor=-0.05) - 0.95) < 1e-6

    seen = []

    class _DummyMod(torch.nn.Module):
        def forward(self, x, timestep=None):
            seen.append(float(timestep.item()))
            return x

    mod = _DummyMod()
    with sigma_lie_context(mod, enabled=True, factor=-0.06, start_pct=0.20, end_pct=0.80) as st:
        mod(torch.zeros(1), timestep=torch.tensor([0.95]))
        mod(torch.zeros(1), timestep=torch.tensor([0.50]))
        mod(torch.zeros(1), timestep=torch.tensor([0.10]))
    # After context exit, hook is removed cleanly
    mod(torch.zeros(1), timestep=torch.tensor([0.50]))

    assert st["calls"] == 3 and st["modified"] == 1
    assert abs(seen[0] - 0.95) < 1e-5
    assert abs(seen[1] - 0.47) < 1e-5
    assert abs(seen[2] - 0.10) < 1e-5
    assert abs(seen[3] - 0.50) < 1e-5


def test_v14_models_and_loras_api(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_SKIN_HOME", str(tmp_path))
    client = TestClient(app)

    m = client.get("/v1/models").json()
    keys = {row["key"] for row in m["models"]}
    assert {"flux2_klein", "flux2_klein_outpaint", "realvisxl"}.issubset(keys)
    assert "flux2_klein_base" not in keys
    assert "flux2_klein_9b" not in keys
    assert "qwen_image_21_turbo" not in keys

    lr = client.get("/v1/loras")
    assert lr.status_code == 200
    lora_ids = {x["id"] for x in lr.json()["loras"]}
    assert "hf_f2k_4b_consist" in lora_ids
    assert not any("bfs" in x or "_9b" in x for x in lora_ids)
    # Detail-Daemon fade_pct smoothly tapers scale at window boundaries
    assert abs(compute_sigma_lie_scale(0.75, factor=-0.10, start_pct=0.20, end_pct=0.80, fade_pct=0.10) - 0.95) < 1e-6

    fake_lora = tmp_path / "my_skin_lora.safetensors"
    fake_lora.write_bytes(b"FAKE_LORA_BYTES")
    imp = client.post("/v1/loras/import", json={"path": str(fake_lora)})
    assert imp.status_code == 200
    assert imp.json()["lora"]["id"] == "local:my_skin_lora.safetensors"
    assert any(x["id"] == "local:my_skin_lora.safetensors" for x in imp.json()["loras"])


def test_flux2_klein_ignores_duplicate_single_file_and_checks_complete_shards(tmp_path, monkeypatch):
    import fnmatch
    import json
    from engine.registry import is_repo_installed, repo_cached_bytes

    spec = get_model_spec("flux2_klein")
    assert spec is not None
    assert any(fnmatch.fnmatch("flux-2-klein-4b.safetensors", pat) for pat in spec.ignore_patterns)
    assert any(fnmatch.fnmatch("editing.jpg", pat) for pat in spec.ignore_patterns)
    assert not any(
        fnmatch.fnmatch("transformer/diffusion_pytorch_model.safetensors", pat) for pat in spec.ignore_patterns
    )

    monkeypatch.setenv("LOCAL_SKIN_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    repo = "example-org/test-flux2"
    cdir = tmp_path / "hf_cache" / "hub" / f"models--{repo.replace('/', '--')}"
    blobs = cdir / "blobs"
    snap = cdir / "snapshots" / "rev1"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)

    (snap / "model_index.json").write_text(
        json.dumps(
            {
                "transformer": ["diffusers", "Flux2Transformer2DModel"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
                "text_encoder": ["transformers", "Qwen3ForCausalLM"],
            }
        ),
        encoding="utf-8",
    )
    # Only an .incomplete blob + model_index.json must NOT be reported as installed.
    (blobs / "abc.incomplete").write_bytes(b"x" * 2048)
    assert repo_cached_bytes(repo, include_incomplete=True) == 2048
    assert repo_cached_bytes(repo, include_incomplete=False) == 0
    assert not is_repo_installed(repo, min_bytes=100)

    # Partial text_encoder sharded index missing shard 2 must NOT pass.
    (snap / "transformer").mkdir()
    (snap / "transformer" / "config.json").write_text("{}", encoding="utf-8")
    (snap / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"t" * 200)
    (snap / "vae").mkdir()
    (snap / "vae" / "config.json").write_text("{}", encoding="utf-8")
    (snap / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"v" * 200)
    (snap / "text_encoder").mkdir()
    (snap / "text_encoder" / "config.json").write_text("{}", encoding="utf-8")
    # Shard 1 arriving before model.safetensors.index.json must NOT pass.
    (snap / "text_encoder" / "model-00001-of-00002.safetensors").write_bytes(b"1" * 200)
    (blobs / "completed_blob").write_bytes(b"c" * 1024)
    assert not is_repo_installed(repo, min_bytes=100)

    # Index referencing missing shard 2 must NOT pass.
    (snap / "text_encoder" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    assert not is_repo_installed(repo, min_bytes=100)

    # Zero-byte shard 2 must NOT pass.
    (snap / "text_encoder" / "model-00002-of-00002.safetensors").write_bytes(b"")
    assert not is_repo_installed(repo, min_bytes=100)

    # Path traversal in an index must NOT pass.
    (snap / "text_encoder" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../model_index.json"}}),
        encoding="utf-8",
    )
    assert not is_repo_installed(repo, min_bytes=100)

    # Restore valid index + non-empty shard 2 (and add an incomplete extra variant index to ensure single-variant succeeds).
    (snap / "text_encoder" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    (snap / "text_encoder" / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"a": "missing.bin"}}),
        encoding="utf-8",
    )
    (snap / "text_encoder" / "model-00002-of-00002.safetensors").write_bytes(b"2" * 200)
    assert is_repo_installed(repo, min_bytes=100)

    # SDXL-style optional [null, null] component must be skipped rather than causing permanent False.
    (snap / "model_index.json").write_text(
        json.dumps(
            {
                "transformer": ["diffusers", "Flux2Transformer2DModel"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
                "text_encoder": [None, None],
            }
        ),
        encoding="utf-8",
    )
    assert is_repo_installed(repo, min_bytes=100)

    # Pruner removes previously cached ignored files (case-insensitive) and their unreferenced blobs.
    from engine.downloader import _prune_ignored_cached_files

    ignored_blob = blobs / "unused_single_file_blob"
    ignored_blob.write_bytes(b"Z" * 512)
    (snap / "flux-2-klein-4b.safetensors").symlink_to(ignored_blob)
    (snap / "SAMPLE.JPG").write_bytes(b"img")
    _prune_ignored_cached_files(repo, ["flux-2-klein-4b.safetensors", "*.jpg"])
    assert not (snap / "flux-2-klein-4b.safetensors").exists()
    assert not (snap / "SAMPLE.JPG").exists()
    assert not ignored_blob.exists()
    assert (blobs / "completed_blob").exists()


def test_shared_models_data_home_precedence_and_fallbacks(tmp_path, monkeypatch):
    import json

    from engine import settings, shared_models

    fake_root = tmp_path / "repo_checkout"
    (fake_root / "hf_cache").mkdir(parents=True)
    fake_default_shared = tmp_path / "default_shared"
    ptr_file = tmp_path / "cfg" / "location.json"
    ptr_file.parent.mkdir(parents=True)
    ptr_target = tmp_path / "pointer_models"
    ptr_file.write_text(json.dumps({"root": str(ptr_target)}), encoding="utf-8")

    monkeypatch.setattr(settings, "ROOT_DIR", fake_root)
    monkeypatch.setattr(settings, "default_shared_root", lambda: fake_default_shared)
    monkeypatch.setattr(shared_models, "pointer_file", lambda: ptr_file)
    monkeypatch.setattr(shared_models, "default_shared_root", lambda: fake_default_shared)
    monkeypatch.delenv("LOCAL_SKIN_HOME", raising=False)
    monkeypatch.delenv("SHARED_AI_MODELS_DIR", raising=False)
    monkeypatch.delenv("LOCAL_SKIN_USER_DATA", raising=False)

    # 1. LOCAL_SKIN_HOME takes precedence over SHARED_AI_MODELS_DIR and location.json.
    local_override = tmp_path / "local_override"
    env_shared = tmp_path / "env_shared"
    monkeypatch.setenv("LOCAL_SKIN_HOME", str(local_override))
    monkeypatch.setenv("SHARED_AI_MODELS_DIR", str(env_shared))
    assert settings.data_home() == local_override

    # 2. SHARED_AI_MODELS_DIR takes precedence over location.json and ROOT_DIR.
    monkeypatch.delenv("LOCAL_SKIN_HOME", raising=False)
    assert settings.data_home() == env_shared
    assert shared_models.read_configured_root() == env_shared

    # 3. location.json overrides legacy ROOT_DIR and routes data_home() to the configured shared directory.
    monkeypatch.delenv("SHARED_AI_MODELS_DIR", raising=False)
    assert shared_models.read_configured_root() == ptr_target
    assert settings.data_home() == ptr_target

    # 4. Existing default_shared_root() (with hf_cache or models) beats legacy ROOT_DIR when unconfigured.
    ptr_file.unlink()
    assert shared_models.read_configured_root() is None
    assert settings.data_home() == fake_root  # legacy checkout fallback when default_shared has no caches
    (fake_default_shared / "models").mkdir(parents=True)
    assert settings.data_home() == fake_default_shared

    # 5. Fresh install (no location.json, no caches in default_shared or ROOT_DIR) defaults to default_shared_root().
    fresh_root = tmp_path / "fresh_repo"
    fresh_root.mkdir()
    fresh_default = tmp_path / "fresh_default_shared"
    monkeypatch.setattr(settings, "ROOT_DIR", fresh_root)
    monkeypatch.setattr(settings, "default_shared_root", lambda: fresh_default)
    monkeypatch.setattr(shared_models, "default_shared_root", lambda: fresh_default)
    assert settings.data_home() == fresh_default
    assert shared_models.shared_models_root(create=True) == fresh_default
    assert fresh_default.is_dir()

    # 6. Unpopulated LOCAL_SKIN_USER_DATA falls through to default_shared_root() so fresh Electron installs share models;
    # populated legacy LOCAL_SKIN_USER_DATA keeps its existing cache without redownload.
    user_data = tmp_path / "desktop_user_data"
    user_data.mkdir()
    monkeypatch.setenv("LOCAL_SKIN_USER_DATA", str(user_data))
    assert settings.data_home() == fresh_default
    (user_data / "hf_cache").mkdir()
    assert settings.data_home() == user_data


def test_shared_models_platform_paths_and_malformed_pointer(tmp_path, monkeypatch):
    from engine import shared_models

    monkeypatch.delenv("SHARED_AI_MODELS_DIR", raising=False)

    monkeypatch.setattr(shared_models.sys, "platform", "darwin")
    assert shared_models.pointer_file().parts[-3:] == ("Application Support", "SharedAIModels", "location.json")
    assert shared_models.default_shared_root().parts[-2:] == ("Application Support", "SharedAIModels")

    monkeypatch.setattr(shared_models.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    assert shared_models.pointer_file() == tmp_path / "Roaming" / "SharedAIModels" / "location.json"
    assert shared_models.default_shared_root() == tmp_path / "Local" / "SharedAIModels"
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert shared_models.pointer_file().parts[-4:] == ("AppData", "Roaming", "SharedAIModels", "location.json")
    assert shared_models.default_shared_root().parts[-3:] == ("AppData", "Local", "SharedAIModels")

    monkeypatch.setattr(shared_models.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    assert shared_models.pointer_file() == tmp_path / "xdg_cfg" / "SharedAIModels" / "location.json"
    assert shared_models.default_shared_root() == tmp_path / "xdg_data" / "SharedAIModels"
    # Relative XDG paths must be ignored per XDG Base Directory Spec
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative/cfg")
    monkeypatch.setenv("XDG_DATA_HOME", "relative/data")
    assert shared_models.pointer_file().parts[-3:] == (".config", "SharedAIModels", "location.json")
    assert shared_models.default_shared_root().parts[-3:] == (".local", "share", "SharedAIModels")

    for payload in ("{not valid json", "[]", "null", "{}", '{"root": 123}', '{"root": "   "}', '{"root": "relative/path"}'):
        bad_ptr = tmp_path / "bad_location.json"
        bad_ptr.write_text(payload, encoding="utf-8")
        monkeypatch.setattr(shared_models, "pointer_file", lambda p=bad_ptr: p)
        assert shared_models.read_configured_root() is None

    # UTF-8 BOM (written by Windows PowerShell 5.1 Set-Content -Encoding UTF8) must parse cleanly.
    bom_ptr = tmp_path / "bom_location.json"
    bom_target = tmp_path / "bom_models"
    bom_ptr.write_bytes(b"\xef\xbb\xbf" + f'{{"root": "{bom_target.as_posix()}"}}'.encode("utf-8"))
    monkeypatch.setattr(shared_models, "pointer_file", lambda: bom_ptr)
    assert shared_models.read_configured_root() == bom_target


def test_configure_hf_env_tracks_home_changes_and_respects_external_override(tmp_path, monkeypatch):
    import os

    from engine import settings

    monkeypatch.setattr(settings, "_MANAGED_HF_HOMES", set())
    monkeypatch.setattr(settings, "_MANAGED_HF_HUBS", set())

    home_a = tmp_path / "home_a"
    home_b = tmp_path / "home_b"
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("LOCAL_SKIN_HOME", raising=False)
    monkeypatch.setenv("SHARED_AI_MODELS_DIR", str(home_a))

    assert settings.configure_hf_env() == home_a / "hf_cache"
    assert os.environ["HF_HOME"] == str(home_a / "hf_cache")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(home_a / "hf_cache" / "hub")

    # Switching to LOCAL_SKIN_HOME updates managed HF_HOME / HUGGINGFACE_HUB_CACHE cleanly.
    monkeypatch.setenv("LOCAL_SKIN_HOME", str(home_b))
    assert settings.configure_hf_env() == home_b / "hf_cache"
    assert os.environ["HF_HOME"] == str(home_b / "hf_cache")
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(home_b / "hf_cache" / "hub")

    # An explicit external HF_HOME override is preserved and aligns managed HUGGINGFACE_HUB_CACHE.
    external = tmp_path / "external_hf"
    monkeypatch.setenv("HF_HOME", str(external))
    assert settings.configure_hf_env() == external
    assert os.environ["HF_HOME"] == str(external)
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(external / "hub")
