"""Unit tests for engine core: registry extensibility, t=0 invariant, expand geometry, and API."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from engine.expand_pipeline import (
    build_green_canvas,
    compute_expand_padding,
    seamless_paste_original,
)
from engine.registry import BaseSkinEngine, ModelSpec, get_model_spec, list_models_status, register_engine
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
