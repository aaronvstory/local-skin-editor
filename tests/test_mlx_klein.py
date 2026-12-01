"""MLX (mflux) klein engine on Apple Silicon, plus the MPS seeded-noise fix it shares a PR with."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.guidance import seeded_randn
from engine.registry import expand_prompt, skin_prompt
from engine.skin_pipeline import recomposite_native


def test_seeded_randn_accepts_cpu_generator_for_mps_device():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("needs Apple Silicon MPS")
    gen = torch.Generator(device="cpu").manual_seed(7)
    ref = torch.randn((1, 4), generator=torch.Generator(device="cpu").manual_seed(7))

    out = seeded_randn((1, 4), gen, torch.device("mps"), torch.float32)

    assert out.device.type == "mps"
    assert torch.equal(out.cpu(), ref)


def test_seeded_randn_cpu_matches_plain_randn():
    torch = pytest.importorskip("torch")
    ref = torch.randn((2, 3), generator=torch.Generator().manual_seed(1))
    assert torch.equal(seeded_randn((2, 3), torch.Generator().manual_seed(1), torch.device("cpu"), torch.float32), ref)


def test_prompt_helpers_keep_engine_parity():
    assert skin_prompt(1.3, "standard").startswith("Keep the exact same person")
    assert "balanced, natural" in skin_prompt(1.3, "standard")
    assert "pronounced pores" in skin_prompt(2.0, "heavy")
    assert expand_prompt("") == "Fill the green spaces according to the image"
    assert expand_prompt("beach").startswith("Fill the green spaces according to the image. beach")
    assert expand_prompt("fill green with sky") == "fill green with sky"


def test_skin_recomposite_drops_a_global_warm_grade():
    # The MLX skin output warms the grade; recomposite transfers only micro/meso texture,
    # so a uniform colour shift must not reach the final image.
    rng = np.random.default_rng(3)
    orig = rng.integers(60, 200, size=(256, 256, 3), dtype=np.uint8)
    o_work = orig.astype(np.float32)
    e_work = o_work + np.array([18.0, 6.0, -10.0], dtype=np.float32)  # warmer, no texture change
    labels = np.ones((256, 256), dtype=np.uint8)

    out, _ = recomposite_native(orig, (0, 0, 256, 256), o_work, e_work, labels, labels, texture=0.37)

    assert np.abs(out.astype(np.int16) - orig.astype(np.int16)).max() <= 1


def test_normalize_lora_keys_rewrites_dotted_peft_names(tmp_path: Path):
    pytest.importorskip("safetensors")
    from safetensors import safe_open
    from safetensors.numpy import save_file

    from engine.mlx_klein import normalize_lora_keys

    src = tmp_path / "lora.safetensors"
    a = np.ones((4, 8), dtype=np.float32)
    save_file(
        {
            "transformer.transformer_blocks.0.attn.to_k.lora.down.weight": a,
            "transformer.transformer_blocks.0.attn.to_k.lora.up.weight": a.T.copy(),
            "transformer.transformer_blocks.0.attn.add_k_proj.lora_A.weight": a,
        },
        str(src),
    )

    out = normalize_lora_keys(str(src), tmp_path / "cache")

    with safe_open(out, "np") as f:
        keys = set(f.keys())
    assert keys == {
        "transformer.transformer_blocks.0.attn.to_k.lora_A.weight",
        "transformer.transformer_blocks.0.attn.to_k.lora_B.weight",
        "transformer.transformer_blocks.0.attn.add_k_proj.lora_A.weight",
    }
    assert normalize_lora_keys(str(src), tmp_path / "cache") == out  # cached, not rewritten


def test_normalize_lora_keys_handles_bf16_and_reuses_cache(tmp_path: Path):
    mx = pytest.importorskip("mlx.core")
    from engine.mlx_klein import normalize_lora_keys

    src = tmp_path / "bf16.safetensors"
    mx.save_safetensors(str(src), {"transformer.transformer_blocks.0.attn.to_q.lora.down.weight": mx.ones((4, 8), dtype=mx.bfloat16)})

    out = normalize_lora_keys(str(src), tmp_path / "cache")

    loaded = mx.load(out)
    assert list(loaded) == ["transformer.transformer_blocks.0.attn.to_q.lora_A.weight"]
    assert loaded["transformer.transformer_blocks.0.attn.to_q.lora_A.weight"].dtype == mx.bfloat16
    assert normalize_lora_keys(str(src), tmp_path / "cache") == out


def test_normalize_lora_keys_rejects_colliding_keys(tmp_path: Path):
    mx = pytest.importorskip("mlx.core")
    from engine.mlx_klein import normalize_lora_keys

    src = tmp_path / "dup.safetensors"
    mx.save_safetensors(str(src), {
        "blk.0.attn.to_k.lora.down.weight": mx.ones((2, 2)),
        "blk.0.attn.to_k.lora_A.weight": mx.zeros((2, 2)),
    })

    with pytest.raises(ValueError, match="collide"):
        normalize_lora_keys(str(src), tmp_path / "cache")


def test_normalize_lora_keys_leaves_clean_files_alone(tmp_path: Path):
    pytest.importorskip("safetensors")
    from safetensors.numpy import save_file

    from engine.mlx_klein import normalize_lora_keys

    src = tmp_path / "clean.safetensors"
    save_file({"transformer_blocks.0.attn.to_q.lora_A.weight": np.ones((2, 2), dtype=np.float32)}, str(src))

    assert normalize_lora_keys(str(src), tmp_path / "cache") == str(src)
    assert not (tmp_path / "cache").exists()


def test_set_lora_scales_activates_one_role_only():
    pytest.importorskip("mflux")
    from mlx import nn

    from engine.mlx_klein import set_lora_scales
    from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
    from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear

    base = nn.Linear(8, 8)
    a = LoRALinear.from_linear(base, r=2, scale=0.0)
    a._mflux_lora_role = "outpaint"
    b = LoRALinear.from_linear(base, r=2, scale=0.0)
    b._mflux_lora_role = "hf_f2k_4b_consist"

    class _T(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = FusedLoRALinear(base_linear=base, loras=[a, b])

    t = _T()
    assert set_lora_scales(t, "outpaint", 1.1) == 1
    assert (a.scale, b.scale) == (1.1, 0.0)
    assert set_lora_scales(t, None, 0.75) == 0
    assert (a.scale, b.scale) == (0.0, 0.0)


def test_set_lora_scales_keeps_lokr_alpha_factor():
    pytest.importorskip("mflux")
    from mlx import nn

    from engine.mlx_klein import set_lora_scales
    from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear

    layer = LoRALinear.from_linear(nn.Linear(8, 8), r=2, scale=0.5)
    layer._mflux_lora_role = "lokr"
    layer._lsk_base_scale = 0.5  # alpha factor recorded at load (loaded at scale 1)

    class _T(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = layer

    set_lora_scales(_T(), "lokr", 0.8)
    assert layer.scale == pytest.approx(0.4)


def test_registry_registers_mlx_engine_only_when_available(monkeypatch: pytest.MonkeyPatch):
    import engine.mlx_klein as mk
    from engine.registry import ENGINE_CLASSES, Flux2KleinEngine

    expected = mk.MlxKleinEngine if mk.mlx_backend_available() else Flux2KleinEngine
    assert ENGINE_CLASSES["flux2_klein"] is expected
    monkeypatch.setenv(mk.MAC_BACKEND_ENV, "torch")
    assert mk.mlx_backend_available() is False


def test_importing_mlx_klein_first_has_no_circular_import():
    import subprocess
    import sys

    code = "import engine.mlx_klein as m; import engine.registry as r; print(r.ENGINE_CLASSES['flux2_klein'].__name__)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr[-400:]


def test_mlx_spec_hides_cuda_only_features():
    pytest.importorskip("mflux")
    from engine.mlx_klein import MlxKleinEngine

    assert MlxKleinEngine.spec.key == "flux2_klein"
    assert MlxKleinEngine.spec.supports_sigma_lie is False
    assert MlxKleinEngine.spec.supports_id_guidance is False
    assert MlxKleinEngine.spec.supports_expand and MlxKleinEngine.spec.supports_edit
