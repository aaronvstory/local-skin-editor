# Phase 0 pause and resume guide

Date: 2026-11-30.
Repo: `https://github.com/aaronvstory/local-skin-editor` (local folder `F:\claude\local-enhancor`).
Authoritative plan: `docs/local-skin-editor-final-plan.md`.

## Completed

- **PR 0 (`_set_busy` fix)** in `selfie-gen-ultimate`:
  - Merged as PR #488 at `68540319` (`v5.15`).
  - All 5 AI Studio run buttons register in one list and toggle cleanly in `_set_busy()`.
  - `docs/local-skin-editor-final-plan.md` committed in both repos.
- **Isolated venv on `F:`**:
  - `F:\claude\local-enhancor\.venv` (Python 3.11, `torch 2.11.0+cu128`, `diffusers 0.44.0.dev0`, `bitsandbytes`, `gguf`, `peft`, `onnxruntime`, `spandrel`, `insightface`).
  - Zero changes to `selfie-gen-ultimate`'s `pyproject.toml` or `uv.lock`.
- **BiSeNet ONNX verified on `F:`**:
  - `F:\claude\local-enhancor\models\face_parsing\resnet18.onnx` (`53,205,364` bytes).
  - SHA-256: `0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f`.
- **Engine 1 (`RealVisXL V5.0`, FP16) complete**:
  - All 36 passes across 6 faces finished and saved in `bakeoff/results/realvisxl.json`.
  - Measured on RTX 4090 Laptop: `6s to 8s` warm, `10.7 GB` peak VRAM, `0.89 to 0.94` identity cosine, `t=0` bit-identical invariant verified.
  - Partial 1-engine HTML report already on disk at `bakeoff/report.html`.

## Paused (safe to resume with zero lost work)

- Engine 2 (`FLUX.2-klein-4B`, ungated Apache 2.0) stopped during download (`13/17` files cached on `F:\claude\local-enhancor\hf_cache`).
- Engine 3 (`Z-Image-Turbo 8-bit`, ungated Apache 2.0) not started yet.
- Engine 4 (`FLUX.1-dev GGUF Q8_0` via `city96/FLUX.1-dev-gguf` + ungated `Freepik/flux.1-lite-8B-alpha` VAE/CLIP/T5 + `tungmtp/flux_skin_lora` `fluxRealSkin-V2.safetensors`) not started yet.
- GPU VRAM returned to idle (`1039 / 16376 MiB`).
- `C:` free space untouched (`199.6 GB`), `F:` free space `168.8 GB`.

## Resume with visual launcher (recommended)

Double-click `F:\claude\local-enhancor\launch_bakeoff.bat`.
It opens `http://127.0.0.1:8749/` with live engine status, disk write speed, GPU VRAM, optional free `HF_TOKEN` input, Pause/Resume buttons, and Open Report.

## Resume from terminal (alternative)

Run from `F:\claude\local-enhancor` (optional: set `HF_TOKEN` for faster Hugging Face downloads):

```powershell
Set-Location F:\claude\local-enhancor
& F:\claude\local-enhancor\.venv\Scripts\python.exe -u bakeoff/run_bakeoff.py --engines flux2_klein z_image_turbo flux1_dev_realskin --max-faces 6
& F:\claude\local-enhancor\.venv\Scripts\python.exe -u bakeoff/run_bakeoff.py --report-only --engines realvisxl flux2_klein z_image_turbo flux1_dev_realskin --max-faces 6
Start-Process F:\claude\local-enhancor\bakeoff\report.html
```

## Reminder before Phase 1

- Do not write engine or UI product code until the user picks winning engines from `bakeoff/report.html`.
- No cloud or paid API anywhere.
- User requested first-class Windows and macOS Electron apps once Phase 0 finishes.
