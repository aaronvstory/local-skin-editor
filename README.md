# Local Skin Editor & Generative Expand

100% local, `$0` AI Skin Editor and Generative Expand desktop studio for Windows (CUDA) and macOS (Apple Silicon MPS).

## Highlights

- **Primary engine**: `FLUX.2 klein 4B` (`black-forest-labs/FLUX.2-klein-4B`, Apache 2.0, 4 steps, `~9.1 s` avg on RTX 4090 Laptop, `9.2 GB` VRAM, runs on MacBook Pro M1 Pro 16 GB via sequential offload).
- **Local Generative Expand (`$0`)**: `fal/flux-2-klein-4B-outpaint-lora` (`72.5 MB`, Apache 2.0) reuses the exact same `FLUX.2 klein 4B` weights for seamless `3:4`, `9:16`, `4:5`, `1:1`, and `16:9` border expansion with Lab seam matching and untouched interior pixels.
- **On-demand only**: Zero RAM/VRAM preload at startup. Weights download on first use with a resumable progress bar (`Plain HTTP` default) and auto-unload after `300 s` idle (plus instant **Unload VRAM**).
- **Extensible model registry**: Add future models in `engine/registry.py` with zero UI or API rewrites.
- **19-class Keep-Unchanged mask & live Texture slider**: BiSeNet face parsing protects eyes, eyebrows, lips, hair, glasses, clothing, and background; adjust Texture in `~270 ms` with zero GPU rerun.

## Quick Start (Windows)

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
launch_studio.bat
```

## Quick Start (macOS Apple Silicon 16 GB+)

```bash
uv venv .venv-macos --python 3.11
uv pip install --python .venv-macos/bin/python -r requirements.txt
./launch_studio.command
```

## Build Standalone Electron Installers

```bash
cd web && npm install && npm run build
cd ../electron && npm install
npm run dist:win   # Windows NSIS installer + portable
npm run dist:mac   # macOS DMG + ZIP (arm64 + x64)
```

## `selfie-gen-ultimate` Integration

Place this folder beside `selfie-gen-ultimate` (or set `LOCAL_SKIN_EDITOR_DIR`).
`selfie-gen-ultimate` starts `engine/server.py` strictly on demand when you run **SKIN EDITOR (LOCAL · $0)**, pick **Local FLUX.2 Klein Expand (free, GPU)**, or enable the opt-in **Local skin ($0)** batch step.
