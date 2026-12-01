# macOS Apple Silicon build and setup guide

This guide builds the native macOS desktop app (`Local Skin Editor.app`, `.dmg`, `.zip`) and connects it to `selfie-gen-ultimate` (`v5.18`) on Apple Silicon (`M1 Pro 16 GB` or newer).

## Prerequisites
- macOS on Apple Silicon (`arm64`, 16 GB unified memory minimum)
- Python 3.11 or 3.12 (`uv` recommended)
- Node.js 20+ and `npm`
- Git

## Step 1: Clone or update `local-skin-editor`
Place the repo next to `selfie-gen-ultimate` (for example `~/claude/local-skin-editor` or `~/local-skin-editor`) so `selfie-gen-ultimate` detects it automatically without extra environment variables.

```bash
mkdir -p ~/claude
cd ~/claude
if [ -d local-skin-editor ]; then
  cd local-skin-editor && git pull --ff-only origin main
else
  git clone https://github.com/aaronvstory/local-skin-editor.git
  cd local-skin-editor
fi
```

## Step 2: Create the Apple Silicon PyTorch MPS virtual environment
```bash
cd ~/claude/local-skin-editor
uv venv .venv-macos --python 3.11
uv pip install --python .venv-macos/bin/python -r requirements.txt
.venv-macos/bin/python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

- Confirm `MPS available: True`.
- Zero model weights download during this step.
- `FLUX.2 klein 4B` (15.3 GB) and the `72.5 MB` Outpaint LoRA download on first use with a live progress bar, pause, and resume.
- On 16 GB Macs, `engine/registry.py` automatically enables `enable_sequential_cpu_offload(device="mps")` so peak memory stays safe (`~38-55 s` per pass).

## Step 3: Build the React Studio UI and native macOS Electron app (`.dmg` + `.app`)
```bash
cd ~/claude/local-skin-editor/web
npm install
npm run build

cd ~/claude/local-skin-editor/electron
npm install
npm run dist:mac
```

- Built artifacts land in `electron/dist/`:
  - `LocalSkinEditor-1.3.0-mac-arm64.dmg`
  - `LocalSkinEditor-1.3.0-mac-arm64.zip`
  - `mac-arm64/Local Skin Editor.app`
- Built-in auto-updater: installed `.app` bundles check GitHub Releases (`aaronvstory/local-skin-editor`) automatically at launch and daily, then download, verify, swap `.app` atomically, remove quarantine, and relaunch.

## Step 4: Install and open `Local Skin Editor.app`
```bash
cp -R ~/claude/local-skin-editor/electron/dist/mac-arm64/"Local Skin Editor.app" /Applications/
open -a "Local Skin Editor"
```

- The app starts with `0 MiB` model memory loaded.
- Open the `Models` tab to inspect hardware telemetry, app build number, auto-updater, model specs, and download progress.
- You can also run `./launch_studio.command` directly at any time.

## Step 5: Sync and launch `selfie-gen-ultimate` (`v5.18`)
```bash
cd ~/claude/selfie-gen-ultimate
git fetch origin
git pull --ff-only origin main
```

- `selfie-gen-ultimate` `v5.18` connects to `~/claude/local-skin-editor/.venv-macos/bin/python` automatically on demand.
- If `local-skin-editor` lives in a custom path, export `LOCAL_SKIN_EDITOR_DIR=/path/to/local-skin-editor` or set `local_skin_editor_dir` in `kling_config.json`.
- Verify the integration:
  - Step 2 Selfie, AI Studio (Edit + Naturalify), and Batch include `FLUX.2 klein 4B (Local GPU)` (`$0 local`, zero API key).
  - AI Studio shows `SKIN EDITOR (LOCAL · $0)`.
  - Expand pickers (Step 1, Step 3, AI Studio, Batch) show `Local FLUX.2 Klein Expand (free, GPU)`.
  - Batch mode includes optional `selfie_skin_local` (OFF by default).
  - DeAI strength dropdown includes `DeAI-Denoise` (`atadenoise + bm3d`), and `scripts/denoise_atadn_bm3d.command` runs standalone on macOS (requires `brew install ffmpeg`).
- Launch the `selfie-gen-ultimate` GUI with its macOS launcher.
