# CLAUDE.md

Project instructions for `local-skin-editor` (`F:\claude\local-enhancor`, junction `C:\claude\local-enhancor`).
Public GitHub repo: `https://github.com/aaronvstory/local-skin-editor`.
Sibling repo: `C:\claude\selfie-gen-ultimate`.

## Goal (Rule 1)

Do what Enhancor's Skin Editor and Portrait Upscaler do, on this PC, for free.
No paid API and no cloud API anywhere.
No Enhancor API, no fal.ai, no Replicate, and no external image uploads.

## Authoritative docs

- Full specification: `docs/local-skin-editor-final-plan.md` (replaces all earlier plans).
- Current Phase 0 pause and resume state: `docs/phase0-resume.md`.
- Session history: `.claude/session-log.md`.

## Hard rules

1. **No product code before Phase 0 engine selection.**
   - Finish the Phase 0 bake-off (`bakeoff/run_bakeoff.py`) and open `bakeoff/report.html`.
   - Wait for the user to pick winning engines by eye before building `engine/`, `web/`, `electron/`, or the AI Studio `"skin"` section.
2. **Physical volume `F:` only for weights, caches, and temp.**
   - `C:\claude` is a junction to `F:\claude`.
   - Always set `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `UV_CACHE_DIR`, `TMP`, and `TEMP` inside `F:\claude\local-enhancor\`.
   - Assert `os.path.realpath` resolves to `F:` at startup. Never write model weights or temp files to `C:`.
3. **Zero new pip dependencies in `selfie-gen-ultimate`.**
   - `local-skin-editor` uses its own isolated `uv` venv (`F:\claude\local-enhancor\.venv`, Python 3.11 + CUDA 12.8).
   - Never touch `selfie-gen-ultimate`'s `pyproject.toml`, `uv.lock`, or `kling_config.json`.
   - `selfie-gen-ultimate` connects strictly over loopback HTTP (`127.0.0.1:8742`) with a per-launch token header.
4. **First-class Windows and macOS Electron apps.**
   - User requirement: ship first-class Electron desktop apps on both Windows and macOS (macOS runs Engine 1 RealVisXL on MPS plus BiSeNet ONNX on CPU).
   - Kill the spawned Python engine process tree cleanly on quit.
5. **Public repo privacy.**
   - Never commit personal photos, real names, folder paths with names, model weights, or API tokens.
   - Local face lists live only in gitignored `bakeoff/faces.local.json`.
6. **Hardware verified on this box (`l3-1`).**
   - `NVIDIA GeForce RTX 4090 Laptop GPU` (`16,376 MiB` VRAM, driver `621.01`).
   - One GPU worker thread behind a job queue. Idle VRAM unload after 300s plus `POST /v1/unload`.
7. **Git author.**
   - Keep local git `user.email` set to the GitHub noreply address (`183355548+aaronvstory@users.noreply.github.com`) so public pushes pass `GH007`.
