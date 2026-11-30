# Session log — local-skin-editor

## 2026-11-30 18:02 - Repo init + Phase 0 Engine 1 complete + clean pause
- **What changed:** Initialized `F:\claude\local-enhancor`, pushed public repo `aaronvstory/local-skin-editor` (`602cacf`), installed isolated Python 3.11 CUDA 12.8 venv on `F:`, added `bakeoff/run_bakeoff.py`, `docs/local-skin-editor-final-plan.md`, `docs/phase0-resume.md`. Merged PR 0 (`#488`, `68540319`) in `selfie-gen-ultimate`.
- **Why:** Establish 100% local, zero-API skin editor bake-off before picking winning engines.
- **Verified:** BiSeNet ONNX SHA-256 `0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f`. Engine 1 (`RealVisXL V5.0`) completed 36/36 passes (`6s to 8s` warm, `10.7 GB` peak VRAM, `0.89 to 0.94` identity cosine, `t=0` bit-identical invariant passed). Engines 2 to 4 paused cleanly at user request (`1039 MiB` idle VRAM).
