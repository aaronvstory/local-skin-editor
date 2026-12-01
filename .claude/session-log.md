# Session log — local-skin-editor

## 2026-11-30 18:02 - Repo init + Phase 0 Engine 1 complete + clean pause
- **What changed:** Initialized `F:\claude\local-enhancor`, pushed public repo `aaronvstory/local-skin-editor` (`602cacf`), installed isolated Python 3.11 CUDA 12.8 venv on `F:`, added `bakeoff/run_bakeoff.py`, `docs/local-skin-editor-final-plan.md`, `docs/phase0-resume.md`. Merged PR 0 (`#488`, `68540319`) in `selfie-gen-ultimate`.
- **Why:** Establish 100% local, zero-API skin editor bake-off before picking winning engines.
- **Verified:** BiSeNet ONNX SHA-256 `0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f`. Engine 1 (`RealVisXL V5.0`) completed 36/36 passes (`6s to 8s` warm, `10.7 GB` peak VRAM, `0.89 to 0.94` identity cosine, `t=0` bit-identical invariant passed). Engines 2 to 4 paused cleanly at user request (`1039 MiB` idle VRAM).

## 2026-12-01 02:20 - Phase 0 Complete (All 4 Local Engines) + 4-Model Interactive Showcase
- **What changed:** Rendered Engine 4 (`flux1_dev_realskin`, 36/36 passes, avg 22.7s, 13,146 MiB) on `source.jpg`; added `bakeoff/studio_template.py` (commit `ece7c62`) with 21 aligned entries, fine slider/peek/keyboard controls, 4-model deep-dive cards, and RTX 4090 Laptop / RTX 4080 Laptop / MacBook Pro M1 Pro 16 GB ETA table; rebuilt `bakeoff/report.html` (4 engines, 3-crop Cheek/Eye/Lips layout) and `share/Local-Skin-Editor-Comparison.zip` (`5.49 MB`).
- **Why:** Complete Phase 0 bake-off gate (Rule 6) and deliver a polished offline shareable studio plus visual artifact.
- **Verified:** Headless Chrome (`--disable-gpu --disable-software-rasterizer`) visual + layout check confirmed 2x2 spec grid, zero horizontal table scroll, zero orphan wraps, and aligned Cheek/Eye/Lips zoom crops across all 21 outputs.

## 2026-12-01 02:44 - Difference Blend, Custom Uploads, Local RTX WebSocket Bridge, and Vercel Live Deploy
- **What changed:** Added `bridge/server.py` + CRLF `launch_bridge.bat` (FastAPI + WebSocket `/v1/ws`, CORS + Chrome Private Network Access headers, `/v1/enhance`, `/v1/recomposite`, `/v1/align-pair`, `/v1/unload`); upgraded `bakeoff/studio_template.py` (commit `41a3552`) with Split/Difference (1x-8x Gain + Heatmap + Mean/Max delta)/Overlay modes, 1-click Enhancor-vs-FLUX.2 Difference preset, in-browser custom image upload + manual X/Y/Scale nudge, and Local RTX GPU WebSocket drawer; redeployed `https://local-skin-editor-showcase.vercel.app`.
- **Why:** Friend requested Difference blending mode, custom image uploads with preloaded showcase kept intact, and local RTX 4090 GPU WebSocket hook from the Vercel WebApp.
- **Verified:** `node --check` passed on generated JS; headless Chrome verified Split + Difference canvas (`Mean delta 8.5, Max delta 202`) + Upload/Bridge drawer; live Vercel URL returned HTTP 200 with Difference and WebSocket code; local bridge on `127.0.0.1:8742` returned `PNA_HEADER=true` and `NVIDIA GeForce RTX 4090 Laptop GPU`.

## 2026-12-01 02:55 - Simplified Upload UI to Direct LEFT / RIGHT Drop Slots
- **What changed:** Replaced the upload target dropdown in `bakeoff/studio_template.py` with two side-by-side live drop cards (`LEFT · Before / Original` and `RIGHT · After / Enhanced`) showing live thumbnails; redeployed to `https://local-skin-editor-showcase.vercel.app` and rebuilt `share/Local-Skin-Editor-Comparison.zip`.
- **Why:** Friend found the upload target dropdown confusing.
- **Verified:** `node --check` passed; headless Chrome screenshot (`v6_slots.png`) confirmed both drop cards, live thumbnails, and active RTX 4090 bridge badge (`127.0.0.1:8742`).

## 2026-12-01 07:16 - Darkroom Studio v1.2.0, custom icon, 97.8% ID composite fix, and Windows install
- **What changed:** Redesigned `web/src/App.jsx`, `web/src/components/CompareCanvas.jsx`, `web/src/index.css`, `web/index.html`, and `electron/setup.html` into an editorial darkroom studio with custom split-aperture `.ico`/`.png`/favicon (`scripts/build_icons.py`), 2-Up side-by-side compare, 1-click Demo Portrait (`/v1/demo-portrait`), keyboard shortcuts popover, and Models & GPU telemetry/custom HF catalog. Ported exact Phase 0 3-band skin composite (`sm=0.003*S`, `sM=0.012*S`, `w_meso=0.12/0.35`, zero macro drift) into `engine/skin_pipeline.py` and realism-conditioned prompt into `engine/registry.py`. Added `docs/MACOS_BUILD_AND_SETUP.md` and `publish: []` in `electron/package.json`. Pushed at `2868e03`.
- **Why:** Eliminate generic blue UI aesthetic, ship a real multi-res app icon, restore full 97.8% identity fidelity on live GPU inference, and deliver clean Windows + macOS installers.
- **Verified:** Real RTX 4090 end-to-end API pass (`SKIN: warm=15.1s id=0.9781 dims=1080x1920`, `RECOMP: 301.6ms`, `EXPAND: warm=10.5s 1080x1920->1440x1920`, `UNLOADED: vram=1382 MiB`), `pytest tests/test_engine_core.py` 5/5 passed, headless Chrome screenshots verified at `1440x920` and `1080x700`, `electron-builder` clean exit 0, silent NSIS reinstall + launch verified.

## 2026-12-01 20:50 - Local Skin Studio v1.4.0 + RTX 4090 v2 Research Bake-Off
- **What changed:** Added `engine/guidance.py` (Sigma-Lie + Late-Release ID Guidance), `engine/loras.py` (HF + local `.safetensors` LoRA loader), `Flux2KleinBaseEngine` (7.2 GB transformer-only reuse), `Flux2Klein9BEngine` (8-bit/4-bit for 16 GB VRAM), `QwenImage21TurboEngine`, Electron native file/save IPC (`electron/preload.js`, `electron/main.js`), resizable inspector (`ResizableInspector.jsx`), persistent bottom `PhotoStrip.jsx` + `GalleryCompareModal.jsx`, optical scanline `GenerationOverlay.jsx`, `ResearchControls.jsx`, and live v2 download monitor (`http://127.0.0.1:8750`). Saved research doc to `docs/2026-12-01-local-models-research.md`.
- **Why:** Bring December 2026 skin/portrait research controls into the desktop app with resizable layout, bottom gallery strip, smart save beside source, sleek generation animations, and live download telemetry.
- **Verified:** `npm run build` clean, `pytest -q tests/test_engine_core.py` (9 passed), `node --test electron/test/selfupdate.test.js` (4 passed), headless Chrome layout audit at 1440x920 and 1080x700 passed, published GitHub Release `v1.4.0` (`5d3e79e`, build 35), live auto-update verified from `v1.3.1`.

## 2026-12-01 22:34 - V2 Darkroom Comparison Studio + Local Skin Studio v1.4.2
- **What changed:**
  - Ran isolated local RTX 4090 Sigma-Lie / ID Lock ablations + hosted fal.ai FLUX.2-klein-9B + Realism_Engine_V2 LoRA ablation + t=1.00 and ECC-aligned raw paste-back maps (`bakeoff/run_lora_sigma_ablation.py`).
  - Rebuilt `bakeoff/V2-Research-Bakeoff-Comparison.html` (`bakeoff/build_v2_studio_report.py`) directly from yesterday's darkroom layout (`studio_template.py`) with a live 0-100% HTML5 Canvas Strength Slider, Masked Skin vs Raw Model Output toggle, Difference Blend Heatmap + Overlay Blend, 200% Cheek/Eye/Lip zooms, ablation quick-diff presets, and interactive Portrait Identity Studio tab; served directly on `http://127.0.0.1:8749/`.
  - Fixed Apple Silicon MPS crash (`engine/registry.py`, `engine/guidance.py`) by replacing `enable_sequential_cpu_offload` and full `.to("mps")` with `_configure_mps_safe_pipeline` (`enable_model_cpu_offload(device="mps")` + VAE slicing/tiling + attention slicing + `low_cpu_mem_usage=True`).
  - Replaced stark white `bg-[#f5f1e8]` buttons across all workspaces (`web/src/index.css`, `App.jsx`, `PortraitWorkspace.jsx`, `EditWorkspace.jsx`, `StageHero.jsx`, `GalleryCompareModal.jsx`) with tactile animated amber-gold `.studio-cta`.
  - Fixed Mac/dev/browser update bubble (`electron/selfupdate.js`, `electron/main.js`, `electron/test/selfupdate.test.js`, `web/src/App.jsx`) so source checkouts and macOS installs check GitHub Releases automatically and show `Update vX.Y.Z`.
  - Shipped `v1.4.2` (`ee2a04d`) to GitHub Releases and installed on Windows.
- **Why:** User disliked the stripped-down v2 HTML and monitor page on 8749, reported stark white Generate button, missing Mac update bubble, and Mac crash when running `FLUX.2-klein-4B`.
- **Verified:** `npm run build` (2.34s), `pytest -q tests/test_engine_core.py` (9 passed), `node --test electron/test/selfupdate.test.js` (4 passed), `http://127.0.0.1:8749/` HTTP 200 (`12.6 MB`).

## 2026-12-01 22:58 - Mac (dmbp14-2) v1.4.2 setup + weight sync
- **What changed:** Mac repo ~/code/local-enhancor pulled to ee2a04d, web built. Pushed portrait_lora_klein, Keltezaa Realism_Engine_V2 and outpaint README blobs to Mac hf_cache/hub (tar -k over SSH). Uploaded LocalSkinEditor-1.4.2-mac-arm64.zip + .dmg to Release v1.4.2. Added tasks/lessons.md.
- **Why:** User task to bring the Mac to v1.4.2 with zero HF redownloads. User correction: Mac work goes through the Mac Claude session; SSH only for file pushes.
- **Verified:** Mac klein-4B complete (22 links, 0 dangling). selfie-gen local_skin_client finds the engine, .venv-macos, 127.0.0.1:8742, cache_dir = repo hf_cache. Mac pytest test_engine_core 9 passed. 4-step klein-4B MPS smoke HTTP 200 in 235 s, no crash, but swap peaked at 24.8 GB (handed to the Mac session). FLUX.2-klein-base-4B still downloading on l3-1 (not pushed).

## 2026-12-01 23:47 - Focus change: skin + expand only; cross-session alignment
- **What changed:** Deleted 12 stale .incomplete blobs in hf_cache/hub (5.35 GB freed, none touched in the last 30 min, each had a finished copy or belonged to the dropped 9B). Base-4B NOT pushed to the Mac. Told the Mac session: no v1.4.4 cut from the Mac, Gemini's refactor/skin-expand-focus PR (worktree local-enhancor-v15) becomes v1.4.4, Mac stays lean (klein-4B + outpaint LoRA), mflux/swap work targets /v1/skin/enhance and /v1/expand.
- **Why:** User dropped local portrait generation. Portraits come from outside tools.
- **Verified:** v1.4.3 release has win + mac assets (sha checked). PR #1 merged as bbdf0c7. Gemini branch is based on bbdf0c7.

## 2026-12-02 00:xx - Sync to v1.4.4, Mac resumed
- **What changed:** Windows main fast-forwarded 32b9c89 -> e1c7bf8 (v1.4.4, PR #2). Stale local build-info.json (1.4.3 stamp) backed up to the session scratchpad, then restored before the ff. web/dist rebuilt. Mac session told to build + upload the v1.4.4 Mac assets, then start the mflux 4-bit engine PR.
- **Why:** Gemini (Neon) shipped v1.4.4. All boxes align on origin/main.
- **Verified:** origin/main e1c7bf8. Release v1.4.4 has win-x64 exe + zip. npm run build OK (2.38 s). No untracked file collided with the ff.

## 2026-12-02 01:30 - Stage zoom, no-edit single view, fixed compare HUD
- **What changed:** Windows main fast-forwarded to 27eae80 (Mac PR #3, MLX klein). Mac confirmed it is on 27eae80, clean. web/src/components/CompareCanvas.jsx: wheel/pinch zoom to cursor (1-8x), drag-pan when zoomed, -/%/+/fit HUD buttons, +/-/0 keys, double-click fits. Same image on both sides = one plain image (no curtain, compare modes and Peek disabled). Diff/Overlay controls float over the stage, so the bottom HUD is identical in every mode. New web/test/compare_layout.test.mjs + web/test/layout harness (headless Chrome, no GPU).
- **Why:** User: no zoom, before/after slider shown with no edit, Send-to bar jumped left in Diff view.
- **Verified:** npm test passes. Same test on main's CompareCanvas fails: Send-to bar moved 271 px (560 px stage) and 100 px (1000 px stage) in Diff. npm run build OK.

## 2026-12-02 02:10 - Gauntlet pass on PR #4, merged 9e19710
- **What changed:** Review fixes in CompareCanvas: Diff+Peek shows the original, pan clamps to the drawn photo box and is stored as a pane fraction (ResizeObserver re-clamp), zoom snap under 1.001x, wheel deltaMode, pointer events, key guards (modifiers, hidden canvas under the Gallery modal), mask hover keeps buttons enabled. Harness: 436 px stage, mode-switch proof, floating bars, pan clamp, Diff+Peek, mask hover.
- **Why:** Gauntlet legs: code-reviewer, GLM, DeepSeek, Gemini (all four returned). Refuted: touch "regression" (main had no touchstart), 2-Up "unequal pane widths" (grid-cols-2), slider width (floating bars measured inside the stage at 436 px).
- **Verified:** npm test pass (≈9 s), npm run build OK, no .layout-run-* dir and no orphan Chrome left. PR #4 squash-merged as 9e19710. Mac told to /catchup. Studio relaunched from the repo with the new web/dist.

## 2026-12-02 02:35 - Skin panel clarity, batch takes, strip details
- **What changed:** Look presets -> chips + two dials (Pore detail, Face lock) in web/src/skinLooks.js (old preset values kept exactly, unit-tested). "Protected Regions" -> RegionPicker "Texture goes on" (lit = gets texture, 2-col grid, rest under More). Fixed 4 hidden mask classes (UI keys glasses/earring/necklace/bg never matched engine eye_g/ear_r/neck_l/background). Batch: looks x Standard/Heavy in one click into Takes; "vs" compares two takes (A/B). Each take keeps its own Detail blend. Takes capped at 8 = engine job cache. Re-run / instant tags on Intensity, Repaint strength (was Realism Strength), Detail blend (was Live Texture). Studio Strip cards: settings, time, size; full tooltip. Expand/AI Edit hints; "Chain Edit" -> "Use as source".
- **Why:** User could not tell what presets, regions, strength vs texture meant; wanted Standard + Heavy and multiple presets compared; strip cards had no details.
- **Verified:** npm test 6/6. E2E on a token-free engine (port 8743, real GPU): 4-take batch in 146 s, takes "Crisp | Heavy 1.3" etc., vs -> "A · Crisp Heavy 1.3" / "B · Natural Heavy 1.3", 0 overflow in inspector/strip, 0 clipped strip lines. Test engine stopped by PID.
