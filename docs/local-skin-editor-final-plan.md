# Final plan: Local Skin Editor (a free, local Enhancor-style skin engine)

Status: plan only. No code yet.
Date: 2026-11-30.
This file replaces `enhancor-skin-plan-ultimate.md`, Claude Code's `docs/enhancor-skin-plan.md` and Neon's `enhancor_mode_plan.md`.
Merged from: both agent plans, the Claude review, the Google review and its addendum.

---

## 0. Rules for the agent

1. Goal in one line: **do what Enhancor's Skin Editor and Portrait Upscaler do, on this PC, for free.**
2. **No paid API and no cloud API.** No Enhancor API, no fal, no Replicate, no image uploads. The app's existing Enhancor key is irrelevant here.
3. Restate the goal before writing code and check it against rule 1.
4. Where this file and an earlier plan disagree, this file wins.
5. Ask before creating any GitHub repo.
6. No product code before the user has picked engines from the phase 0 report.
7. Every number marked "start value" is a guess. Phase 0 calibrates it by eye.

## 1. Goal and non-goals

Goal: one local engine, three front ends.
1. Engine service + CLI in its own folder.
2. A new "SKIN EDITOR (LOCAL)" section in selfie-gen-ultimate's AI Studio (Tk).
3. A standalone web app and an Electron shell, both served by the engine.

Non-goals:
- Naturalify is not touched.
- No hosted service. Everything binds to localhost.
- No custom LoRA training in this plan.

## 2. How Enhancor works (evidence)

1. Enhancor's own ComfyUI template (`sirioberati/Enhancor-Skin-Fix-Experimental-Workflow`): "masked sampling, guided CFG, controlled denoise, and upscale refinement", denoise 0.30 to 0.35, CFG 0.7 to 2.0, 30 steps, plus a private custom skin LoRA. The repo forbids reusing the file. We use the method, not the file.
2. Its 19 "Keep Certain Areas Unchanged" toggles are the 19 CelebAMask-HQ face-parsing classes. So the mask comes from a BiSeNet-style parser.
3. Video 09:28: it separates frequency layers, adds pores and fine texture, and adjusts lighting and reflections on the skin.
4. Video 08:24 and the app toggle: it crops to the face first.
5. The `Felox/restore_skin` LoRA uses the same high-pass-only idea, and its author reports pixel shift from FLUX 2 Klein in img2img. So alignment is mandatory.

## 3. Architecture

```
F:\claude\local-enhancor\          own folder, own git repo, own uv venv
  engine/
    settings.py    ONE pydantic model for every control. CLI, HTTP and Tk keys all map to it here.
    core.py        crop math, masks, 3-band split, delta paste-back (numpy + cv2 only, no torch)
    parse.py       BiSeNet ResNet18 ONNX on onnxruntime
    align.py       bounded ECC alignment
    diffuse.py     one adapter class per engine, lazy torch import
    pipeline.py    enhance() and recomposite(), with the cache
    upscale.py     spandrel models, tiled
    models.py      download manager, SHA-256 pins, storage check
    server.py      FastAPI + uvicorn on 127.0.0.1:8742
    cli.py         python -m engine run|serve|download
  web/             single-page UI in the Enhancor layout
  electron/        thin shell
  bakeoff/         phase 0 script and HTML report
```

Folder name: `local-enhancor` is a working name. If the app is ever shared, its public name must not use Enhancor's brand.

Rules:
- **selfie-gen-ultimate gets zero new pip dependencies.** Its numpy<2, TensorFlow 2.16.2 and uv.lock stay untouched. It talks to the engine over loopback HTTP only.
- The engine never imports from selfie-gen and never reads or writes `kling_config.json`. An import-boundary test enforces this. (The parked port shared that file and rewrote the Tk app's settings.)
- **Storage check at startup:** resolve `os.path.realpath` of the model folder and `HF_HOME`. Confirm they sit on physical volume F: with enough free space. The logs show both `C:\claude` and `F:\claude` for the same project, which suggests a junction. Never let weights or temp files land on C:.
- **One GPU worker.** All model work runs on a single worker thread behind a job queue. HTTP handlers never touch the GPU directly.
- **VRAM hygiene:** unload the model after 300 s idle (configurable). `POST /v1/unload` frees it at once. selfie-gen calls that before its own GPU jobs.
- Why FastAPI: pydantic validates the settings model and generates the schema for free. Warm-run speed comes from keeping the model loaded, not from the web framework.

### 3.1 HTTP contract v1 (freeze this before any client work)

Every request needs the per-launch token header. The server binds to 127.0.0.1 only.

| Endpoint | Purpose |
|---|---|
| `GET /v1/health` | Version, engine loaded or not, VRAM in use |
| `GET /v1/defaults` | The settings schema and defaults. Clients read defaults from here, never from literals. |
| `GET /v1/models`, `POST /v1/models/download` | Status and explicit download with progress |
| `POST /v1/enhance` | Starts a job. Input is a local file path (Tk) or an upload (web). Returns a job id. |
| `GET /v1/jobs/{id}` | Progress, result path, error as JSON |
| `POST /v1/recomposite` | Re-runs the numpy steps from the cache. Synchronous, target under 200 ms. |
| `POST /v1/upscale` | Starts an upscale job |
| `POST /v1/unload` | Frees VRAM |

If two agents build in parallel, this table and `settings.py` are written and committed first. Neither agent changes them without the user's OK.

## 4. Pipeline

Notation: `o` is the original crop and `e` is the diffused crop, both at working size S, in float32. `G(x, s)` is a Gaussian blur with sigma s.

1. **Detect and crop** (toggle, default on). Largest face via insightface with an OpenCV fallback. Square crop at 1.65x the face box, clamped to the image. No face with the toggle on: refuse with one clear message. Toggle off: the whole image is the crop. That mode is labeled experimental until phase 8, because BiSeNet only parses faces.
2. **Working size S.** Start value: 1024 if the native crop is 1024 px or smaller, else `min(native, 1536)` rounded down to a multiple of 16. A small S on a large face makes pores too coarse once the result scales back up. Phase 0 measures what each engine can afford.
3. **Parse `o`** with BiSeNet ResNet18 ONNX (`yakhyo/face-parsing`, about 43 MB, MIT, SHA-256 pinned). Use the ONNX file on onnxruntime directly, not the `uniface` package.
4. **Diffuse** the full crop with img2img, not inpaint. Strength, start value: `clip(0.10 + 0.10 x realism + (0.08 if heavy), 0.10, 0.55)`. Reason: the video recommends realism near 2.0, and Enhancor's template says denoise 0.30, so 2.0 maps to 0.30. Prompt: "raw unretouched portrait photo, natural skin micro-texture, visible pores, fine vellus hair, subtle skin imperfections". Extra words go in Advanced.
5. **Align** `e` to `o` with bounded `cv2.findTransformECC` (translation or euclidean) on low-pass grayscale. Clamp the shift to 0.4% of S (about 4 px at 1024). On low correlation, fall back to identity and log it.
6. **Parse the aligned `e`** as well. This costs about 0.2 s.
7. **Cache** `e` aligned, both parse maps and the crop box, keyed by (image sha256, crop box, S, engine, mode, strength, seed, prompt, LoRA id).
8. **Edit mask.** For every class the user keeps: `locked = locked_o | locked_e`. Dilate by 0.5% of S. `mask = 1 - locked`, multiplied by a border falloff so it reaches exactly 0 at the crop edge. Feather with a Gaussian of 1.0% of S, then force the dilated locked area and the crop edge back to exactly 0.
9. **3-band delta.** `sm = 0.003 x S`, `sM = 0.012 x S` (start values).
   - `micro_o = o - G(o, sm)` and `micro_e = e - G(e, sm)`
   - `meso_o = G(o, sm) - G(o, sM)` and `meso_e = G(e, sm) - G(e, sM)`
   - The macro band (color, shading, face shape) is never touched. This is the tone lock, and it avoids the PR #172 washed-out failure.
   - Texture slider `t` in 0 to 1, with `t0 = 0.37`:
     - `a = min(1, t / t0)`
     - `g = 1` when `t <= t0`, else `1 + 0.5 x (t - t0) / (1 - t0)`, so the top of the slider is 1.5x
   - `w = 0.12` in Standard, `0.35` in Heavy (start values). This band carries the change in how light reflects off the skin.
   - `delta = a x [ w x (meso_e - meso_o) + (g x micro_e - micro_o) ]`
   - At `t = 0`, `delta` is exactly zero by construction.
10. **Delta paste-back at native resolution.** Resize `delta` to the native crop size with `INTER_CUBIC`. Resize `mask` with `INTER_LINEAR` and clip it to 0..1, because cubic overshoots on masks. `out = clip(round(orig_native + mask_native x delta_native), 0, 255)`. The native pixels are never resampled, so eyelashes, brows and grain outside the edit stay sharp. Write a lossless PNG.

Steps 8 to 10 are numpy. **Texture, Keep toggles and Show mask preview live from the cache through `/v1/recomposite`.** Realism, Mode, crop, seed and engine changes re-run step 4. On Enhancor every change costs credits.

Correction to the Google draft: its micro formula applied the slider twice (`texture_gain = t / 0.37` inside a lerp that was also weighted by `t / 0.37`), and it said 1.0 gives 1.6x while `1 / 0.37` is 2.7x. Use the formula in step 9.

## 5. Controls (match the Enhancor app)

| Control | Range, default | Drives | Re-runs model? |
|---|---|---|---|
| Tab switch: Skin Editor / Portrait Upscaler | | | |
| Face Detection & Cropping (Recommended) | on | Step 1 | Yes |
| Enhancement Mode: Standard / Heavy | Standard | Strength +0.08 and meso weight | Yes |
| Skin Texture Adjuster, Smooth to Detailed | 0 to 1, 0.37 | `t` in step 9 | No, live |
| Skin Realism Level, Stylized to Realistic | 0 to 5, 1.3 | Strength in step 4 | Yes |
| Keep Certain Areas Unchanged | 19 toggles | Step 8 | No, live |
| Est. time + output W x H | | Replaces "Cost: N credits" | |
| Enhance Skin, Help, Reset | | | |

Keep grid, same columns and labels as the app:

| FACE | EYES | HEAD | BODY |
|---|---|---|---|
| Skin (`skin`) | Eye General (`eye_g`) | Hair (`hair`) | Neck (`neck`) |
| Nose (`nose`) | Left Eye (`l_eye`) | Hat (`hat`) | Neck Line (`neck_l`) |
| Mouth (`mouth`) | Right Eye (`r_eye`) | Left Ear (`l_ear`) | Clothing (`cloth`) |
| Upper Lip (`u_lip`) | Left Brow (`l_brow`) | Right Ear (`r_ear`) | Background (`background`) |
| Lower Lip (`l_lip`) | Right Brow (`r_brow`) | Earring (`ear_r`) | |

- Default: 5 selected (Mouth, Upper Lip, Lower Lip, Left Eye, Right Eye), with the "N selected" counter and "Reset all".
- Extras: Show mask overlay, a model status row with an explicit Download button, a Free VRAM button, and a collapsed Advanced section (seed, extra prompt words, LoRA file and weight, engine picker).
- Result panel: before and after with a drag compare slider and zoom.
- Running again on an output with the eyes unlocked must work (video 10:33).

## 6. Engines and the phase 0 bake-off

All local, all free to run.

| # | Engine | License | Notes |
|---|---|---|---|
| 1 | RealVisXL V5.0 (SDXL, FP16) | OpenRAIL++-M, verify the file | Fast baseline. The only practical Mac option. |
| 2 | FLUX.2 klein 4B | Apache 2.0 | BFL states about 13 GB VRAM. Editing-native. Expect pixel shift, which step 5 handles. |
| 3 | Z-Image Turbo, 8-bit | Apache 2.0 | `num_inference_steps = ceil(8 / strength)`, or img2img runs too few real steps. |
| 4 | FLUX.1-dev GGUF Q8_0 + FluxRealSkin v2 LoRA | Non-commercial, gated (free HF token) | The community skin setup. |

Stage A, engine choice:
- 6 to 10 plastic-skin faces from `F:\Downloads\Telegram Desktop\DLs\`.
- Per engine and face: realism 0.5, 1.3, 3.0 in Standard and Heavy. That is 6 model runs. Texture 0.2, 0.37 and 0.7 render from the cache at no cost.
- One self-contained HTML report: before, after, 200% cheek crop, 200% eye and lip edge crop (to catch ghosting), identity score, cold and warm seconds, peak VRAM.
- Optional reference column: Enhancor web outputs for the same faces, saved by hand by the user. Evaluation only.
- The user picks by eye. Numbers break ties. Keep at most 2 engines (one quality, one fast).

Stage B, only if engine 4 wins: compare NF4 against GGUF Q8_0 for that engine. This is a quantization question, so it does not belong in stage A.

Stage C: calibrate `sm`, `sM`, `w`, the strength map and S on the winning engine.

## 7. Portrait Upscaler tab

- spandrel loads `4x-ClearRealityV1` and `1x-ITF-SkinDiffDetail-Lite-v1`. Run tiled.
- Fast: 1x skin detail, then 4x, resized to the chosen 2K or 4K target.
- Professional: Fast, then a tiled 0.15 strength detail pass with the chosen engine, with eyes and lips locked through the same mask code.
- Check each model file's license before bundling.

## 8. Dependencies and models

- Engine venv via uv: torch (CUDA 12.8 wheel), diffusers, transformers, accelerate, safetensors, onnxruntime, opencv-python, spandrel, fastapi, uvicorn, pydantic. Add gguf or bitsandbytes only if engine 4 survives.
- Run the supply-chain scanners before committing the lockfile.
- First use of any model is an explicit Download step with size and progress. Enhance Skin never starts a large download by itself.
- Engine 4 needs a free HF token once, or weights placed by hand in the models folder.
- selfie-gen's frozen PyInstaller exe does not bundle the engine. The section shows "Engine not installed" with setup steps.

## 9. selfie-gen-ultimate work

- **PR 0, standalone:** fix `_set_busy` in `ai_studio_tab.py` so it disables every section's run button from one registry list. Today it misses Naturalify and Two Tensors.
- New mixin `kling_gui/tabs/ai_studio_skin.py`. `ai_studio_tab.py` is already 2293 lines.
- Add `"skin"` to `_SECTIONS`. Config keys `ai_studio_skin_*`, one per control.
- HTTP client to the engine. If the engine is not running, start it with the engine venv's python through the `automation.rppg.stream_subprocess_with_timeout` pattern. Kill the process tree on quit only if selfie-gen started it.
- Keep grid: measure with `winfo_reqwidth()` at 200% scaling in a DPI-aware process. If 4 columns do not fit, stack the 4 groups 2 x 2. No label wraps or clips.
- The run button text never changes during a run.
- Output: `<stem>-skin<N>.png` sibling, added to the carousel, identity score shown as information only.
- Call `/v1/unload` before any local GPU video job.

## 10. Web app and Electron

- Web UI served by the engine, in the Enhancor layout.
- Electron: spawn the server, poll until it answers (60 s cold budget), load the page, kill the tree on quit. Copy this logic from `origin/port-v4.53` `electron/main.js`. Copy, do not import.
- First-run setup in Electron: create the venv, install, offer the model download, all with progress.
- Windows first. macOS later with engine 1 only.

## 11. Tests

No test loads a diffusion model. A fake engine stands in.

- **Texture 0 returns the native input bit for bit, inside and outside the mask.**
- **Locked areas and everything outside the crop are bit-identical at any setting.**
- The macro band of the output matches the original within tolerance inside the mask.
- Each Keep toggle adds or removes exactly its class. The union mask covers a locked class that moved in the diffused parse.
- Alignment: a synthetic 2 px shift is recovered, a shift over the clamp is rejected, low correlation falls back to identity.
- Delta paste-back: a 2000 px native crop keeps its native sharpness outside the edit (compare the Laplacian variance against the input).
- Crop math round-trips on odd sizes and faces at the image edge.
- Cache: Texture and Keep changes do not call the engine. Realism, Mode, seed and crop changes do.
- `/v1/recomposite` returns in under 200 ms on a cached 1024 crop.
- Import boundary. Missing token gives 401. Bad input gives a JSON error, not a traceback.
- Idle unload returns VRAM to baseline. `/v1/unload` does the same at once.
- Server lifecycle: no orphan process after selfie-gen quits, and a server that was already running survives.
- Storage check fails loudly if the model folder resolves to C:.
- AI Studio: `"skin"` in `_SECTIONS`, config round-trips, `_set_busy(True)` disables every run button, HTTP is mocked.
- Each regression test fails with its fix removed and passes with it restored.

Measure before each PR: cold and warm seconds, peak VRAM, C: free space and `%TEMP%` folder count before and after 5 runs.

## 12. Phases

| Phase | Scope | Repo | Size |
|---|---|---|---|
| PR 0 | `_set_busy` fix | selfie-gen | 1 to 2 hours |
| 0 | Bake-off stages A to C. The user picks engines. | engine | About 1 day with downloads |
| 1 | `settings.py`, HTTP contract, core, parse, align, diffuse, pipeline + cache, CLI, tests | engine | About 2 days |
| 2 | FastAPI server, job queue, token, idle unload, model manager | engine | About 1 day |
| 3 | AI Studio section | selfie-gen | About 1 day |
| 4 | Web UI with live Texture and Keep preview | engine | About 1.5 days |
| 5 | Electron shell and first-run setup, Windows | engine | About 1.5 days |
| 6 | Portrait Upscaler tab | engine | About 1 day |
| 7 | Batch and CLI step `selfie_skin_local`, ships off (GUI/CLI parity mandate) | selfie-gen | About 1 day |
| 8 | Body mode: tiled processing and a body-skin parser | engine | Later |

Suggested split if two agents build it: Claude Code takes the selfie-gen rows (PR 0, 3, 7), because its launcher, hooks and repo memory already cover that repo. The engine rows can go to either agent. Phase 3 can start as soon as phase 1 has frozen section 3.1.

## 13. Decisions for the user (recommended default in bold)

1. License policy: **personal use now, so all four engines are tested.** If the app is ever shared or sold, it ships engines 1 to 3 only, and engine 4 becomes bring-your-own-weights.
2. One agent or two: **one agent is simpler.** Two agents is faster only if section 3.1 is frozen first.
3. Enhancor reference column in the bake-off: yes or no.
4. Platforms: **Windows first.**
5. Public app name.

## 14. Out of scope

- Any cloud API call.
- Any change to Naturalify.
- Enhancor's Character Consistency tab and other generators.
- Training a custom skin LoRA. Later project, with the bake-off faces as the eval set.

## 15. History and lessons

- PR #172 built a de-AI skin pass with a paid prompt edit, a tone-curve LUT and a box mask. PR #194 deleted it for a flat, washed look. This plan has no tone curve, uses a parser mask, and never touches the macro band.
- 2026-11-30: both agents first planned around the Enhancor API. "Do what X does, myself" means rebuild X's method locally.
- The parked port (`origin/port-v4.53`) shared `kling_config.json` and rewrote the Tk app's settings. The engine keeps its own.
