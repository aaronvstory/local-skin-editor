# selfie-gen-ultimate: Local Model Research for Reference Selfies, Skin Realism and Outpainting (December 2026)

*Saved for ongoing reference and A/B testing (`2026-12-01`).*

Bottom line: no local model in December 2026 has been shown to reach Nano Banana-level identity (>75% buffalo_l) from a single reference photo. The best bet is to keep FLUX.2-klein-4B as the shippable baseline. For identity, A/B two upgrades: FLUX.2-klein-9B (FP8/GGUF, non-commercial) and Qwen-Image-Edit-2511 + Lightning (Apache 2.0). A third candidate is the brand-new Qwen-Image-2.1 (research-only license). The biggest lever is probably still a short per-subject LoRA, not a bigger base model. For skin, the best payoff comes from moving the existing Klein-4B skin pass onto the undistilled Klein base model. That gives a "sigma-lie" (Detail Daemon-style) trick enough steps to work, plus a skin LoRA and a high-frequency-only SeedVR2 blend. For outpainting, Klein 9B now outpaints natively, but the license makes the existing Klein-4B + fal LoRA the right default for anything you share.

## TL;DR
- **Goal 1 (identity selfies):** Test FLUX.2-klein-9B FP8 + a phone-photo LoRA first, then Qwen-Image-Edit-2511 Q4_K_M/FP8 + Lightning-4step. Expect a gain of a few points of ArcFace similarity, not a jump to 75–85%. In the IdGlow paper (arXiv 2603.00607, Task 1 Direct Group Fusion, ArcFace buffalo_l), Qwen-Image-Edit-2511 scores 0.52/0.59 FaceSim vs Nano Banana Pro's 0.66/0.70 (static/dynamic). To actually close the gap you will likely need a per-subject Klein-4B LoRA bootstrapped from the one reference (feasible on 16 GB).
- **Goal 2 (Enhancor-grade skin):** Nobody has published how Enhancor works. The replicable recipe is a texture-specialised LoRA, then a low-denoise pass with a lowered model-facing sigma, then a face-masked paste-back. In plain diffusers: FLUX.2-klein-base-4B (Apache, ~20–28 steps) + a Klein skin LoRA (e.g., Portrait Engine Moss_v1) + a transformer-timestep wrapper that tells the model sigma is 3–8% lower mid-schedule. Then blend only the high-frequency band of a SeedVR2-3B pass.
- **Goal 3 (outpaint):** Keep Klein-4B + fal outpaint LoRA as the default, since it is Apache and shippable. A/B it against Klein-9B native/PixaOutpaint and Qwen-Image-Edit-2511 + the "Uncrop" LoRA. FLUX.1-Fill-dev GGUF is a dedicated masked model, but it is older, non-commercial and slower, with documented colour shifts and edge lines.

## Key Findings

1. **Three big H2-2026 releases change the picture, but none is a clean win for your use case.**
   - **Qwen-Image-2.1** (Sept 20, 2026). One 7B DiT with a Qwen3-VL 8B encoder handles both generation and editing, with up to 10 references and native 2K. It replaces the 20B Qwen-Image/Edit line. It ships under the *Qwen Research License* (non-commercial), unlike the Apache-2.0 Qwen-Image-Edit-2511.
   - **FLUX 3 Image Klein** (Oct 15, 2026): 5.6B parameters, FLUX Kommunity License. In Hacker News thread #50123580, user vunderba reports the stock ComfyUI Flux3 Klein template "produces SD 1.5 levels of half-melted faces and various other body horror," and minimaxir says it failed "my typical human test that has never failed on newer image models."
   - **FLUX.2 klein 9B** is the realistic "heavier FLUX" option: 9B transformer + Qwen3-8B text encoder. Its Hugging Face model card says it "fits in ~29GB VRAM and is accessible on NVIDIA RTX 4090 and above." Its license is non-commercial.
2. **Hard identity numbers for local models are scarce, and they sit below Nano Banana.**
   - IdGlow (arXiv 2603.00607, Task 1 Direct Group Fusion, buffalo_l FaceSim): Qwen-Image-Edit-2511 scores 0.52 (static) / 0.59 (dynamic) vs Nano Banana Pro 0.66 / 0.70. On Task 2 the gap is 0.23/0.24 vs 0.32.
   - MirrorPPR (portrait retouching, text-guided): Face Similarity is 0.463–0.501 for Qwen-Image-Edit-2511, 0.531–0.616 for FLUX.2-dev and 0.601–0.667 for Nano Banana 2.
   - PixelSmile says FLUX-Klein "performs the worst" on identity among the editors it tested (expression-editing task).
3. **Your 75–85% target depends on how you measure.** The 2026 WithEveryone paper (arXiv 2608.20336) found every baseline depends strongly on relative face size: Nano Banana 2 gains 0.016±0.003 similarity per percentage point of relative face side. Normalise face crop size before comparing local outputs to Gemini.
4. **PuLID for FLUX.2 exists but is not usable today.** ComfyUI-only (`iFayens/ComfyUI-PuLID-Flux2`); issue #22 reports untrained cross-attention layers and mismatched key names (injects nothing). Skip it.
5. **The most useful new ComfyUI trick is easy to port to diffusers.** "FLUX.2 Klein Identity Guidance" (`capitan01R/ComfyUI-Flux2Klein-Enhancer`) pulls the denoised prediction a fraction (default 0.3) toward a VAE-encoded reference latent from `start_percent 0.0` to `end_percent 0.8`, releasing the final 20% for texture refinement. Takes ~20 lines via `callback_on_step_end` in diffusers. Spatial (suits skin & edit passes).
6. **Klein 9B outpaints natively.** Draw Things and the Uncrop LoRA author agree Klein 9B outpaints cleanly without a LoRA.

## Details

### Goal 1 — Reference Photo -> Candid Smartphone Selfie

#### Ranked shortlist
- **#1 FLUX.2-klein-9B (distilled) + phone-photo LoRA + reference image**
  - Weights: `black-forest-labs/FLUX.2-klein-9B` (gated, FLUX Non-Commercial), ungated mirror `unsloth/FLUX.2-klein-9B`, GGUF `unsloth/FLUX.2-klein-9B-GGUF`, FP8 `black-forest-labs/FLUX.2-klein-9B-fp8`, KV `black-forest-labs/FLUX.2-klein-9b-kv`.
  - Diffusers: `Flux2KleinPipeline` (drop-in swap).
  - VRAM: ~29 GB BF16, ~14 GB FP8 at 1024². Fits RTX 4090 Laptop 16 GB with FP8/quant + CPU offload (~15–30s). Impractical on 16 GB M1 Pro.
  - LoRAs (Klein 9B): Phone Photography (2000-2025) Civitai 2537408 (2020 variant), Instagram Reality v2.0 Civitai 2129457, `Badnerle/FLUX.2-Klein-iPhoneStyle`.
- **#2 Qwen-Image-Edit-2511 + Lightning 4-step (Apache 2.0)**
  - `Qwen/Qwen-Image-Edit-2511` + `lightx2v/Qwen-Image-Edit-2511-Lightning` + `tlennon-ie/qwen-edit-skin` (Civitai 2097058).
  - Diffusers: `QwenImageEditPlusPipeline`. Q4_K_M ~12.8 GB (`unsloth/Qwen-Image-Edit-2511-GGUF`). ~25–50s on 4090 Laptop; ~5 min 20 s on 16 GB M1 Pro.
- **#3 Qwen-Image-2.1 / Qwen-Image-2.1-Turbo (Sept 2026, Qwen Research License)**
  - `Qwen/Qwen-Image-2.1` and `Qwen/Qwen-Image-2.1-Turbo` (8-step). Diffusers: `QwenImage21Pipeline`.
  - 7B DiT + Qwen3-VL 8B (~14.2 GB BF16 / ~7.26 GB INT8 transformer, ~15.6 GB offloaded). Up to 10 references, native 2K. Estimate ~20–60s on 4090 Laptop.
- **Per-subject LoRA lever:** Klein-4B character LoRA (8–12 views bootstrapped + ArcFace >=0.60 filtered, 900–1,500 steps, `adamw8bit`, ~30–60 min on 16 GB VRAM).

### Goal 2 — Enhancor-Grade Skin Realism

- **#1 FLUX.2-klein-base-4B (Apache 2.0) + Klein skin LoRA + sigma-lie wrapper + late-release Identity Guidance**
  - Undistilled base gives 20–28 steps so sigma-lie (`transformer.forward` timestep * `1 + factor`, factor `-0.03` to `-0.08` over 20–80% schedule) and late-release Identity Guidance (lerp toward VAE source latent up to 70–80%, release last 20–30% for pores) have real schedule headroom.
  - Skin LoRAs: Portrait Engine Moss_v1 (Civitai 2067704), Beauty skin Klein (Civitai 2432178), Lust Skin Klein (Civitai 2432047).
  - VRAM/time: ~10–15 GB offloaded, ~25–60s on RTX 4090 Laptop.
- **#2 SeedVR2-3B (Apache 2.0) high-frequency donor:** `numz/SeedVR2_comfyUI` CLI; run 3B at 1.5–2x, extract Gaussian high-pass (sigma ~1.5–3px), blend 30–50% in Lab L-channel inside skin mask only.
- **#3 Qwen-Image-Edit-2511 + `tlennon-ie/qwen-edit-skin` + Lightning:** trained specifically on blur->pores pairs; paste back via BiSeNet mask.

### Goal 3 — Generative Expand (Outpainting)
- **#1 Keep: `FLUX.2-klein-4B` + `fal/flux-2-klein-4B-outpaint-lora`** (Apache 2.0, 7–10s, works on Win + Mac).
- **#2 A/B: `FLUX.2-klein-9B` native or `Pixaroma/experimental_loras` PixaOutpaint (MIT) / Civitai 2106308 Uncrop.**
- **#3 A/B: `Qwen-Image-Edit-2511` + Uncrop LoRA v2511.**

### Licensing & Packaging Matrix

| Component | License | Ship in commercial app? | Plain diffusers? |
|---|---|---|---|
| FLUX.2-klein-4B / klein-base-4B | Apache 2.0 | Yes | Yes |
| Qwen-Image-Edit-2511 + Lightning + unsloth GGUF | Apache 2.0 | Yes | Yes |
| SeedVR2 | Apache 2.0 | Yes | CLI/ComfyUI |
| FLUX.2-klein-9B (all variants) | FLUX Non-Commercial | No | Yes |
| Qwen-Image-2.1 / Turbo | Qwen Research License | No | Yes |
| FLUX 3 Image Klein | FLUX Kommunity | Conditional | Yes (ModularPipeline) |
| FLUX.1-Fill-dev / Kontext-dev | FLUX.1-dev Non-Commercial | No | Yes |
