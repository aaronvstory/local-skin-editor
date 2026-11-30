"""Local AI Selfie Generation Benchmark ($0 GPU) using cached models.

Tests two real selfie-gen-ultimate use cases on our RTX 4090 Laptop GPU:
  Part A — Reference-to-Selfie (Identity-Preserving, like Segmind/fal Nano Banana):
    Uses FLUX.2 klein 4B (editing-native, 4 steps, Apache 2.0) to transform a
    front reference portrait (`enhancor-samples/source.jpg`) into candid
    smartphone selfies across 3 real selfie-gen-ultimate prompts (Lived-in Kitchen,
    Parked Car Daylight, Evening Living Room), scored with InsightFace buffalo_l!
  Part B — Text-to-Selfie (Pure Candid Portrait Realism):
    Compares FLUX.2 klein 4B vs Z-Image Turbo vs RealVisXL V5.0 on identical
    unretouched smartphone selfie prompts.

Outputs an interactive darkroom HTML showcase at:
  bakeoff/Local-Selfie-Gen-Benchmark.html
"""

from __future__ import annotations

import base64
import gc
import html
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.settings import configure_hf_env, detect_device_info

configure_hf_env()

import cv2
import numpy as np
import torch
from PIL import Image

from engine.skin_pipeline import BiSeNetParser, FaceLocator

OUT_DIR = ROOT / "bakeoff" / "selfie_bench_out"
REPORT_HTML = ROOT / "bakeoff" / "Local-Selfie-Gen-Benchmark.html"
REF_PATH = ROOT / "enhancor-samples" / "source.jpg"

# Exact realistic selfie-gen-ultimate style scenarios (adapted from default_config_template.json slots 3 & 9).
REF_SCENES = [
    {
        "key": "kitchen",
        "title": "Lived-In Kitchen · Mid-Morning Daylight",
        "prompt": (
            "Edit this photo into a casual, candid smartphone selfie of the exact same man. "
            "Keep his exact facial structure, jawline, nose, eyes, eyebrows, lips, hairline, hair color, and skin tone identical. "
            "Do not beautify, smooth, or reshape his face. Unretouched matte skin with natural visible pores, subtle uneven tone, and minor redness. "
            "Wide front-facing smartphone camera selfie taken at arm's length, head slightly off-center, clear ceiling headroom above his head, both shoulders visible down to mid-chest, wearing a plain dark grey t-shirt. "
            "Standing in a lived-in home kitchen in mid-morning daylight from a side window, dishes near the sink, crumpled tea towel, coffee mug on counter. "
            "Deep depth of field with sharp focus front to back (no portrait mode bokeh), raw unedited iPhone camera look with natural grain and slightly imperfect exposure."
        ),
    },
    {
        "key": "car",
        "title": "Parked Car · Driver's Seat Daylight",
        "prompt": (
            "Edit this photo into an ultra-realistic front-facing smartphone selfie of the exact same man sitting in the driver's seat of a parked car. "
            "Strictly preserve his exact facial structure, identity, age, eyes, nose, lips, hair, and natural skin texture with visible pores and micro-imperfections. "
            "Camera held at arm's length, eye-level 24mm front camera perspective, centered head-and-shoulders framing with both shoulders visible, wearing a plain navy crew-neck t-shirt. "
            "Natural daytime sunlight entering from the passenger window casting a soft band of daylight across part of his face and shirt, clean modern car interior with beige upholstery and headrests, trees and bright sky visible in sharp focus through the rear windows. "
            "Deep depth of field, zero bokeh, no beauty filters, raw unedited smartphone photo."
        ),
    },
    {
        "key": "living_room",
        "title": "Living Room · Evening Lamp Light",
        "prompt": (
            "Edit this photo into a candid handheld smartphone selfie of the exact same man in a cluttered living room in early evening. "
            "Keep his exact facial identity, bone structure, eyes, brows, nose, mouth, hairline, and unretouched matte skin with visible pores. "
            "Wide 26mm front phone camera held at arm's length, pulled back so his head is slightly off-center with ceiling and room wall clearly visible around both shoulders, wearing a plain olive hoodie. "
            "Lit by one warm side lamp and dim overhead ceiling light, sofa with throw blanket and coffee table in sharp focus behind him. "
            "Raw amateur smartphone capture, slight shadow noise, natural imperfect auto white balance, no studio lighting, no blur."
        ),
    },
]

T2I_PROMPT = (
    "Candid unedited front-facing smartphone selfie of a 31-year-old man standing in a lived-in home kitchen in morning window light, "
    "wearing a plain grey t-shirt, camera held at arm's length, head slightly off-center with clear headroom and kitchen cabinets and coffee mug in sharp focus behind him, "
    "honest matte human skin with clearly visible pores, fine facial texture, slight uneven tone, stray hairs, raw iPhone camera photo, deep depth of field, no bokeh, no beauty filter, no airbrushing."
)


def flush_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def encode_pil_uri(im: Image.Image, max_dim: int = 1024, quality: int = 92) -> str:
    im = im.convert("RGB")
    if max(im.size) > max_dim:
        scale = max_dim / max(im.size)
        im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def extract_face_crop_uri(im: Image.Image, locator: FaceLocator, parser: BiSeNetParser) -> str:
    rgb = np.array(im.convert("RGB"))
    fbox, _ = locator.detect(rgb, parser)
    h, w = rgb.shape[:2]
    if fbox:
        x1, y1, x2, y2 = fbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        side = int(round(max(x2 - x1, y2 - y1) * 1.45))
        side = max(128, min(side, w, h))
        bx1 = int(round(max(0, min(cx - side / 2.0, w - side))))
        by1 = int(round(max(0, min(cy - side / 2.0, h - side))))
        crop = rgb[by1 : by1 + side, bx1 : bx1 + side]
    else:
        side = min(w, h)
        crop = rgb[:side, :side]
    return encode_pil_uri(Image.fromarray(crop), max_dim=480, quality=94)


def run_benchmark() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_pil = Image.open(REF_PATH).convert("RGB")
    ref_rgb = np.array(ref_pil)
    # Prepare a clean 3:4 portrait input crop for FLUX.2 klein reference conditioning
    ref_cond = ref_pil.resize((768, 1024), Image.Resampling.LANCZOS)

    parser = BiSeNetParser()
    locator = FaceLocator()

    results: Dict[str, Any] = {
        "gpu": detect_device_info(),
        "ref_uri": encode_pil_uri(ref_pil, max_dim=900),
        "ref_face_uri": extract_face_crop_uri(ref_pil, locator, parser),
        "ref_to_selfie": [],
        "text_to_selfie": [],
    }

    # --- PART A + B1: FLUX.2 klein 4B (Ref->Selfie + Text->Selfie) ---
    print("[bench] Loading FLUX.2 klein 4B...", flush=True)
    from diffusers import Flux2KleinPipeline

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()

    for idx, sc in enumerate(REF_SCENES):
        print(f"[bench] FLUX.2 klein Ref->Selfie: {sc['key']}...", flush=True)
        t0 = time.perf_counter()
        gen = torch.Generator(device="cuda").manual_seed(101 + idx)
        out = pipe(
            image=[ref_cond],
            prompt=sc["prompt"],
            width=832,
            height=1104,
            num_inference_steps=4,
            guidance_scale=1.0,
            generator=gen,
        ).images[0]
        dt = round(time.perf_counter() - t0, 1)
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0
        out_path = OUT_DIR / f"flux2_klein_ref_{sc['key']}.png"
        out.save(out_path)
        sim = locator.identity_similarity(ref_rgb, np.array(out))
        print(f"  -> {out_path.name}: {dt}s, peak={peak_mib} MiB, ID={sim}", flush=True)
        results["ref_to_selfie"].append(
            {
                "model": "FLUX.2 klein 4B",
                "license": "Apache 2.0",
                "scene_key": sc["key"],
                "scene_title": sc["title"],
                "seconds": dt,
                "peak_vram_mib": peak_mib,
                "identity_cos": sim,
                "dims": f"{out.width}x{out.height}",
                "uri": encode_pil_uri(out, max_dim=900),
                "face_uri": extract_face_crop_uri(out, locator, parser),
            }
        )

    # Pure Text-to-Selfie on FLUX.2 klein 4B
    print("[bench] FLUX.2 klein Text->Selfie...", flush=True)
    t0 = time.perf_counter()
    out_t2i = pipe(
        prompt=T2I_PROMPT,
        width=832,
        height=1104,
        num_inference_steps=4,
        guidance_scale=1.0,
        generator=torch.Generator(device="cuda").manual_seed(42),
    ).images[0]
    dt = round(time.perf_counter() - t0, 1)
    peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0
    out_t2i.save(OUT_DIR / "t2i_flux2_klein.png")
    print(f"  -> t2i_flux2_klein.png: {dt}s, peak={peak_mib} MiB", flush=True)
    results["text_to_selfie"].append(
        {
            "model": "FLUX.2 klein 4B",
            "subtitle": "4 steps · Apache 2.0 · Editing-Native",
            "seconds": dt,
            "peak_vram_mib": peak_mib,
            "supports_ref_id": True,
            "uri": encode_pil_uri(out_t2i, max_dim=900),
            "face_uri": extract_face_crop_uri(out_t2i, locator, parser),
        }
    )
    del pipe
    flush_gpu()

    # --- PART B2: Z-Image Turbo (Text->Selfie) ---
    try:
        print("[bench] Loading Z-Image Turbo...", flush=True)
        from diffusers import ZImagePipeline

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        zpipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", dtype=torch.bfloat16)
        zpipe.enable_model_cpu_offload()
        t0 = time.perf_counter()
        out_z = zpipe(
            prompt=T2I_PROMPT,
            width=832,
            height=1104,
            num_inference_steps=8,
            guidance_scale=0.0,
            generator=torch.Generator(device="cuda").manual_seed(42),
        ).images[0]
        dt = round(time.perf_counter() - t0, 1)
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0
        out_z.save(OUT_DIR / "t2i_z_image_turbo.png")
        print(f"  -> t2i_z_image_turbo.png: {dt}s, peak={peak_mib} MiB", flush=True)
        results["text_to_selfie"].append(
            {
                "model": "Z-Image Turbo",
                "subtitle": "8 steps · Apache 2.0 · Text-to-Image",
                "seconds": dt,
                "peak_vram_mib": peak_mib,
                "supports_ref_id": False,
                "uri": encode_pil_uri(out_z, max_dim=900),
                "face_uri": extract_face_crop_uri(out_z, locator, parser),
            }
        )
        del zpipe
        flush_gpu()
    except Exception as exc:
        print(f"[bench] Z-Image Turbo skipped: {exc}", flush=True)

    # --- PART B3: RealVisXL V5.0 (Text->Selfie) ---
    try:
        print("[bench] Loading RealVisXL V5.0...", flush=True)
        from diffusers import StableDiffusionXLPipeline

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        rpipe = StableDiffusionXLPipeline.from_pretrained(
            "SG161222/RealVisXL_V5.0", dtype=torch.float16, variant="fp16"
        )
        rpipe.enable_model_cpu_offload()
        t0 = time.perf_counter()
        out_r = rpipe(
            prompt=T2I_PROMPT,
            negative_prompt="studio lighting, bokeh, portrait mode, beauty filter, airbrushed, plastic skin, cgi, 3d render",
            width=832,
            height=1104,
            num_inference_steps=28,
            guidance_scale=5.0,
            generator=torch.Generator(device="cuda").manual_seed(42),
        ).images[0]
        dt = round(time.perf_counter() - t0, 1)
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0
        out_r.save(OUT_DIR / "t2i_realvisxl.png")
        print(f"  -> t2i_realvisxl.png: {dt}s, peak={peak_mib} MiB", flush=True)
        results["text_to_selfie"].append(
            {
                "model": "RealVisXL V5.0",
                "subtitle": "28 steps · OpenRAIL++ · SDXL",
                "seconds": dt,
                "peak_vram_mib": peak_mib,
                "supports_ref_id": False,
                "uri": encode_pil_uri(out_r, max_dim=900),
                "face_uri": extract_face_crop_uri(out_r, locator, parser),
            }
        )
        del rpipe
        flush_gpu()
    except Exception as exc:
        print(f"[bench] RealVisXL V5.0 skipped: {exc}", flush=True)

    (OUT_DIR / "results.json").write_text(
        json.dumps(
            {
                "gpu": results["gpu"],
                "ref_to_selfie": [{k: v for k, v in r.items() if not k.endswith("_uri") and k != "uri"} for r in results["ref_to_selfie"]],
                "text_to_selfie": [{k: v for k, v in r.items() if not k.endswith("_uri") and k != "uri"} for r in results["text_to_selfie"]],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    build_html_report(results)
    return results


def build_html_report(res: Dict[str, Any]) -> None:
    ref_cards = []
    for r in res["ref_to_selfie"]:
        sim_pct = f"{r['identity_cos'] * 100:.1f}%" if isinstance(r.get("identity_cos"), (int, float)) else "n/a"
        sim_cls = "good" if (r.get("identity_cos") or 0) >= 0.60 else "warn"
        ref_cards.append(f"""
        <article class="card">
          <div class="card-head">
            <div>
              <div class="card-title">{html.escape(r['scene_title'])}</div>
              <div class="card-sub">{html.escape(r['model'])} · {html.escape(r['dims'])} · {r['seconds']}s · $0</div>
            </div>
            <span class="pill {sim_cls}">ID Match {sim_pct}</span>
          </div>
          <div class="pair">
            <div class="img-wrap"><img src="{r['uri']}" alt="{html.escape(r['scene_title'])}" /><span class="tag">Full Selfie</span></div>
            <div class="img-wrap crop"><img src="{r['face_uri']}" alt="Face crop" /><span class="tag">Face Detail</span></div>
          </div>
        </article>""")

    t2i_cards = []
    for r in res["text_to_selfie"]:
        badge = "Ref-ID Capable" if r["supports_ref_id"] else "Text-Only"
        badge_cls = "good" if r["supports_ref_id"] else "muted"
        t2i_cards.append(f"""
        <article class="card">
          <div class="card-head">
            <div>
              <div class="card-title">{html.escape(r['model'])}</div>
              <div class="card-sub">{html.escape(r['subtitle'])} · {r['seconds']}s · {r['peak_vram_mib']} MiB</div>
            </div>
            <span class="pill {badge_cls}">{badge}</span>
          </div>
          <div class="pair">
            <div class="img-wrap"><img src="{r['uri']}" alt="{html.escape(r['model'])}" /><span class="tag">Full Selfie</span></div>
            <div class="img-wrap crop"><img src="{r['face_uri']}" alt="Face crop" /><span class="tag">Face Detail</span></div>
          </div>
        </article>""")

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Local AI Selfie Generation Benchmark ($0 GPU)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: #0a0a09;
    color: #f5f1e8;
    font-family: "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    padding: 28px 24px 60px;
  }}
  .wrap {{ max-width: 1320px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
    gap: 16px; border-bottom: 1px solid rgba(255,250,240,0.09); padding-bottom: 18px; margin-bottom: 24px;
  }}
  .eyebrow {{ font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; color: #dfa958; font-weight: 600; }}
  h1 {{ margin: 4px 0 0; font-size: 30px; font-weight: 600; letter-spacing: -0.02em; }}
  .meta {{ font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: #a49f94; }}
  .ref-bar {{
    display: grid; grid-template-columns: 140px 140px 1fr; gap: 16px; align-items: center;
    background: #121211; border: 1px solid rgba(255,250,240,0.08); border-radius: 14px; padding: 14px; margin-bottom: 28px;
  }}
  .ref-bar img {{ width: 100%; height: 165px; object-fit: cover; border-radius: 8px; outline: 1px solid rgba(255,255,255,0.1); }}
  h2 {{ font-size: 18px; margin: 28px 0 12px; color: #f5f1e8; letter-spacing: -0.01em; }}
  .note {{ font-size: 13px; color: #a49f94; margin: 0 0 16px; line-height: 1.5; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; }}
  .card {{
    background: #121211; border: 1px solid rgba(255,250,240,0.08); border-radius: 14px; padding: 14px;
    display: flex; flex-direction: column; gap: 12px;
  }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }}
  .card-title {{ font-size: 14px; font-weight: 600; color: #f5f1e8; }}
  .card-sub {{ font-size: 11.5px; color: #8e897f; margin-top: 2px; font-family: ui-monospace, Consolas, monospace; }}
  .pill {{
    font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px; white-space: nowrap;
    font-family: ui-monospace, Consolas, monospace;
  }}
  .pill.good {{ background: rgba(94,194,141,0.14); color: #5ec28d; border: 1px solid rgba(94,194,141,0.32); }}
  .pill.warn {{ background: rgba(223,169,88,0.14); color: #dfa958; border: 1px solid rgba(223,169,88,0.35); }}
  .pill.muted {{ background: rgba(255,250,240,0.06); color: #a49f94; border: 1px solid rgba(255,250,240,0.1); }}
  .pair {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 10px; }}
  .img-wrap {{ position: relative; background: #080807; border-radius: 8px; overflow: hidden; aspect-ratio: 3/4; }}
  .img-wrap.crop {{ aspect-ratio: 1/1; align-self: center; }}
  .img-wrap img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .tag {{
    position: absolute; top: 8px; left: 8px; background: rgba(10,10,9,0.78); color: #e6e1d7;
    font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 5px; border: 1px solid rgba(255,255,255,0.1);
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="eyebrow">Local GPU Benchmark · $0 Cloud Cost</div>
      <h1>Local AI Selfie Generation Test</h1>
    </div>
    <div class="meta">{html.escape(res['gpu'].get('name', 'GPU'))} · InsightFace buffalo_l ID Scoring</div>
  </header>

  <section class="ref-bar">
    <img src="{res['ref_uri']}" alt="Reference portrait" />
    <img src="{res['ref_face_uri']}" alt="Reference face" />
    <div>
      <div class="card-title">Reference Subject (AI-Generated Portrait)</div>
      <p class="note" style="margin-top:6px;">
        Part A feeds this reference directly into <b>FLUX.2 klein 4B</b> with the real <code>selfie-gen-ultimate</code> prompts (Kitchen, Parked Car, Living Room) and scores InsightFace <code>buffalo_l</code> cosine identity similarity.
        Part B tests pure Text-to-Selfie realism across <b>FLUX.2 klein 4B</b>, <b>Z-Image Turbo</b>, and <b>RealVisXL V5.0</b> on the identical kitchen selfie prompt.
      </p>
    </div>
  </section>

  <h2>Part A · Reference-to-Selfie (Identity-Preserving, FLUX.2 klein 4B)</h2>
  <p class="note">One reference photo in, new candid smartphone selfie scene out in ~7-10s locally for $0.</p>
  <div class="grid">{''.join(ref_cards)}</div>

  <h2>Part B · Pure Text-to-Selfie Realism (Local Models Head-to-Head)</h2>
  <p class="note">Identical candid kitchen smartphone selfie prompt across all 3 cached local models.</p>
  <div class="grid">{''.join(t2i_cards)}</div>
</div>
</body>
</html>
"""
    REPORT_HTML.write_text(doc, encoding="utf-8")
    print(f"[bench] Wrote HTML report: {REPORT_HTML} ({REPORT_HTML.stat().st_size / 1024:.0f} KB)", flush=True)


if __name__ == "__main__":
    run_benchmark()
