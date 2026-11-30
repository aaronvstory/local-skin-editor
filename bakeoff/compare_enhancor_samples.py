"""Head-to-head comparison harness: Enhancor Official samples vs Local Engines.

Runs cached local engines from Phase 0 on enhancor-samples/source.jpg and builds
an interactive HTML harness (bakeoff/enhancor_head_to_head.html) with:
- Draggable BEFORE / AFTER split-curtain (pick ANY left vs ANY right)
- 200% cheek pore zoom and 200% eye + lip edge zoom crops
- Measured identity cosine, warm seconds, peak VRAM, and native resolution
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None

import cv2
import numpy as np

from bakeoff.run_bakeoff import (
    ALL_ENGINES,
    DEFAULT_LOCKED,
    BiSeNetParser,
    FaceAnalyzer,
    compute_square_crop,
    ecc_align,
    extract_zoom_crops,
    img_to_data_uri,
    recomposite_native,
    strength_for,
    verify_f_volume,
    working_size,
)

SAMPLES_DIR = ROOT_DIR / "enhancor-samples"
SAMPLES_OUT = ROOT_DIR / "bakeoff" / "samples_out"
REPORT_OUT = ROOT_DIR / "bakeoff" / "enhancor_head_to_head.html"
STATE_JSON = SAMPLES_OUT / "head_to_head.json"


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def _make_entry(
    entry_id: str,
    group: str,
    label: str,
    meta: str,
    rgb_native: np.ndarray,
    orig_full: np.ndarray,
    crop_box,
    labels_o,
    analyzer: FaceAnalyzer,
    native_dims: str,
) -> Dict[str, Any]:
    ih, iw = orig_full.shape[:2]
    if rgb_native.shape[:2] != (ih, iw):
        aligned_ref = cv2.resize(rgb_native, (iw, ih), interpolation=cv2.INTER_AREA)
    else:
        aligned_ref = rgb_native
    x1, y1, x2, y2 = crop_box
    sim = analyzer.identity_similarity(orig_full, aligned_ref)
    cheek_u8, edge_u8 = extract_zoom_crops(aligned_ref, crop_box, labels_o)
    face_crop = aligned_ref[y1:y2, x1:x2]
    return {
        "id": entry_id,
        "group": group,
        "label": label,
        "meta": f"{meta} · {native_dims} · cos={sim}",
        "identity_cos": sim,
        "native_dims": native_dims,
        "face_uri": img_to_data_uri(face_crop, max_dim=768, fmt="JPEG", quality=93),
        "cheek_uri": img_to_data_uri(cheek_u8, fmt="PNG"),
        "edge_uri": img_to_data_uri(edge_u8, fmt="PNG"),
    }


def build_html(entries: List[Dict[str, Any]], source_dims: str, out_path: Path) -> None:
    entries_json = json.dumps(entries)
    options_html = "".join(
        f"<option value='{html.escape(e['id'])}'>[{html.escape(e['group'])}] {html.escape(e['label'])}</option>"
        for e in entries
    )

    cards_html = []
    for e in entries:
        cls = "card orig" if e["group"] == "ORIGINAL" else ("card ref" if e["group"] == "ENHANCOR OFFICIAL" else "card local")
        cards_html.append(
            f"<div class='{cls}' data-group='{html.escape(e['group'])}'>"
            f"<div class='tag'><span>{html.escape(e['group'])}</span> · {html.escape(e['label'])}</div>"
            f"<img class='full' src='{e['face_uri']}' onclick=\"pickRight('{html.escape(e['id'])}')\" title='Click to load on RIGHT side of split compare'/>"
            f"<div class='crops'>"
            f"<img src='{e['cheek_uri']}' title='200% cheek pores'/>"
            f"<img src='{e['edge_uri']}' title='200% eye + lip edge'/>"
            f"</div>"
            f"<div class='meta'>{html.escape(e['meta'])}</div>"
            f"<div class='acts'>"
            f"<button onclick=\"pickLeft('{html.escape(e['id'])}')\">Set LEFT</button>"
            f"<button onclick=\"pickRight('{html.escape(e['id'])}')\">Set RIGHT</button>"
            f"</div></div>"
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Head-to-Head: Enhancor Official vs Local Engines</title>
<style>
  :root {{ --bg:#0b0b0e; --card:#141418; --border:#27272a; --text:#e4e4e7; --dim:#a1a1aa; --blue:#2563eb; --amber:#d97706; --green:#16a34a; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:20px; background:var(--bg); color:var(--text); font-family:Segoe UI, system-ui, sans-serif; }}
  h1, h2 {{ margin:0 0 10px 0; }}
  .sub {{ color:var(--dim); font-size:13px; margin-bottom:14px; }}
  .hero {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; margin-bottom:20px; }}
  .bar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:12px; }}
  select, button {{ background:#1c1c22; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }}
  button.active {{ background:var(--blue); border-color:#3b82f6; }}
  .stage-wrap {{ display:flex; justify-content:center; }}
  .stage {{ position:relative; width:min(720px, 92vw); aspect-ratio:1/1; overflow:hidden; border-radius:10px; border:1px solid var(--border); user-select:none; cursor:ew-resize; background:#09090b; }}
  .stage img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; pointer-events:none; }}
  #rightWrap {{ position:absolute; inset:0; overflow:hidden; clip-path:inset(0 0 0 50%); }}
  #divider {{ position:absolute; top:0; bottom:0; left:50%; width:2px; background:#fff; transform:translateX(-1px); pointer-events:none; }}
  #knob {{ position:absolute; top:50%; left:50%; width:38px; height:38px; border-radius:50%; background:#fff; color:#111; font-weight:700; display:flex; align-items:center; justify-content:center; transform:translate(-50%,-50%); box-shadow:0 2px 10px rgba(0,0,0,0.6); pointer-events:none; }}
  .pill {{ position:absolute; top:12px; padding:4px 10px; border-radius:6px; background:rgba(0,0,0,0.72); font-size:12px; font-weight:600; pointer-events:none; }}
  .pill.left {{ left:12px; }}
  .pill.right {{ right:12px; }}
  .grid {{ display:flex; flex-wrap:wrap; gap:12px; }}
  .card {{ flex:1 1 280px; max-width:340px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px; display:flex; flex-direction:column; gap:6px; }}
  .card.orig {{ border-color:#60a5fa; }}
  .card.ref {{ border-color:#f59e0b; }}
  .card.local {{ border-color:#22c55e; }}
  .tag {{ font-size:12px; font-weight:600; }}
  .tag span {{ color:#93c5fd; }}
  .card.ref .tag span {{ color:#fbbf24; }}
  .card.local .tag span {{ color:#86efac; }}
  img.full {{ width:100%; border-radius:6px; cursor:pointer; }}
  .crops {{ display:grid; grid-template-columns:1fr 1fr; gap:4px; }}
  .crops img {{ width:100%; border-radius:4px; border:1px solid var(--border); }}
  .meta {{ font-size:11px; color:var(--dim); }}
  .acts {{ display:flex; gap:6px; }}
  .acts button {{ flex:1; font-size:12px; padding:5px 8px; }}
</style></head><body>
<h1>Head-to-Head: Enhancor Official vs Local Engines ($0)</h1>
<div class="sub">Source: enhancor-samples/source.jpg ({html.escape(source_dims)}). Drag the split handle to compare ANY two outputs directly.</div>

<div class="hero">
  <div class="bar">
    <label>LEFT: <select id="selLeft" onchange="syncStage()">{options_html}</select></label>
    <label>RIGHT: <select id="selRight" onchange="syncStage()">{options_html}</select></label>
    <button class="active" id="vFace" onclick="setView('face_uri', this)">Face Crop</button>
    <button id="vCheek" onclick="setView('cheek_uri', this)">200% Cheek Pores</button>
    <button id="vEdge" onclick="setView('edge_uri', this)">200% Eye &amp; Lip Edge</button>
  </div>
  <div class="stage-wrap">
    <div class="stage" id="stage">
      <img id="imgLeft"/>
      <div id="rightWrap"><img id="imgRight"/></div>
      <div id="divider"></div>
      <div id="knob">&lt; &gt;</div>
      <div class="pill left" id="pillLeft">LEFT</div>
      <div class="pill right" id="pillRight">RIGHT</div>
    </div>
  </div>
</div>

<h2>All Outputs (Click Set LEFT / Set RIGHT to load into the draggable compare)</h2>
<div class="grid">{''.join(cards_html)}</div>

<script>
const ENTRIES = {entries_json};
const BY_ID = Object.fromEntries(ENTRIES.map(e => [e.id, e]));
let viewKey = "face_uri";
let splitPct = 50;

function setSplit(pct) {{
  splitPct = Math.max(0, Math.min(100, pct));
  document.getElementById("rightWrap").style.clipPath = `inset(0 0 0 ${{splitPct}}%)`;
  document.getElementById("divider").style.left = `${{splitPct}}%`;
  document.getElementById("knob").style.left = `${{splitPct}}%`;
}}

function syncStage() {{
  const l = BY_ID[document.getElementById("selLeft").value];
  const r = BY_ID[document.getElementById("selRight").value];
  if (!l || !r) return;
  document.getElementById("imgLeft").src = l[viewKey];
  document.getElementById("imgRight").src = r[viewKey];
  document.getElementById("pillLeft").textContent = `${{l.group}}: ${{l.label}}`;
  document.getElementById("pillRight").textContent = `${{r.group}}: ${{r.label}}`;
}}

function setView(key, btn) {{
  viewKey = key;
  ["vFace", "vCheek", "vEdge"].forEach(id => document.getElementById(id).classList.remove("active"));
  btn.classList.add("active");
  syncStage();
}}

function pickLeft(id) {{ document.getElementById("selLeft").value = id; syncStage(); window.scrollTo({{top:0, behavior:"smooth"}}); }}
function pickRight(id) {{ document.getElementById("selRight").value = id; syncStage(); window.scrollTo({{top:0, behavior:"smooth"}}); }}

const stage = document.getElementById("stage");
let dragging = false;
function updateFromEvent(e) {{
  const rect = stage.getBoundingClientRect();
  const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
  setSplit((x / rect.width) * 100);
}}
stage.addEventListener("mousedown", e => {{ dragging = true; updateFromEvent(e); }});
window.addEventListener("mousemove", e => {{ if (dragging) updateFromEvent(e); }});
window.addEventListener("mouseup", () => dragging = false);
stage.addEventListener("touchstart", e => {{ dragging = true; updateFromEvent(e); }});
window.addEventListener("touchmove", e => {{ if (dragging) updateFromEvent(e); }});
window.addEventListener("touchend", () => dragging = false);

// Default: Enhancor Official on LEFT vs first local Standard r1.3 on RIGHT.
const firstRef = ENTRIES.find(e => e.group === "ENHANCOR OFFICIAL") || ENTRIES[0];
const firstLocal = ENTRIES.find(e => e.group === "LOCAL" && e.id.includes("standard_r1.3")) || ENTRIES[ENTRIES.length - 1];
document.getElementById("selLeft").value = firstRef.id;
document.getElementById("selRight").value = firstLocal.id;
setSplit(50);
syncStage();
</script>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    print(f"[head2head] Wrote interactive comparison harness -> {out_path} ({out_path.stat().st_size // 1024} KB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=list(ALL_ENGINES.keys()))
    ap.add_argument("--realisms", nargs="+", type=float, default=[1.3, 3.0])
    ap.add_argument("--modes", nargs="+", default=["standard", "heavy"])
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()

    verify_f_volume()
    SAMPLES_OUT.mkdir(parents=True, exist_ok=True)
    source_path = SAMPLES_DIR / "source.jpg"
    if not source_path.is_file():
        print(f"ERROR: Missing {source_path}", file=sys.stderr)
        return 2

    parser = BiSeNetParser()
    analyzer = FaceAnalyzer()
    orig_full = _load_rgb(source_path)
    ih, iw = orig_full.shape[:2]
    fbox = analyzer.detect_face_box(orig_full, parser)
    if fbox is None:
        print("ERROR: No face detected in source.jpg", file=sys.stderr)
        return 2

    crop_box = compute_square_crop(iw, ih, fbox, factor=1.65)
    x1, y1, x2, y2 = crop_box
    S = working_size(x2 - x1)
    o_work_u8 = cv2.resize(orig_full[y1:y2, x1:x2], (S, S), interpolation=cv2.INTER_LANCZOS4)
    o_work_f32 = o_work_u8.astype(np.float32)
    labels_o = parser.parse(o_work_u8)
    pil_crop = Image.fromarray(o_work_u8)

    entries: List[Dict[str, Any]] = [
        _make_entry(
            "original",
            "ORIGINAL",
            "source.jpg",
            "Unedited input",
            orig_full,
            orig_full,
            crop_box,
            labels_o,
            analyzer,
            f"{iw}x{ih}",
        )
    ]

    # Add all official Enhancor reference outputs from enhancor-samples/.
    for p in sorted(SAMPLES_DIR.iterdir()):
        if not p.is_file() or p.name.lower() == "source.jpg":
            continue
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        print(f"[head2head] Loading Enhancor Official reference: {p.name}", flush=True)
        ref_rgb = _load_rgb(p)
        rh, rw = ref_rgb.shape[:2]
        entries.append(
            _make_entry(
                f"enhancor_{p.stem}",
                "ENHANCOR OFFICIAL",
                p.name,
                "Paid Enhancor output",
                ref_rgb,
                orig_full,
                crop_box,
                labels_o,
                analyzer,
                f"{rw}x{rh}",
            )
        )

    if not args.skip_gpu:
        import torch

        for ekey in args.engines:
            if ekey not in ALL_ENGINES:
                continue
            eng = ALL_ENGINES[ekey]()
            print(f"\n[head2head] Loading local engine: {eng.label}", flush=True)
            try:
                eng.load()
            except Exception as exc:
                print(f"[head2head] Skip {ekey} (load failed): {exc}", flush=True)
                continue
            try:
                for mode in args.modes:
                    for realism in args.realisms:
                        rk = f"{mode}_r{realism}"
                        st = strength_for(realism, mode)
                        t0 = time.perf_counter()
                        if torch.cuda.is_available():
                            torch.cuda.reset_peak_memory_stats()
                        diff_pil = eng.diffuse(pil_crop, st, realism, mode, seed=42)
                        diff_u8 = np.array(diff_pil.convert("RGB"))
                        if diff_u8.shape[:2] != (S, S):
                            diff_u8 = cv2.resize(diff_u8, (S, S), interpolation=cv2.INTER_LANCZOS4)
                        warm_s = round(time.perf_counter() - t0, 2)
                        vram = round(torch.cuda.max_memory_allocated() / (1024**2), 0) if torch.cuda.is_available() else 0
                        aligned_f32, al = ecc_align(o_work_f32, diff_u8.astype(np.float32))
                        labels_e = parser.parse(np.clip(aligned_f32, 0, 255).astype(np.uint8))
                        out_u8, recomp_ms = recomposite_native(
                            orig_full, crop_box, o_work_f32, aligned_f32,
                            labels_o, labels_e, texture=0.37, mode=mode, locked_names=DEFAULT_LOCKED,
                        )
                        out_png = SAMPLES_OUT / f"source_{ekey}_{rk}_t0.37.png"
                        Image.fromarray(out_u8).save(out_png)
                        entries.append(
                            _make_entry(
                                f"local_{ekey}_{rk}",
                                "LOCAL",
                                f"{eng.label} · {rk}",
                                f"$0 · {warm_s}s · {vram:.0f}MiB · recomp {recomp_ms}ms",
                                out_u8,
                                orig_full,
                                crop_box,
                                labels_o,
                                analyzer,
                                f"{iw}x{ih}",
                            )
                        )
                        print(f"[head2head] {ekey} {rk}: {warm_s}s, {vram:.0f}MiB, align={al}", flush=True)
            except Exception as exc:
                print(f"[head2head] {ekey} error: {exc}\n{traceback.format_exc()[-500:]}", flush=True)
            finally:
                eng.unload()

    STATE_JSON.write_text(json.dumps({"source_dims": f"{iw}x{ih}", "count": len(entries)}, indent=2), encoding="utf-8")
    build_html(entries, f"{iw}x{ih}", REPORT_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
