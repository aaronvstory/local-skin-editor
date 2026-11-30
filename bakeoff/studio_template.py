"""Professional self-contained HTML builder for the 4-Model Local Skin Editor Showcase."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List


def load_bakeoff_summary(results_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Read real measured 6-face bake-off averages from bakeoff/results/*.json."""
    out: Dict[str, Dict[str, Any]] = {}
    for key in ("flux2_klein", "flux1_dev_realskin", "realvisxl", "z_image_turbo"):
        p = results_dir / f"{key}.json"
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        warms, sims, recomps, s13_w, s13_s = [], [], [], [], []
        for fdata in d.get("faces", {}).values():
            for rk, rdata in fdata.get("runs", {}).items():
                if "warm_s" in rdata:
                    warms.append(float(rdata["warm_s"]))
                if rdata.get("identity_cos") is not None:
                    sims.append(float(rdata["identity_cos"]))
                if "recomp_ms" in rdata:
                    recomps.append(float(rdata["recomp_ms"]))
                if rk == "standard_r1.3":
                    if "warm_s" in rdata:
                        s13_w.append(float(rdata["warm_s"]))
                    if rdata.get("identity_cos") is not None:
                        s13_s.append(float(rdata["identity_cos"]))
        out[key] = {
            "status": d.get("status", "unknown"),
            "passes": len(warms),
            "peak_vram_gb": round(float(d.get("peak_vram_mib", 0.0)) / 1024.0, 1),
            "peak_vram_mib": round(float(d.get("peak_vram_mib", 0.0))),
            "avg_warm_s": round(sum(warms) / len(warms), 1) if warms else 0.0,
            "std13_warm_s": round(sum(s13_w) / len(s13_w), 1) if s13_w else 0.0,
            "avg_sim_pct": round(100.0 * sum(sims) / len(sims), 1) if sims else 0.0,
            "std13_sim_pct": round(100.0 * sum(s13_s) / len(s13_s), 1) if s13_s else 0.0,
            "avg_recomp_ms": round(sum(recomps) / len(recomps)) if recomps else 0,
            "lora_error": d.get("lora_error", ""),
        }
    return out


def _build_model_specs(stats: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    def _s(k: str) -> Dict[str, Any]:
        return stats.get(k, {})

    return [
        {
            "key": "flux2_klein",
            "name": "FLUX.2 klein 4B",
            "badge": "Top Pick · Apache 2.0",
            "badge_cls": "b-green",
            "repo": "black-forest-labs/FLUX.2-klein-4B",
            "arch": "4B Flux2 DiT + Qwen3-4B encoder · 4 distilled steps",
            "license": "Apache 2.0 (commercial OK)",
            "disk_gb": "15.3 GB BF16 (~5.5 GB 4-bit)",
            "vram": f"{_s('flux2_klein').get('peak_vram_gb', 9.2)} GB",
            "rtx4090": f"{_s('flux2_klein').get('avg_warm_s', 9.1)} s ({_s('flux2_klein').get('std13_warm_s', 9.2)} s Std)",
            "rtx4080": "~11 to 14 s (native)",
            "m1pro": "~25 to 60 s (MLX/offload)",
            "m1fit": "Yes (Best Mac)",
            "m1cls": "fit-ok",
            "id_avg": f"{_s('flux2_klein').get('avg_sim_pct', 94.3)}%",
            "id_std": f"{_s('flux2_klein').get('std13_sim_pct', 96.5)}%",
            "recomp": f"{_s('flux2_klein').get('avg_recomp_ms', 269)} ms",
            "note": "Fastest and cleanest natural skin pores across all 6 test portraits with highest identity preservation.",
        },
        {
            "key": "flux1_dev_realskin",
            "name": "FLUX.1-dev Q8_0 + FluxRealSkin v2",
            "badge": "FLUX + Skin LoRA",
            "badge_cls": "b-blue",
            "repo": "city96/FLUX.1-dev-gguf + tungmtp/flux_skin_lora",
            "arch": "12B Flux1 Q8_0 GGUF + T5-XXL + FluxRealSkin v2 LoRA · 20+ steps",
            "license": "FLUX.1-dev Non-Commercial",
            "disk_gb": "21.3 GB (GGUF + T5 + LoRA)",
            "vram": f"{_s('flux1_dev_realskin').get('peak_vram_gb', 12.8)} GB",
            "rtx4090": f"{_s('flux1_dev_realskin').get('avg_warm_s', 22.7)} s ({_s('flux1_dev_realskin').get('std13_warm_s', 20.4)} s Std)",
            "rtx4080": "~32 to 45 s (offload)",
            "m1pro": "~2 to 4 min (Q4 only)",
            "m1fit": "Q4 only",
            "m1cls": "fit-warn",
            "id_avg": f"{_s('flux1_dev_realskin').get('avg_sim_pct', 90.4)}%",
            "id_std": f"{_s('flux1_dev_realskin').get('std13_sim_pct', 93.5)}%",
            "recomp": f"{_s('flux1_dev_realskin').get('avg_recomp_ms', 307)} ms",
            "note": "Dedicated skin-texture LoRA on full 12B FLUX.1-dev. Rich micro-detail, slower and heavier than FLUX.2 klein.",
        },
        {
            "key": "realvisxl",
            "name": "RealVisXL V5.0 (SDXL FP16)",
            "badge": "Legacy SDXL",
            "badge_cls": "b-dim",
            "repo": "SG161222/RealVisXL_V5.0",
            "arch": "2.6B SDXL UNet FP16 + Dual CLIP · 20 steps",
            "license": "CreativeML OpenRAIL++-M",
            "disk_gb": "6.5 GB",
            "vram": f"{_s('realvisxl').get('peak_vram_gb', 10.5)} GB",
            "rtx4090": f"{_s('realvisxl').get('avg_warm_s', 12.5)} s ({_s('realvisxl').get('std13_warm_s', 8.0)} s Std)",
            "rtx4080": "~15 to 19 s (native)",
            "m1pro": "~45 to 90 s (MPS)",
            "m1fit": "Yes (MPS)",
            "m1cls": "fit-ok",
            "id_avg": f"{_s('realvisxl').get('avg_sim_pct', 92.8)}%",
            "id_std": f"{_s('realvisxl').get('std13_sim_pct', 95.0)}%",
            "recomp": f"{_s('realvisxl').get('avg_recomp_ms', 302)} ms",
            "note": "Smallest download and easy on Mac MPS, but softens fine cheek pores compared to FLUX models.",
        },
        {
            "key": "z_image_turbo",
            "name": "Z-Image Turbo (8-bit)",
            "badge": "Heavy 8-bit · CUDA",
            "badge_cls": "b-dim",
            "repo": "Tongyi-MAI/Z-Image-Turbo",
            "arch": "6B S3-DiT 8-bit BnB + Qwen3-4B · 8+ steps",
            "license": "Apache 2.0 (commercial OK)",
            "disk_gb": "31.1 GB cached",
            "vram": f"{_s('z_image_turbo').get('peak_vram_gb', 15.0)} GB",
            "rtx4090": f"{_s('z_image_turbo').get('avg_warm_s', 16.0)} s ({_s('z_image_turbo').get('std13_warm_s', 16.6)} s Std)",
            "rtx4080": "~28 to 40 s (offload)",
            "m1pro": "Not practical",
            "m1fit": "No (CUDA 8-bit)",
            "m1cls": "fit-no",
            "id_avg": f"{_s('z_image_turbo').get('avg_sim_pct', 92.2)}%",
            "id_std": f"{_s('z_image_turbo').get('std13_sim_pct', 94.4)}%",
            "recomp": f"{_s('z_image_turbo').get('avg_recomp_ms', 303)} ms",
            "note": "High VRAM footprint and CUDA-only 8-bit quantization; skin texture trails FLUX.2 klein.",
        },
    ]


def render_showcase_html(
    entries: List[Dict[str, Any]],
    source_dims: str,
    results_dir: Path,
    out_path: Path,
) -> None:
    stats = load_bakeoff_summary(results_dir)
    specs = _build_model_specs(stats)

    # Order local engines cleanly: FLUX.2 klein -> FLUX.1-dev RealSkin -> RealVisXL -> Z-Image Turbo
    eng_order = {"flux2_klein": 0, "flux1_dev_realskin": 1, "realvisxl": 2, "z_image_turbo": 3}
    grp_order = {"ORIGINAL": 0, "ENHANCOR OFFICIAL": 1, "LOCAL": 2}
    ordered = sorted(
        entries,
        key=lambda e: (
            grp_order.get(e["group"], 9),
            eng_order.get(e["engine_key"], 9),
            0 if e.get("mode") == "standard" else 1,
            float(e.get("realism", 0.0)),
            e["id"],
        ),
    )

    entries_json = json.dumps(ordered)

    spec_cards_html = []
    for sp in specs:
        spec_cards_html.append(
            f"""<div class="spec-card">
  <div class="spec-head">
    <div>
      <div class="spec-name">{html.escape(sp['name'])}</div>
      <div class="spec-repo">{html.escape(sp['repo'])}</div>
    </div>
    <span class="badge {sp['badge_cls']}">{html.escape(sp['badge'])}</span>
  </div>
  <div class="spec-note">{html.escape(sp['note'])}</div>
  <div class="kv-grid">
    <div class="kv"><span>Architecture</span><b>{html.escape(sp['arch'])}</b></div>
    <div class="kv"><span>License</span><b>{html.escape(sp['license'])}</b></div>
    <div class="kv"><span>Disk Size</span><b>{html.escape(sp['disk_gb'])}</b></div>
    <div class="kv"><span>Peak VRAM (4090)</span><b>{html.escape(sp['vram'])}</b></div>
    <div class="kv"><span>6-Face Identity</span><b>{html.escape(sp['id_std'])} Std · {html.escape(sp['id_avg'])} Avg</b></div>
    <div class="kv"><span>Texture Recomp</span><b>{html.escape(sp['recomp'])} (zero GPU rerun)</b></div>
  </div>
</div>"""
        )

    eta_rows_html = []
    for sp in specs:
        eta_rows_html.append(
            f"""<tr>
  <td><b>{html.escape(sp['name'])}</b></td>
  <td>{html.escape(sp['license'])}</td>
  <td class="num">{html.escape(sp['disk_gb'].split(' ')[0])} GB</td>
  <td class="num">{html.escape(sp['vram'])}</td>
  <td class="num hi-cell">{html.escape(sp['rtx4090'])}</td>
  <td class="num">{html.escape(sp['rtx4080'])}</td>
  <td class="num">{html.escape(sp['m1pro'])}</td>
  <td><span class="fit-pill {sp['m1cls']}">{html.escape(sp['m1fit'])}</span></td>
</tr>"""
        )
    eta_rows_html.append(
        """<tr class="ref-row">
  <td><b>Enhancor Official (Paid Cloud)</b></td>
  <td>Commercial SaaS</td>
  <td class="num">Cloud</td>
  <td class="num">Cloud</td>
  <td class="num">Cloud queue (credits)</td>
  <td class="num">Cloud queue (credits)</td>
  <td class="num">Cloud queue (credits)</td>
  <td><span class="fit-pill fit-dim">Browser upload</span></td>
</tr>"""
    )

    local_count = sum(1 for e in ordered if e["group"] == "LOCAL")
    ref_count = sum(1 for e in ordered if e["group"] == "ENHANCOR OFFICIAL")
    total_count = len(ordered)

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Local Skin Editor · 4-Model Interactive Comparison Studio</title>
<style>
  :root {{
    --bg:#09090c; --surface:#111116; --card:#17171e; --card-hi:#1e1e28;
    --border:#272733; --border-hi:#3b3b4c;
    --text:#f4f4f6; --dim:#a1a1b0; --muted:#717182;
    --blue:#2563eb; --blue-hi:#3b82f6; --blue-bg:#172554;
    --green:#16a34a; --green-hi:#22c55e; --green-bg:#052e16;
    --amber:#d97706; --amber-bg:#451a03;
    --red:#dc2626; --red-bg:#450a0a;
  }}
  * {{ box-sizing:border-box; }}
  html {{ scroll-behavior:smooth; }}
  body {{
    margin:0; background:var(--bg); color:var(--text);
    font-family:Segoe UI, system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    line-height:1.45;
  }}

  .topbar {{
    position:sticky; top:0; z-index:30;
    background:rgba(9,9,12,0.92); backdrop-filter:blur(12px);
    border-bottom:1px solid var(--border);
    padding:11px 24px;
    display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px;
  }}
  .brand {{ display:flex; align-items:center; gap:10px; font-weight:700; font-size:15px; white-space:nowrap; }}
  .brand .dot {{ width:10px; height:10px; border-radius:50%; background:var(--blue-hi); box-shadow:0 0 12px var(--blue-hi); }}
  .nav-links {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; }}
  .nav-links a {{
    color:var(--dim); text-decoration:none; font-size:12px; font-weight:600;
    padding:5px 10px; border-radius:8px; border:1px solid var(--border); background:var(--card);
    white-space:nowrap;
  }}
  .nav-links a:hover {{ color:#fff; border-color:var(--border-hi); }}
  .pill-meta {{
    font-size:12px; color:#bfdbfe; background:#0f1d3d; border:1px solid #1e3a8a;
    padding:5px 11px; border-radius:99px; white-space:nowrap; font-weight:600;
  }}

  .wrap {{ max-width:1400px; margin:0 auto; padding:20px 24px 64px; }}

  .studio {{ display:grid; grid-template-columns:348px 1fr; gap:18px; align-items:start; }}
  @media (max-width: 1020px) {{ .studio {{ grid-template-columns:1fr; }} }}

  .panel {{
    background:var(--surface); border:1px solid var(--border); border-radius:14px;
    padding:16px; display:flex; flex-direction:column; gap:14px;
  }}
  .sec-title {{
    font-size:11px; text-transform:uppercase; letter-spacing:0.08em;
    color:var(--dim); font-weight:700; margin-bottom:6px; white-space:nowrap;
  }}
  .btn-stack {{ display:flex; flex-direction:column; gap:5px; }}
  .pick-btn {{
    width:100%; text-align:left; background:var(--card); color:var(--text);
    border:1px solid var(--border); border-radius:8px; padding:8px 10px;
    font-size:12.5px; font-weight:500; cursor:pointer;
    display:flex; justify-content:space-between; align-items:center; gap:8px;
    transition:border-color 0.12s, background 0.12s;
  }}
  .pick-btn span:first-child {{ white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .pick-btn:hover {{ border-color:var(--border-hi); background:var(--card-hi); }}
  .pick-btn.active-left {{ border-color:#60a5fa; background:var(--blue-bg); }}
  .pick-btn.active-right {{ border-color:#22c55e; background:var(--green-bg); }}
  .pick-btn.active-ref {{ border-color:#f59e0b; background:var(--amber-bg); }}
  .tag-mini {{
    font-size:10px; padding:2px 7px; border-radius:99px; font-weight:700;
    white-space:nowrap; background:#272733; color:var(--dim); flex-shrink:0;
  }}
  .active-left .tag-mini {{ background:var(--blue); color:#fff; }}
  .active-right .tag-mini {{ background:var(--green); color:#fff; }}
  .active-ref .tag-mini {{ background:var(--amber); color:#fff; }}

  .seg {{ display:flex; gap:6px; flex-wrap:wrap; }}
  .seg button {{
    flex:1 1 auto; background:var(--card); color:var(--dim);
    border:1px solid var(--border); border-radius:8px; padding:7px 9px;
    font-size:12px; font-weight:600; cursor:pointer; white-space:nowrap;
  }}
  .seg button:hover {{ color:#fff; border-color:var(--border-hi); }}
  .seg button.active {{ background:var(--blue); color:#fff; border-color:var(--blue-hi); }}

  .slider-ctrl {{ display:flex; flex-direction:column; gap:6px; }}
  .slider-row {{ display:flex; align-items:center; justify-content:space-between; font-size:12px; color:var(--dim); }}
  .slider-row b {{ color:var(--text); font-variant-numeric:tabular-nums; }}
  input[type=range] {{ width:100%; accent-color:var(--blue-hi); cursor:pointer; }}
  .kbd-hint {{ font-size:11px; color:var(--muted); }}
  .kbd-hint code {{ background:var(--card); border:1px solid var(--border); border-radius:4px; padding:1px 5px; color:var(--dim); }}

  .stage-card {{
    background:var(--surface); border:1px solid var(--border); border-radius:14px;
    padding:16px; display:flex; flex-direction:column; gap:12px;
  }}
  .stage-bar {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }}
  .stage-heading {{ display:flex; flex-direction:column; gap:2px; min-width:0; }}
  .stage-heading strong {{ font-size:15px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .stage-sub {{ font-size:12px; color:var(--dim); white-space:nowrap; }}

  .stage-wrap {{
    display:flex; justify-content:center; align-items:center;
    background:#060608; border:1px solid var(--border); border-radius:12px; padding:10px;
  }}
  .stage {{
    position:relative; width:min(760px, 100%); aspect-ratio:1/1;
    overflow:hidden; border-radius:8px; user-select:none; cursor:ew-resize;
    background:#09090c; touch-action:none;
  }}
  .stage.portrait {{ aspect-ratio:9/16; width:min(450px, 100%); }}
  .stage img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; pointer-events:none; }}
  #diffCanvas {{ position:absolute; inset:0; width:100%; height:100%; display:none; pointer-events:none; }}
  #rightWrap {{ position:absolute; inset:0; overflow:hidden; clip-path:inset(0 0 0 50%); }}
  .stage.mode-diff #rightWrap, .stage.mode-diff #divider, .stage.mode-diff #knob, .stage.mode-diff .hint {{ display:none; }}
  .stage.mode-diff #diffCanvas {{ display:block; }}
  .stage.mode-diff {{ cursor:default; }}
  .stage.mode-overlay #rightWrap {{ clip-path:none !important; }}
  .stage.mode-overlay #divider, .stage.mode-overlay #knob, .stage.mode-overlay .hint {{ display:none; }}
  .stage.mode-overlay {{ cursor:default; }}
  .mode-bar {{
    display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px;
    background:var(--card); border:1px solid var(--border); border-radius:10px; padding:8px 10px;
  }}
  .mode-pills {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
  .mode-pills button {{
    background:var(--surface); color:var(--dim); border:1px solid var(--border);
    border-radius:7px; padding:6px 10px; font-size:12px; font-weight:600; cursor:pointer; white-space:nowrap;
  }}
  .mode-pills button.active {{ background:var(--blue); color:#fff; border-color:var(--blue-hi); }}
  .mode-pills button.diff-active {{ background:#7c3aed; color:#fff; border-color:#a78bfa; }}
  .mode-extra {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; font-size:12px; color:var(--dim); }}
  .mode-extra input[type=range] {{ width:110px; }}
  .mode-extra b {{ color:var(--text); font-variant-numeric:tabular-nums; }}
  .gpu-pill {{
    display:inline-flex; align-items:center; gap:6px; cursor:pointer;
    font-size:12px; font-weight:600; padding:5px 11px; border-radius:99px;
    background:var(--card); border:1px solid var(--border); color:var(--dim); white-space:nowrap;
  }}
  .gpu-pill.online {{ background:var(--green-bg); border-color:#166534; color:#86efac; }}
  .gpu-dot {{ width:8px; height:8px; border-radius:50%; background:#717182; }}
  .gpu-pill.online .gpu-dot {{ background:#22c55e; box-shadow:0 0 8px #22c55e; }}
  .bridge-drawer {{
    display:none; background:var(--surface); border:1px solid var(--border-hi); border-radius:14px;
    padding:16px; margin-bottom:18px;
  }}
  .bridge-drawer.open {{ display:block; }}
  .bridge-grid {{ display:grid; grid-template-columns:1.1fr 1fr; gap:16px; align-items:start; }}
  @media (max-width: 960px) {{ .bridge-grid {{ grid-template-columns:1fr; }} }}
  .bridge-box {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:10px; }}
  .drop-pair {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
  @media (max-width: 600px) {{ .drop-pair {{ grid-template-columns:1fr; }} }}
  .drop-slot {{
    border:1.5px dashed var(--border-hi); border-radius:10px; padding:10px;
    cursor:pointer; background:#0d0d12; display:flex; align-items:center; gap:10px;
    transition:border-color 0.15s, background 0.15s;
  }}
  .drop-slot.left-slot {{ border-color:#2563eb; }}
  .drop-slot.right-slot {{ border-color:#16a34a; }}
  .drop-slot:hover, .drop-slot.over {{ background:#151824; border-style:solid; }}
  .drop-slot img {{ width:44px; height:44px; border-radius:6px; object-fit:cover; border:1px solid var(--border); flex-shrink:0; }}
  .drop-meta {{ min-width:0; display:flex; flex-direction:column; gap:2px; }}
  .drop-title {{ font-size:12px; font-weight:700; white-space:nowrap; }}
  .left-slot .drop-title {{ color:#93c5fd; }}
  .right-slot .drop-title {{ color:#86efac; }}
  .drop-sub {{ font-size:11px; color:var(--dim); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .drop-cta {{ font-size:10.5px; color:var(--muted); white-space:nowrap; }}
  .row-inline {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  .row-inline input[type=text], .row-inline select {{
    background:#0d0d12; color:var(--text); border:1px solid var(--border);
    border-radius:7px; padding:6px 9px; font-size:12px;
  }}
  .btn-pri {{
    background:var(--blue); color:#fff; border:1px solid var(--blue-hi);
    border-radius:8px; padding:7px 13px; font-size:12.5px; font-weight:700; cursor:pointer; white-space:nowrap;
  }}
  .btn-pri:disabled {{ opacity:0.45; cursor:not-allowed; }}
  .btn-sec {{
    background:var(--card-hi); color:var(--text); border:1px solid var(--border-hi);
    border-radius:8px; padding:6px 10px; font-size:12px; font-weight:600; cursor:pointer; white-space:nowrap;
  }}
  .prog-track {{ height:7px; border-radius:99px; background:#0d0d12; border:1px solid var(--border); overflow:hidden; }}
  .prog-fill {{ height:100%; width:0%; background:linear-gradient(90deg, #2563eb, #22c55e); transition:width 0.2s; }}
  .nudge-row {{ display:none; flex-wrap:wrap; gap:8px; align-items:center; font-size:11.5px; color:var(--dim); background:#0d0d12; border:1px solid var(--border); border-radius:8px; padding:7px 10px; }}
  .nudge-row.show {{ display:flex; }}
  .nudge-row input[type=number] {{ width:58px; background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:5px; padding:3px 5px; font-size:11.5px; }}
  .code-snip {{
    font-family:Consolas, monospace; font-size:11px; color:#cbd5e1;
    background:#09090c; border:1px solid var(--border); border-radius:7px; padding:8px 10px;
    white-space:pre-wrap; word-break:break-all;
  }}
  #divider {{
    position:absolute; top:0; bottom:0; left:50%; width:2px;
    background:#fff; box-shadow:0 0 10px rgba(0,0,0,0.85);
    transform:translateX(-1px); pointer-events:none;
  }}
  #knob {{
    position:absolute; top:50%; left:50%; width:44px; height:44px; border-radius:50%;
    background:#fff; color:#111; font-weight:800; font-size:14px;
    display:flex; align-items:center; justify-content:center;
    transform:translate(-50%,-50%); box-shadow:0 4px 18px rgba(0,0,0,0.7);
    pointer-events:none;
  }}
  .pill {{
    position:absolute; top:12px; padding:5px 11px; border-radius:8px;
    background:rgba(9,9,12,0.84); border:1px solid rgba(255,255,255,0.14);
    font-size:12px; font-weight:600; pointer-events:none; backdrop-filter:blur(6px);
    max-width:46%; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  }}
  .pill.left {{ left:12px; color:#93c5fd; }}
  .pill.right {{ right:12px; color:#86efac; }}
  .hint {{
    position:absolute; bottom:12px; left:50%; transform:translateX(-50%);
    padding:5px 12px; border-radius:99px; background:rgba(9,9,12,0.8);
    color:#d4d4d8; font-size:11.5px; pointer-events:none; white-space:nowrap;
  }}

  .metrics-row {{ display:flex; flex-wrap:wrap; gap:8px; }}
  .mcard {{
    flex:1 1 145px; background:var(--card); border:1px solid var(--border);
    border-radius:10px; padding:9px 11px;
  }}
  .mcard .k {{ font-size:11px; color:var(--dim); white-space:nowrap; }}
  .mcard .v {{ font-size:14.5px; font-weight:700; margin-top:2px; white-space:nowrap; font-variant-numeric:tabular-nums; }}
  .v-good {{ color:#4ade80; }}
  .v-blue {{ color:#93c5fd; }}

  .section {{ margin-top:34px; }}
  .section-hdr {{ display:flex; flex-wrap:wrap; align-items:flex-end; justify-content:space-between; gap:12px; margin-bottom:14px; }}
  .section-hdr h2 {{ margin:0; font-size:19px; font-weight:700; }}
  .section-hdr p {{ margin:4px 0 0; font-size:13px; color:var(--dim); }}

  .pipeline-banner {{
    background:var(--surface); border:1px solid var(--border); border-radius:12px;
    padding:14px 16px; margin-bottom:14px; display:flex; flex-wrap:wrap; gap:10px; align-items:center;
  }}
  .pipe-step {{
    background:var(--card); border:1px solid var(--border); border-radius:8px;
    padding:6px 10px; font-size:12px; color:var(--text); white-space:nowrap;
  }}
  .pipe-step b {{ color:#93c5fd; }}

  .spec-grid {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:12px; margin-bottom:16px; }}
  @media (max-width: 900px) {{ .spec-grid {{ grid-template-columns:1fr; }} }}
  .spec-card {{
    background:var(--surface); border:1px solid var(--border);
    border-radius:12px; padding:15px; display:flex; flex-direction:column; gap:10px;
  }}
  .spec-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }}
  .spec-name {{ font-size:15px; font-weight:700; }}
  .spec-repo {{ font-size:11.5px; color:var(--muted); font-family:Consolas, monospace; margin-top:2px; }}
  .spec-note {{ font-size:12.5px; color:var(--dim); }}
  .badge {{ font-size:11px; font-weight:700; padding:3px 9px; border-radius:99px; white-space:nowrap; }}
  .b-green {{ background:var(--green-bg); color:#86efac; border:1px solid #166534; }}
  .b-blue {{ background:var(--blue-bg); color:#93c5fd; border:1px solid #1d4ed8; }}
  .b-dim {{ background:#22222b; color:var(--dim); border:1px solid var(--border-hi); }}

  .kv-grid {{ display:grid; grid-template-columns:repeat(2, 1fr); gap:8px; }}
  @media (max-width: 600px) {{ .kv-grid {{ grid-template-columns:1fr; }} }}
  .kv {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:7px 10px; }}
  .kv span {{ display:block; font-size:10.5px; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; }}
  .kv b {{ display:block; font-size:12.5px; color:var(--text); margin-top:2px; font-weight:600; }}

  .table-wrap {{
    overflow-x:auto; background:var(--surface); border:1px solid var(--border);
    border-radius:12px;
  }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }}
  th {{ background:var(--card); color:var(--dim); font-size:11px; text-transform:uppercase; letter-spacing:0.06em; }}
  tr:last-child td {{ border-bottom:none; }}
  .num {{ font-variant-numeric:tabular-nums; }}
  .hi-cell {{ color:#86efac; font-weight:700; }}
  .ref-row td {{ color:var(--dim); background:rgba(217,119,6,0.06); }}
  .fit-pill {{ font-size:11px; font-weight:700; padding:2px 8px; border-radius:99px; white-space:nowrap; }}
  .fit-ok {{ background:var(--green-bg); color:#86efac; border:1px solid #166534; }}
  .fit-warn {{ background:var(--amber-bg); color:#fcd34d; border:1px solid #b45309; }}
  .fit-no {{ background:var(--red-bg); color:#fca5a5; border:1px solid #991b1b; }}
  .fit-dim {{ background:#22222b; color:var(--dim); border:1px solid var(--border-hi); }}
  .table-foot {{ font-size:11.5px; color:var(--muted); margin-top:8px; }}

  .filter-bar {{ display:flex; flex-wrap:wrap; gap:6px; }}
  .filter-bar button {{
    background:var(--card); color:var(--dim); border:1px solid var(--border);
    border-radius:8px; padding:6px 11px; font-size:12px; font-weight:600; cursor:pointer; white-space:nowrap;
  }}
  .filter-bar button.active {{ background:var(--blue); color:#fff; border-color:var(--blue-hi); }}

  .gallery {{ display:flex; flex-wrap:wrap; gap:12px; margin-top:12px; }}
  .gcard {{
    flex:1 1 285px; max-width:340px; background:var(--surface);
    border:1px solid var(--border); border-radius:12px; padding:10px;
    display:flex; flex-direction:column; gap:7px;
  }}
  .gcard.ref {{ border-color:#92400e; }}
  .gcard.local {{ border-color:#166534; }}
  .gcard.orig {{ border-color:#1d4ed8; }}
  .gtag {{ font-size:12.5px; font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .gcard img.thumb {{ width:100%; border-radius:6px; cursor:pointer; display:block; aspect-ratio:1/1; object-fit:cover; }}
  .gcrops {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:5px; }}
  .gcrop-box {{ position:relative; border-radius:5px; overflow:hidden; border:1px solid var(--border); cursor:pointer; background:#09090c; }}
  .gcrop-box img {{ width:100%; display:block; aspect-ratio:1/1; object-fit:cover; }}
  .gcrop-cap {{
    position:absolute; left:4px; bottom:4px; font-size:10px; font-weight:700;
    padding:1px 5px; border-radius:4px; background:rgba(9,9,12,0.8); color:#e4e4e7; pointer-events:none;
  }}
  .gmeta {{ font-size:11px; color:var(--dim); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .gacts {{ display:flex; gap:6px; }}
  .gacts button {{
    flex:1; background:var(--card); color:var(--text); border:1px solid var(--border);
    border-radius:6px; padding:5px 8px; font-size:12px; font-weight:600; cursor:pointer; white-space:nowrap;
  }}
  .gacts button:hover {{ background:var(--card-hi); border-color:var(--border-hi); }}
</style></head><body>

<div class="topbar">
  <div class="brand"><span class="dot"></span> Local Skin Editor · 4-Model Showcase</div>
  <div class="nav-links">
    <a href="#sliderSec">Live Compare</a>
    <a href="#specsSec">Models &amp; Hardware ETA</a>
    <a href="#gallerySec">All Outputs</a>
    <button class="gpu-pill" id="gpuPill" onclick="toggleBridgeDrawer()"><span class="gpu-dot"></span><span id="gpuPillTxt">Upload / Local RTX GPU</span></button>
    <span class="pill-meta">100% Local ($0) · {html.escape(source_dims)}</span>
  </div>
</div>

<div class="wrap">
  <div class="bridge-drawer" id="bridgeDrawer">
    <div class="bridge-grid">
      <div class="bridge-box">
        <div class="sec-title" style="margin:0;">Upload Your Own Photos (100% In-Browser · Zero Cloud)</div>
        <div class="drop-pair">
          <div class="drop-slot left-slot" id="dropLeft" onclick="document.getElementById('fileLeft').click()">
            <img id="slotLeftImg" alt="Left"/>
            <div class="drop-meta">
              <div class="drop-title">LEFT · Before / Original</div>
              <div class="drop-sub" id="slotLeftName">Original (source.jpg)</div>
              <div class="drop-cta">Click or drop photo here</div>
            </div>
            <input id="fileLeft" type="file" accept="image/*" style="display:none" onchange="handleSlotFile('left', this.files)"/>
          </div>
          <div class="drop-slot right-slot" id="dropRight" onclick="document.getElementById('fileRight').click()">
            <img id="slotRightImg" alt="Right"/>
            <div class="drop-meta">
              <div class="drop-title">RIGHT · After / Enhanced</div>
              <div class="drop-sub" id="slotRightName">FLUX.2 klein 4B</div>
              <div class="drop-cta">Click or drop photo here</div>
            </div>
            <input id="fileRight" type="file" accept="image/*" style="display:none" onchange="handleSlotFile('right', this.files)"/>
          </div>
        </div>
        <div class="row-inline">
          <button class="btn-sec" id="autoAlignBtn" onclick="autoAlignViaBridge()" title="Uses local GPU bridge 5-point landmarks + ECC">Auto-Align RIGHT to LEFT</button>
          <span style="font-size:11.5px;color:var(--muted);">Then click <b>Difference Blend</b> (or press <code>D</code>) to compare pixel-for-pixel.</span>
        </div>
      </div>

      <div class="bridge-box">
        <div class="row-inline" style="justify-content:space-between;">
          <div class="sec-title" style="margin:0;">Local RTX GPU Bridge (WebSocket · $0 Local Run)</div>
          <span id="bridgeBadge" class="badge b-dim">Offline</span>
        </div>
        <div class="row-inline">
          <input id="bridgeUrl" type="text" value="http://127.0.0.1:8742" style="flex:1;min-width:170px;" aria-label="Local Bridge URL"/>
          <button class="btn-sec" onclick="connectBridge()">Reconnect</button>
          <button class="btn-sec" id="unloadBtn" onclick="unloadBridgeVram()" disabled>Unload VRAM</button>
        </div>
        <div class="row-inline">
          <select id="gpuEngine">
            <option value="flux2_klein">FLUX.2 klein 4B (~9s · Best Pores)</option>
            <option value="flux1_dev_realskin">FLUX.1-dev + RealSkin v2 (~23s)</option>
            <option value="realvisxl">RealVisXL V5.0 (~8s)</option>
            <option value="z_image_turbo">Z-Image Turbo 8-bit (~16s)</option>
          </select>
          <select id="gpuMode">
            <option value="standard">Standard (Identity)</option>
            <option value="heavy">Heavy (Stronger)</option>
          </select>
          <label style="font-size:12px;color:var(--dim);">Realism <b id="gpuRealLbl">1.3</b>
            <input id="gpuReal" type="range" min="0.5" max="3.0" step="0.1" value="1.3" style="width:78px;" oninput="document.getElementById('gpuRealLbl').textContent=this.value"/>
          </label>
        </div>
        <div class="row-inline">
          <button class="btn-pri" id="gpuRunBtn" onclick="runOnLocalGpu()" disabled>Generate from Current LEFT ($0)</button>
          <label id="liveTexWrap" style="display:none;font-size:12px;color:var(--dim);">Live Texture (~270ms) <b id="liveTexLbl">0.37</b>
            <input id="liveTexRange" type="range" min="0.0" max="1.0" step="0.02" value="0.37" style="width:92px;" onchange="recompositeLiveTexture(Number(this.value))" oninput="document.getElementById('liveTexLbl').textContent=Number(this.value).toFixed(2)"/>
          </label>
        </div>
        <div class="prog-track"><div class="prog-fill" id="gpuProgFill"></div></div>
        <div id="gpuStatusTxt" style="font-size:11.5px;color:var(--dim);">Run local bridge on any RTX 4090 / 4080 laptop to generate live from this page:</div>
        <div class="code-snip">git clone https://github.com/aaronvstory/local-skin-editor.git &amp;&amp; cd local-skin-editor
launch_bridge.bat   (listens on http://127.0.0.1:8742 + ws://127.0.0.1:8742/v1/ws)</div>
      </div>
    </div>
  </div>

  <section id="sliderSec" class="studio">
    <div class="panel">
      <div>
        <div class="sec-title">1. Left Side (Baseline)</div>
        <div class="btn-stack" id="leftList"></div>
      </div>

      <div>
        <div class="sec-title">2. Right Side (Model to Inspect)</div>
        <div class="btn-stack" id="rightList"></div>
      </div>

      <div>
        <div class="sec-title">3. Local Model Mode &amp; Strength</div>
        <div class="seg" id="modeSeg">
          <button class="active" onclick="setMode('standard', this)">Standard (Identity)</button>
          <button onclick="setMode('heavy', this)">Heavy (Stronger)</button>
        </div>
        <div class="seg" style="margin-top:6px;" id="realSeg">
          <button class="active" onclick="setRealism(1.3, this)">Realism 1.3 (Balanced)</button>
          <button onclick="setRealism(3.0, this)">Realism 3.0 (Detailed)</button>
        </div>
      </div>

      <div>
        <div class="sec-title">4. Zoom View inside Slider</div>
        <div class="seg" id="viewSeg">
          <button class="active" onclick="setView('face_uri', false, this)">Face Close-Up</button>
          <button onclick="setView('cheek_uri', false, this)">200% Cheek</button>
          <button onclick="setView('eye_uri', false, this)">200% Eye</button>
          <button onclick="setView('lip_uri', false, this)">200% Lips</button>
          <button onclick="setView('full_uri', true, this)">Full 9:16</button>
        </div>
      </div>

      <div class="slider-ctrl">
        <div class="slider-row">
          <span class="sec-title" style="margin:0;">5. Fine Curtain Control</span>
          <b id="pctLabel">50%</b>
        </div>
        <input id="splitRange" type="range" min="0" max="100" value="50" oninput="setSplit(Number(this.value))"/>
        <div class="seg">
          <button onclick="setSplit(0)">All Right</button>
          <button onclick="setSplit(50)">Center 50%</button>
          <button onclick="setSplit(100)">All Left</button>
          <button onclick="swapSides()">Swap L/R</button>
        </div>
        <div class="kbd-hint" style="white-space:nowrap;">Keys: <code>&larr;</code> <code>&rarr;</code> · <code>Space</code> peek · <code>D</code> diff · <code>1</code>-<code>5</code> zoom</div>
      </div>
    </div>

    <div class="stage-card">
      <div class="stage-bar">
        <div class="stage-heading">
          <strong id="compareTitle">Comparing...</strong>
          <span class="stage-sub" id="compareSub">Aligned to source.jpg pixel coordinates</span>
        </div>
        <div class="seg" style="flex:0 0 auto;">
          <button id="blinkBtn" onmousedown="peekLeft(true)" onmouseup="peekLeft(false)" onmouseleave="peekLeft(false)" ontouchstart="peekLeft(true)" ontouchend="peekLeft(false)">Hold to Peek Left</button>
          <button onclick="swapSides()">Swap L/R</button>
          <button onclick="toggleBridgeDrawer()">+ Upload / Local GPU</button>
        </div>
      </div>

      <div class="mode-bar">
        <div class="mode-pills" id="compareModePills">
          <button class="active" data-cmode="split" onclick="setCompareMode('split')">Split Curtain</button>
          <button data-cmode="diff" onclick="setCompareMode('diff')">Difference Blend</button>
          <button data-cmode="overlay" onclick="setCompareMode('overlay')">Overlay Blend</button>
          <button onclick="quickEnhancorDiff()" title="Set LEFT=Enhancor enhancor-image.jpg, RIGHT=FLUX.2 klein 4B, Mode=Difference">Diff: Enhancor vs FLUX.2</button>
        </div>
        <div class="mode-extra" id="diffControls" style="display:none;">
          <label>Gain <b id="diffGainLbl">3.0x</b>
            <input id="diffGain" type="range" min="1" max="8" step="0.5" value="3" oninput="onDiffControl()"/>
          </label>
          <label style="cursor:pointer;"><input id="diffHeat" type="checkbox" onchange="onDiffControl()"/> Heatmap</label>
          <span id="diffStats" style="color:#c4b5fd;font-weight:600;white-space:nowrap;"></span>
        </div>
        <div class="mode-extra" id="overlayControls" style="display:none;">
          <label>RIGHT Opacity <b id="ovPctLbl">50%</b>
            <input id="ovRange" type="range" min="0" max="100" step="1" value="50" oninput="setOverlayOpacity(Number(this.value))"/>
          </label>
        </div>
      </div>

      <div class="nudge-row" id="nudgeRow">
        <span>Custom RIGHT Align Nudge:</span>
        <label>X <input id="nudgeX" type="number" value="0" step="1" oninput="applyNudge()"/>px</label>
        <label>Y <input id="nudgeY" type="number" value="0" step="1" oninput="applyNudge()"/>px</label>
        <label>Scale <input id="nudgeS" type="number" value="100" step="0.5" min="50" max="150" oninput="applyNudge()"/>%</label>
        <button class="btn-sec" onclick="resetNudge()">Reset</button>
      </div>

      <div class="stage-wrap">
        <div class="stage" id="stage">
          <img id="imgLeft" alt="Before"/>
          <div id="rightWrap"><img id="imgRight" alt="After"/></div>
          <canvas id="diffCanvas"></canvas>
          <div id="divider"></div>
          <div id="knob">&lt; &gt;</div>
          <div class="pill left" id="pillLeft">LEFT</div>
          <div class="pill right" id="pillRight">RIGHT</div>
          <div class="hint">Drag left and right to compare</div>
        </div>
      </div>

      <div class="metrics-row" id="metricsRow"></div>
    </div>
  </section>

  <section id="specsSec" class="section">
    <div class="section-hdr">
      <div>
        <h2>Models Tested, Architecture &amp; Hardware ETAs</h2>
        <p>Every local engine runs inside the same identity-preserving face pipeline with zero cloud uploads and $0 per photo.</p>
      </div>
    </div>

    <div class="pipeline-banner">
      <div class="pipe-step"><b>1.</b> 1.65x face crop + BiSeNet 19-class parse</div>
      <div class="pipe-step"><b>2.</b> Local GPU diffusion (no cloud API)</div>
      <div class="pipe-step"><b>3.</b> Sub-pixel ECC align + dual-parse eye/lip/hair lock</div>
      <div class="pipe-step"><b>4.</b> 3-band skin transfer + native paste-back (~300 ms live texture knob)</div>
    </div>

    <div class="spec-grid">
      {''.join(spec_cards_html)}
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>License</th>
            <th>Disk</th>
            <th>VRAM</th>
            <th>4090 Laptop · Measured</th>
            <th>4080 Laptop · Est.</th>
            <th>M1 Pro 16 GB · Est.</th>
            <th>Mac Fit</th>
          </tr>
        </thead>
        <tbody>
          {''.join(eta_rows_html)}
        </tbody>
      </table>
    </div>
    <div class="table-foot">
      Measured column reports actual 36-pass averages (6 portraits x 6 presets) on an RTX 4090 Laptop GPU (16 GB VRAM).
      RTX 4080 Laptop (12 GB) and MacBook Pro M1 Pro (16 GB unified RAM) ETAs are estimates scaled from memory fit, bandwidth, and step count.
      Mac 16 GB leaves ~10.5 to 12 GB wired memory for Metal/MPS; FLUX.2 klein 4B runs cleanly via sequential offload or 4-bit MLX.
    </div>
  </section>

  <section id="gallerySec" class="section">
    <div class="section-hdr">
      <div>
        <h2>All Rendered Outputs ({total_count} Total: 1 Original · {ref_count} Paid Refs · {local_count} Local $0)</h2>
        <p>Click any portrait or 200% zoom tile to inspect it in the live slider above.</p>
      </div>
      <div class="filter-bar" id="filterBar">
        <button class="active" onclick="setFilter('all', this)">All ({total_count})</button>
        <button onclick="setFilter('flux', this)">FLUX Models Only</button>
        <button onclick="setFilter('local', this)">All Local $0 ({local_count})</button>
        <button onclick="setFilter('ref', this)">Enhancor Paid Refs ({ref_count})</button>
        <button onclick="setFilter('std13', this)">Standard r=1.3</button>
        <button onclick="setFilter('heavy30', this)">Heavy r=3.0</button>
      </div>
    </div>
    <div class="gallery" id="gallery"></div>
  </section>
</div>

<script>
const ENTRIES = {entries_json};
const BY_ID = Object.fromEntries(ENTRIES.map(e => [e.id, e]));

let leftId = "original";
let rightModelKey = null;
let rightExactId = null;
let mode = "standard";
let realism = 1.3;
let viewKey = "face_uri";
let splitPct = 50;
let savedSplitBeforePeek = 50;
let galleryFilter = "all";
let compareMode = "split"; // "split" | "diff" | "overlay"
let overlayOpacity = 0.5;
let nudgeX = 0, nudgeY = 0, nudgeS = 100;
let bridgeOnline = false;
let bridgeWs = null;
let activeLiveJobId = null;
let activeLiveEntryId = null;
let customCount = 0;

function getLocalEngines() {{
  return [...new Set(ENTRIES.filter(e => e.group === "LOCAL").map(e => e.engine_key))];
}}
function getOfficialRefs() {{
  return ENTRIES.filter(e => e.group === "ENHANCOR OFFICIAL");
}}
function getCustomUploads() {{
  return ENTRIES.filter(e => e.group === "CUSTOM UPLOAD");
}}

const initLocals = getLocalEngines();
const initRefs = getOfficialRefs();
if (initLocals.length > 0) {{
  rightModelKey = initLocals[0];
}} else if (initRefs.length > 0) {{
  rightExactId = initRefs[0].id;
}} else {{
  rightExactId = "original";
}}

function resolveRight() {{
  if (rightExactId && BY_ID[rightExactId]) return BY_ID[rightExactId];
  const exact = ENTRIES.find(e => e.group === "LOCAL" && e.engine_key === rightModelKey && e.mode === mode && Math.abs(e.realism - realism) < 0.05);
  if (exact) return exact;
  return ENTRIES.find(e => e.group === "LOCAL" && e.engine_key === rightModelKey) || ENTRIES[0];
}}

function setSplit(pct) {{
  splitPct = Math.max(0, Math.min(100, pct));
  document.getElementById("rightWrap").style.clipPath = compareMode === "split" ? `inset(0 0 0 ${{splitPct}}%)` : "none";
  document.getElementById("divider").style.left = `${{splitPct}}%`;
  document.getElementById("knob").style.left = `${{splitPct}}%`;
  document.getElementById("splitRange").value = Math.round(splitPct);
  document.getElementById("pctLabel").textContent = `${{Math.round(splitPct)}}%`;
}}

function peekLeft(active) {{
  if (compareMode === "diff") {{
    document.getElementById("diffCanvas").style.display = active ? "none" : "block";
    return;
  }}
  if (compareMode === "overlay") {{
    document.getElementById("rightWrap").style.opacity = active ? "0" : String(overlayOpacity);
    return;
  }}
  if (active) {{
    savedSplitBeforePeek = splitPct;
    setSplit(100);
  }} else {{
    setSplit(savedSplitBeforePeek);
  }}
}}

function setCompareMode(m) {{
  compareMode = m;
  const st = document.getElementById("stage");
  st.classList.remove("mode-diff", "mode-overlay");
  if (m === "diff") st.classList.add("mode-diff");
  if (m === "overlay") st.classList.add("mode-overlay");
  document.querySelectorAll("#compareModePills button[data-cmode]").forEach(b => {{
    b.classList.remove("active", "diff-active");
    if (b.dataset.cmode === m) b.classList.add(m === "diff" ? "diff-active" : "active");
  }});
  document.getElementById("diffControls").style.display = m === "diff" ? "flex" : "none";
  document.getElementById("overlayControls").style.display = m === "overlay" ? "flex" : "none";
  document.getElementById("rightWrap").style.opacity = m === "overlay" ? String(overlayOpacity) : "1";
  const r = resolveRight();
  const rErr = r.align_err_px == null ? "custom / unmeasured" : `${{r.align_err_px}} px`;
  document.getElementById("compareSub").textContent = `Mode: ${{m.toUpperCase()}} · RIGHT landmark residual: ${{rErr}}`;
  setSplit(splitPct);
  if (m === "diff") renderDifferenceCanvas();
}}

function setOverlayOpacity(pct) {{
  overlayOpacity = Math.max(0, Math.min(100, pct)) / 100;
  document.getElementById("ovPctLbl").textContent = `${{Math.round(overlayOpacity * 100)}}%`;
  if (compareMode === "overlay") document.getElementById("rightWrap").style.opacity = String(overlayOpacity);
}}

function onDiffControl() {{
  const g = Number(document.getElementById("diffGain").value);
  document.getElementById("diffGainLbl").textContent = `${{g.toFixed(1)}}x`;
  if (compareMode === "diff") renderDifferenceCanvas();
}}

function quickEnhancorDiff() {{
  const pref = ENTRIES.find(e => e.id === "enhancor_enhancor-image.jpg") || getOfficialRefs()[0];
  if (pref) leftId = pref.id;
  rightModelKey = "flux2_klein";
  rightExactId = null;
  mode = "standard";
  realism = 1.3;
  renderSidebar();
  renderStage();
  setCompareMode("diff");
}}

function applyNudge() {{
  nudgeX = Number(document.getElementById("nudgeX").value) || 0;
  nudgeY = Number(document.getElementById("nudgeY").value) || 0;
  nudgeS = Number(document.getElementById("nudgeS").value) || 100;
  const rImg = document.getElementById("imgRight");
  rImg.style.transform = (nudgeX === 0 && nudgeY === 0 && nudgeS === 100)
    ? ""
    : `translate(${{nudgeX}}px, ${{nudgeY}}px) scale(${{nudgeS / 100}})`;
  if (compareMode === "diff") renderDifferenceCanvas();
}}

function resetNudge() {{
  document.getElementById("nudgeX").value = "0";
  document.getElementById("nudgeY").value = "0";
  document.getElementById("nudgeS").value = "100";
  applyNudge();
}}

function renderDifferenceCanvas() {{
  const imgL = document.getElementById("imgLeft");
  const imgR = document.getElementById("imgRight");
  const cvs = document.getElementById("diffCanvas");
  if (!imgL.complete || !imgR.complete || !imgL.naturalWidth || !imgR.naturalWidth) return;
  const w = Math.min(880, imgL.naturalWidth);
  const h = Math.round(w * (imgL.naturalHeight / imgL.naturalWidth));
  cvs.width = w;
  cvs.height = h;
  const ctx = cvs.getContext("2d", {{ willReadFrequently: true }});
  const c1 = document.createElement("canvas");
  c1.width = w; c1.height = h;
  const x1 = c1.getContext("2d");
  x1.drawImage(imgL, 0, 0, w, h);
  const d1 = x1.getImageData(0, 0, w, h).data;

  const c2 = document.createElement("canvas");
  c2.width = w; c2.height = h;
  const x2 = c2.getContext("2d");
  const sc = nudgeS / 100;
  const dw = w * sc, dh = h * sc;
  const dx = (w - dw) / 2 + nudgeX;
  const dy = (h - dh) / 2 + nudgeY;
  x2.drawImage(imgR, dx, dy, dw, dh);
  const d2 = x2.getImageData(0, 0, w, h).data;

  const out = ctx.createImageData(w, h);
  const o = out.data;
  const gain = Number(document.getElementById("diffGain").value) || 3;
  const heat = document.getElementById("diffHeat").checked;
  let sumD = 0, maxD = 0;
  const nPx = w * h;
  for (let i = 0; i < d1.length; i += 4) {{
    const dr = Math.abs(d1[i] - d2[i]);
    const dg = Math.abs(d1[i + 1] - d2[i + 1]);
    const db = Math.abs(d1[i + 2] - d2[i + 2]);
    const lum = (dr + dg + db) / 3;
    sumD += lum;
    if (lum > maxD) maxD = lum;
    if (heat) {{
      const v = Math.min(255, lum * gain);
      o[i] = Math.min(255, v * 1.6);
      o[i + 1] = Math.min(255, Math.max(0, (v - 75) * 1.6));
      o[i + 2] = Math.min(255, Math.max(0, 140 - Math.abs(v - 90) * 1.6));
      o[i + 3] = 255;
    }} else {{
      o[i] = Math.min(255, dr * gain);
      o[i + 1] = Math.min(255, dg * gain);
      o[i + 2] = Math.min(255, db * gain);
      o[i + 3] = 255;
    }}
  }}
  ctx.putImageData(out, 0, 0);
  const meanD = (sumD / nPx).toFixed(1);
  document.getElementById("diffStats").textContent = `Mean Δ ${{meanD}} · Max Δ ${{Math.round(maxD)}}`;
}}

document.getElementById("imgLeft").addEventListener("load", () => {{ if (compareMode === "diff") renderDifferenceCanvas(); }});
document.getElementById("imgRight").addEventListener("load", () => {{ if (compareMode === "diff") renderDifferenceCanvas(); }});

function toggleBridgeDrawer(forceOpen) {{
  const el = document.getElementById("bridgeDrawer");
  if (typeof forceOpen === "boolean") el.classList.toggle("open", forceOpen);
  else el.classList.toggle("open");
}}

function addCustomEntry(name, dataUri, w, h, targetSide) {{
  customCount += 1;
  const cid = `custom_${{Date.now()}}_${{customCount}}`;
  const shortN = name.length > 26 ? name.slice(0, 24) + ".." : name;
  const ent = {{
    id: cid,
    group: "CUSTOM UPLOAD",
    engine_key: "custom",
    label: `Custom · ${{name}}`,
    short_label: `Custom: ${{shortN}}`,
    mode: "",
    realism: 0,
    warm_s: 0,
    vram_mib: 0,
    recomp_ms: 0,
    identity_cos: null,
    align_err_px: null,
    native_dims: `${{w}}x${{h}}`,
    face_uri: dataUri,
    full_uri: dataUri,
    cheek_uri: dataUri,
    eye_uri: dataUri,
    lip_uri: dataUri,
  }};
  ENTRIES.push(ent);
  BY_ID[cid] = ent;
  if (targetSide === "left") leftId = cid;
  else rightExactId = cid;
  renderSidebar();
  renderStage();
  renderGallery();
  return ent;
}}

function handleSlotFile(side, fileList) {{
  const file = (fileList && fileList[0]) || null;
  if (!file) return;
  const reader = new FileReader();
  reader.onload = ev => {{
    const uri = ev.target.result;
    const im = new Image();
    im.onload = () => {{
      addCustomEntry(file.name, uri, im.naturalWidth, im.naturalHeight, side);
    }};
    im.src = uri;
  }};
  reader.readAsDataURL(file);
}}

[["dropLeft", "left"], ["dropRight", "right"]].forEach(([elId, side]) => {{
  const el = document.getElementById(elId);
  el.addEventListener("dragover", e => {{ e.preventDefault(); el.classList.add("over"); }});
  el.addEventListener("dragleave", () => el.classList.remove("over"));
  el.addEventListener("drop", e => {{
    e.preventDefault(); el.classList.remove("over");
    handleSlotFile(side, e.dataTransfer.files);
  }});
}});

function getBridgeBase() {{
  return (document.getElementById("bridgeUrl").value || "http://127.0.0.1:8742").trim().replace(/\/+$/, "");
}}

function setBridgeUi(online, text, gpuText) {{
  bridgeOnline = online;
  const pill = document.getElementById("gpuPill");
  const badge = document.getElementById("bridgeBadge");
  pill.classList.toggle("online", online);
  document.getElementById("gpuPillTxt").textContent = online ? gpuText : "Upload / Local RTX GPU";
  badge.textContent = online ? gpuText : "Offline";
  badge.className = "badge " + (online ? "b-green" : "b-dim");
  document.getElementById("gpuRunBtn").disabled = !online;
  document.getElementById("unloadBtn").disabled = !online;
  if (text) document.getElementById("gpuStatusTxt").textContent = text;
}}

async function connectBridge() {{
  const base = getBridgeBase();
  try {{
    const res = await fetch(`${{base}}/v1/health`, {{ mode: "cors" }});
    if (!res.ok) throw new Error(`HTTP ${{res.status}}`);
    const data = await res.json();
    const g = data.gpu || {{}};
    const gTxt = g.available ? `${{g.name.replace("NVIDIA GeForce ", "")}} · $0` : "Local Bridge Ready · $0";
    setBridgeUi(true, `Connected to ${{base}} · Loaded: ${{data.loaded_engine || "idle"}} · VRAM ${{g.vram_used_mib || 0}}/${{g.vram_total_mib || 0}} MiB`, gTxt);
    openBridgeWs(base);
  }} catch (_err) {{
    setBridgeUi(false, "Bridge offline. Run launch_bridge.bat on your RTX 4090 / 4080 laptop, then click Reconnect.", "");
  }}
}}

function openBridgeWs(base) {{
  if (bridgeWs) {{ try {{ bridgeWs.close(); }} catch (_e) {{}} }}
  const wsUrl = base.replace(/^http/, "ws") + "/v1/ws";
  try {{
    bridgeWs = new WebSocket(wsUrl);
    bridgeWs.onmessage = ev => {{
      try {{
        const msg = JSON.parse(ev.data);
        if (msg.type === "progress") {{
          document.getElementById("gpuProgFill").style.width = `${{msg.pct || 0}}%`;
          document.getElementById("gpuStatusTxt").textContent = `[${{msg.stage}}] ${{msg.detail}}`;
        }}
      }} catch (_e) {{}}
    }};
    bridgeWs.onclose = () => {{ bridgeWs = null; }};
  }} catch (_e) {{}}
}}

async function runOnLocalGpu() {{
  if (!bridgeOnline) return;
  const l = BY_ID[leftId] || ENTRIES[0];
  const base = getBridgeBase();
  const engine = document.getElementById("gpuEngine").value;
  const gMode = document.getElementById("gpuMode").value;
  const gReal = Number(document.getElementById("gpuReal").value);
  const gTex = Number(document.getElementById("liveTexRange").value) || 0.37;
  document.getElementById("gpuRunBtn").disabled = true;
  document.getElementById("gpuProgFill").style.width = "6%";
  document.getElementById("gpuStatusTxt").textContent = "Sending image to local GPU (127.0.0.1)...";
  try {{
    const res = await fetch(`${{base}}/v1/enhance`, {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        image_b64: l.full_uri || l.face_uri,
        engine,
        mode: gMode,
        realism: gReal,
        texture: gTex,
        label: l.short_label,
      }}),
    }});
    if (!res.ok) {{
      const err = await res.json().catch(() => ({{ detail: `HTTP ${{res.status}}` }}));
      throw new Error(err.detail || `HTTP ${{res.status}}`);
    }}
    const d = await res.json();
    const origId = `live_orig_${{d.job_id}}`;
    const outId = `live_out_${{d.job_id}}`;
    const origEnt = {{
      id: origId, group: "CUSTOM UPLOAD", engine_key: "custom",
      label: `Aligned Input · ${{l.short_label}}`, short_label: `Input: ${{l.short_label}}`,
      mode: "", realism: 0, warm_s: 0, vram_mib: 0, recomp_ms: 0, identity_cos: 1.0, align_err_px: 0,
      native_dims: d.native_dims,
      face_uri: d.orig_face_uri, full_uri: d.orig_full_uri,
      cheek_uri: d.orig_cheek_uri, eye_uri: d.orig_eye_uri, lip_uri: d.orig_lip_uri,
    }};
    const outEnt = {{
      id: outId, group: "LOCAL", engine_key: d.engine,
      label: `${{d.engine_label}} · Live ${{d.mode}} r=${{d.realism}}`,
      short_label: `Live: ${{d.engine_label}}`,
      mode: d.mode, realism: d.realism, warm_s: d.warm_s, vram_mib: d.vram_mib,
      recomp_ms: d.recomp_ms, identity_cos: d.identity_cos, align_err_px: d.align_err_px,
      native_dims: d.native_dims,
      face_uri: d.face_uri, full_uri: d.full_uri,
      cheek_uri: d.cheek_uri, eye_uri: d.eye_uri, lip_uri: d.lip_uri,
    }};
    ENTRIES.push(origEnt, outEnt);
    BY_ID[origId] = origEnt;
    BY_ID[outId] = outEnt;
    leftId = origId;
    rightExactId = outId;
    activeLiveJobId = d.job_id;
    activeLiveEntryId = outId;
    document.getElementById("liveTexWrap").style.display = "inline-flex";
    renderSidebar();
    renderStage();
    renderGallery();
  }} catch (e) {{
    document.getElementById("gpuStatusTxt").textContent = `Error: ${{e.message}}`;
  }} finally {{
    document.getElementById("gpuRunBtn").disabled = !bridgeOnline;
  }}
}}

async function recompositeLiveTexture(tex) {{
  if (!bridgeOnline || !activeLiveJobId || !activeLiveEntryId) return;
  const base = getBridgeBase();
  try {{
    const res = await fetch(`${{base}}/v1/recomposite`, {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ job_id: activeLiveJobId, texture: tex }}),
    }});
    if (!res.ok) return;
    const d = await res.json();
    const ent = BY_ID[activeLiveEntryId];
    if (ent) {{
      ent.face_uri = d.face_uri;
      ent.full_uri = d.full_uri;
      ent.cheek_uri = d.cheek_uri;
      ent.eye_uri = d.eye_uri;
      ent.lip_uri = d.lip_uri;
      ent.recomp_ms = d.recomp_ms;
      document.getElementById("gpuStatusTxt").textContent = `Recomposited texture=${{tex.toFixed(2)}} in ${{d.recomp_ms}} ms (zero GPU rerun)`;
      renderStage();
    }}
  }} catch (_e) {{}}
}}

async function autoAlignViaBridge() {{
  if (!bridgeOnline) {{
    document.getElementById("gpuStatusTxt").textContent = "Start local bridge (launch_bridge.bat) to auto-align custom images, or use the manual X/Y/Scale nudge below.";
    document.getElementById("nudgeRow").classList.add("show");
    return;
  }}
  const l = BY_ID[leftId] || ENTRIES[0];
  const r = resolveRight();
  const base = getBridgeBase();
  document.getElementById("gpuStatusTxt").textContent = "Auto-aligning RIGHT to LEFT via 5-point landmarks + ECC...";
  try {{
    const res = await fetch(`${{base}}/v1/align-pair`, {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ source_b64: l.full_uri || l.face_uri, target_b64: r.full_uri || r.face_uri }}),
    }});
    if (!res.ok) throw new Error(`HTTP ${{res.status}}`);
    const d = await res.json();
    r.face_uri = d.face_uri;
    r.full_uri = d.full_uri;
    r.cheek_uri = d.cheek_uri;
    r.eye_uri = d.eye_uri;
    r.lip_uri = d.lip_uri;
    r.align_err_px = d.align_err_px;
    r.identity_cos = d.identity_cos;
    resetNudge();
    renderStage();
    document.getElementById("gpuStatusTxt").textContent = `Auto-aligned cleanly! Landmark residual: ${{d.align_err_px}} px`;
  }} catch (e) {{
    document.getElementById("gpuStatusTxt").textContent = `Auto-align error: ${{e.message}}`;
  }}
}}

async function unloadBridgeVram() {{
  if (!bridgeOnline) return;
  await fetch(`${{getBridgeBase()}}/v1/unload`, {{ method: "POST" }});
  connectBridge();
}}

function renderSidebar() {{
  const localEngines = getLocalEngines();
  const officialRefs = getOfficialRefs();
  const customs = getCustomUploads();
  const leftList = document.getElementById("leftList");
  const leftItems = [
    BY_ID["original"],
    ...customs,
    ...localEngines.map(k => ENTRIES.find(e => e.group === "LOCAL" && e.engine_key === k && e.mode === mode && Math.abs(e.realism - realism) < 0.05) || ENTRIES.find(e => e.engine_key === k)),
    ...officialRefs
  ].filter(Boolean);

  leftList.innerHTML = leftItems.map(e => {{
    const active = e.id === leftId ? "active-left" : "";
    const tag = e.group === "ORIGINAL" ? "ORIGINAL" : (e.group === "ENHANCOR OFFICIAL" ? "PAID REF" : (e.group === "CUSTOM UPLOAD" ? "CUSTOM" : "LOCAL $0"));
    return `<button class="pick-btn ${{active}}" onclick="pickLeft('${{e.id}}')"><span>${{e.short_label}}</span><span class="tag-mini">${{tag}}</span></button>`;
  }}).join("");

  const rightList = document.getElementById("rightList");
  const rightBtns = [];
  for (const c of customs) {{
    const active = (rightExactId === c.id) ? "active-ref" : "";
    rightBtns.push(`<button class="pick-btn ${{active}}" onclick="pickRightExact('${{c.id}}')"><span>${{c.short_label}}</span><span class="tag-mini">CUSTOM</span></button>`);
  }}
  for (const k of localEngines) {{
    const sample = ENTRIES.find(e => e.group === "LOCAL" && e.engine_key === k && e.mode === mode && Math.abs(e.realism - realism) < 0.05) || ENTRIES.find(e => e.engine_key === k);
    const active = (!rightExactId && rightModelKey === k) ? "active-right" : "";
    rightBtns.push(`<button class="pick-btn ${{active}}" onclick="pickRightModel('${{k}}')"><span>${{sample.short_label}}</span><span class="tag-mini">${{sample.warm_s}}s · $0</span></button>`);
  }}
  for (const ref of officialRefs) {{
    const active = (rightExactId === ref.id) ? "active-ref" : "";
    rightBtns.push(`<button class="pick-btn ${{active}}" onclick="pickRightExact('${{ref.id}}')"><span>${{ref.short_label}}</span><span class="tag-mini">PAID REF</span></button>`);
  }}
  rightList.innerHTML = rightBtns.join("");
}}

function renderStage() {{
  const l = BY_ID[leftId] || ENTRIES[0];
  const r = resolveRight();
  document.getElementById("imgLeft").src = l[viewKey] || l.face_uri;
  document.getElementById("imgRight").src = r[viewKey] || r.face_uri;
  document.getElementById("slotLeftImg").src = l.face_uri;
  document.getElementById("slotRightImg").src = r.face_uri;
  document.getElementById("slotLeftName").textContent = l.short_label;
  document.getElementById("slotRightName").textContent = r.short_label;
  document.getElementById("pillLeft").textContent = `LEFT · ${{l.label}}`;
  document.getElementById("pillRight").textContent = `RIGHT · ${{r.label}}`;
  document.getElementById("compareTitle").textContent = `${{l.short_label}}  vs  ${{r.label}}`;
  const rErr = r.align_err_px == null ? "custom / unmeasured" : `${{r.align_err_px}} px`;
  document.getElementById("compareSub").textContent = `Mode: ${{compareMode.toUpperCase()}} · RIGHT landmark residual: ${{rErr}}`;
  document.getElementById("nudgeRow").classList.toggle("show", r.group === "CUSTOM UPLOAD" || l.group === "CUSTOM UPLOAD");

  const simPct = v => v == null ? "n/a" : `${{(v * 100).toFixed(1)}}%`;
  const isLocal = r.group === "LOCAL";
  document.getElementById("metricsRow").innerHTML = `
    <div class="mcard"><div class="k">Cost per Image</div><div class="v ${{isLocal ? 'v-good' : ''}}">${{isLocal ? "$0 (Local GPU)" : (r.group === "ENHANCOR OFFICIAL" ? "Paid Credits" : "$0 Local/Upload")}}</div></div>
    <div class="mcard"><div class="k">RTX 4090 Speed</div><div class="v v-blue">${{r.warm_s > 0 ? r.warm_s + " s" : "Ref / Upload"}}</div></div>
    <div class="mcard"><div class="k">Peak VRAM</div><div class="v">${{r.vram_mib > 0 ? (r.vram_mib/1024).toFixed(1) + " GB" : "n/a"}}</div></div>
    <div class="mcard"><div class="k">Identity Match</div><div class="v ${{r.identity_cos >= 0.92 ? 'v-good' : ''}}">${{simPct(r.identity_cos)}}</div></div>
    <div class="mcard"><div class="k">Alignment Residual</div><div class="v">${{rErr}}</div></div>
    <div class="mcard"><div class="k">Native Resolution</div><div class="v">${{r.native_dims}}</div></div>
  `;
  if (compareMode === "diff") setTimeout(renderDifferenceCanvas, 30);
}}

function matchesFilter(e) {{
  if (galleryFilter === "all") return true;
  if (galleryFilter === "local") return e.group === "LOCAL";
  if (galleryFilter === "ref") return e.group === "ENHANCOR OFFICIAL" || e.group === "ORIGINAL";
  if (galleryFilter === "flux") return e.group === "ORIGINAL" || e.engine_key === "flux2_klein" || e.engine_key === "flux1_dev_realskin";
  if (galleryFilter === "std13") return e.group !== "LOCAL" || (e.mode === "standard" && Math.abs(e.realism - 1.3) < 0.05);
  if (galleryFilter === "heavy30") return e.group !== "LOCAL" || (e.mode === "heavy" && Math.abs(e.realism - 3.0) < 0.05);
  return true;
}}

function setFilter(f, btn) {{
  galleryFilter = f;
  document.querySelectorAll("#filterBar button").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  renderGallery();
}}

function renderGallery() {{
  const gal = document.getElementById("gallery");
  gal.innerHTML = ENTRIES.filter(matchesFilter).map(e => {{
    const cls = e.group === "ORIGINAL" ? "gcard orig" : (e.group === "ENHANCOR OFFICIAL" || e.group === "CUSTOM UPLOAD" ? "gcard ref" : "gcard local");
    const sim = e.identity_cos == null ? "n/a" : `${{(e.identity_cos * 100).toFixed(1)}}%`;
    const speed = e.warm_s > 0 ? `${{e.warm_s}}s · ${{(e.vram_mib/1024).toFixed(1)}}GB · $0` : e.group;
    return `<div class="${{cls}}">
      <div class="gtag" title="${{e.label}}">${{e.label}}</div>
      <img class="thumb" src="${{e.face_uri}}" onclick="pickRightExact('${{e.id}}')" title="Load on RIGHT"/>
      <div class="gcrops">
        <div class="gcrop-box" onclick="pickRightExact('${{e.id}}'); setView('cheek_uri', false, document.querySelectorAll('#viewSeg button')[1])" title="200% cheek skin"><img src="${{e.cheek_uri}}" alt="Cheek"/><span class="gcrop-cap">Cheek</span></div>
        <div class="gcrop-box" onclick="pickRightExact('${{e.id}}'); setView('eye_uri', false, document.querySelectorAll('#viewSeg button')[2])" title="200% eye and brow"><img src="${{e.eye_uri}}" alt="Eye"/><span class="gcrop-cap">Eye</span></div>
        <div class="gcrop-box" onclick="pickRightExact('${{e.id}}'); setView('lip_uri', false, document.querySelectorAll('#viewSeg button')[3])" title="200% lips and chin"><img src="${{e.lip_uri}}" alt="Lips"/><span class="gcrop-cap">Lips</span></div>
      </div>
      <div class="gmeta" title="${{speed}} · ID ${{sim}} · ${{e.native_dims}}">${{speed}} · ID ${{sim}} · ${{e.native_dims}}</div>
      <div class="gacts">
        <button onclick="pickLeft('${{e.id}}')">Set LEFT</button>
        <button onclick="pickRightExact('${{e.id}}')">Set RIGHT</button>
      </div>
    </div>`;
  }}).join("");
}}

function pickLeft(id) {{ leftId = id; renderSidebar(); renderStage(); window.scrollTo({{top:0, behavior:"smooth"}}); }}
function pickRightModel(key) {{ rightModelKey = key; rightExactId = null; renderSidebar(); renderStage(); }}
function pickRightExact(id) {{ rightExactId = id; renderSidebar(); renderStage(); window.scrollTo({{top:0, behavior:"smooth"}}); }}
function setMode(m, btn) {{
  mode = m; rightExactId = null;
  document.querySelectorAll("#modeSeg button").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderSidebar(); renderStage();
}}
function setRealism(r, btn) {{
  realism = r; rightExactId = null;
  document.querySelectorAll("#realSeg button").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderSidebar(); renderStage();
}}
function setView(key, isPortrait, btn) {{
  viewKey = key;
  document.getElementById("stage").classList.toggle("portrait", isPortrait);
  document.querySelectorAll("#viewSeg button").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  renderStage();
}}
function swapSides() {{
  const r = resolveRight();
  const oldL = leftId;
  leftId = r.id;
  rightExactId = oldL;
  renderSidebar(); renderStage();
}}

const stage = document.getElementById("stage");
let dragging = false;
function updateFromEvent(e) {{
  if (compareMode !== "split") return;
  const rect = stage.getBoundingClientRect();
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  setSplit(((clientX - rect.left) / rect.width) * 100);
}}
stage.addEventListener("mousedown", e => {{ if (compareMode === "split") {{ dragging = true; updateFromEvent(e); }} }});
window.addEventListener("mousemove", e => {{ if (dragging) updateFromEvent(e); }});
window.addEventListener("mouseup", () => dragging = false);
stage.addEventListener("touchstart", e => {{ if (compareMode === "split") {{ dragging = true; updateFromEvent(e); }} }}, {{passive:true}});
stage.addEventListener("touchmove", e => {{ if (dragging) updateFromEvent(e); }}, {{passive:true}});
stage.addEventListener("touchend", () => dragging = false);

let spacePeeking = false;
window.addEventListener("keydown", e => {{
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.key === "ArrowLeft") {{ e.preventDefault(); setSplit(splitPct - (e.shiftKey ? 10 : 2)); }}
  else if (e.key === "ArrowRight") {{ e.preventDefault(); setSplit(splitPct + (e.shiftKey ? 10 : 2)); }}
  else if (e.key === "d" || e.key === "D") {{ e.preventDefault(); setCompareMode(compareMode === "diff" ? "split" : "diff"); }}
  else if (e.code === "Space" && !spacePeeking) {{ e.preventDefault(); spacePeeking = true; peekLeft(true); }}
  else if (["1","2","3","4","5"].includes(e.key)) {{
    const btns = document.querySelectorAll("#viewSeg button");
    const idx = Number(e.key) - 1;
    if (btns[idx]) btns[idx].click();
  }}
}});
window.addEventListener("keyup", e => {{
  if (e.code === "Space" && spacePeeking) {{ spacePeeking = false; peekLeft(false); }}
}});

renderSidebar();
renderStage();
renderGallery();
setSplit(50);
connectBridge();
</script>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    print(f"[studio] Wrote 4-Model Showcase Studio -> {out_path} ({out_path.stat().st_size // 1024} KB)", flush=True)
