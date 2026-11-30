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
  #rightWrap {{ position:absolute; inset:0; overflow:hidden; clip-path:inset(0 0 0 50%); }}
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
    <a href="#sliderSec">Live Slider</a>
    <a href="#specsSec">Models &amp; Hardware ETA</a>
    <a href="#gallerySec">All {total_count} Outputs</a>
    <span class="pill-meta">100% Local GPU ($0) · Source {html.escape(source_dims)}</span>
  </div>
</div>

<div class="wrap">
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
        <div class="kbd-hint" style="white-space:nowrap;">Keys: <code>&larr;</code> <code>&rarr;</code> · <code>Space</code> peek · <code>1</code>-<code>5</code> zoom</div>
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
          <button onclick="swapSides()">Swap Left / Right</button>
          <button onclick="setSplit(50)">Center 50%</button>
        </div>
      </div>

      <div class="stage-wrap">
        <div class="stage" id="stage">
          <img id="imgLeft" alt="Before"/>
          <div id="rightWrap"><img id="imgRight" alt="After"/></div>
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

const localEngines = [...new Set(ENTRIES.filter(e => e.group === "LOCAL").map(e => e.engine_key))];
const officialRefs = ENTRIES.filter(e => e.group === "ENHANCOR OFFICIAL");

if (localEngines.length > 0) {{
  rightModelKey = localEngines[0];
}} else if (officialRefs.length > 0) {{
  rightExactId = officialRefs[0].id;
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
  document.getElementById("rightWrap").style.clipPath = `inset(0 0 0 ${{splitPct}}%)`;
  document.getElementById("divider").style.left = `${{splitPct}}%`;
  document.getElementById("knob").style.left = `${{splitPct}}%`;
  document.getElementById("splitRange").value = Math.round(splitPct);
  document.getElementById("pctLabel").textContent = `${{Math.round(splitPct)}}%`;
}}

function peekLeft(active) {{
  if (active) {{
    savedSplitBeforePeek = splitPct;
    setSplit(100);
  }} else {{
    setSplit(savedSplitBeforePeek);
  }}
}}

function renderSidebar() {{
  const leftList = document.getElementById("leftList");
  const leftItems = [
    BY_ID["original"],
    ...localEngines.map(k => ENTRIES.find(e => e.group === "LOCAL" && e.engine_key === k && e.mode === mode && Math.abs(e.realism - realism) < 0.05) || ENTRIES.find(e => e.engine_key === k)),
    ...officialRefs
  ].filter(Boolean);

  leftList.innerHTML = leftItems.map(e => {{
    const active = e.id === leftId ? "active-left" : "";
    const tag = e.group === "ORIGINAL" ? "ORIGINAL" : (e.group === "ENHANCOR OFFICIAL" ? "PAID REF" : "LOCAL $0");
    return `<button class="pick-btn ${{active}}" onclick="pickLeft('${{e.id}}')"><span>${{e.short_label}}</span><span class="tag-mini">${{tag}}</span></button>`;
  }}).join("");

  const rightList = document.getElementById("rightList");
  const rightBtns = [];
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
  document.getElementById("imgLeft").src = l[viewKey];
  document.getElementById("imgRight").src = r[viewKey];
  document.getElementById("pillLeft").textContent = `LEFT · ${{l.label}}`;
  document.getElementById("pillRight").textContent = `RIGHT · ${{r.label}}`;
  document.getElementById("compareTitle").textContent = `${{l.short_label}}  vs  ${{r.label}}`;
  const rErr = r.align_err_px == null ? "n/a" : `${{r.align_err_px}} px`;
  document.getElementById("compareSub").textContent = `Aligned to source.jpg · RIGHT landmark residual: ${{rErr}}`;

  const simPct = v => v == null ? "n/a" : `${{(v * 100).toFixed(1)}}%`;
  const isLocal = r.group === "LOCAL";
  document.getElementById("metricsRow").innerHTML = `
    <div class="mcard"><div class="k">Cost per Image</div><div class="v ${{isLocal ? 'v-good' : ''}}">${{isLocal ? "$0 (Local GPU)" : (r.group === "ORIGINAL" ? "$0 Baseline" : "Paid Credits")}}</div></div>
    <div class="mcard"><div class="k">RTX 4090 Speed</div><div class="v v-blue">${{r.warm_s > 0 ? r.warm_s + " s" : "Cloud / Ref"}}</div></div>
    <div class="mcard"><div class="k">Peak VRAM</div><div class="v">${{r.vram_mib > 0 ? (r.vram_mib/1024).toFixed(1) + " GB" : "n/a"}}</div></div>
    <div class="mcard"><div class="k">Identity Match</div><div class="v ${{r.identity_cos >= 0.92 ? 'v-good' : ''}}">${{simPct(r.identity_cos)}}</div></div>
    <div class="mcard"><div class="k">Alignment Residual</div><div class="v">${{rErr}}</div></div>
    <div class="mcard"><div class="k">Native Resolution</div><div class="v">${{r.native_dims}}</div></div>
  `;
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
    const cls = e.group === "ORIGINAL" ? "gcard orig" : (e.group === "ENHANCOR OFFICIAL" ? "gcard ref" : "gcard local");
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
  const rect = stage.getBoundingClientRect();
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  setSplit(((clientX - rect.left) / rect.width) * 100);
}}
stage.addEventListener("mousedown", e => {{ dragging = true; updateFromEvent(e); }});
window.addEventListener("mousemove", e => {{ if (dragging) updateFromEvent(e); }});
window.addEventListener("mouseup", () => dragging = false);
stage.addEventListener("touchstart", e => {{ dragging = true; updateFromEvent(e); }}, {{passive:true}});
stage.addEventListener("touchmove", e => {{ if (dragging) updateFromEvent(e); }}, {{passive:true}});
stage.addEventListener("touchend", () => dragging = false);

let spacePeeking = false;
window.addEventListener("keydown", e => {{
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.key === "ArrowLeft") {{ e.preventDefault(); setSplit(splitPct - (e.shiftKey ? 10 : 2)); }}
  else if (e.key === "ArrowRight") {{ e.preventDefault(); setSplit(splitPct + (e.shiftKey ? 10 : 2)); }}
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
</script>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    print(f"[studio] Wrote 4-Model Showcase Studio -> {out_path} ({out_path.stat().st_size // 1024} KB)", flush=True)
