"""Local Phase 0 Bake-Off Dashboard (100% stdlib, loopback 127.0.0.1:8749).

Provides visual progress, live download speed (MB/s), GPU VRAM, disk checks,
optional HF_TOKEN input, and clean Pause / Resume / Open Report controls.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
VENV_PYTHON = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
if not VENV_PYTHON.is_file():
    VENV_PYTHON = Path(sys.executable)
BAKEOFF_SCRIPT = ROOT_DIR / "bakeoff" / "run_bakeoff.py"
RESULTS_DIR = ROOT_DIR / "bakeoff" / "results"
OUT_DIR = ROOT_DIR / "bakeoff" / "out"
HF_HUB_DIR = ROOT_DIR / "hf_cache" / "hub"
HF_XET_DIR = ROOT_DIR / "hf_cache" / "xet"
HF_TOKEN_FILE = ROOT_DIR / "hf_cache" / "token"
REPORT_PATH = ROOT_DIR / "bakeoff" / "report.html"
STUDIO_PATH = ROOT_DIR / "bakeoff" / "enhancor_head_to_head.html"


def _has_saved_hf_token() -> bool:
    if (os.environ.get("HF_TOKEN") or "").strip():
        return True
    try:
        return HF_TOKEN_FILE.is_file() and bool(HF_TOKEN_FILE.read_text(encoding="utf-8").strip())
    except OSError:
        return False


def _engine_json_ok(key: str) -> bool:
    res_file = RESULTS_DIR / f"{key}.json"
    if not res_file.is_file():
        return False
    try:
        return json.loads(res_file.read_text(encoding="utf-8")).get("status") == "ok"
    except Exception:
        return False

ENGINES: List[Dict[str, Any]] = [
    {
        "key": "realvisxl",
        "label": "1. RealVisXL V5.0 (SDXL FP16)",
        "est_gb": 6.9,
        "license": "OpenRAIL++ (ungated, Mac MPS)",
        "cache_prefixes": ["models--SG161222--RealVisXL_V5.0"],
    },
    {
        "key": "flux2_klein",
        "label": "2. FLUX.2 klein 4B",
        "est_gb": 13.0,
        "license": "Apache 2.0 (ungated)",
        "cache_prefixes": ["models--black-forest-labs--FLUX.2-klein-4B"],
    },
    {
        "key": "z_image_turbo",
        "label": "3. Z-Image Turbo 8-bit",
        "est_gb": 16.0,
        "license": "Apache 2.0 (ungated)",
        "cache_prefixes": ["models--Tongyi-MAI--Z-Image-Turbo"],
    },
    {
        "key": "flux1_dev_realskin",
        "label": "4. FLUX.1-dev GGUF Q8_0 + FluxRealSkin v2",
        "est_gb": 22.5,
        "license": "FLUX.1-dev non-commercial (ungated GGUF)",
        "cache_prefixes": [
            "models--city96--FLUX.1-dev-gguf",
            "models--Freepik--flux.1-lite-8B-alpha",
            "models--tungmtp--flux_skin_lora",
        ],
    },
]

_PROGRESS_RE = re.compile(r"^\[progress\]\s+(\S+)\s+(\d+)/(\d+)\s+(\S+)\s+(\S+)")
_FETCH_RE = re.compile(r"Fetching\s+(\d+)\s+files:\s+(\d+)%\|.*?\|\s*(\d+)/(\d+)")
_XET_BYTES_RE = re.compile(r"observed bytes sent so far\s*=\s*(\d+)")
_TQDM_FILE_RE = re.compile(r"([A-Za-z0-9._-]+\.(?:safetensors|gguf|bin|onnx)):\s*(\d+)%\|.*?\|\s*([^|\r\n]+)")


def _read_xet_bytes_for_pid(pid: Optional[int]) -> int:
    """Read live downloaded bytes from hf_xet's JSON log for *pid*."""
    if not pid or not HF_XET_DIR.is_dir():
        return 0
    logs_dir = HF_XET_DIR / "logs"
    if not logs_dir.is_dir():
        return 0
    matches = sorted(logs_dir.glob(f"xet_*_{pid}.log"), key=lambda p: p.stat().st_mtime)
    if not matches:
        return 0
    log_path = matches[-1]
    try:
        size = log_path.stat().st_size
        with open(log_path, "rb") as fh:
            fh.seek(max(0, size - 65536))
            tail = fh.read().decode("utf-8", errors="replace")
        hits = _XET_BYTES_RE.findall(tail)
        return int(hits[-1]) if hits else 0
    except OSError:
        return 0


def _iter_stream_lines(stream):
    """Yield lines split on BOTH \\r and \\n so tqdm progress bars stream live."""
    buf: List[str] = []
    while True:
        ch = stream.read(1)
        if not ch:
            if buf:
                yield "".join(buf)
            break
        if ch in ("\r", "\n"):
            if buf:
                yield "".join(buf)
                buf.clear()
        else:
            buf.append(ch)


def _dir_bytes(path: Path) -> int:
    total = 0
    if not path.is_dir():
        return 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _gpu_snapshot() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                return {
                    "name": parts[0],
                    "vram_used_mib": int(float(parts[1])),
                    "vram_total_mib": int(float(parts[2])),
                    "gpu_util_pct": int(float(parts[3])),
                }
    except Exception:
        pass
    return {"name": "GPU unavailable", "vram_used_mib": 0, "vram_total_mib": 0, "gpu_util_pct": 0}


def _disk_snapshot() -> Dict[str, Any]:
    c_free = shutil.disk_usage("C:/").free / (1024**3) if os.path.exists("C:/") else 0.0
    f_free = shutil.disk_usage("F:/").free / (1024**3) if os.path.exists("F:/") else 0.0
    return {"c_free_gb": round(c_free, 2), "f_free_gb": round(f_free, 2)}


class BakeoffController:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._state: str = "idle"  # idle | running | paused | done | error
        self._active_engine: Optional[str] = None
        self._queue: List[str] = []
        self._pass_done: int = 0
        self._pass_total: int = 36
        self._pass_detail: str = ""
        self._fetch_detail: str = ""
        self._logs: collections.deque = collections.deque(maxlen=250)
        self._stop_requested: bool = False
        self._last_f_free_bytes: Optional[int] = None
        self._last_xet_bytes: int = 0
        self._last_speed_ts: Optional[float] = None
        self._speed_mbps: float = 0.0
        self._active_xet_gb: float = 0.0
        self._hf_token_present: bool = _has_saved_hf_token()

    def _log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self._logs.append(f"[{ts}] {line}")

    def _engine_status_map(self) -> List[Dict[str, Any]]:
        rows = []
        for eng in ENGINES:
            key = eng["key"]
            res_file = RESULTS_DIR / f"{key}.json"
            done = False
            status = "queued"
            summary = ""
            if res_file.is_file():
                try:
                    data = json.loads(res_file.read_text(encoding="utf-8"))
                    status = "done" if data.get("status") == "ok" else "error"
                    done = status == "done"
                    if done:
                        warms = [
                            r["warm_s"]
                            for f in data.get("faces", {}).values()
                            for r in f.get("runs", {}).values()
                            if "warm_s" in r
                        ]
                        avg_w = f"{sum(warms)/len(warms):.1f}s" if warms else "n/a"
                        summary = f"{len(warms)}/36 passes · avg {avg_w} · {data.get('peak_vram_mib', 0):.0f} MiB"
                    else:
                        summary = str(data.get("error", "failed"))[:100]
                except Exception:
                    status = "error"
            if self._active_engine == key and self._state == "running":
                status = "running"
            elif self._active_engine == key and self._state == "paused":
                status = "paused"

            cached_bytes = sum(_dir_bytes(HF_HUB_DIR / p / "blobs") for p in eng["cache_prefixes"])
            cached_gb = round(cached_bytes / (1024**3), 2)
            if self._active_engine == key and self._state == "running" and self._active_xet_gb > cached_gb:
                cached_gb = round(self._active_xet_gb, 2)
            out_count = len(list(OUT_DIR.glob(f"*_{key}_*.png"))) if OUT_DIR.is_dir() else 0
            rows.append(
                {
                    "key": key,
                    "label": eng["label"],
                    "license": eng["license"],
                    "est_gb": eng["est_gb"],
                    "cached_gb": cached_gb,
                    "out_count": out_count,
                    "status": status,
                    "done": done,
                    "summary": summary,
                }
            )
        return rows

    def _sample_speed_mbps(self) -> float:
        now = time.monotonic()
        try:
            f_free = shutil.disk_usage("F:/").free
        except OSError:
            return 0.0
        with self._lock:
            pid = self._proc.pid if self._proc is not None and self._proc.poll() is None else None
        xet_bytes = _read_xet_bytes_for_pid(pid)
        with self._lock:
            self._active_xet_gb = xet_bytes / (1024**3) if xet_bytes > 0 else 0.0
            if self._last_f_free_bytes is not None and self._last_speed_ts is not None:
                dt = now - self._last_speed_ts
                if dt >= 1.5:
                    disk_delta = max(0, self._last_f_free_bytes - f_free)
                    xet_delta = max(0, xet_bytes - self._last_xet_bytes) if xet_bytes >= self._last_xet_bytes else 0
                    delta = max(disk_delta, xet_delta)
                    inst = (delta / (1024**2)) / dt
                    self._speed_mbps = round(0.4 * inst + 0.6 * self._speed_mbps, 2)
                    self._last_f_free_bytes = f_free
                    self._last_xet_bytes = xet_bytes
                    self._last_speed_ts = now
            else:
                self._last_f_free_bytes = f_free
                self._last_xet_bytes = xet_bytes
                self._last_speed_ts = now
            return self._speed_mbps if self._state == "running" else 0.0

    def snapshot(self) -> Dict[str, Any]:
        speed = self._sample_speed_mbps()
        with self._lock:
            engines = self._engine_status_map()
            return {
                "state": self._state,
                "active_engine": self._active_engine,
                "queue": list(self._queue),
                "pass_done": self._pass_done,
                "pass_total": self._pass_total,
                "pass_detail": self._pass_detail,
                "fetch_detail": self._fetch_detail,
                "speed_mbps": speed,
                "hf_token_set": _has_saved_hf_token(),
                "report_exists": REPORT_PATH.is_file(),
                "report_path": str(REPORT_PATH),
                "studio_exists": STUDIO_PATH.is_file(),
                "gpu": _gpu_snapshot(),
                "disk": _disk_snapshot(),
                "engines": engines,
                "logs": list(self._logs),
            }

    def start(
        self,
        engines: List[str],
        hf_token: str = "",
        disable_xet: bool = True,
        force_rerun: bool = False,
    ) -> Tuple[bool, str]:
        valid_keys = {e["key"] for e in ENGINES}
        picked = [k for k in engines if k in valid_keys]
        if not picked:
            return False, "Select at least one engine."
        if not force_rerun:
            picked = [k for k in picked if not _engine_json_ok(k)]
            if not picked:
                return False, "All selected engines are already complete."

        cleaned_tok = hf_token.strip()
        if cleaned_tok:
            try:
                HF_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
                HF_TOKEN_FILE.write_text(cleaned_tok, encoding="utf-8")
            except OSError:
                pass

        with self._lock:
            if self._state == "running":
                return False, "Bake-off is already active."
            self._state = "running"
            self._stop_requested = False
            self._queue = list(picked)
            self._pass_done = 0
            self._pass_total = 36
            self._pass_detail = ""
            self._fetch_detail = ""
            self._hf_token_present = _has_saved_hf_token()

        threading.Thread(
            target=self._run_worker,
            args=(picked, cleaned_tok, disable_xet),
            daemon=True,
        ).start()
        return True, f"Started queue: {', '.join(picked)}"

    def _kill_proc_tree(self, proc: Optional[subprocess.Popen]) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def pause(self) -> Tuple[bool, str]:
        with self._lock:
            if self._state != "running":
                return False, "Nothing is active."
            self._stop_requested = True
            proc = self._proc
        self._log("Pause requested: stopping active worker cleanly (partial files kept on F:)...")
        self._kill_proc_tree(proc)
        with self._lock:
            self._state = "paused"
            self._proc = None
        return True, "Paused cleanly. Partial downloads and completed JSONs stay on F:."

    def build_report_and_open(self, open_browser: bool = True) -> Tuple[bool, str]:
        completed = [e["key"] for e in ENGINES if (RESULTS_DIR / f"{e['key']}.json").is_file()]
        if not completed:
            return False, "No completed engine results found yet."
        cmd = [
            str(VENV_PYTHON),
            "-u",
            str(BAKEOFF_SCRIPT),
            "--report-only",
            "--engines",
            *completed,
            "--max-faces",
            "6",
        ]
        self._log(f"Rebuilding HTML report for: {', '.join(completed)}")
        res = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True)
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "unknown error")[-300:]
            self._log(f"Report rebuild failed: {err}")
            return False, err
        self._log(f"Report ready: {REPORT_PATH}")
        if open_browser and REPORT_PATH.is_file():
            webbrowser.open(REPORT_PATH.as_uri())
        return True, f"Built report with {', '.join(completed)}"

    def _run_worker(self, engine_keys: List[str], hf_token: str, disable_xet: bool) -> None:
        env = os.environ.copy()
        env["HF_HOME"] = str(ROOT_DIR / "hf_cache")
        env["HUGGINGFACE_HUB_CACHE"] = str(ROOT_DIR / "hf_cache" / "hub")
        env["TMP"] = str(ROOT_DIR / ".tmp")
        env["TEMP"] = str(ROOT_DIR / ".tmp")
        env["PYTHONUNBUFFERED"] = "1"
        effective_tok = hf_token
        if not effective_tok and HF_TOKEN_FILE.is_file():
            try:
                effective_tok = HF_TOKEN_FILE.read_text(encoding="utf-8").strip()
            except OSError:
                effective_tok = ""
        if effective_tok:
            env["HF_TOKEN"] = effective_tok
        if disable_xet:
            env["HF_HUB_DISABLE_XET"] = "1"
            env.pop("HF_XET_HIGH_PERFORMANCE", None)
        else:
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
            env.pop("HF_HUB_DISABLE_XET", None)

        try:
            for ekey in engine_keys:
                with self._lock:
                    if self._stop_requested:
                        self._state = "paused"
                        return
                    self._active_engine = ekey
                    self._pass_done = 0
                    self._pass_total = 36
                    self._pass_detail = "Loading or downloading weights..."
                    self._fetch_detail = ""
                self._log(f"Starting engine: {ekey}")
                cmd = [
                    str(VENV_PYTHON),
                    "-u",
                    str(BAKEOFF_SCRIPT),
                    "--engines",
                    ekey,
                    "--max-faces",
                    "6",
                ]
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT_DIR),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    errors="replace",
                )
                with self._lock:
                    self._proc = proc
                assert proc.stdout is not None
                for raw in _iter_stream_lines(proc.stdout):
                    line = raw.strip()
                    if not line:
                        continue
                    m_prog = _PROGRESS_RE.match(line)
                    if m_prog:
                        with self._lock:
                            self._pass_done = int(m_prog.group(2))
                            self._pass_total = int(m_prog.group(3))
                            self._pass_detail = f"{m_prog.group(4)} · {m_prog.group(5)}"
                            self._fetch_detail = "GPU passes active"
                        continue
                    m_fetch = _FETCH_RE.search(line)
                    if m_fetch:
                        with self._lock:
                            self._fetch_detail = f"Files {m_fetch.group(3)}/{m_fetch.group(4)} ({m_fetch.group(2)}%)"
                        continue
                    m_file = _TQDM_FILE_RE.search(line)
                    if m_file:
                        with self._lock:
                            self._fetch_detail = f"{m_file.group(1)} {m_file.group(2)}% ({m_file.group(3).strip()})"
                        continue
                    # Skip noisy diffusers float32 cast warnings.
                    if "There are modules in AutoencoderKL" in line:
                        continue
                    self._log(line)
                rc = proc.wait()
                with self._lock:
                    self._proc = None
                    if self._stop_requested:
                        self._state = "paused"
                        self._log(f"Paused during {ekey}.")
                        return
                if rc != 0:
                    self._log(f"Engine {ekey} exited with code {rc}.")
                else:
                    self._log(f"Engine {ekey} finished cleanly.")

            self.build_report_and_open(open_browser=True)
            with self._lock:
                self._active_engine = None
                self._state = "done"
        except Exception as exc:
            self._log(f"Controller error: {exc}")
            with self._lock:
                self._state = "error"
                self._proc = None

    def shutdown(self) -> None:
        with self._lock:
            self._stop_requested = True
            proc = self._proc
        self._kill_proc_tree(proc)


HTML_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Local Skin Editor — Phase 0 Bake-Off Launcher</title>
<style>
  :root {
    --bg: #0b0b0e; --card: #141418; --border: #27272a;
    --text: #e4e4e7; --dim: #a1a1aa; --blue: #2563eb;
    --green: #16a34a; --amber: #d97706; --red: #dc2626;
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 20px; background: var(--bg); color: var(--text); font-family: Segoe UI, system-ui, sans-serif; }
  .wrap { max-width: 1120px; margin: 0 auto; }
  .top { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 16px; }
  h1 { margin: 0; font-size: 20px; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; }
  .chip { background: var(--card); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; font-size: 12px; white-space: nowrap; }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 14px; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  input[type=password] { background: #1c1c22; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; width: 280px; font-size: 13px; }
  label.chk { display: flex; align-items: center; gap: 6px; font-size: 13px; color: var(--dim); white-space: nowrap; cursor: pointer; }
  button { border: 1px solid var(--border); border-radius: 6px; padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer; color: #fff; background: #27272a; min-width: 132px; white-space: nowrap; }
  button.primary { background: var(--blue); border-color: #3b82f6; }
  button.warn { background: var(--amber); border-color: #f59e0b; }
  button.good { background: var(--green); border-color: #22c55e; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .cards { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; }
  .card { flex: 1 1 250px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 6px; }
  .card.active { border-color: var(--blue); }
  .card.done { border-color: var(--green); }
  .crow { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .badge { font-size: 11px; padding: 2px 7px; border-radius: 99px; text-transform: uppercase; font-weight: 700; white-space: nowrap; }
  .b-done { background: #14532d; color: #86efac; }
  .b-running { background: #1e3a8a; color: #93c5fd; }
  .b-paused { background: #78350f; color: #fde68a; }
  .b-queued { background: #27272a; color: #d4d4d8; }
  .b-error { background: #7f1d1d; color: #fecaca; }
  .sub { font-size: 12px; color: var(--dim); }
  .bar-bg { height: 8px; background: #27272a; border-radius: 4px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--blue); width: 0%; transition: width 0.3s; }
  .card.done .bar-fill { background: var(--green); }
  .logbox { background: #09090b; border: 1px solid var(--border); border-radius: 8px; padding: 10px; height: 260px; overflow-y: auto; font-family: Consolas, Menlo, monospace; font-size: 12px; line-height: 1.45; color: #d4d4d8; white-space: pre-wrap; }
  .msg { font-size: 12px; color: #93c5fd; margin-top: 8px; min-height: 16px; }
</style></head><body>
<div class="wrap">
  <div class="top">
    <h1>Local Skin Editor · Phase 0 Bake-Off</h1>
    <div class="chips">
      <div class="chip" id="gpuChip">GPU: --</div>
      <div class="chip" id="diskChip">Disk: --</div>
      <div class="chip" id="speedChip">Speed: 0.0 MB/s</div>
      <div class="chip" id="tokChip">HF Token: --</div>
      <div class="chip" id="stateChip">State: idle</div>
    </div>
  </div>

  <div class="panel">
    <div class="controls">
      <button class="primary" id="startBtn" onclick="startBakeoff()">Resume / Start</button>
      <button class="warn" id="pauseBtn" onclick="pauseBakeoff()" disabled>Pause Now</button>
      <button class="good" id="studioBtn" onclick="openStudio()">Open Studio</button>
      <button class="good" id="reportBtn" onclick="openReport()">Open Full Report</button>
      <input type="password" id="hfToken" placeholder="Optional free HF_TOKEN (saved locally)"/>
      <label class="chk"><input type="checkbox" id="disableXet" checked/> Plain HTTP resume (recommended)</label>
    </div>
    <div class="msg" id="msgBar">Partial downloads and finished JSONs stay on F: across pauses.</div>
  </div>

  <div class="cards" id="cards"></div>

  <div class="panel">
    <div class="crow" style="margin-bottom:8px;">
      <strong>Live Progress &amp; Log</strong>
      <span class="sub" id="activeDetail">Idle</span>
    </div>
    <div class="logbox" id="logBox"></div>
  </div>
</div>
<script>
let selected = new Set(["flux2_klein", "z_image_turbo", "flux1_dev_realskin"]);
let firstLoad = true;

async function api(path, body) {
  const opts = body ? { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  return await r.json();
}

function toggleEng(key, checked) {
  if (checked) selected.add(key); else selected.delete(key);
}

async function startBakeoff() {
  const token = document.getElementById("hfToken").value.trim();
  const disableXet = document.getElementById("disableXet").checked;
  const res = await api("/api/start", { engines: Array.from(selected), hf_token: token, disable_xet: disableXet });
  document.getElementById("msgBar").textContent = res.message || "";
  poll();
}

async function pauseBakeoff() {
  const res = await api("/api/pause", {});
  document.getElementById("msgBar").textContent = res.message || "";
  poll();
}

function openStudio() {
  window.open("/studio", "_blank");
}

async function openReport() {
  document.getElementById("msgBar").textContent = "Opening report in new tab...";
  window.open("/report", "_blank");
}

function render(s) {
  document.getElementById("gpuChip").textContent = `${s.gpu.name} · ${s.gpu.vram_used_mib}/${s.gpu.vram_total_mib} MiB (${s.gpu.gpu_util_pct}%)`;
  document.getElementById("diskChip").textContent = `C: ${s.disk.c_free_gb} GB · F: ${s.disk.f_free_gb} GB free`;
  document.getElementById("speedChip").textContent = `Speed: ${s.speed_mbps.toFixed(1)} MB/s`;
  document.getElementById("tokChip").textContent = s.hf_token_set ? "HF Token: active" : "HF Token: none";
  document.getElementById("stateChip").textContent = `State: ${s.state}`;

  const running = s.state === "running";
  document.getElementById("startBtn").disabled = running;
  document.getElementById("pauseBtn").disabled = !running;
  document.getElementById("studioBtn").disabled = !s.studio_exists;
  document.getElementById("reportBtn").disabled = !s.report_exists;

  if (firstLoad) {
    selected = new Set(s.engines.filter(e => !e.done).map(e => e.key));
    firstLoad = false;
  }

  const cards = document.getElementById("cards");
  cards.innerHTML = s.engines.map(e => {
    let pct = 0;
    if (e.done) pct = 100;
    else if (s.active_engine === e.key && s.pass_done > 0) pct = Math.min(99, Math.round(50 + 50 * (s.pass_done / Math.max(1, s.pass_total))));
    else if (e.cached_gb > 0) pct = Math.min(48, Math.round(48 * (e.cached_gb / Math.max(1, e.est_gb))));
    const cls = e.done ? "card done" : (s.active_engine === e.key ? "card active" : "card");
    const chk = selected.has(e.key) ? "checked" : "";
    const detail = e.done ? e.summary : (s.active_engine === e.key ? `${s.fetch_detail || ""} ${s.pass_detail || ""}`.trim() : `Cached ${e.cached_gb} / ~${e.est_gb} GB`);
    return `<div class="${cls}">
      <div class="crow">
        <label class="chk" style="color:#fff;font-weight:600;"><input type="checkbox" ${chk} ${running ? "disabled" : ""} onchange="toggleEng('${e.key}', this.checked)"/> ${e.label}</label>
        <span class="badge b-${e.status}">${e.status}</span>
      </div>
      <div class="sub">${e.license}</div>
      <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
      <div class="sub">${detail} · outputs: ${e.out_count}/36</div>
    </div>`;
  }).join("");

  document.getElementById("activeDetail").textContent = s.active_engine
    ? `${s.active_engine} · pass ${s.pass_done}/${s.pass_total} · ${s.fetch_detail || s.pass_detail}`
    : (s.state === "done" ? "All queued engines complete" : "Idle");

  const lb = document.getElementById("logBox");
  const atBottom = lb.scrollHeight - lb.scrollTop - lb.clientHeight < 40;
  lb.textContent = s.logs.join("\\n");
  if (atBottom) lb.scrollTop = lb.scrollHeight;
}

async function poll() {
  try {
    const s = await api("/api/status");
    render(s);
  } catch (e) {}
}
poll();
setInterval(poll, 2000);
</script>
</body></html>
"""


def make_handler(ctrl: BakeoffController):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/status":
                self._send_json(ctrl.snapshot())
                return
            if self.path == "/report" and REPORT_PATH.is_file():
                raw = REPORT_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/studio" and STUDIO_PATH.is_file():
                raw = STUDIO_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(body.decode("utf-8"))
            except ValueError:
                data = {}
            if self.path == "/api/start":
                ok, msg = ctrl.start(
                    engines=data.get("engines") or [],
                    hf_token=str(data.get("hf_token") or ""),
                    disable_xet=bool(data.get("disable_xet")),
                    force_rerun=bool(data.get("force_rerun")),
                )
                self._send_json({"ok": ok, "message": msg}, 200 if ok else 400)
                return
            if self.path == "/api/pause":
                ok, msg = ctrl.pause()
                self._send_json({"ok": ok, "message": msg}, 200 if ok else 400)
                return
            if self.path == "/api/report":
                ok, msg = ctrl.build_report_and_open(open_browser=True)
                self._send_json({"ok": ok, "message": msg}, 200 if ok else 400)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8749)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    ctrl = BakeoffController()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ctrl))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"[dashboard] Local Skin Editor Phase 0 Dashboard at {url}", flush=True)
    print("[dashboard] Close this window or press Ctrl+C to stop cleanly.", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[dashboard] Shutting down and cleaning up child worker...", flush=True)
    finally:
        ctrl.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
