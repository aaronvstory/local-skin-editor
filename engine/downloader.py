"""Resumable on-demand weight downloader with real byte/file progress for Electron & Tk."""

from __future__ import annotations

import fnmatch
import hashlib
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from engine.registry import _repo_cache_dir, get_model_spec, is_repo_installed, repo_cached_bytes
from engine.settings import bisenet_path, configure_hf_env

BISENET_URL = (
    "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx"
)
BISENET_SHA256 = "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f"


def _matches_ignore(filename: str, ignores: List[str]) -> bool:
    low = filename.lower()
    return any(fnmatch.fnmatch(low, pat.lower()) for pat in ignores)


def _prune_ignored_cached_files(repo_id: str, ignores: List[str]) -> None:
    """Remove previously downloaded files now excluded by ignore_patterns so resumed ETA/disk stay accurate."""
    if not ignores:
        return
    cdir = _repo_cache_dir(repo_id)
    snaps = cdir / "snapshots"
    blobs = cdir / "blobs"
    if not snaps.is_dir():
        return
    candidate_blobs: set[Path] = set()
    for snap in snaps.iterdir():
        if not snap.is_dir():
            continue
        for entry in list(snap.rglob("*")):
            if entry.is_dir():
                continue
            rel = entry.relative_to(snap).as_posix()
            if not _matches_ignore(rel, ignores):
                continue
            try:
                if entry.is_symlink():
                    resolved = entry.resolve()
                    if blobs.is_dir() and resolved.parent == blobs.resolve():
                        candidate_blobs.add(resolved)
                entry.unlink(missing_ok=True)
            except OSError:
                pass
    if not candidate_blobs or not blobs.is_dir():
        return
    referenced: set[Path] = set()
    for snap in snaps.iterdir():
        if not snap.is_dir():
            continue
        for entry in snap.rglob("*"):
            if entry.is_symlink():
                try:
                    referenced.add(entry.resolve())
                except OSError:
                    pass
    for blob in candidate_blobs:
        if blob not in referenced:
            try:
                blob.unlink(missing_ok=True)
            except OSError:
                pass


def ensure_bisenet_weights(progress_cb: Optional[Callable[[str, int, str], None]] = None) -> Path:
    """Download BiSeNet ResNet18 ONNX (53 MB) on demand if missing and verify SHA-256."""
    dst = bisenet_path()
    if dst.is_file() and dst.stat().st_size > 40_000_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".onnx.part")
    if progress_cb:
        progress_cb("downloading", 5, "Downloading BiSeNet face parser (53 MB)...")
    urllib.request.urlretrieve(BISENET_URL, tmp)
    h = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if h != BISENET_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"BiSeNet SHA-256 mismatch: {h}")
    tmp.replace(dst)
    return dst


class ModelDownloadManager:
    """Background resumable downloader with byte-accurate progress & cancel support."""

    def __init__(self, emit_cb: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self._lock = threading.Lock()
        self._emit_cb = emit_cb
        self._thread: Optional[threading.Thread] = None
        self._cancel = threading.Event()
        self._status: Dict[str, Any] = {
            "state": "idle",  # idle | downloading | done | canceled | error
            "model_key": None,
            "pct": 0.0,
            "downloaded_mb": 0.0,
            "total_mb": 0.0,
            "speed_mbps": 0.0,
            "eta_s": None,
            "done_files": 0,
            "total_files": 0,
            "current_file": "",
            "error": "",
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self._status.update(kwargs)
            snap = dict(self._status)
        if self._emit_cb:
            self._emit_cb({"type": "download", **snap})

    def start(self, model_key: str, include_expand_lora: bool = True) -> Dict[str, Any]:
        spec = get_model_spec(model_key)
        if spec is None:
            raise ValueError(f"Unknown model key: {model_key}")
        with self._lock:
            if self._status["state"] == "downloading":
                return dict(self._status)
            self._cancel.clear()
        self._update(
            state="downloading",
            model_key=model_key,
            pct=0.0,
            downloaded_mb=0.0,
            total_mb=round(spec.est_gb * 1024.0, 1),
            speed_mbps=0.0,
            eta_s=None,
            done_files=0,
            total_files=0,
            current_file="Inspecting repository files...",
            error="",
        )
        t = threading.Thread(
            target=self._run, args=(model_key, include_expand_lora), daemon=True
        )
        self._thread = t
        t.start()
        return self.status()

    def cancel(self) -> Dict[str, Any]:
        self._cancel.set()
        self._update(state="canceled", current_file="Download paused (progress saved on disk)")
        return self.status()

    def _run(self, model_key: str, include_expand_lora: bool) -> None:
        try:
            configure_hf_env()
            from huggingface_hub import HfApi, hf_hub_download

            # Always ensure 53 MB BiSeNet parser is present on first download.
            ensure_bisenet_weights()

            targets: List[tuple[str, Optional[str], List[str]]] = []
            spec = get_model_spec(model_key)
            assert spec is not None
            if spec.parent_key:
                parent = get_model_spec(spec.parent_key)
                if parent and not is_repo_installed(parent.repo_id):
                    targets.append((parent.repo_id, parent.filename, list(parent.ignore_patterns)))
            targets.append((spec.repo_id, spec.filename, list(spec.ignore_patterns)))
            if include_expand_lora and model_key == "flux2_klein":
                lora_sp = get_model_spec("flux2_klein_outpaint")
                if lora_sp and not is_repo_installed(lora_sp.repo_id, filename=lora_sp.filename, min_bytes=10_000_000):
                    targets.append((lora_sp.repo_id, lora_sp.filename, []))

            api = HfApi()
            file_jobs: List[tuple[str, str, int]] = []
            total_bytes = 0
            for repo_id, only_file, ignores in targets:
                if ignores and not only_file:
                    _prune_ignored_cached_files(repo_id, ignores)
                info = api.model_info(repo_id, files_metadata=True)
                for sib in info.siblings or []:
                    fn = sib.rfilename
                    if only_file and fn != only_file:
                        continue
                    if not only_file and (fn.startswith(".") or fn.endswith(".md")):
                        continue
                    if ignores and _matches_ignore(fn, ignores):
                        continue
                    sz = int(sib.size or 0)
                    file_jobs.append((repo_id, fn, sz))
                    total_bytes += sz

            total_files = len(file_jobs)
            self._update(
                total_files=total_files,
                total_mb=round(total_bytes / (1024**2), 1),
            )

            # Background byte-rate sampler so UI progress moves smoothly on multi-GB shards.
            stop_sampler = threading.Event()
            repo_ids = list(dict.fromkeys(r for r, _, _ in targets))
            samples: deque[tuple[float, int]] = deque(
                [(time.perf_counter(), sum(repo_cached_bytes(r) for r in repo_ids))],
                maxlen=6,
            )

            def _sample_loop() -> None:
                while not stop_sampler.wait(1.0):
                    if stop_sampler.is_set():
                        break
                    now = time.perf_counter()
                    cur_b = sum(repo_cached_bytes(r) for r in repo_ids)
                    samples.append((now, cur_b))
                    old_t, old_b = samples[0]
                    dt = max(0.2, now - old_t)
                    rate = max(0.0, (cur_b - old_b) / dt / (1024**2))
                    pct = min(99.5, (100.0 * cur_b / total_bytes)) if total_bytes > 0 else 0.0
                    rem_mb = max(0.0, (total_bytes - cur_b) / (1024**2))
                    eta = round(rem_mb / rate) if rate > 0.05 else None
                    if stop_sampler.is_set():
                        break
                    self._update(
                        downloaded_mb=round(cur_b / (1024**2), 1),
                        pct=round(pct, 1),
                        speed_mbps=round(rate, 2),
                        eta_s=eta,
                    )

            sampler = threading.Thread(target=_sample_loop, daemon=True)
            sampler.start()
            try:
                done = 0
                for repo_id, fn, _sz in file_jobs:
                    if self._cancel.is_set():
                        return
                    self._update(done_files=done, current_file=fn)
                    for attempt in range(5):
                        if self._cancel.is_set():
                            return
                        try:
                            hf_hub_download(repo_id=repo_id, filename=fn)
                            break
                        except Exception:
                            if attempt == 4:
                                raise
                            time.sleep(2.0 * (attempt + 1))
                    done += 1
                    self._update(done_files=done)
            finally:
                stop_sampler.set()
                sampler.join(timeout=2.0)

            if self._cancel.is_set():
                return
            self._update(
                state="done",
                pct=100.0,
                downloaded_mb=round(total_bytes / (1024**2), 1),
                speed_mbps=0.0,
                eta_s=0,
                done_files=total_files,
                current_file="All weights verified and ready.",
            )
        except Exception as exc:
            self._update(state="error", error=f"{type(exc).__name__}: {exc}", speed_mbps=0.0, eta_s=None)
