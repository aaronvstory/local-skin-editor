import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Cpu,
  Download,
  Expand,
  HardDrive,
  ImagePlus,
  Loader2,
  Power,
  Sparkles,
  Trash2,
} from "lucide-react";
import { apiGet, apiPost, defaultBaseUrl, openEngineWs } from "./api.js";
import CompareCanvas from "./components/CompareCanvas.jsx";

function fmtEta(sec) {
  if (sec == null || !Number.isFinite(sec)) return "";
  if (sec < 60) return `${sec}s left`;
  return `${Math.floor(sec / 60)}m ${sec % 60}s left`;
}

function triggerDownload(dataUri, filename) {
  const a = document.createElement("a");
  a.href = dataUri;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export default function App() {
  const baseUrl = useMemo(() => defaultBaseUrl(), []);
  const [tab, setTab] = useState("skin"); // skin | expand | models
  const [connected, setConnected] = useState(false);
  const [health, setHealth] = useState(null);
  const [models, setModels] = useState([]);
  const [download, setDownload] = useState({ state: "idle", pct: 0 });
  const [progress, setProgress] = useState({ stage: "", pct: 0, detail: "" });
  const [errorMsg, setErrorMsg] = useState("");

  // Skin Editor state
  const [skinInput, setSkinInput] = useState(null); // { name, uri }
  const [skinModel, setSkinModel] = useState("flux2_klein");
  const [skinMode, setSkinMode] = useState("standard");
  const [realism, setRealism] = useState(1.3);
  const [texture, setTexture] = useState(0.37);
  const [locked, setLocked] = useState(new Set());
  const [skinRunning, setSkinRunning] = useState(false);
  const [skinResult, setSkinResult] = useState(null);
  const [skinZoom, setSkinZoom] = useState("face"); // face | cheek | eye | lip | full
  const [skinHistory, setSkinHistory] = useState([]);
  const [maskHoverUri, setMaskHoverUri] = useState(null);

  // Generative Expand state
  const [expInput, setExpInput] = useState(null);
  const [expAspect, setExpAspect] = useState("3:4");
  const [expZoomOut, setExpZoomOut] = useState(0);
  const [expPrompt, setExpPrompt] = useState("");
  const [expRunning, setExpRunning] = useState(false);
  const [expResult, setExpResult] = useState(null);
  const [expHistory, setExpHistory] = useState([]);

  const skinFileRef = useRef(null);
  const expFileRef = useRef(null);

  const refreshState = async () => {
    try {
      const [h, m] = await Promise.all([apiGet(baseUrl, "/v1/health"), apiGet(baseUrl, "/v1/models")]);
      setHealth(h);
      setModels(m.models || []);
      setDownload(m.download || { state: "idle", pct: 0 });
      setConnected(true);
      if (h.classes && locked.size === 0) {
        setLocked(new Set(h.classes.filter((c) => c.default_locked).map((c) => c.key)));
      }
    } catch {
      setConnected(false);
    }
  };

  useEffect(() => {
    refreshState();
    const closeWs = openEngineWs(
      baseUrl,
      (msg) => {
        if (msg.type === "hello") {
          setHealth(msg.health);
          setModels(msg.models || []);
          setDownload(msg.health?.download || { state: "idle", pct: 0 });
          if (msg.health?.classes) {
            setLocked((prev) =>
              prev.size > 0
                ? prev
                : new Set(msg.health.classes.filter((c) => c.default_locked).map((c) => c.key))
            );
          }
        } else if (msg.type === "progress") {
          setProgress({ stage: msg.stage, pct: msg.pct || 0, detail: msg.detail || "" });
        } else if (msg.type === "download") {
          setDownload(msg);
          if (msg.state === "done") refreshState();
        }
      },
      (isOpen) => setConnected(isOpen)
    );
    const poll = setInterval(refreshState, 6000);
    return () => {
      closeWs();
      clearInterval(poll);
    };
  }, [baseUrl]);

  // Global clipboard paste into active tab
  useEffect(() => {
    const onPaste = (e) => {
      const item = Array.from(e.clipboardData?.items || []).find((i) => i.type.startsWith("image/"));
      if (!item) return;
      const file = item.getAsFile();
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        const payload = { name: "clipboard.png", uri: ev.target.result };
        if (tab === "expand") {
          setExpInput(payload);
          setExpResult(null);
        } else {
          setSkinInput(payload);
          setSkinResult(null);
        }
      };
      reader.readAsDataURL(file);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [tab]);

  const readFileInto = (file, setter) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => setter({ name: file.name, uri: ev.target.result });
    reader.readAsDataURL(file);
  };

  const skinModels = models.filter((m) => m.role === "skin");
  const selectedModelSpec = models.find((m) => m.key === skinModel);
  const expandLoraSpec = models.find((m) => m.key === "flux2_klein_outpaint");
  const isDownloading = download?.state === "downloading";

  const triggerModelDownload = async (modelKey) => {
    setErrorMsg("");
    try {
      const st = await apiPost(baseUrl, "/v1/models/download", {
        model_key: modelKey,
        include_expand_lora: true,
      });
      setDownload(st);
    } catch (e) {
      setErrorMsg(e.message);
    }
  };

  const runSkinGenerate = async () => {
    if (!skinInput || skinRunning) return;
    setErrorMsg("");
    if (selectedModelSpec && !selectedModelSpec.installed) {
      await triggerModelDownload(skinModel);
      return;
    }
    setSkinRunning(true);
    setProgress({ stage: "starting", pct: 5, detail: "Preparing local GPU job..." });
    try {
      const res = await apiPost(baseUrl, "/v1/skin/enhance", {
        image_b64: skinInput.uri,
        engine: skinModel,
        mode: skinMode,
        realism,
        texture,
        locked: Array.from(locked),
      });
      setSkinResult(res);
      setSkinZoom("face");
      setSkinHistory((prev) => [res, ...prev].slice(0, 12));
      refreshState();
    } catch (e) {
      if (String(e.message).startsWith("MODEL_NOT_INSTALLED:")) {
        await triggerModelDownload(e.message.split(":")[1]);
      } else {
        setErrorMsg(e.message);
      }
    } finally {
      setSkinRunning(false);
    }
  };

  const runLiveRecomposite = async (nextTex, nextLockedSet) => {
    if (!skinResult?.job_id) return;
    try {
      const res = await apiPost(baseUrl, "/v1/skin/recomposite", {
        job_id: skinResult.job_id,
        texture: nextTex,
        locked: Array.from(nextLockedSet),
      });
      setSkinResult((prev) => (prev ? { ...prev, ...res } : prev));
    } catch (e) {
      setErrorMsg(e.message);
    }
  };

  const toggleLockClass = (key) => {
    const next = new Set(locked);
    if (next.has(key)) next.delete(key);
    else next.add(key);
    setLocked(next);
    if (skinResult?.job_id) runLiveRecomposite(texture, next);
  };

  const hoverLockClass = async (key) => {
    if (!skinResult?.job_id || skinZoom !== "face") return;
    try {
      const r = await apiPost(baseUrl, "/v1/skin/mask-preview", {
        job_id: skinResult.job_id,
        class_key: key,
      });
      setMaskHoverUri(r.overlay_uri);
    } catch {
      // ignore hover errors
    }
  };

  const runExpandGenerate = async () => {
    if (!expInput || expRunning) return;
    setErrorMsg("");
    if (selectedModelSpec && !selectedModelSpec.installed) {
      await triggerModelDownload("flux2_klein");
      return;
    }
    if (expandLoraSpec && !expandLoraSpec.installed) {
      await triggerModelDownload("flux2_klein_outpaint");
      return;
    }
    setExpRunning(true);
    setProgress({ stage: "preparing", pct: 8, detail: "Preparing local generative expand..." });
    try {
      const res = await apiPost(baseUrl, "/v1/expand", {
        image_b64: expInput.uri,
        engine: "flux2_klein",
        target_aspect: expAspect,
        zoom_out_pct: expZoomOut,
        prompt: expPrompt,
      });
      setExpResult(res);
      setExpHistory((prev) => [res, ...prev].slice(0, 12));
      refreshState();
    } catch (e) {
      if (String(e.message).startsWith("MODEL_NOT_INSTALLED:")) {
        await triggerModelDownload(e.message.split(":")[1]);
      } else {
        setErrorMsg(e.message);
      }
    } finally {
      setExpRunning(false);
    }
  };

  const handleUnload = async () => {
    await apiPost(baseUrl, "/v1/unload");
    refreshState();
  };

  const skinPair = useMemo(() => {
    if (!skinResult) return { left: skinInput?.uri || "", right: skinInput?.uri || "" };
    const map = {
      face: [skinResult.orig_face_uri, skinResult.face_uri],
      cheek: [skinResult.orig_cheek_uri, skinResult.cheek_uri],
      eye: [skinResult.orig_eye_uri, skinResult.eye_uri],
      lip: [skinResult.orig_lip_uri, skinResult.lip_uri],
      full: [skinResult.orig_full_uri, skinResult.full_uri],
    };
    const [l, r] = map[skinZoom] || map.face;
    return { left: l, right: r };
  }, [skinResult, skinInput, skinZoom]);

  const gpu = health?.gpu || {};
  const gpuShort = gpu.name ? gpu.name.replace("NVIDIA GeForce ", "") : "Detecting GPU";

  return (
    <div className="min-h-screen bg-[#09090c] text-[#f4f4f6] flex flex-col">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-3 border-b border-[#272733] bg-[#09090c]/95 px-5 py-2.5 backdrop-blur">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2 font-bold text-sm tracking-tight whitespace-nowrap">
            <span className="h-2.5 w-2.5 rounded-full bg-blue-500 shadow-[0_0_10px_#3b82f6]" />
            <span>Local Skin Editor</span>
          </div>
          <nav className="flex items-center gap-1 rounded-lg border border-[#272733] bg-[#111116] p-1">
            {[
              ["skin", "Skin Editor", Sparkles],
              ["expand", "Generative Expand", Expand],
              ["models", "Models & GPU", HardDrive],
            ].map(([k, lbl, Icon]) => (
              <button
                key={k}
                onClick={() => setTab(k)}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold whitespace-nowrap cursor-pointer transition ${
                  tab === k ? "bg-blue-600 text-white" : "text-zinc-400 hover:text-white"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{lbl}</span>
              </button>
            ))}
          </nav>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className={`flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold whitespace-nowrap ${
              connected
                ? "border-emerald-800 bg-emerald-950/70 text-emerald-300"
                : "border-zinc-700 bg-zinc-900 text-zinc-400"
            }`}
          >
            <Cpu className="h-3.5 w-3.5" />
            <span>
              {connected
                ? `${gpuShort} · ${gpu.vram_used_mib || 0}/${gpu.vram_total_mib || 0} MiB · $0`
                : "Engine offline"}
            </span>
          </div>
          {health?.loaded_engine && (
            <button
              onClick={handleUnload}
              className="flex items-center gap-1 rounded-full border border-amber-700/70 bg-amber-950/60 px-2.5 py-1 text-xs font-semibold text-amber-200 hover:bg-amber-900/60 whitespace-nowrap cursor-pointer"
              title="Free GPU VRAM immediately"
            >
              <Power className="h-3 w-3" />
              <span>Unload VRAM</span>
            </button>
          )}
        </div>
      </header>

      {/* Global Download Progress Banner (shows automatically on first-use download) */}
      {isDownloading && (
        <div className="border-b border-blue-900/60 bg-blue-950/40 px-5 py-2.5">
          <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2 font-semibold text-blue-200">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              <span>
                Downloading {download.model_key}: {download.pct?.toFixed(1)}% ({download.downloaded_mb} /{" "}
                {download.total_mb} MB · {download.speed_mbps} MB/s {fmtEta(download.eta_s)})
              </span>
            </div>
            <button
              onClick={() => apiPost(baseUrl, "/v1/models/download/cancel")}
              className="rounded-md border border-blue-700 bg-blue-900/60 px-2.5 py-1 font-semibold text-blue-100 hover:bg-blue-800 cursor-pointer"
            >
              Pause Download
            </button>
          </div>
          <div className="mx-auto mt-1.5 h-1.5 max-w-[1440px] overflow-hidden rounded-full bg-zinc-900">
            <div
              className="h-full bg-gradient-to-r from-blue-500 to-emerald-400 transition-all"
              style={{ width: `${Math.min(100, download.pct || 0)}%` }}
            />
          </div>
        </div>
      )}

      {errorMsg && (
        <div className="mx-auto mt-3 w-full max-w-[1440px] px-5">
          <div className="flex items-center justify-between rounded-lg border border-red-800 bg-red-950/60 px-3 py-2 text-xs text-red-200">
            <span>{errorMsg}</span>
            <button onClick={() => setErrorMsg("")} className="font-bold text-red-300 hover:text-white cursor-pointer">
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* TAB 1: SKIN EDITOR */}
      {tab === "skin" && (
        <main className="mx-auto grid w-full max-w-[1460px] flex-1 grid-cols-1 gap-4 p-4 lg:grid-cols-[336px_1fr_118px]">
          {/* Left Controls */}
          <aside className="flex flex-col gap-3.5 rounded-2xl border border-[#272733] bg-[#111116] p-4">
            <div>
              <div className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-zinc-400">Input Portrait</div>
              <div
                onClick={() => skinFileRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  readFileInto(e.dataTransfer.files?.[0], (p) => {
                    setSkinInput(p);
                    setSkinResult(null);
                  });
                }}
                className="flex cursor-pointer items-center gap-3 rounded-xl border border-dashed border-[#3b3b4c] bg-[#0b0b10] p-2.5 hover:border-blue-500"
              >
                {skinInput ? (
                  <img src={skinInput.uri} alt="Input" className="h-12 w-12 rounded-lg object-cover border border-[#272733]" />
                ) : (
                  <div className="flex h-12 w-12 items-center justify-center rounded-lg bg-[#17171e] text-zinc-400">
                    <ImagePlus className="h-5 w-5" />
                  </div>
                )}
                <div className="min-w-0">
                  <div className="truncate text-xs font-semibold text-zinc-100">
                    {skinInput ? skinInput.name : "Drop photo or Ctrl+V"}
                  </div>
                  <div className="text-[11px] text-zinc-500">100% local · zero cloud upload</div>
                </div>
                <input
                  ref={skinFileRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) =>
                    readFileInto(e.target.files?.[0], (p) => {
                      setSkinInput(p);
                      setSkinResult(null);
                    })
                  }
                />
              </div>
            </div>

            <div>
              <div className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-zinc-400">Local Model</div>
              <select
                value={skinModel}
                onChange={(e) => setSkinModel(e.target.value)}
                className="w-full rounded-lg border border-[#272733] bg-[#17171e] px-2.5 py-2 text-xs font-semibold text-zinc-100"
              >
                {skinModels.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.label} {m.installed ? "· Ready" : `· Download ${m.est_gb} GB`}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <div className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-zinc-400">Mode &amp; Realism</div>
              <div className="grid grid-cols-2 gap-1.5">
                {[
                  ["standard", "Standard"],
                  ["heavy", "Heavy"],
                ].map(([k, lbl]) => (
                  <button
                    key={k}
                    onClick={() => setSkinMode(k)}
                    className={`rounded-lg border py-1.5 text-xs font-semibold cursor-pointer ${
                      skinMode === k
                        ? "border-blue-400 bg-blue-600 text-white"
                        : "border-[#272733] bg-[#17171e] text-zinc-400 hover:text-white"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <div className="mt-2.5 flex items-center justify-between text-xs text-zinc-400">
                <span>Realism Strength</span>
                <b className="text-zinc-100 tabular-nums">{realism.toFixed(1)}</b>
              </div>
              <input
                type="range"
                min="0.5"
                max="3.0"
                step="0.1"
                value={realism}
                onChange={(e) => setRealism(Number(e.target.value))}
                className="w-full"
              />
            </div>

            <div className="rounded-xl border border-[#272733] bg-[#17171e] p-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-zinc-200">Live Texture</span>
                <b className="text-blue-300 tabular-nums">
                  {texture.toFixed(2)} {skinResult ? `(${skinResult.recomp_ms} ms)` : ""}
                </b>
              </div>
              <input
                type="range"
                min="0.0"
                max="1.0"
                step="0.02"
                value={texture}
                onChange={(e) => setTexture(Number(e.target.value))}
                onMouseUp={() => skinResult && runLiveRecomposite(texture, locked)}
                onTouchEnd={() => skinResult && runLiveRecomposite(texture, locked)}
                className="mt-1 w-full"
              />
              <div className="text-[10.5px] text-zinc-500">Adjusts pore intensity in ~270 ms with zero GPU rerun</div>
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                  Keep Certain Areas Unchanged
                </span>
                <span className="text-[10.5px] text-zinc-500">{locked.size}/19 locked</span>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(health?.classes || []).map((c) => {
                  const on = locked.has(c.key);
                  return (
                    <button
                      key={c.key}
                      onClick={() => toggleLockClass(c.key)}
                      onMouseEnter={() => hoverLockClass(c.key)}
                      onMouseLeave={() => setMaskHoverUri(null)}
                      title={c.label}
                      className={`truncate rounded-md border px-1.5 py-1 text-[10.5px] font-semibold cursor-pointer transition ${
                        on
                          ? "border-blue-500/70 bg-blue-950/70 text-blue-200"
                          : "border-[#272733] bg-[#17171e] text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      {c.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <button
              onClick={runSkinGenerate}
              disabled={!skinInput || skinRunning || isDownloading}
              className="mt-auto flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 py-2.5 text-sm font-bold text-white shadow-lg shadow-blue-600/20 hover:bg-blue-500 disabled:opacity-45 cursor-pointer"
            >
              {skinRunning ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>{progress.detail || "Processing..."}</span>
                </>
              ) : selectedModelSpec && !selectedModelSpec.installed ? (
                <>
                  <Download className="h-4 w-4" />
                  <span>Download {selectedModelSpec.est_gb} GB Weights First</span>
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  <span>Generate Authentic Skin ($0)</span>
                </>
              )}
            </button>
            {skinRunning && (
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-900">
                <div className="h-full bg-blue-500 transition-all" style={{ width: `${progress.pct}%` }} />
              </div>
            )}
          </aside>

          {/* Center Hero Stage */}
          <section className="flex flex-col gap-3 rounded-2xl border border-[#272733] bg-[#111116] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                {[
                  ["face", "Face"],
                  ["cheek", "200% Cheek"],
                  ["eye", "200% Eye"],
                  ["lip", "200% Lips"],
                  ["full", "Full Frame"],
                ].map(([k, lbl]) => (
                  <button
                    key={k}
                    disabled={!skinResult}
                    onClick={() => setSkinZoom(k)}
                    className={`rounded-lg border px-2.5 py-1 text-xs font-semibold whitespace-nowrap cursor-pointer disabled:opacity-40 ${
                      skinZoom === k
                        ? "border-blue-400 bg-blue-600 text-white"
                        : "border-[#272733] bg-[#17171e] text-zinc-400 hover:text-white"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              {skinResult && (
                <button
                  onClick={() => triggerDownload(skinResult.full_uri, `skin_${skinResult.engine}_${skinResult.job_id}.png`)}
                  className="flex items-center gap-1.5 rounded-lg border border-emerald-700 bg-emerald-950/70 px-3 py-1 text-xs font-bold text-emerald-200 hover:bg-emerald-900/70 whitespace-nowrap cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Save Native PNG</span>
                </button>
              )}
            </div>

            {skinInput ? (
              <CompareCanvas
                leftSrc={skinPair.left}
                rightSrc={skinPair.right}
                leftLabel="BEFORE · Original"
                rightLabel={skinResult ? `AFTER · ${skinResult.engine_label}` : "Click Generate ($0)"}
                overlayHintSrc={maskHoverUri}
                aspectClass={skinZoom === "full" ? "aspect-[3/4] max-w-[540px]" : "aspect-square max-w-[740px]"}
              />
            ) : (
              <div
                onClick={() => skinFileRef.current?.click()}
                className="flex flex-1 min-h-[480px] cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-[#272733] bg-[#07070a] text-center"
              >
                <ImagePlus className="h-10 w-10 text-zinc-600" />
                <div className="text-sm font-semibold text-zinc-300">Drop a portrait or press Ctrl+V to start</div>
                <div className="text-xs text-zinc-500">Zero VRAM used until you click Generate · 100% offline</div>
              </div>
            )}

            {skinResult && (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                <div className="rounded-lg border border-[#272733] bg-[#17171e] px-3 py-2">
                  <div className="text-[11px] text-zinc-400">Local Time</div>
                  <div className="text-sm font-bold text-blue-300">{skinResult.warm_s} s</div>
                </div>
                <div className="rounded-lg border border-[#272733] bg-[#17171e] px-3 py-2">
                  <div className="text-[11px] text-zinc-400">Identity Match</div>
                  <div className="text-sm font-bold text-emerald-400">
                    {skinResult.identity_cos ? `${(skinResult.identity_cos * 100).toFixed(1)}%` : "n/a"}
                  </div>
                </div>
                <div className="rounded-lg border border-[#272733] bg-[#17171e] px-3 py-2">
                  <div className="text-[11px] text-zinc-400">Resolution</div>
                  <div className="text-sm font-bold">{skinResult.native_dims}</div>
                </div>
                <div className="rounded-lg border border-[#272733] bg-[#17171e] px-3 py-2">
                  <div className="text-[11px] text-zinc-400">Cost</div>
                  <div className="text-sm font-bold text-emerald-400">$0 Local</div>
                </div>
              </div>
            )}
          </section>

          {/* Right Filmstrip */}
          <aside className="flex flex-col gap-2 rounded-2xl border border-[#272733] bg-[#111116] p-3">
            <div className="text-center text-[10px] font-bold uppercase tracking-wider text-zinc-500">
              Last Runs
            </div>
            <div className="flex flex-row gap-2 overflow-auto lg:flex-col">
              {skinHistory.length === 0 ? (
                <div className="py-6 text-center text-[11px] text-zinc-600">Empty</div>
              ) : (
                skinHistory.map((item) => (
                  <button
                    key={item.job_id}
                    onClick={() => setSkinResult(item)}
                    className={`overflow-hidden rounded-lg border cursor-pointer shrink-0 ${
                      skinResult?.job_id === item.job_id ? "border-blue-500" : "border-[#272733]"
                    }`}
                  >
                    <img src={item.face_uri} alt="Run" className="h-20 w-20 lg:h-22 lg:w-full object-cover" />
                    <div className="bg-[#17171e] px-1 py-0.5 text-[10px] text-zinc-400 truncate">
                      {item.mode} r={item.realism}
                    </div>
                  </button>
                ))
              )}
            </div>
          </aside>
        </main>
      )}

      {/* TAB 2: LOCAL GENERATIVE EXPAND */}
      {tab === "expand" && (
        <main className="mx-auto grid w-full max-w-[1460px] flex-1 grid-cols-1 gap-4 p-4 lg:grid-cols-[336px_1fr_118px]">
          <aside className="flex flex-col gap-3.5 rounded-2xl border border-[#272733] bg-[#111116] p-4">
            <div>
              <div className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-zinc-400">Input Image</div>
              <div
                onClick={() => expFileRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  readFileInto(e.dataTransfer.files?.[0], (p) => {
                    setExpInput(p);
                    setExpResult(null);
                  });
                }}
                className="flex cursor-pointer items-center gap-3 rounded-xl border border-dashed border-[#3b3b4c] bg-[#0b0b10] p-2.5 hover:border-blue-500"
              >
                {expInput ? (
                  <img src={expInput.uri} alt="Expand Input" className="h-12 w-12 rounded-lg object-cover border border-[#272733]" />
                ) : (
                  <div className="flex h-12 w-12 items-center justify-center rounded-lg bg-[#17171e] text-zinc-400">
                    <Expand className="h-5 w-5" />
                  </div>
                )}
                <div className="min-w-0">
                  <div className="truncate text-xs font-semibold text-zinc-100">
                    {expInput ? expInput.name : "Drop photo or Ctrl+V"}
                  </div>
                  <div className="text-[11px] text-zinc-500">Reuses FLUX.2 klein + 72 MB LoRA</div>
                </div>
                <input
                  ref={expFileRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) =>
                    readFileInto(e.target.files?.[0], (p) => {
                      setExpInput(p);
                      setExpResult(null);
                    })
                  }
                />
              </div>
            </div>

            <div>
              <div className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-zinc-400">Target Aspect</div>
              <div className="grid grid-cols-3 gap-1.5">
                {["3:4", "4:5", "9:16", "1:1", "4:3", "16:9"].map((ar) => (
                  <button
                    key={ar}
                    onClick={() => setExpAspect(ar)}
                    className={`rounded-lg border py-1.5 text-xs font-semibold cursor-pointer ${
                      expAspect === ar
                        ? "border-blue-400 bg-blue-600 text-white"
                        : "border-[#272733] bg-[#17171e] text-zinc-400 hover:text-white"
                    }`}
                  >
                    {ar}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs text-zinc-400">
                <span>Extra Zoom-Out Padding</span>
                <b className="text-zinc-100 tabular-nums">{expZoomOut}%</b>
              </div>
              <input
                type="range"
                min="0"
                max="35"
                step="5"
                value={expZoomOut}
                onChange={(e) => setExpZoomOut(Number(e.target.value))}
                className="w-full"
              />
            </div>

            <div>
              <div className="mb-1 text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                Optional Scene Guidance
              </div>
              <input
                type="text"
                value={expPrompt}
                onChange={(e) => setExpPrompt(e.target.value)}
                placeholder="Leave blank for automatic natural continuation"
                className="w-full rounded-lg border border-[#272733] bg-[#17171e] px-2.5 py-2 text-xs text-zinc-100 placeholder:text-zinc-600"
              />
            </div>

            <div className="rounded-xl border border-[#272733] bg-[#17171e] p-2.5 text-[11px] text-zinc-400">
              Original pixels stay 100% untouched in the center with Lab seam matching along the new border.
            </div>

            <button
              onClick={runExpandGenerate}
              disabled={!expInput || expRunning || isDownloading}
              className="mt-auto flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 py-2.5 text-sm font-bold text-white shadow-lg shadow-blue-600/20 hover:bg-blue-500 disabled:opacity-45 cursor-pointer"
            >
              {expRunning ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>{progress.detail || "Expanding..."}</span>
                </>
              ) : (
                <>
                  <Expand className="h-4 w-4" />
                  <span>Expand to {expAspect} ($0 Local)</span>
                </>
              )}
            </button>
          </aside>

          <section className="flex flex-col gap-3 rounded-2xl border border-[#272733] bg-[#111116] p-4">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold text-zinc-300">
                {expResult
                  ? `Expanded ${expResult.orig_dims} -> ${expResult.out_dims} in ${expResult.warm_s} s ($0 local)`
                  : "Local Generative Expand · FLUX.2 klein 4B + Outpaint LoRA"}
              </div>
              {expResult && (
                <button
                  onClick={() => triggerDownload(expResult.full_uri, `expand_${expAspect.replace(":", "x")}_${expResult.job_id}.png`)}
                  className="flex items-center gap-1.5 rounded-lg border border-emerald-700 bg-emerald-950/70 px-3 py-1 text-xs font-bold text-emerald-200 hover:bg-emerald-900/70 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Save Expanded PNG</span>
                </button>
              )}
            </div>

            {expResult ? (
              <CompareCanvas
                leftSrc={expResult.before_canvas_uri}
                rightSrc={expResult.preview_uri}
                leftLabel={`ORIGINAL (${expResult.orig_dims})`}
                rightLabel={`EXPANDED (${expResult.out_dims})`}
                aspectClass="aspect-[3/4] max-w-[600px]"
              />
            ) : expInput ? (
              <div className="flex flex-1 min-h-[480px] items-center justify-center rounded-xl border border-[#272733] bg-[#07070a] p-4">
                <img src={expInput.uri} alt="Ready" className="max-h-[540px] rounded-lg object-contain" />
              </div>
            ) : (
              <div
                onClick={() => expFileRef.current?.click()}
                className="flex flex-1 min-h-[480px] cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-[#272733] bg-[#07070a] text-center"
              >
                <Expand className="h-10 w-10 text-zinc-600" />
                <div className="text-sm font-semibold text-zinc-300">Drop a portrait to expand to 3:4, 9:16, or 16:9</div>
                <div className="text-xs text-zinc-500">Real diffusion borders, zero smudged edges, $0 local GPU</div>
              </div>
            )}
          </section>

          <aside className="flex flex-col gap-2 rounded-2xl border border-[#272733] bg-[#111116] p-3">
            <div className="text-center text-[10px] font-bold uppercase tracking-wider text-zinc-500">
              Last Expands
            </div>
            <div className="flex flex-row gap-2 overflow-auto lg:flex-col">
              {expHistory.length === 0 ? (
                <div className="py-6 text-center text-[11px] text-zinc-600">Empty</div>
              ) : (
                expHistory.map((item) => (
                  <button
                    key={item.job_id}
                    onClick={() => setExpResult(item)}
                    className={`overflow-hidden rounded-lg border cursor-pointer shrink-0 ${
                      expResult?.job_id === item.job_id ? "border-blue-500" : "border-[#272733]"
                    }`}
                  >
                    <img src={item.preview_uri} alt="Expand" className="h-20 w-20 lg:h-22 lg:w-full object-cover" />
                    <div className="bg-[#17171e] px-1 py-0.5 text-[10px] text-zinc-400 truncate">{item.out_dims}</div>
                  </button>
                ))
              )}
            </div>
          </aside>
        </main>
      )}

      {/* TAB 3: MODELS & GPU */}
      {tab === "models" && (
        <main className="mx-auto flex w-full max-w-[1160px] flex-1 flex-col gap-4 p-5">
          <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#272733] bg-[#111116] p-5">
            <div>
              <h2 className="text-base font-bold">On-Demand Local GPU Runtime</h2>
              <p className="mt-1 text-xs text-zinc-400">
                Zero models preload at startup. Weights load only when you generate and auto-unload after{" "}
                {health?.idle_unload_s || 300}s idle.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={refreshState}
                className="rounded-lg border border-[#3b3b4c] bg-[#17171e] px-3 py-1.5 text-xs font-semibold text-zinc-200 hover:bg-[#1e1e28] cursor-pointer"
              >
                Refresh
              </button>
              <button
                onClick={handleUnload}
                disabled={!health?.loaded_engine}
                className="flex items-center gap-1.5 rounded-lg border border-amber-700 bg-amber-950/70 px-3 py-1.5 text-xs font-bold text-amber-200 disabled:opacity-40 cursor-pointer"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>Unload VRAM Now</span>
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {models.map((m) => (
              <div key={m.key} className="flex flex-col justify-between gap-3 rounded-2xl border border-[#272733] bg-[#111116] p-4">
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-sm font-bold text-zinc-100">{m.label}</div>
                      <div className="font-mono text-[11px] text-zinc-500">{m.repo_id}</div>
                    </div>
                    <span
                      className={`rounded-full border px-2.5 py-0.5 text-[10.5px] font-bold whitespace-nowrap ${
                        m.installed
                          ? "border-emerald-700 bg-emerald-950 text-emerald-300"
                          : "border-zinc-700 bg-zinc-900 text-zinc-400"
                      }`}
                    >
                      {m.installed ? "Installed" : "Not Downloaded"}
                    </span>
                  </div>
                  <p className="mt-2 text-xs text-zinc-400">{m.description}</p>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#272733] pt-3 text-xs">
                  <div className="text-zinc-400">
                    {m.license} · {m.est_gb} GB · Mac 16 GB: <b className="text-zinc-200">{m.mac_16gb_fit}</b>
                  </div>
                  {!m.installed && (
                    <button
                      onClick={() => triggerModelDownload(m.key)}
                      disabled={isDownloading}
                      className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-blue-500 disabled:opacity-45 cursor-pointer"
                    >
                      <Download className="h-3.5 w-3.5" />
                      <span>Download ({m.est_gb} GB)</span>
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </main>
      )}
    </div>
  );
}
