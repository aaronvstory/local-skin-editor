import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Cpu,
  Download,
  Expand,
  HardDrive,
  ImagePlus,
  Info,
  Loader2,
  Pause,
  Plus,
  Power,
  RefreshCw,
  ShieldCheck,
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

  // Models manager state (custom future model drawer + safe cache removal)
  const [addOpen, setAddOpen] = useState(false);
  const [newRepo, setNewRepo] = useState("");
  const [newLabel, setNewLabel] = useState("");
  const [newArch, setNewArch] = useState("flux2_klein");
  const [newEstGb, setNewEstGb] = useState("15.0");
  const [newLicense, setNewLicense] = useState("Apache 2.0");
  const [confirmDeleteKey, setConfirmDeleteKey] = useState(null);
  const [statusNotice, setStatusNotice] = useState("");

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
    setStatusNotice("VRAM unloaded cleanly.");
    refreshState();
  };

  const handleRegisterCustomModel = async (e) => {
    e.preventDefault();
    setErrorMsg("");
    setStatusNotice("");
    try {
      const res = await apiPost(baseUrl, "/v1/models/register", {
        repo_id: newRepo.trim(),
        label: newLabel.trim(),
        pipeline_type: newArch,
        est_gb: parseFloat(newEstGb) || 8.0,
        license: newLicense.trim() || "Open Weights",
      });
      setModels(res.models || []);
      setNewRepo("");
      setNewLabel("");
      setAddOpen(false);
      setStatusNotice(`Added ${res.entry?.label || "model"} to catalog.`);
    } catch (err) {
      setErrorMsg(err.message);
    }
  };

  const handleDeleteCache = async (modelKey) => {
    setErrorMsg("");
    setStatusNotice("");
    try {
      const res = await apiPost(baseUrl, "/v1/models/delete-cache", { model_key: modelKey });
      setModels(res.models || []);
      setConfirmDeleteKey(null);
      setStatusNotice(`Cleared cache for ${modelKey} (${res.freed_gb || 0} GB freed).`);
      refreshState();
    } catch (err) {
      setErrorMsg(err.message);
      setConfirmDeleteKey(null);
    }
  };

  const sendSkinResultToExpand = () => {
    if (!skinResult?.full_uri) return;
    setExpInput({ name: `skin_${skinResult.job_id}.png`, uri: skinResult.full_uri });
    setExpResult(null);
    setTab("expand");
  };

  const sendExpandResultToSkin = () => {
    if (!expResult?.full_uri) return;
    setSkinInput({ name: `expand_${expResult.job_id}.png`, uri: expResult.full_uri });
    setSkinResult(null);
    setTab("skin");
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
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-bold uppercase tracking-wider text-zinc-400">Local Model</span>
                <button
                  onClick={() => setTab("models")}
                  className="flex items-center gap-1 text-[10.5px] font-semibold text-blue-400 hover:text-blue-300 whitespace-nowrap cursor-pointer"
                >
                  <Info className="h-3 w-3" />
                  <span>Specs &amp; Models</span>
                </button>
              </div>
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
              {selectedModelSpec && (
                <div className="mt-2 grid grid-cols-3 gap-1.5 rounded-lg border border-[#232330] bg-[#0c0c12] p-2 text-[10.5px]">
                  <div className="min-w-0">
                    <div className="text-zinc-500 whitespace-nowrap">VRAM</div>
                    <div className="font-bold text-zinc-200 whitespace-nowrap">{selectedModelSpec.vram_gb_est} GB</div>
                  </div>
                  <div className="min-w-0">
                    <div className="text-zinc-500 whitespace-nowrap">4090 ETA</div>
                    <div className="font-bold text-blue-300 whitespace-nowrap">{selectedModelSpec.eta_4090_s || "~9s"}</div>
                  </div>
                  <div className="min-w-0">
                    <div className="text-zinc-500 whitespace-nowrap">Identity</div>
                    <div className="font-bold text-emerald-400 whitespace-nowrap">
                      {selectedModelSpec.identity_cos_est ? `${selectedModelSpec.identity_cos_est}%` : "High"}
                    </div>
                  </div>
                </div>
              )}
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
                <div className="flex items-center gap-2">
                  <button
                    onClick={sendSkinResultToExpand}
                    className="flex items-center gap-1.5 rounded-lg border border-blue-700/80 bg-blue-950/60 px-2.5 py-1 text-xs font-bold text-blue-200 hover:bg-blue-900/60 whitespace-nowrap cursor-pointer"
                  >
                    <Expand className="h-3.5 w-3.5" />
                    <span>Send to Expand</span>
                  </button>
                  <button
                    onClick={() => triggerDownload(skinResult.full_uri, `skin_${skinResult.engine}_${skinResult.job_id}.png`)}
                    className="flex items-center gap-1.5 rounded-lg border border-emerald-700 bg-emerald-950/70 px-3 py-1 text-xs font-bold text-emerald-200 hover:bg-emerald-900/70 whitespace-nowrap cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>Save Native PNG</span>
                  </button>
                </div>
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
                <div className="flex items-center gap-2">
                  <button
                    onClick={sendExpandResultToSkin}
                    className="flex items-center gap-1.5 rounded-lg border border-blue-700/80 bg-blue-950/60 px-2.5 py-1 text-xs font-bold text-blue-200 hover:bg-blue-900/60 whitespace-nowrap cursor-pointer"
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    <span>Send to Skin Editor</span>
                  </button>
                  <button
                    onClick={() => triggerDownload(expResult.full_uri, `expand_${expAspect.replace(":", "x")}_${expResult.job_id}.png`)}
                    className="flex items-center gap-1.5 rounded-lg border border-emerald-700 bg-emerald-950/70 px-3 py-1 text-xs font-bold text-emerald-200 hover:bg-emerald-900/70 whitespace-nowrap cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>Save Expanded PNG</span>
                  </button>
                </div>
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
      {tab === "models" && (() => {
        const storage = health?.storage || {};
        const totalCachedGb = models.reduce((acc, m) => acc + (Number(m.cached_gb) || 0), 0);
        const vramPct = gpu.vram_total_mib ? Math.min(100, Math.round(((gpu.vram_used_mib || 0) / gpu.vram_total_mib) * 100)) : 0;
        return (
          <main className="mx-auto flex w-full max-w-[1260px] flex-1 flex-col gap-4 p-5">
            {/* Top Hardware & Runtime Telemetry */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="flex flex-col justify-between rounded-2xl border border-[#272733] bg-[#111116] p-4">
                <div className="flex items-center justify-between text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                  <span className="whitespace-nowrap">GPU &amp; Backend</span>
                  <span className="rounded-full border border-emerald-800/80 bg-emerald-950/60 px-2 py-0.5 text-[10px] font-bold text-emerald-300 whitespace-nowrap">
                    {(gpu.backend || "cpu").toUpperCase()}
                  </span>
                </div>
                <div className="mt-2 truncate text-sm font-bold text-zinc-100" title={gpu.name || "CPU"}>
                  {gpuShort}
                </div>
                <div className="mt-2">
                  <div className="flex items-center justify-between text-[11px] text-zinc-400">
                    <span className="whitespace-nowrap">VRAM Active</span>
                    <span className="font-mono font-semibold text-zinc-200 whitespace-nowrap">
                      {gpu.vram_used_mib || 0} / {gpu.vram_total_mib || 0} MiB
                    </span>
                  </div>
                  <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-zinc-900">
                    <div className="h-full bg-blue-500 transition-all" style={{ width: `${vramPct}%` }} />
                  </div>
                </div>
              </div>

              <div className="flex flex-col justify-between rounded-2xl border border-[#272733] bg-[#111116] p-4">
                <div className="flex items-center justify-between text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                  <span className="whitespace-nowrap">Loaded Model</span>
                  <span className="text-[10.5px] font-semibold text-zinc-500 whitespace-nowrap">
                    Auto-unload {health?.idle_unload_s || 300}s
                  </span>
                </div>
                <div className="mt-2 truncate text-sm font-bold text-zinc-100">
                  {health?.loaded_engine ? health.loaded_engine : "Idle · 0 MiB loaded"}
                </div>
                <div className="mt-2 flex items-center justify-between gap-2">
                  <span className="text-[11px] text-zinc-400 whitespace-nowrap">
                    {health?.idle_remaining_s != null ? `Unloads in ${health.idle_remaining_s}s` : "On-demand only"}
                  </span>
                  <button
                    onClick={handleUnload}
                    disabled={!health?.loaded_engine}
                    className="flex items-center gap-1 rounded-md border border-amber-700/80 bg-amber-950/60 px-2.5 py-1 text-[11px] font-bold text-amber-200 hover:bg-amber-900/60 disabled:opacity-40 whitespace-nowrap cursor-pointer"
                  >
                    <Power className="h-3 w-3" />
                    <span>Unload</span>
                  </button>
                </div>
              </div>

              <div className="flex flex-col justify-between rounded-2xl border border-[#272733] bg-[#111116] p-4">
                <div className="text-[11px] font-bold uppercase tracking-wider text-zinc-400 whitespace-nowrap">
                  Local Weight Cache
                </div>
                <div className="mt-2 text-sm font-bold text-zinc-100 whitespace-nowrap">
                  {totalCachedGb.toFixed(2)} GB cached · {storage.disk_free_gb ?? "?"} GB free
                </div>
                <div
                  className="mt-2 truncate font-mono text-[10.5px] text-zinc-500"
                  title={storage.cache_dir || "Local Hugging Face cache"}
                >
                  {storage.cache_dir || "Local cache"}
                </div>
              </div>

              <div className="flex flex-col justify-between rounded-2xl border border-[#272733] bg-[#111116] p-4">
                <div className="flex items-center justify-between text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                  <span className="whitespace-nowrap">Face Parser</span>
                  <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                </div>
                <div className="mt-2 text-sm font-bold text-zinc-100 whitespace-nowrap">
                  BiSeNet 19-Class ONNX
                </div>
                <div className="mt-2 flex items-center justify-between text-[11px]">
                  <span className={storage.bisenet_installed ? "font-semibold text-emerald-400" : "text-zinc-400"}>
                    {storage.bisenet_installed ? "Verified · 53 MB" : "Auto-fetches on first run"}
                  </span>
                  <span className="text-zinc-500 whitespace-nowrap">SHA-256</span>
                </div>
              </div>
            </div>

            {/* Catalog Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#272733] bg-[#111116] px-5 py-3.5">
              <div>
                <h2 className="text-sm font-bold text-zinc-100">Model Catalog &amp; Benchmarks</h2>
                <p className="mt-0.5 text-xs text-zinc-400">
                  Inspect VRAM, speed ETAs, and license stats before downloading. Add future Hugging Face models anytime.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={refreshState}
                  className="flex items-center gap-1.5 rounded-lg border border-[#3b3b4c] bg-[#17171e] px-3 py-1.5 text-xs font-semibold text-zinc-200 hover:bg-[#1e1e28] whitespace-nowrap cursor-pointer"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  <span>Refresh</span>
                </button>
                <button
                  onClick={() => setAddOpen((v) => !v)}
                  className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-blue-500 whitespace-nowrap cursor-pointer"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span>Add Future Model</span>
                </button>
              </div>
            </div>

            {statusNotice && (
              <div className="flex items-center justify-between rounded-xl border border-emerald-800/70 bg-emerald-950/40 px-4 py-2 text-xs text-emerald-200">
                <span>{statusNotice}</span>
                <button onClick={() => setStatusNotice("")} className="font-bold text-emerald-300 hover:text-white cursor-pointer">
                  Dismiss
                </button>
              </div>
            )}

            {/* Collapsible Add Future Model Form */}
            {addOpen && (
              <form
                onSubmit={handleRegisterCustomModel}
                className="rounded-2xl border border-blue-800/60 bg-[#0f1320] p-4"
              >
                <div className="mb-3 flex items-center justify-between">
                  <div>
                    <div className="text-xs font-bold uppercase tracking-wider text-blue-300">
                      Register Custom Hugging Face Diffusers Model
                    </div>
                    <div className="mt-0.5 text-[11px] text-zinc-400">
                      Saved locally in custom_models.json. Appears in the Skin Editor picker and downloads on demand with resume.
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setAddOpen(false)}
                    className="text-xs font-semibold text-zinc-400 hover:text-white cursor-pointer"
                  >
                    Close
                  </button>
                </div>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
                  <label className="flex flex-col gap-1 text-[11px] text-zinc-400 lg:col-span-2">
                    <span>Hugging Face Repo ID</span>
                    <input
                      required
                      value={newRepo}
                      onChange={(e) => setNewRepo(e.target.value)}
                      placeholder="owner/model-name"
                      className="rounded-lg border border-[#2f3548] bg-[#0b0d15] px-2.5 py-1.5 font-mono text-xs text-zinc-100"
                    />
                  </label>
                  <label className="flex flex-col gap-1 text-[11px] text-zinc-400">
                    <span>Display Name</span>
                    <input
                      value={newLabel}
                      onChange={(e) => setNewLabel(e.target.value)}
                      placeholder="My Fine-Tune"
                      className="rounded-lg border border-[#2f3548] bg-[#0b0d15] px-2.5 py-1.5 text-xs text-zinc-100"
                    />
                  </label>
                  <label className="flex flex-col gap-1 text-[11px] text-zinc-400">
                    <span>Pipeline Type</span>
                    <select
                      value={newArch}
                      onChange={(e) => setNewArch(e.target.value)}
                      className="rounded-lg border border-[#2f3548] bg-[#0b0d15] px-2.5 py-1.5 text-xs text-zinc-100"
                    >
                      <option value="flux2_klein">FLUX.2 Klein (4-step)</option>
                      <option value="sdxl_img2img">SDXL Img2Img (20-step)</option>
                    </select>
                  </label>
                  <div className="grid grid-cols-2 gap-2">
                    <label className="flex flex-col gap-1 text-[11px] text-zinc-400">
                      <span>Est. GB</span>
                      <input
                        type="number"
                        step="0.1"
                        min="0.2"
                        max="100"
                        value={newEstGb}
                        onChange={(e) => setNewEstGb(e.target.value)}
                        className="rounded-lg border border-[#2f3548] bg-[#0b0d15] px-2 py-1.5 text-xs text-zinc-100"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-[11px] text-zinc-400">
                      <span>License</span>
                      <input
                        value={newLicense}
                        onChange={(e) => setNewLicense(e.target.value)}
                        className="rounded-lg border border-[#2f3548] bg-[#0b0d15] px-2 py-1.5 text-xs text-zinc-100"
                      />
                    </label>
                  </div>
                </div>
                <div className="mt-3 flex justify-end">
                  <button
                    type="submit"
                    className="rounded-lg bg-blue-600 px-4 py-1.5 text-xs font-bold text-white hover:bg-blue-500 whitespace-nowrap cursor-pointer"
                  >
                    Add to Local Catalog
                  </button>
                </div>
              </form>
            )}

            {/* Model Cards */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {models.map((m) => {
                const activeDl = isDownloading && download.model_key === m.key;
                const partialCached = !m.installed && (Number(m.cached_gb) || 0) > 0.05;
                return (
                  <div
                    key={m.key}
                    className={`flex flex-col justify-between gap-3.5 rounded-2xl border bg-[#111116] p-4 ${
                      m.recommended ? "border-blue-700/60" : "border-[#272733]"
                    }`}
                  >
                    <div className="flex flex-col gap-3">
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-bold text-zinc-100 whitespace-nowrap">{m.label}</span>
                            {m.recommended && (
                              <span className="rounded-full border border-blue-600/70 bg-blue-950/70 px-2 py-0.5 text-[10px] font-bold text-blue-300 whitespace-nowrap">
                                Recommended
                              </span>
                            )}
                            {m.custom && (
                              <span className="rounded-full border border-purple-700/70 bg-purple-950/60 px-2 py-0.5 text-[10px] font-bold text-purple-300 whitespace-nowrap">
                                Custom
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 truncate font-mono text-[11px] text-zinc-500" title={m.repo_id}>
                            {m.repo_id}
                          </div>
                        </div>
                        <span
                          className={`flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[10.5px] font-bold whitespace-nowrap ${
                            activeDl
                              ? "border-blue-600 bg-blue-950/80 text-blue-200"
                              : m.installed
                                ? "border-emerald-700 bg-emerald-950 text-emerald-300"
                                : partialCached
                                  ? "border-amber-700 bg-amber-950/70 text-amber-200"
                                  : "border-zinc-700 bg-zinc-900 text-zinc-400"
                          }`}
                        >
                          {m.installed && <CheckCircle2 className="h-3 w-3" />}
                          {activeDl
                            ? `${(download.pct || 0).toFixed(0)}%`
                            : m.installed
                              ? "Installed"
                              : partialCached
                                ? `Partial (${m.cached_gb} GB)`
                                : "On Demand"}
                        </span>
                      </div>

                      <p className="text-xs leading-relaxed text-zinc-400">{m.description}</p>

                      {Array.isArray(m.capabilities) && m.capabilities.length > 0 && (
                        <div className="flex flex-wrap gap-1.5">
                          {m.capabilities.map((cap) => (
                            <span
                              key={cap}
                              className="rounded-md border border-[#2a2a38] bg-[#17171f] px-2 py-0.5 text-[10.5px] font-semibold text-zinc-300 whitespace-nowrap"
                            >
                              {cap}
                            </span>
                          ))}
                        </div>
                      )}

                      {/* Structured Label->Value Benchmark Grid */}
                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                        <div className="rounded-lg border border-[#232330] bg-[#0c0c12] px-2.5 py-2">
                          <div className="text-[10px] font-semibold uppercase tracking-wide text-zinc-500 whitespace-nowrap">
                            Disk Footprint
                          </div>
                          <div className="mt-0.5 text-xs font-bold text-zinc-100 whitespace-nowrap">
                            {m.installed ? `${m.cached_gb || m.est_gb} GB` : `${m.est_gb} GB`}
                          </div>
                        </div>
                        <div className="rounded-lg border border-[#232330] bg-[#0c0c12] px-2.5 py-2">
                          <div className="text-[10px] font-semibold uppercase tracking-wide text-zinc-500 whitespace-nowrap">
                            Peak VRAM
                          </div>
                          <div className="mt-0.5 text-xs font-bold text-zinc-100 whitespace-nowrap">
                            {m.vram_gb_est} GB
                          </div>
                        </div>
                        <div className="rounded-lg border border-[#232330] bg-[#0c0c12] px-2.5 py-2">
                          <div className="text-[10px] font-semibold uppercase tracking-wide text-zinc-500 whitespace-nowrap">
                            Identity / Steps
                          </div>
                          <div className="mt-0.5 text-xs font-bold text-emerald-400 whitespace-nowrap">
                            {m.identity_cos_est ? `${m.identity_cos_est}% · ` : ""}
                            {m.steps || 4} steps
                          </div>
                        </div>
                        <div className="rounded-lg border border-[#232330] bg-[#0c0c12] px-2.5 py-2">
                          <div className="text-[10px] font-semibold uppercase tracking-wide text-zinc-500 whitespace-nowrap">
                            RTX 4090 / 4080
                          </div>
                          <div className="mt-0.5 text-xs font-bold text-blue-300 whitespace-nowrap">
                            {m.eta_4090_s || "~9s"} / {m.eta_4080_s || "~13s"}
                          </div>
                        </div>
                        <div className="rounded-lg border border-[#232330] bg-[#0c0c12] px-2.5 py-2">
                          <div className="text-[10px] font-semibold uppercase tracking-wide text-zinc-500 whitespace-nowrap">
                            Mac M1 Pro 16 GB
                          </div>
                          <div className="mt-0.5 text-xs font-bold text-zinc-200 whitespace-nowrap">
                            {m.eta_m1_pro_s || "~45s"}
                          </div>
                        </div>
                        <div className="rounded-lg border border-[#232330] bg-[#0c0c12] px-2.5 py-2">
                          <div className="text-[10px] font-semibold uppercase tracking-wide text-zinc-500 whitespace-nowrap">
                            License
                          </div>
                          <div className="mt-0.5 truncate text-xs font-bold text-zinc-200" title={m.license}>
                            {m.license}
                          </div>
                        </div>
                      </div>

                      {/* Inline Per-Card Live Download Progress Bar */}
                      {activeDl && (
                        <div className="rounded-xl border border-blue-800/70 bg-blue-950/30 p-3">
                          <div className="flex items-center justify-between gap-2 text-[11px] font-semibold text-blue-200">
                            <span className="whitespace-nowrap">
                              {(download.pct || 0).toFixed(1)}% · {download.downloaded_mb}/{download.total_mb} MB
                            </span>
                            <span className="whitespace-nowrap">
                              {download.speed_mbps} MB/s {fmtEta(download.eta_s)}
                            </span>
                          </div>
                          <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-zinc-900">
                            <div
                              className="h-full bg-gradient-to-r from-blue-500 to-emerald-400 transition-all"
                              style={{ width: `${Math.min(100, download.pct || 0)}%` }}
                            />
                          </div>
                          <div className="mt-1.5 flex items-center justify-between gap-2 text-[10.5px] text-zinc-400">
                            <span className="truncate font-mono" title={download.current_file || ""}>
                              File {download.done_files || 0}/{download.total_files || "?"}: {download.current_file || "Starting..."}
                            </span>
                            <button
                              onClick={() => apiPost(baseUrl, "/v1/models/download/cancel")}
                              className="flex items-center gap-1 rounded border border-blue-700 bg-blue-900/60 px-2 py-0.5 font-semibold text-blue-100 hover:bg-blue-800 whitespace-nowrap cursor-pointer"
                            >
                              <Pause className="h-3 w-3" />
                              <span>Pause</span>
                            </button>
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Card Action Row */}
                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#232330] pt-3 text-xs">
                      <span className="text-[11px] text-zinc-400 whitespace-nowrap">
                        Mac 16 GB: <b className="text-zinc-200">{m.mac_16gb_fit}</b>
                      </span>
                      <div className="flex items-center gap-2">
                        {m.installed && m.role === "skin" && (
                          <button
                            onClick={() => {
                              setSkinModel(m.key);
                              setTab("skin");
                            }}
                            className="flex items-center gap-1 rounded-lg border border-blue-700/80 bg-blue-950/60 px-3 py-1.5 text-xs font-bold text-blue-200 hover:bg-blue-900/60 whitespace-nowrap cursor-pointer"
                          >
                            <span>Use in Studio</span>
                            <ArrowRight className="h-3.5 w-3.5" />
                          </button>
                        )}
                        {m.installed && m.role === "expand_lora" && (
                          <button
                            onClick={() => setTab("expand")}
                            className="flex items-center gap-1 rounded-lg border border-blue-700/80 bg-blue-950/60 px-3 py-1.5 text-xs font-bold text-blue-200 hover:bg-blue-900/60 whitespace-nowrap cursor-pointer"
                          >
                            <span>Open Expand</span>
                            <ArrowRight className="h-3.5 w-3.5" />
                          </button>
                        )}
                        {!m.installed && !activeDl && (
                          <button
                            onClick={() => triggerModelDownload(m.key)}
                            disabled={isDownloading}
                            className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-blue-500 disabled:opacity-45 whitespace-nowrap cursor-pointer"
                          >
                            <Download className="h-3.5 w-3.5" />
                            <span>{partialCached ? "Resume Download" : `Download (${m.est_gb} GB)`}</span>
                          </button>
                        )}
                        {(m.installed || partialCached || m.custom) && !activeDl && (
                          confirmDeleteKey === m.key ? (
                            <div className="flex items-center gap-1.5">
                              <button
                                onClick={() => handleDeleteCache(m.key)}
                                className="rounded-lg border border-red-700 bg-red-950/80 px-2.5 py-1.5 text-[11px] font-bold text-red-200 hover:bg-red-900/80 whitespace-nowrap cursor-pointer"
                              >
                                Confirm Remove
                              </button>
                              <button
                                onClick={() => setConfirmDeleteKey(null)}
                                className="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-[11px] font-semibold text-zinc-300 whitespace-nowrap cursor-pointer"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              onClick={() => setConfirmDeleteKey(m.key)}
                              disabled={isDownloading}
                              title="Remove cached weights to free disk space"
                              className="flex items-center gap-1 rounded-lg border border-[#323242] bg-[#17171f] px-2.5 py-1.5 text-[11px] font-semibold text-zinc-400 hover:border-red-800 hover:text-red-300 disabled:opacity-40 whitespace-nowrap cursor-pointer"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                              <span>Remove</span>
                            </button>
                          )
                        )}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </main>
        );
      })()}
    </div>
  );
}
