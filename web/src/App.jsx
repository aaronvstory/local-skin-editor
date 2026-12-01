import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  Camera,
  Check,
  ChevronDown,
  ChevronRight,
  Download,
  Expand,
  FolderOpen,
  HardDrive,
  ImagePlus,
  Keyboard,
  Loader2,
  Pause,
  Plus,
  Power,
  RefreshCw,
  Save,
  Shield,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
  Wand2,
} from "lucide-react";
import { apiGet, apiPost, defaultBaseUrl, openEngineWs } from "./api.js";
import CompareCanvas from "./components/CompareCanvas.jsx";
import EditWorkspace from "./components/EditWorkspace.jsx";
import GalleryCompareModal from "./components/GalleryCompareModal.jsx";
import GenerationOverlay from "./components/GenerationOverlay.jsx";
import HandoffBar from "./components/HandoffBar.jsx";
import PhotoStrip from "./components/PhotoStrip.jsx";
import PortraitWorkspace from "./components/PortraitWorkspace.jsx";
import ResearchControls from "./components/ResearchControls.jsx";
import ResizableInspector from "./components/ResizableInspector.jsx";
import { buildTaggedFilename, dirnameFromPath, shortEngineTag, shortFolderLabel } from "./utils/saveHelpers.js";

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

function BrandMark({ size = 22 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" fill="none" aria-hidden="true">
      <rect x="2" y="2" width="44" height="44" rx="11" fill="#171614" stroke="rgba(223,169,88,0.38)" strokeWidth="1.5" />
      <path d="M22.2 10.5 A13.5 13.5 0 1 0 22.2 37.5" stroke="#f5f1e8" strokeWidth="3.2" strokeLinecap="butt" />
      <path d="M25.8 10.5 A13.5 13.5 0 1 1 25.8 37.5" stroke="#dfa958" strokeWidth="3.2" strokeLinecap="butt" />
      <line x1="24" y1="8.5" x2="24" y2="39.5" stroke="#f5f1e8" strokeWidth="1.2" opacity="0.9" />
      <circle cx="24" cy="24" r="4.2" fill="#121211" stroke="#dfa958" strokeWidth="1.8" />
      <circle cx="24" cy="24" r="1.6" fill="#f5f1e8" />
    </svg>
  );
}

const REGION_GROUPS = [
  { label: "Eyes & Brows", keys: ["l_eye", "r_eye", "l_brow", "r_brow", "glasses"] },
  { label: "Mouth & Nose", keys: ["u_lip", "l_lip", "mouth", "nose"] },
  { label: "Skin Zones", keys: ["skin", "neck", "l_ear", "r_ear"] },
  { label: "Hair & Wardrobe", keys: ["hair", "hat", "earring", "necklace", "cloth", "bg"] },
];

const ASPECT_OPTIONS = [
  { id: "3:4", w: 12, h: 16 },
  { id: "4:5", w: 13, h: 16 },
  { id: "9:16", w: 9, h: 16 },
  { id: "1:1", w: 14, h: 14 },
  { id: "4:3", w: 16, h: 12 },
  { id: "16:9", w: 16, h: 9 },
];

export default function App() {
  const baseUrl = useMemo(() => defaultBaseUrl(), []);
  const [tab, setTab] = useState("portrait"); // portrait | edit | expand | skin | models
  const [connected, setConnected] = useState(false);
  const [health, setHealth] = useState(null);
  const [models, setModels] = useState([]);
  const [loras, setLoras] = useState([]);
  const [download, setDownload] = useState({ state: "idle", pct: 0 });
  const [progress, setProgress] = useState({ stage: "", pct: 0, detail: "" });
  const [errorMsg, setErrorMsg] = useState("");
  const [statusNotice, setStatusNotice] = useState("");
  const [lastSavedPath, setLastSavedPath] = useState("");

  // Draggable right inspector width (persisted across restarts)
  const [inspectorWidth, setInspectorWidth] = useState(() => {
    try {
      const v = Number(localStorage.getItem("lse_inspector_width"));
      return v >= 280 && v <= 560 ? v : 340;
    } catch {
      return 340;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem("lse_inspector_width", String(inspectorWidth));
    } catch {
      // ignore storage errors
    }
  }, [inspectorWidth]);

  // Persistent bottom Studio Photo Strip + Any-2 Gallery Compare + Auto-save beside source
  const [gallery, setGallery] = useState([]);
  const [stripCollapsed, setStripCollapsed] = useState(false);
  const [compareMode, setCompareMode] = useState(false);
  const [compareIds, setCompareIds] = useState([]);
  const [compareOpen, setCompareOpen] = useState(false);
  const [autoSaveBeside, setAutoSaveBeside] = useState(() => {
    try {
      return localStorage.getItem("lse_autosave_beside") === "1";
    } catch {
      return false;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem("lse_autosave_beside", autoSaveBeside ? "1" : "0");
    } catch {
      // ignore
    }
  }, [autoSaveBeside]);

  // Shared active photo reference so users can move one photo across all 4 modes effortlessly
  const [activePhoto, setActivePhoto] = useState(null);

  // Portrait Gen state
  const [portInput, setPortInput] = useState(null);
  const [portModel, setPortModel] = useState("flux2_klein");
  const [portSigmaLie, setPortSigmaLie] = useState(false);
  const [portSigmaFactor, setPortSigmaFactor] = useState(-0.04);
  const [portLoraId, setPortLoraId] = useState("");
  const [portLoraScale, setPortLoraScale] = useState(0.75);
  const [portSlots, setPortSlots] = useState([]);
  const [portSlotNum, setPortSlotNum] = useState(1);
  const [portTitle, setPortTitle] = useState("");
  const [portPrompt, setPortPrompt] = useState("");
  const [portDirty, setPortDirty] = useState(false);
  const [portSavingSlot, setPortSavingSlot] = useState(false);
  const [portJustSaved, setPortJustSaved] = useState(false);
  const [portAspect, setPortAspect] = useState("3:4");
  const [portSteps, setPortSteps] = useState(4);
  const [portSeedText, setPortSeedText] = useState("");
  const [portRunning, setPortRunning] = useState(false);
  const [portResult, setPortResult] = useState(null);
  const [portHistory, setPortHistory] = useState([]);

  // AI Edit state
  const [editInput, setEditInput] = useState(null);
  const [editModel, setEditModel] = useState("flux2_klein");
  const [editSigmaLie, setEditSigmaLie] = useState(true);
  const [editSigmaFactor, setEditSigmaFactor] = useState(-0.04);
  const [editIdLock, setEditIdLock] = useState(false);
  const [editIdStrength, setEditIdStrength] = useState(0.20);
  const [editIdEnd, setEditIdEnd] = useState(0.75);
  const [editLoraId, setEditLoraId] = useState("");
  const [editLoraScale, setEditLoraScale] = useState(0.75);
  const [editRef2, setEditRef2] = useState(null);
  const [editSlots, setEditSlots] = useState([]);
  const [editSlotNum, setEditSlotNum] = useState(1);
  const [editTitle, setEditTitle] = useState("");
  const [editPrompt, setEditPrompt] = useState("");
  const [editDirty, setEditDirty] = useState(false);
  const [editSavingSlot, setEditSavingSlot] = useState(false);
  const [editJustSaved, setEditJustSaved] = useState(false);
  const [editSteps, setEditSteps] = useState(4);
  const [editSeedText, setEditSeedText] = useState("");
  const [editRunning, setEditRunning] = useState(false);
  const [editResult, setEditResult] = useState(null);
  const [editHistory, setEditHistory] = useState([]);

  // Retouch state (Sigma-Lie + Late-Release ID Guidance defaulted ON per v1.4 research)
  const [skinInput, setSkinInput] = useState(null);
  const [skinModel, setSkinModel] = useState("flux2_klein");
  const [skinSigmaLie, setSkinSigmaLie] = useState(true);
  const [skinSigmaFactor, setSkinSigmaFactor] = useState(-0.05);
  const [skinIdLock, setSkinIdLock] = useState(true);
  const [skinIdStrength, setSkinIdStrength] = useState(0.25);
  const [skinIdEnd, setSkinIdEnd] = useState(0.75);
  const [skinLoraId, setSkinLoraId] = useState("");
  const [skinLoraScale, setSkinLoraScale] = useState(0.75);
  const [skinMode, setSkinMode] = useState("standard");
  const [realism, setRealism] = useState(1.3);
  const [texture, setTexture] = useState(0.37);
  const [locked, setLocked] = useState(new Set());
  const [maskDrawerOpen, setMaskDrawerOpen] = useState(false);
  const [skinRunning, setSkinRunning] = useState(false);
  const [skinResult, setSkinResult] = useState(null);
  const [skinZoom, setSkinZoom] = useState("face");
  const [skinHistory, setSkinHistory] = useState([]);
  const [maskHoverUri, setMaskHoverUri] = useState(null);

  // Expand state
  const [expInput, setExpInput] = useState(null);
  const [expAspect, setExpAspect] = useState("3:4");
  const [expZoomOut, setExpZoomOut] = useState(0);
  const [expPrompt, setExpPrompt] = useState("");
  const [expRunning, setExpRunning] = useState(false);
  const [expResult, setExpResult] = useState(null);
  const [expHistory, setExpHistory] = useState([]);

  // Models manager state
  const [addOpen, setAddOpen] = useState(false);
  const [newRepo, setNewRepo] = useState("");
  const [newLabel, setNewLabel] = useState("");
  const [newArch, setNewArch] = useState("flux2_klein");
  const [newEstGb, setNewEstGb] = useState("15.0");
  const [newLicense, setNewLicense] = useState("Apache 2.0");
  const [confirmDeleteKey, setConfirmDeleteKey] = useState(null);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);

  // Desktop build version + auto-updater state (from Electron preload IPC when packaged)
  const desktop = typeof window !== "undefined" ? window.localSkinDesktop : null;
  const [appUpdate, setAppUpdate] = useState(() => ({
    state: "idle",
    currentVersion: desktop?.version || "1.4.0",
    build: desktop?.build || 0,
    sha: desktop?.sha || "",
    installKind: desktop?.installKind || (desktop ? "desktop" : "browser"),
    availableVersion: null,
    releaseUrl: null,
    pct: 0,
    gotMb: 0,
    totalMb: 0,
    error: "",
  }));

  const portFileRef = useRef(null);
  const editFileRef = useRef(null);
  const editRef2FileRef = useRef(null);
  const skinFileRef = useRef(null);
  const expFileRef = useRef(null);
  const stripFileRef = useRef(null);
  const promptsLoadedRef = useRef(false);

  const defaultLockedKeys = useMemo(() => {
    return new Set((health?.classes || []).filter((c) => c.default_locked).map((c) => c.key));
  }, [health]);

  const classMap = useMemo(() => {
    const m = {};
    for (const c of health?.classes || []) m[c.key] = c;
    return m;
  }, [health]);

  const applyPromptsPayload = (p, { forceSyncEditors = false } = {}) => {
    const pSlots = p?.portrait_slots || [];
    const eSlots = p?.edit_slots || [];
    setPortSlots(pSlots);
    setEditSlots(eSlots);
    if (!promptsLoadedRef.current || forceSyncEditors) {
      const curP = pSlots.find((s) => s.slot === portSlotNum) || pSlots[0];
      if (curP) {
        setPortSlotNum(curP.slot);
        setPortTitle(curP.title);
        setPortPrompt(curP.prompt);
        setPortDirty(false);
      }
      const curE = eSlots.find((s) => s.slot === editSlotNum) || eSlots[0];
      if (curE) {
        setEditSlotNum(curE.slot);
        setEditTitle(curE.title);
        setEditPrompt(curE.prompt);
        setEditDirty(false);
      }
      promptsLoadedRef.current = true;
    }
  };

  const refreshState = async () => {
    try {
      const reqs = [apiGet(baseUrl, "/v1/health"), apiGet(baseUrl, "/v1/models")];
      if (!promptsLoadedRef.current) reqs.push(apiGet(baseUrl, "/v1/prompts"));
      const [h, m, p] = await Promise.all(reqs);
      setHealth(h);
      setModels(m.models || []);
      if (m.loras) setLoras(m.loras);
      setDownload(m.download || { state: "idle", pct: 0 });
      setConnected(true);
      if (p) applyPromptsPayload(p);
      if (h.classes) {
        setLocked((prev) =>
          prev.size > 0 ? prev : new Set(h.classes.filter((c) => c.default_locked).map((c) => c.key))
        );
      }
    } catch {
      setConnected(false);
    }
  };

  useEffect(() => {
    if (!statusNotice) return;
    const t = setTimeout(() => {
      setStatusNotice("");
      setLastSavedPath("");
    }, 6500);
    return () => clearTimeout(t);
  }, [statusNotice]);

  useEffect(() => {
    const desk = typeof window !== "undefined" ? window.localSkinDesktop : null;
    if (!desk?.getUpdateState) return undefined;
    desk.getUpdateState().then((st) => {
      if (st) setAppUpdate((prev) => ({ ...prev, ...st }));
    }).catch(() => {});
    const off = desk.onUpdateEvent ? desk.onUpdateEvent((st) => {
      if (st) setAppUpdate((prev) => ({ ...prev, ...st }));
    }) : () => {};
    return off;
  }, []);

  const handleCheckUpdate = async () => {
    const desk = typeof window !== "undefined" ? window.localSkinDesktop : null;
    if (!desk?.checkForUpdates) return;
    const st = await desk.checkForUpdates();
    if (st) setAppUpdate((prev) => ({ ...prev, ...st }));
  };

  const handleApplyUpdate = async () => {
    const desk = typeof window !== "undefined" ? window.localSkinDesktop : null;
    if (!desk?.applyUpdate) return;
    const res = await desk.applyUpdate();
    if (res && !res.ok && res.error) {
      setErrorMsg(res.error);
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

  const setInputForTab = (targetTab, payload) => {
    if (!payload) return;
    setActivePhoto(payload);
    if (targetTab === "portrait") {
      setPortInput(payload);
      setPortResult(null);
    } else if (targetTab === "edit") {
      setEditInput(payload);
      setEditResult(null);
    } else if (targetTab === "expand") {
      setExpInput(payload);
      setExpResult(null);
    } else {
      setSkinInput(payload);
      setSkinResult(null);
    }
  };

  // Global clipboard paste into active workspace
  useEffect(() => {
    const onPaste = (e) => {
      const item = Array.from(e.clipboardData?.items || []).find((i) => i.type.startsWith("image/"));
      if (!item) return;
      const file = item.getAsFile();
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        const payload = { name: "clipboard.png", uri: ev.target.result };
        const dest = tab === "models" ? "portrait" : tab;
        if (tab === "models") setTab("portrait");
        setInputForTab(dest, payload);
      };
      reader.readAsDataURL(file);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [tab]);

  // Ctrl+Enter / Cmd+Enter runs the active workspace pass
  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        if (tab === "portrait") runPortraitGenerate();
        else if (tab === "edit") runEditGenerate();
        else if (tab === "expand") runExpandGenerate();
        else if (tab === "skin") runSkinGenerate();
      } else if (e.key === "Escape") {
        if (compareOpen) setCompareOpen(false);
        else if (shortcutsOpen) setShortcutsOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const pushGalleryItem = (item) => {
    if (!item?.uri) return;
    const id = item.id || `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    setGallery((prev) => {
      const dedup = prev.filter((x) => !(x.uri === item.uri && x.kind === item.kind));
      return [{ ...item, id }, ...dedup].slice(0, 48);
    });
  };

  const savePhotoSmart = async (
    { uri, filename, sourcePath },
    { askFolder = false, silentNotice = false } = {}
  ) => {
    if (!uri) return;
    const desk = typeof window !== "undefined" ? window.localSkinDesktop : null;
    if (desk?.saveImageBesideSource && desk?.saveImageDialog) {
      const res = askFolder
        ? await desk.saveImageDialog({
            dataUri: uri,
            sourcePath: sourcePath || "",
            filename: filename || "local_skin_output.png",
          })
        : await desk.saveImageBesideSource({
            dataUri: uri,
            sourcePath: sourcePath || "",
            filename: filename || "local_skin_output.png",
          });
      if (res?.ok && res.savedPath) {
        setLastSavedPath(res.savedPath);
        if (!silentNotice) {
          const base = res.savedPath.split(/[\\/]/).pop();
          const dirLbl = shortFolderLabel(res.folder || dirnameFromPath(res.savedPath));
          setStatusNotice(`Saved ${base} in ${dirLbl}`);
        }
      } else if (res?.error) {
        setErrorMsg(res.error);
      }
      return;
    }
    triggerDownload(uri, filename || "local_skin_output.png");
    if (!silentNotice) setStatusNotice(`Downloaded ${filename || "local_skin_output.png"}.`);
  };

  const handleImportLora = async () => {
    const desk = typeof window !== "undefined" ? window.localSkinDesktop : null;
    if (!desk?.pickLoraFile) {
      setErrorMsg("Local LoRA import requires the Electron desktop app.");
      return;
    }
    const pick = await desk.pickLoraFile();
    if (!pick || pick.canceled || !pick.path) return;
    setErrorMsg("");
    try {
      const res = await apiPost(baseUrl, "/v1/loras/import", { path: pick.path });
      setLoras(res.loras || []);
      const newId = res.lora?.id || "";
      if (newId) {
        if (tab === "portrait") setPortLoraId(newId);
        else if (tab === "edit") setEditLoraId(newId);
        else if (tab === "skin") setSkinLoraId(newId);
      }
      setStatusNotice(`Imported LoRA: ${res.lora?.label || "local .safetensors"}`);
    } catch (e) {
      setErrorMsg(e.message);
    }
  };

  const loadDemoPortrait = async (targetTab) => {
    setErrorMsg("");
    try {
      const res = await apiGet(baseUrl, "/v1/demo-portrait");
      const payload = { name: res.name || "demo_portrait.jpg", uri: res.uri, path: "" };
      setInputForTab(targetTab, payload);
      pushGalleryItem({ kind: "source", name: payload.name, label: payload.name, uri: payload.uri, sourcePath: "" });
    } catch (e) {
      setErrorMsg(e.message);
    }
  };

  const readFileInto = (file, setter) => {
    if (!file) return;
    const desk = typeof window !== "undefined" ? window.localSkinDesktop : null;
    const osPath = desk?.getPathForFile ? desk.getPathForFile(file) : "";
    const reader = new FileReader();
    reader.onload = (ev) => {
      const payload = { name: file.name, uri: ev.target.result, path: osPath };
      setActivePhoto(payload);
      pushGalleryItem({
        kind: "source",
        name: file.name,
        label: file.name,
        uri: ev.target.result,
        sourcePath: osPath,
      });
      setter(payload);
    };
    reader.readAsDataURL(file);
  };

  const readFilesIntoStrip = (files) => {
    const list = Array.from(files || []).filter((f) => f && f.type?.startsWith("image/"));
    if (!list.length) return;
    const desk = typeof window !== "undefined" ? window.localSkinDesktop : null;
    list.forEach((file, idx) => {
      const osPath = desk?.getPathForFile ? desk.getPathForFile(file) : "";
      const reader = new FileReader();
      reader.onload = (ev) => {
        const payload = { name: file.name, uri: ev.target.result, path: osPath };
        pushGalleryItem({
          kind: "source",
          name: file.name,
          label: file.name,
          uri: ev.target.result,
          sourcePath: osPath,
        });
        if (idx === 0) {
          setActivePhoto(payload);
          const curEmpty =
            (tab === "portrait" && !portInput) ||
            (tab === "edit" && !editInput) ||
            (tab === "expand" && !expInput) ||
            (tab === "skin" && !skinInput);
          if (curEmpty) setInputForTab(tab, payload);
        }
      };
      reader.readAsDataURL(file);
    });
  };

  const pickImageForTab = async (targetTab) => {
    const desk = typeof window !== "undefined" ? window.localSkinDesktop : null;
    if (desk?.openImageFiles) {
      const res = await desk.openImageFiles({ multiple: false });
      const first = res?.files?.[0];
      if (!first) return;
      const payload = { name: first.name, uri: first.uri, path: first.path || "" };
      pushGalleryItem({
        kind: "source",
        name: first.name,
        label: first.name,
        uri: first.uri,
        sourcePath: first.path || "",
      });
      setInputForTab(targetTab, payload);
      return;
    }
    if (targetTab === "portrait") portFileRef.current?.click();
    else if (targetTab === "edit") editFileRef.current?.click();
    else if (targetTab === "expand") expFileRef.current?.click();
    else skinFileRef.current?.click();
  };

  const addPhotosToStrip = async () => {
    const desk = typeof window !== "undefined" ? window.localSkinDesktop : null;
    if (desk?.openImageFiles) {
      const res = await desk.openImageFiles({ multiple: true });
      const files = res?.files || [];
      files.forEach((f, idx) => {
        const payload = { name: f.name, uri: f.uri, path: f.path || "" };
        pushGalleryItem({
          kind: "source",
          name: f.name,
          label: f.name,
          uri: f.uri,
          sourcePath: f.path || "",
        });
        if (idx === 0) {
          setActivePhoto(payload);
          const curEmpty =
            (tab === "portrait" && !portInput) ||
            (tab === "edit" && !editInput) ||
            (tab === "expand" && !expInput) ||
            (tab === "skin" && !skinInput);
          if (curEmpty && tab !== "models") setInputForTab(tab, payload);
        }
      });
      return;
    }
    stripFileRef.current?.click();
  };

  const skinModels = models.filter((m) => m.role === "skin");
  const portraitModels = models.filter((m) => m.role === "skin" && m.supports_portrait !== false && m.key !== "realvisxl");
  const editModels = models.filter((m) => m.role === "skin" && m.supports_edit !== false && m.key !== "realvisxl");
  const selectedModelSpec = models.find((m) => m.key === skinModel);
  const selectedPortModelSpec = models.find((m) => m.key === portModel);
  const selectedEditModelSpec = models.find((m) => m.key === editModel);
  const kleinSpec = models.find((m) => m.key === "flux2_klein");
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

  const selectPortSlot = (slotNum) => {
    const found = portSlots.find((s) => s.slot === slotNum);
    setPortSlotNum(slotNum);
    setPortTitle(found?.title || `Slot ${slotNum}`);
    setPortPrompt(found?.prompt || "");
    setPortDirty(false);
    setPortJustSaved(false);
  };

  const savePortSlot = async () => {
    setPortSavingSlot(true);
    setErrorMsg("");
    try {
      const res = await apiPost(baseUrl, "/v1/prompts/save", {
        kind: "portrait",
        slot: portSlotNum,
        title: portTitle,
        prompt: portPrompt,
      });
      setPortSlots(res.portrait_slots || []);
      setPortDirty(false);
      setPortJustSaved(true);
      setStatusNotice(`Saved Portrait slot ${portSlotNum}.`);
      setTimeout(() => setPortJustSaved(false), 1800);
    } catch (e) {
      setErrorMsg(e.message);
    } finally {
      setPortSavingSlot(false);
    }
  };

  const resetPortSlot = async () => {
    setErrorMsg("");
    try {
      const res = await apiPost(baseUrl, "/v1/prompts/reset", {
        kind: "portrait",
        slot: portSlotNum,
      });
      const updated = (res.portrait_slots || []).find((s) => s.slot === portSlotNum);
      setPortSlots(res.portrait_slots || []);
      if (updated) {
        setPortTitle(updated.title);
        setPortPrompt(updated.prompt);
      }
      setPortDirty(false);
      setStatusNotice(`Reset Portrait slot ${portSlotNum} to default.`);
    } catch (e) {
      setErrorMsg(e.message);
    }
  };

  const selectEditSlot = (slotNum) => {
    const found = editSlots.find((s) => s.slot === slotNum);
    setEditSlotNum(slotNum);
    setEditTitle(found?.title || `Slot ${slotNum}`);
    setEditPrompt(found?.prompt || "");
    setEditDirty(false);
    setEditJustSaved(false);
  };

  const saveEditSlot = async () => {
    setEditSavingSlot(true);
    setErrorMsg("");
    try {
      const res = await apiPost(baseUrl, "/v1/prompts/save", {
        kind: "edit",
        slot: editSlotNum,
        title: editTitle,
        prompt: editPrompt,
      });
      setEditSlots(res.edit_slots || []);
      setEditDirty(false);
      setEditJustSaved(true);
      setStatusNotice(`Saved AI Edit slot ${editSlotNum}.`);
      setTimeout(() => setEditJustSaved(false), 1800);
    } catch (e) {
      setErrorMsg(e.message);
    } finally {
      setEditSavingSlot(false);
    }
  };

  const resetEditSlot = async () => {
    setErrorMsg("");
    try {
      const res = await apiPost(baseUrl, "/v1/prompts/reset", {
        kind: "edit",
        slot: editSlotNum,
      });
      const updated = (res.edit_slots || []).find((s) => s.slot === editSlotNum);
      setEditSlots(res.edit_slots || []);
      if (updated) {
        setEditTitle(updated.title);
        setEditPrompt(updated.prompt);
      }
      setEditDirty(false);
      setStatusNotice(`Reset AI Edit slot ${editSlotNum} to default.`);
    } catch (e) {
      setErrorMsg(e.message);
    }
  };

  const runPortraitGenerate = async () => {
    if (!portPrompt.trim() || portRunning) return;
    setErrorMsg("");
    if (selectedPortModelSpec && !selectedPortModelSpec.installed) {
      await triggerModelDownload(portModel);
      return;
    }
    setPortRunning(true);
    setProgress({ stage: "preparing", pct: 6, detail: `Preparing ${selectedPortModelSpec?.label || "local"} portrait generation...` });
    try {
      const seedVal = portSeedText.trim() === "" ? -1 : parseInt(portSeedText, 10);
      const res = await apiPost(baseUrl, "/v1/portrait/generate", {
        image_b64: portInput?.uri || null,
        prompt: portPrompt,
        aspect: portAspect,
        steps: portSteps,
        seed: Number.isFinite(seedVal) ? seedVal : -1,
        engine: portModel,
        sigma_lie_enabled: portSigmaLie,
        sigma_lie_factor: portSigmaFactor,
        lora_id: portLoraId || null,
        lora_scale: portLoraScale,
      });
      const srcPath = portInput?.path || "";
      const taggedName = buildTaggedFilename({
        sourceName: portInput?.name || "portrait",
        mode: "portrait",
        engineKey: portModel,
        aspect: portAspect,
        sigmaLie: portSigmaLie,
        loraId: portLoraId,
        identityCos: res.identity_cos,
        seed: res.seed,
      });
      const enriched = { ...res, sourcePath: srcPath, taggedFilename: taggedName };
      setPortResult(enriched);
      setPortHistory((prev) => [enriched, ...prev].slice(0, 14));
      setActivePhoto({ name: taggedName, uri: res.full_uri, path: srcPath });
      pushGalleryItem({
        kind: "portrait",
        name: taggedName,
        label: `${shortEngineTag(portModel)} · s${res.seed % 10000}`,
        uri: res.full_uri,
        thumbUri: res.preview_uri,
        sourcePath: srcPath,
        identityCos: res.identity_cos,
        filename: taggedName,
      });
      if (autoSaveBeside && srcPath) {
        await savePhotoSmart({ uri: res.full_uri, filename: taggedName, sourcePath: srcPath });
      }
      refreshState();
    } catch (e) {
      if (String(e.message).startsWith("MODEL_NOT_INSTALLED:")) {
        await triggerModelDownload(e.message.split(":")[1]);
      } else {
        setErrorMsg(e.message);
      }
    } finally {
      setPortRunning(false);
    }
  };

  const runEditGenerate = async () => {
    if (!editInput || !editPrompt.trim() || editRunning) return;
    setErrorMsg("");
    if (selectedEditModelSpec && !selectedEditModelSpec.installed) {
      await triggerModelDownload(editModel);
      return;
    }
    setEditRunning(true);
    setProgress({ stage: "preparing", pct: 6, detail: `Preparing ${selectedEditModelSpec?.label || "local"} AI edit...` });
    try {
      const seedVal = editSeedText.trim() === "" ? -1 : parseInt(editSeedText, 10);
      const res = await apiPost(baseUrl, "/v1/edit", {
        image_b64: editInput.uri,
        ref_image_b64: editRef2?.uri || null,
        prompt: editPrompt,
        steps: editSteps,
        seed: Number.isFinite(seedVal) ? seedVal : -1,
        engine: editModel,
        sigma_lie_enabled: editSigmaLie,
        sigma_lie_factor: editSigmaFactor,
        id_guidance_enabled: editIdLock,
        id_guidance_strength: editIdStrength,
        id_guidance_end: editIdEnd,
        lora_id: editLoraId || null,
        lora_scale: editLoraScale,
      });
      const srcPath = editInput?.path || "";
      const taggedName = buildTaggedFilename({
        sourceName: editInput?.name || "edit",
        mode: "edit",
        engineKey: editModel,
        sigmaLie: editSigmaLie,
        idGuidance: editIdLock,
        loraId: editLoraId,
        identityCos: res.identity_cos,
        seed: res.seed,
      });
      const enriched = { ...res, sourcePath: srcPath, taggedFilename: taggedName };
      setEditResult(enriched);
      setEditHistory((prev) => [enriched, ...prev].slice(0, 14));
      setActivePhoto({ name: taggedName, uri: res.full_uri, path: srcPath });
      pushGalleryItem({
        kind: "edit",
        name: taggedName,
        label: `Edit · ${shortEngineTag(editModel)}`,
        uri: res.full_uri,
        thumbUri: res.preview_uri,
        sourcePath: srcPath,
        identityCos: res.identity_cos,
        filename: taggedName,
      });
      if (autoSaveBeside && srcPath) {
        await savePhotoSmart({ uri: res.full_uri, filename: taggedName, sourcePath: srcPath });
      }
      refreshState();
    } catch (e) {
      if (String(e.message).startsWith("MODEL_NOT_INSTALLED:")) {
        await triggerModelDownload(e.message.split(":")[1]);
      } else {
        setErrorMsg(e.message);
      }
    } finally {
      setEditRunning(false);
    }
  };

  const sendImageToTab = (destTab, uri, name, sourcePath = "") => {
    if (!uri) return;
    const payload = { name: name || "studio_image.png", uri, path: sourcePath || activePhoto?.path || "" };
    setInputForTab(destTab, payload);
    setTab(destTab);
    const labelMap = { portrait: "Portrait Ref", edit: "AI Edit", expand: "Expand", skin: "Retouch" };
    setStatusNotice(`Loaded into ${labelMap[destTab] || destTab}.`);
  };

  const runSkinGenerate = async () => {
    if (!skinInput || skinRunning) return;
    setErrorMsg("");
    if (selectedModelSpec && !selectedModelSpec.installed) {
      await triggerModelDownload(skinModel);
      return;
    }
    setSkinRunning(true);
    setProgress({ stage: "starting", pct: 6, detail: `Initializing ${selectedModelSpec?.label || "local GPU"} pass...` });
    try {
      const res = await apiPost(baseUrl, "/v1/skin/enhance", {
        image_b64: skinInput.uri,
        engine: skinModel,
        mode: skinMode,
        realism,
        texture,
        sigma_lie_enabled: skinSigmaLie,
        sigma_lie_factor: skinSigmaFactor,
        id_guidance_enabled: skinIdLock,
        id_guidance_strength: skinIdStrength,
        id_guidance_end: skinIdEnd,
        lora_id: skinLoraId || null,
        lora_scale: skinLoraScale,
        locked: Array.from(locked),
      });
      const srcPath = skinInput?.path || "";
      const taggedName = buildTaggedFilename({
        sourceName: skinInput?.name || "skin",
        mode: `skin-${skinMode}`,
        engineKey: skinModel,
        sigmaLie: skinSigmaLie,
        idGuidance: skinIdLock,
        loraId: skinLoraId,
        identityCos: res.identity_cos,
      });
      const enriched = { ...res, sourcePath: srcPath, taggedFilename: taggedName };
      setSkinResult(enriched);
      setSkinZoom("face");
      setSkinHistory((prev) => [enriched, ...prev].slice(0, 12));
      setActivePhoto({ name: taggedName, uri: res.full_uri, path: srcPath });
      pushGalleryItem({
        kind: "skin",
        name: taggedName,
        label: `Skin · ${shortEngineTag(skinModel)}`,
        uri: res.full_uri,
        thumbUri: res.face_uri,
        sourcePath: srcPath,
        identityCos: res.identity_cos,
        filename: taggedName,
      });
      if (autoSaveBeside && srcPath) {
        await savePhotoSmart({ uri: res.full_uri, filename: taggedName, sourcePath: srcPath });
      }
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

  const applyLockPreset = (preset) => {
    let next;
    if (preset === "portrait") {
      next = new Set(defaultLockedKeys);
    } else {
      const allKeys = (health?.classes || []).map((c) => c.key);
      next = new Set(allKeys.filter((k) => k !== "skin" && k !== "neck"));
    }
    setLocked(next);
    if (skinResult?.job_id) runLiveRecomposite(texture, next);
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
    if (kleinSpec && !kleinSpec.installed) {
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
      const srcPath = expInput?.path || "";
      const taggedName = buildTaggedFilename({
        sourceName: expInput?.name || "expand",
        mode: "expand",
        engineKey: "flux2_klein",
        aspect: expAspect,
      });
      const enriched = { ...res, sourcePath: srcPath, taggedFilename: taggedName };
      setExpResult(enriched);
      setExpHistory((prev) => [enriched, ...prev].slice(0, 12));
      setActivePhoto({ name: taggedName, uri: res.full_uri, path: srcPath });
      pushGalleryItem({
        kind: "expand",
        name: taggedName,
        label: `Expand · ${expAspect}`,
        uri: res.full_uri,
        thumbUri: res.preview_uri,
        sourcePath: srcPath,
        filename: taggedName,
      });
      if (autoSaveBeside && srcPath) {
        await savePhotoSmart({ uri: res.full_uri, filename: taggedName, sourcePath: srcPath });
      }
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
      setStatusNotice(`Added ${res.entry?.label || "model"} to local catalog.`);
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
    setExpInput({ name: `retouch_${skinResult.job_id}.png`, uri: skinResult.full_uri });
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
  const gpuShort = gpu.name
    ? gpu.name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", " Laptop")
    : "Detecting GPU";
  const realismPct = ((realism - 0.5) / 2.5) * 100;
  const texturePct = texture * 100;
  const zoomOutPct = (expZoomOut / 35) * 100;

  const activeSaveTarget =
    tab === "portrait" && portResult
      ? {
          uri: portResult.full_uri,
          filename: portResult.taggedFilename || `portrait_${portResult.seed}_${portResult.job_id}.png`,
          sourcePath: portResult.sourcePath || portInput?.path || "",
        }
      : tab === "edit" && editResult
        ? {
            uri: editResult.full_uri,
            filename: editResult.taggedFilename || `edit_${editResult.seed}_${editResult.job_id}.png`,
            sourcePath: editResult.sourcePath || editInput?.path || "",
          }
        : tab === "skin" && skinResult
          ? {
              uri: skinResult.full_uri,
              filename: skinResult.taggedFilename || `skin_${skinResult.engine}_${skinResult.job_id}.png`,
              sourcePath: skinResult.sourcePath || skinInput?.path || "",
            }
          : tab === "expand" && expResult
            ? {
                uri: expResult.full_uri,
                filename: expResult.taggedFilename || `expand_${expAspect.replace(":", "x")}_${expResult.job_id}.png`,
                sourcePath: expResult.sourcePath || expInput?.path || "",
              }
            : null;

  const compareItemA = compareIds[0] ? gallery.find((x) => x.id === compareIds[0]) : null;
  const compareItemB = compareIds[1] ? gallery.find((x) => x.id === compareIds[1]) : null;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#0a0a09] text-[#f5f1e8]">
      {/* Hidden File Inputs */}
      <input
        ref={portFileRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          readFileInto(e.target.files?.[0], (p) => {
            setPortInput(p);
            setPortResult(null);
          });
          e.target.value = "";
        }}
      />
      <input
        ref={editFileRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          readFileInto(e.target.files?.[0], (p) => {
            setEditInput(p);
            setEditResult(null);
          });
          e.target.value = "";
        }}
      />
      <input
        ref={editRef2FileRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) {
            const reader = new FileReader();
            reader.onload = (ev) => setEditRef2({ name: file.name, uri: ev.target.result });
            reader.readAsDataURL(file);
          }
          e.target.value = "";
        }}
      />
      <input
        ref={skinFileRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          readFileInto(e.target.files?.[0], (p) => {
            setSkinInput(p);
            setSkinResult(null);
          });
          e.target.value = "";
        }}
      />
      <input
        ref={expFileRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          readFileInto(e.target.files?.[0], (p) => {
            setExpInput(p);
            setExpResult(null);
          });
          e.target.value = "";
        }}
      />
      <input
        ref={stripFileRef}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        onChange={(e) => {
          readFilesIntoStrip(e.target.files);
          e.target.value = "";
        }}
      />

      {/* 48px Studio Top Chrome */}
      <header className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-white/[0.08] bg-[#121211] px-4">
        <div className="flex items-center gap-2 whitespace-nowrap">
          <BrandMark size={22} />
          <span className="text-[13px] font-semibold tracking-[-0.01em] text-[#f5f1e8]">
            Local Skin Studio
          </span>
          <button
            type="button"
            onClick={() => setTab("models")}
            title={`Version v${appUpdate.currentVersion || health?.version || "1.4.0"}${appUpdate.build ? ` (build ${appUpdate.build}${appUpdate.sha ? ` · ${appUpdate.sha}` : ""})` : ""}`}
            className="hidden sm:inline-flex items-center rounded border border-white/[0.08] bg-[#171715] px-1.5 py-0.5 font-mono-num text-[10px] text-[#8e897f] hover:border-[#dfa958]/40 hover:text-[#e6e1d7] whitespace-nowrap cursor-pointer"
          >
            v{appUpdate.currentVersion || health?.version || "1.4.0"}
            {appUpdate.build ? ` · b${appUpdate.build}` : ""}
          </button>
          {appUpdate.state === "available" && appUpdate.availableVersion && (
            <button
              type="button"
              onClick={handleApplyUpdate}
              title={`Download and install v${appUpdate.availableVersion} automatically`}
              className="flex items-center gap-1 rounded-md border border-[#dfa958]/55 bg-[#dfa958]/16 px-2 py-0.5 text-[10.5px] font-semibold text-[#f1d5a5] hover:bg-[#dfa958]/24 whitespace-nowrap cursor-pointer"
            >
              <Download className="h-3 w-3" />
              <span>Update v{appUpdate.availableVersion}</span>
            </button>
          )}
          {appUpdate.state === "downloading" && (
            <span className="flex items-center gap-1 rounded-md border border-[#dfa958]/40 bg-[#dfa958]/12 px-2 py-0.5 font-mono-num text-[10.5px] text-[#dfa958] whitespace-nowrap">
              <Loader2 className="h-3 w-3 animate-spin" />
              <span>{appUpdate.pct}%</span>
            </span>
          )}
        </div>

        {/* Center Recessed 5-Mode Workspace Switcher */}
        <nav className="flex items-center rounded-lg border border-white/[0.07] bg-[#0a0a09] p-0.5">
          {[
            ["portrait", "Portrait", Camera],
            ["edit", "AI Edit", Wand2],
            ["expand", "Expand", Expand],
            ["skin", "Retouch", Sparkles],
            ["models", "Models", HardDrive],
          ].map(([k, lbl, Icon]) => (
            <button
              key={k}
              onClick={() => setTab(k)}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[12px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,color] duration-150 ${
                tab === k
                  ? "bg-[#22211e] text-[#f5f1e8] shadow-[inset_0_1px_0_rgba(255,250,240,0.08)]"
                  : "text-[#8e897f] hover:text-[#e6e1d7]"
              }`}
            >
              <Icon className={`h-3.5 w-3.5 ${tab === k ? "text-[#dfa958]" : "text-[#7a756c]"}`} />
              <span>{lbl}</span>
            </button>
          ))}
        </nav>

        {/* Right Telemetry + Primary Export */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => setTab("models")}
            className="flex items-center gap-2 rounded-lg border border-white/[0.07] bg-[#171715] px-2.5 py-1 text-[11px] text-[#c8c3b8] hover:border-white/[0.14] whitespace-nowrap cursor-pointer transition-[border-color] duration-150"
            title="Inspect GPU telemetry and model catalog"
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                !connected
                  ? "bg-[#6b675f]"
                  : health?.loaded_engine
                    ? "bg-[#dfa958]"
                    : "bg-[#5ec28d]"
              }`}
            />
            <span className="font-medium text-[#e6e1d7]">{connected ? gpuShort : "Offline"}</span>
            {connected && (
              <span className="hidden xl:inline font-mono-num text-[#8e897f]">
                {gpu.vram_used_mib || 0}/{gpu.vram_total_mib || 0} MiB
              </span>
            )}
          </button>

          {health?.loaded_engine && (
            <button
              onClick={handleUnload}
              className="flex items-center gap-1 rounded-lg border border-[#dfa958]/35 bg-[#dfa958]/10 px-2.5 py-1 text-[11px] font-medium text-[#e8bd78] hover:bg-[#dfa958]/18 enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
              title="Unload model from GPU VRAM immediately"
            >
              <Power className="h-3 w-3" />
              <span>Unload</span>
            </button>
          )}

          {activeSaveTarget && (
            <div className="flex items-center gap-1">
              <button
                onClick={() => savePhotoSmart(activeSaveTarget, { askFolder: false })}
                title={
                  activeSaveTarget.sourcePath
                    ? `Save directly beside source in ${dirnameFromPath(activeSaveTarget.sourcePath)}`
                    : "Save tagged PNG"
                }
                className="flex items-center gap-1.5 rounded-lg bg-[#f5f1e8] px-3 py-1 text-[11.5px] font-semibold text-[#0d0d0c] hover:bg-white enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
              >
                <Save className="h-3.5 w-3.5" />
                <span>{activeSaveTarget.sourcePath ? "Save Beside Source" : "Save PNG"}</span>
              </button>
              <button
                onClick={() => savePhotoSmart(activeSaveTarget, { askFolder: true })}
                title="Save to a chosen folder..."
                className="flex items-center gap-1 rounded-lg border border-white/[0.1] bg-[#171715] px-2 py-1 text-[11px] font-medium text-[#d8d3c8] hover:border-[#dfa958]/50 hover:text-[#dfa958] enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[border-color,color,transform] duration-150"
              >
                <FolderOpen className="h-3.5 w-3.5" />
                <span className="hidden lg:inline">Folder</span>
              </button>
            </div>
          )}

          <div className="relative">
            <button
              onClick={() => setShortcutsOpen((v) => !v)}
              className="flex h-7 w-7 items-center justify-center rounded-lg border border-white/[0.08] bg-[#171715] text-[#8e897f] hover:border-white/[0.16] hover:text-[#f5f1e8] cursor-pointer transition-[border-color,color] duration-150"
              title="Keyboard shortcuts"
              aria-label="Keyboard shortcuts"
            >
              <Keyboard className="h-3.5 w-3.5" />
            </button>
            {shortcutsOpen && (
              <div className="absolute right-0 top-9 z-40 w-60 rounded-xl border border-white/[0.12] bg-[#141413] p-3 shadow-[0_18px_48px_rgba(0,0,0,0.75)]">
                <div className="mb-2 text-[10px] font-semibold uppercase tracking-[0.14em] text-[#dfa958]">
                  Studio Shortcuts
                </div>
                <div className="flex flex-col gap-1.5 text-[11.5px]">
                  {[
                    ["Paste portrait", "Ctrl + V"],
                    ["Run active pass", "Ctrl + Enter"],
                    ["Peek original", "Hold Space"],
                    ["Toggle Diff map", "D"],
                    ["Nudge split", "← / →"],
                    ["Center split 50%", "Double-click"],
                  ].map(([act, key]) => (
                    <div key={act} className="flex items-center justify-between gap-2 text-[#c8c3b8]">
                      <span>{act}</span>
                      <kbd className="rounded border border-white/[0.1] bg-[#0a0a09] px-1.5 py-0.5 font-mono-num text-[10px] text-[#f5f1e8] whitespace-nowrap">
                        {key}
                      </kbd>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Live Weight Download Progress Strip */}
      {isDownloading && (
        <div className="shrink-0 border-b border-[#dfa958]/25 bg-[#191611] px-4 py-2">
          <div className="flex flex-wrap items-center justify-between gap-3 text-[11.5px]">
            <div className="flex items-center gap-2 text-[#f1d5a5]">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[#dfa958]" />
              <span className="font-medium whitespace-nowrap">
                Downloading {download.model_key}
              </span>
              <span className="font-mono-num text-[#c9b48d] whitespace-nowrap">
                {(download.pct || 0).toFixed(1)}% · {download.downloaded_mb}/{download.total_mb} MB · {download.speed_mbps} MB/s {fmtEta(download.eta_s)}
              </span>
            </div>
            <button
              onClick={() => apiPost(baseUrl, "/v1/models/download/cancel")}
              className="flex items-center gap-1 rounded-md border border-[#dfa958]/40 bg-[#dfa958]/12 px-2.5 py-0.5 text-[11px] font-medium text-[#f1d5a5] hover:bg-[#dfa958]/20 whitespace-nowrap cursor-pointer"
            >
              <Pause className="h-3 w-3" />
              <span>Pause</span>
            </button>
          </div>
          <div className="mt-1.5 h-[3px] overflow-hidden rounded-full bg-white/[0.08]">
            <div
              className="h-full bg-[#dfa958] transition-[width] duration-300"
              style={{ width: `${Math.min(100, download.pct || 0)}%` }}
            />
          </div>
        </div>
      )}

      {/* Subtle Error Banner */}
      {errorMsg && (
        <div className="shrink-0 flex items-center justify-between border-b border-red-500/25 bg-red-950/35 px-4 py-1.5 text-[12px] text-red-200">
          <span className="truncate">{errorMsg}</span>
          <button
            onClick={() => setErrorMsg("")}
            className="ml-3 text-[11px] font-semibold text-red-300 hover:text-white whitespace-nowrap cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Subtle Status Notice Strip */}
      {statusNotice && !errorMsg && (
        <div className="shrink-0 flex items-center justify-between gap-3 border-b border-[#5ec28d]/20 bg-[#121915] px-4 py-1 text-[11.5px] text-[#9be0b8]">
          <span className="truncate">{statusNotice}</span>
          <div className="flex items-center gap-2 shrink-0">
            {lastSavedPath && desktop?.revealFile && (
              <button
                type="button"
                onClick={() => desktop.revealFile(lastSavedPath)}
                className="rounded border border-[#5ec28d]/40 bg-[#5ec28d]/12 px-2 py-0.5 text-[10.5px] font-semibold text-[#b8f0d0] hover:bg-[#5ec28d]/22 whitespace-nowrap cursor-pointer"
              >
                Show in Folder
              </button>
            )}
            <button
              onClick={() => {
                setStatusNotice("");
                setLastSavedPath("");
              }}
              className="text-[10.5px] font-medium text-[#7ac89c] hover:text-white whitespace-nowrap cursor-pointer"
            >
              OK
            </button>
          </div>
        </div>
      )}

      {/* ================================================================= */}
      {/* WORKSPACE 1: PORTRAIT GEN                                         */}
      {/* ================================================================= */}
      {tab === "portrait" && (
        <PortraitWorkspace
          refInput={portInput}
          onPickFile={() => pickImageForTab("portrait")}
          onDropFile={(f) =>
            readFileInto(f, (p) => {
              setPortInput(p);
              setPortResult(null);
            })
          }
          onClearRef={() => {
            setPortInput(null);
            setPortResult(null);
          }}
          onLoadDemo={() => loadDemoPortrait("portrait")}
          demoAvailable={Boolean(health?.demo_available)}
          activePhoto={activePhoto}
          onUseActivePhoto={() => setInputForTab("portrait", activePhoto)}
          slots={portSlots}
          activeSlot={portSlotNum}
          onSelectSlot={selectPortSlot}
          titleValue={portTitle}
          onChangeTitle={(v) => {
            setPortTitle(v);
            setPortDirty(true);
            setPortJustSaved(false);
          }}
          promptValue={portPrompt}
          onChangePrompt={(v) => {
            setPortPrompt(v);
            setPortDirty(true);
            setPortJustSaved(false);
          }}
          dirty={portDirty}
          savingSlot={portSavingSlot}
          justSaved={portJustSaved}
          onSaveSlot={savePortSlot}
          onResetSlot={resetPortSlot}
          aspectOptions={ASPECT_OPTIONS}
          aspect={portAspect}
          onChangeAspect={setPortAspect}
          steps={portSteps}
          onChangeSteps={setPortSteps}
          seedText={portSeedText}
          onChangeSeedText={setPortSeedText}
          running={portRunning}
          isDownloading={isDownloading}
          progress={progress}
          result={portResult}
          history={portHistory}
          onSelectHistory={(item) => setPortResult(item)}
          onRun={runPortraitGenerate}
          onSendImage={(dest, uri, name) => sendImageToTab(dest, uri, name, portResult?.sourcePath || portInput?.path || "")}
          inspectorWidth={inspectorWidth}
          onChangeInspectorWidth={setInspectorWidth}
          models={portraitModels}
          selectedModel={portModel}
          onSelectModel={(k) => {
            setPortModel(k);
            const sp = models.find((m) => m.key === k);
            if (sp?.steps) setPortSteps(sp.steps);
          }}
          onOpenCatalog={() => setTab("models")}
          loras={loras}
          loraId={portLoraId}
          onChangeLoraId={setPortLoraId}
          loraScale={portLoraScale}
          onChangeLoraScale={setPortLoraScale}
          onImportLora={handleImportLora}
          sigmaLieEnabled={portSigmaLie}
          onToggleSigmaLie={setPortSigmaLie}
          sigmaLieFactor={portSigmaFactor}
          onChangeSigmaLieFactor={setPortSigmaFactor}
        />
      )}

      {/* ================================================================= */}
      {/* WORKSPACE 2: AI INSTRUCTION EDIT                                  */}
      {/* ================================================================= */}
      {tab === "edit" && (
        <EditWorkspace
          srcInput={editInput}
          ref2Input={editRef2}
          onPickSrc={() => pickImageForTab("edit")}
          onDropSrc={(f) =>
            readFileInto(f, (p) => {
              setEditInput(p);
              setEditResult(null);
            })
          }
          onPickRef2={() => editRef2FileRef.current?.click()}
          onDropRef2={(f) => {
            if (!f) return;
            const reader = new FileReader();
            reader.onload = (ev) => setEditRef2({ name: f.name, uri: ev.target.result });
            reader.readAsDataURL(f);
          }}
          onClearRef2={() => setEditRef2(null)}
          onLoadDemo={() => loadDemoPortrait("edit")}
          demoAvailable={Boolean(health?.demo_available)}
          activePhoto={activePhoto}
          onUseActivePhoto={() => setInputForTab("edit", activePhoto)}
          slots={editSlots}
          activeSlot={editSlotNum}
          onSelectSlot={selectEditSlot}
          titleValue={editTitle}
          onChangeTitle={(v) => {
            setEditTitle(v);
            setEditDirty(true);
            setEditJustSaved(false);
          }}
          promptValue={editPrompt}
          onChangePrompt={(v) => {
            setEditPrompt(v);
            setEditDirty(true);
            setEditJustSaved(false);
          }}
          dirty={editDirty}
          savingSlot={editSavingSlot}
          justSaved={editJustSaved}
          onSaveSlot={saveEditSlot}
          onResetSlot={resetEditSlot}
          steps={editSteps}
          onChangeSteps={setEditSteps}
          seedText={editSeedText}
          onChangeSeedText={setEditSeedText}
          running={editRunning}
          isDownloading={isDownloading}
          progress={progress}
          result={editResult}
          history={editHistory}
          onSelectHistory={(item) => setEditResult(item)}
          onChainOutput={() => {
            if (!editResult?.full_uri) return;
            setEditInput({
              name: editResult.taggedFilename || `edit_${editResult.job_id}.png`,
              uri: editResult.full_uri,
              path: editResult.sourcePath || editInput?.path || "",
            });
            setEditResult(null);
            setStatusNotice("Promoted edit result to source for next pass.");
          }}
          onRun={runEditGenerate}
          onSendImage={(dest, uri, name) => sendImageToTab(dest, uri, name, editResult?.sourcePath || editInput?.path || "")}
          inspectorWidth={inspectorWidth}
          onChangeInspectorWidth={setInspectorWidth}
          models={editModels}
          selectedModel={editModel}
          onSelectModel={(k) => {
            setEditModel(k);
            const sp = models.find((m) => m.key === k);
            if (sp?.steps) setEditSteps(sp.steps);
          }}
          onOpenCatalog={() => setTab("models")}
          loras={loras}
          loraId={editLoraId}
          onChangeLoraId={setEditLoraId}
          loraScale={editLoraScale}
          onChangeLoraScale={setEditLoraScale}
          onImportLora={handleImportLora}
          sigmaLieEnabled={editSigmaLie}
          onToggleSigmaLie={setEditSigmaLie}
          sigmaLieFactor={editSigmaFactor}
          onChangeSigmaLieFactor={setEditSigmaFactor}
          idGuidanceEnabled={editIdLock}
          onToggleIdGuidance={setEditIdLock}
          idGuidanceStrength={editIdStrength}
          onChangeIdGuidanceStrength={setEditIdStrength}
          idGuidanceEnd={editIdEnd}
          onChangeIdGuidanceEnd={setEditIdEnd}
        />
      )}

      {/* ================================================================= */}
      {/* WORKSPACE 3: RETOUCH (SKIN EDITOR)                                */}
      {/* ================================================================= */}
      {tab === "skin" && (
        <div className="flex flex-1 min-h-0 overflow-hidden">
          {/* Left Filmstrip Rail (appears cleanly once you have runs) */}
          {skinHistory.length > 0 && (
            <aside className="studio-scroll flex w-[84px] shrink-0 flex-col gap-2 overflow-y-auto border-r border-white/[0.07] bg-[#10100f] p-2">
              <div className="pt-1 text-center text-[9.5px] font-semibold uppercase tracking-[0.14em] text-[#6b675f] whitespace-nowrap">
                Takes
              </div>
              {skinHistory.map((item) => {
                const active = skinResult?.job_id === item.job_id;
                return (
                  <button
                    key={item.job_id}
                    onClick={() => setSkinResult(item)}
                    className={`group overflow-hidden rounded-md border text-left cursor-pointer transition-[border-color] duration-150 ${
                      active ? "border-[#dfa958]" : "border-white/[0.08] hover:border-white/25"
                    }`}
                  >
                    <img src={item.face_uri} alt="Take" className="h-16 w-full object-cover" />
                    <div className="bg-[#171715] px-1.5 py-0.5 font-mono-num text-[9.5px] text-[#a49f94] truncate">
                      {item.mode === "heavy" ? "H" : "S"} · {item.realism}
                    </div>
                  </button>
                );
              })}
            </aside>
          )}

          {/* Center Darkroom Canvas */}
          <section
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              readFileInto(e.dataTransfer.files?.[0], (p) => {
                setSkinInput(p);
                setSkinResult(null);
              });
            }}
            className="darkroom-stage relative flex flex-1 min-w-0 min-h-0 flex-col"
          >
            <GenerationOverlay
              active={skinRunning}
              mode="skin"
              progress={progress}
              modelLabel={selectedModelSpec?.label || "FLUX.2 klein 4B"}
              badges={[
                ...(skinSigmaLie && selectedModelSpec?.supports_sigma_lie !== false ? ["Sigma-Lie"] : []),
                ...(skinIdLock && selectedModelSpec?.supports_id_guidance !== false ? ["ID Lock"] : []),
                ...(skinLoraId ? ["LoRA"] : []),
              ]}
            />
            {skinInput ? (
              <CompareCanvas
                leftSrc={skinPair.left}
                rightSrc={skinPair.right}
                leftLabel="Original"
                rightLabel={skinResult ? skinResult.engine_label : "Ready to Enhance"}
                overlayHintSrc={maskHoverUri}
                toolbarLeft={
                  <div className="flex items-center rounded-lg border border-white/[0.08] bg-[#0a0a09] p-0.5">
                    {[
                      ["face", "Face"],
                      ["cheek", "Cheek 200%"],
                      ["eye", "Eye 200%"],
                      ["lip", "Lips 200%"],
                      ["full", "Full"],
                    ].map(([k, lbl]) => (
                      <button
                        key={k}
                        disabled={!skinResult}
                        onClick={() => setSkinZoom(k)}
                        className={`rounded-md px-2.5 py-1 text-[11px] font-medium whitespace-nowrap cursor-pointer disabled:opacity-35 transition-[background-color,color] duration-150 ${
                          skinZoom === k && skinResult
                            ? "bg-[#242320] text-[#dfa958]"
                            : "text-[#8e897f] hover:text-[#f5f1e8]"
                        }`}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                }
                toolbarRight={
                  <div className="flex items-center gap-2">
                    {skinResult && (
                      <span className="hidden 2xl:inline font-mono-num text-[11px] text-[#8e897f] whitespace-nowrap">
                        {skinResult.warm_s}s · {skinResult.identity_cos ? `${(skinResult.identity_cos * 100).toFixed(1)}% ID` : ""} · {skinResult.native_dims}
                      </span>
                    )}
                    <HandoffBar
                      currentTab="skin"
                      onSend={(dest) =>
                        sendImageToTab(
                          dest,
                          skinResult?.full_uri || skinInput?.uri,
                          skinResult ? `retouch_${skinResult.job_id}.png` : skinInput?.name
                        )
                      }
                    />
                  </div>
                }
              />
            ) : (
              /* Editorial Darkroom Empty State */
              <div className="darkroom-grid relative flex flex-1 flex-col items-center justify-center p-10">
                {/* Optical Corner Viewfinder Reticles */}
                <div className="pointer-events-none absolute inset-10">
                  <div className="absolute top-0 left-0 h-5 w-5 border-t border-l border-white/15" />
                  <div className="absolute top-0 right-0 h-5 w-5 border-t border-r border-white/15" />
                  <div className="absolute bottom-0 left-0 h-5 w-5 border-b border-l border-white/15" />
                  <div className="absolute bottom-0 right-0 h-5 w-5 border-b border-r border-white/15" />
                </div>

                <div className="relative z-10 flex max-w-[440px] flex-col items-center text-center">
                  <div className="mb-5">
                    <BrandMark size={44} />
                  </div>
                  <h1 className="font-editorial text-[42px] leading-[1.04] tracking-[-0.01em] text-[#f5f1e8]">
                    Natural skin, <span className="italic text-[#dfa958]">pixel-true.</span>
                  </h1>
                  <p className="mt-3 text-[13px] leading-relaxed text-[#9e998e]">
                    Drop a portrait onto the darkroom stage or paste from clipboard. Eyes, lips, hair, and full native resolution stay locked.
                  </p>
                  <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
                    <button
                      onClick={() => pickImageForTab("skin")}
                      className="flex items-center gap-2 rounded-lg bg-[#f5f1e8] px-4 py-2 text-[12.5px] font-semibold text-[#0d0d0c] hover:bg-white enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
                    >
                      <Upload className="h-3.5 w-3.5" />
                      <span>Open Portrait</span>
                    </button>
                    {activePhoto && (
                      <button
                        onClick={() => setInputForTab("skin", activePhoto)}
                        className="flex items-center gap-1.5 rounded-lg border border-[#dfa958]/40 bg-[#dfa958]/10 px-3.5 py-2 text-[12.5px] font-medium text-[#f1d5a5] hover:bg-[#dfa958]/18 enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
                      >
                        <ImagePlus className="h-3.5 w-3.5 text-[#dfa958]" />
                        <span>Use Active Photo</span>
                      </button>
                    )}
                    {health?.demo_available && (
                      <button
                        onClick={() => loadDemoPortrait("skin")}
                        className="flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#171715] px-3.5 py-2 text-[12.5px] font-medium text-[#e6e1d7] hover:border-[#dfa958]/50 hover:text-[#dfa958] enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[border-color,color,transform] duration-150"
                      >
                        <Sparkles className="h-3.5 w-3.5 text-[#dfa958]" />
                        <span>Try Demo Portrait</span>
                      </button>
                    )}
                  </div>
                  <div className="mt-8 flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 border-t border-white/[0.08] pt-4 text-[11px] text-[#7a756c]">
                    <span className="whitespace-nowrap">FLUX.2 klein 4B</span>
                    <span>·</span>
                    <span className="whitespace-nowrap">19-Class Mask</span>
                    <span>·</span>
                    <span className="whitespace-nowrap">0 MiB Idle VRAM</span>
                    <span>·</span>
                    <span className="whitespace-nowrap">$0 Offline</span>
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* Right Precision Inspector (Draggable Width) */}
          <ResizableInspector width={inspectorWidth} onChangeWidth={setInspectorWidth}>
            <div className="studio-scroll flex-1 overflow-y-auto divide-y divide-white/[0.07]">
              {/* Source Portrait Strip */}
              <div className="p-4">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c]">
                    Source Portrait
                  </span>
                  {skinInput && (
                    <button
                      onClick={() => pickImageForTab("skin")}
                      className="text-[11px] font-medium text-[#dfa958] hover:text-[#f0c780] whitespace-nowrap cursor-pointer"
                    >
                      Replace
                    </button>
                  )}
                </div>
                <button
                  onClick={() => pickImageForTab("skin")}
                  className="flex w-full items-center gap-3 rounded-lg border border-white/[0.08] bg-[#171715] p-2 text-left hover:border-white/[0.16] cursor-pointer transition-[border-color] duration-150"
                >
                  {skinInput ? (
                    <img
                      src={skinInput.uri}
                      alt="Source"
                      className="h-10 w-10 shrink-0 rounded object-cover outline outline-1 -outline-offset-1 outline-white/10"
                    />
                  ) : (
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded bg-[#0e0e0d] text-[#7a756c]">
                      <ImagePlus className="h-4 w-4" />
                    </div>
                  )}
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[12px] font-medium text-[#f5f1e8]">
                      {skinInput ? skinInput.name : "Choose portrait..."}
                    </div>
                    <div className="text-[10.5px] text-[#7a756c] whitespace-nowrap">
                      100% local · never uploaded
                    </div>
                  </div>
                </button>
              </div>

              {/* Engine Selection & Inline Specs */}
              <div className="p-4">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c]">
                    Model Engine
                  </span>
                  <button
                    onClick={() => setTab("models")}
                    className="text-[11px] font-medium text-[#a49f94] hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
                  >
                    Specs &amp; Catalog
                  </button>
                </div>
                <select
                  value={skinModel}
                  onChange={(e) => setSkinModel(e.target.value)}
                  className="w-full rounded-lg border border-white/[0.09] bg-[#171715] px-2.5 py-2 text-[12px] font-medium text-[#f5f1e8] focus:border-[#dfa958]/60 focus:outline-none"
                >
                  {skinModels.map((m) => (
                    <option key={m.key} value={m.key} className="bg-[#171715]">
                      {m.label} {m.installed ? "· Ready" : `· ${m.est_gb} GB`}
                    </option>
                  ))}
                </select>
                {selectedModelSpec && (
                  <div className="mt-2.5 grid grid-cols-3 divide-x divide-white/[0.07] rounded-lg border border-white/[0.06] bg-[#0e0e0d] py-1.5 text-center">
                    <div>
                      <div className="text-[9.5px] uppercase tracking-[0.1em] text-[#6b675f]">VRAM</div>
                      <div className="font-mono-num text-[11px] font-medium text-[#e6e1d7] whitespace-nowrap">
                        {selectedModelSpec.vram_gb_est} GB
                      </div>
                    </div>
                    <div>
                      <div className="text-[9.5px] uppercase tracking-[0.1em] text-[#6b675f]">4090</div>
                      <div className="font-mono-num text-[11px] font-medium text-[#dfa958] whitespace-nowrap">
                        {selectedModelSpec.eta_4090_s || "~9s"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[9.5px] uppercase tracking-[0.1em] text-[#6b675f]">ID Match</div>
                      <div className="font-mono-num text-[11px] font-medium text-[#5ec28d] whitespace-nowrap">
                        {selectedModelSpec.identity_cos_est ? `${selectedModelSpec.identity_cos_est}%` : "High"}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Sigma-Lie Detail Boost, Late-Release ID Lock & LoRA */}
              <ResearchControls
                mode="skin"
                showModelSelector={false}
                models={skinModels}
                selectedModel={skinModel}
                onSelectModel={setSkinModel}
                loras={loras}
                loraId={skinLoraId}
                onChangeLoraId={setSkinLoraId}
                loraScale={skinLoraScale}
                onChangeLoraScale={setSkinLoraScale}
                onImportLora={handleImportLora}
                sigmaLieEnabled={skinSigmaLie}
                onToggleSigmaLie={setSkinSigmaLie}
                sigmaLieFactor={skinSigmaFactor}
                onChangeSigmaLieFactor={setSkinSigmaFactor}
                idGuidanceEnabled={skinIdLock}
                onToggleIdGuidance={setSkinIdLock}
                idGuidanceStrength={skinIdStrength}
                onChangeIdGuidanceStrength={setSkinIdStrength}
                idGuidanceEnd={skinIdEnd}
                onChangeIdGuidanceEnd={setSkinIdEnd}
              />

              {/* Realism & Live Texture Sliders */}
              <div className="flex flex-col gap-4 p-4">
                <div>
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c]">
                      Skin Intensity
                    </span>
                  </div>
                  <div className="grid grid-cols-2 rounded-lg border border-white/[0.08] bg-[#0a0a09] p-0.5">
                    {[
                      ["standard", "Standard"],
                      ["heavy", "Heavy"],
                    ].map(([k, lbl]) => (
                      <button
                        key={k}
                        onClick={() => setSkinMode(k)}
                        className={`rounded-md py-1.5 text-[11.5px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,color] duration-150 ${
                          skinMode === k
                            ? "bg-[#242320] text-[#f5f1e8]"
                            : "text-[#8e897f] hover:text-[#e6e1d7]"
                        }`}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-[12px]">
                    <span className="text-[#c8c3b8]">Realism Strength</span>
                    <span className="font-mono-num text-[#f5f1e8]">{realism.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min="0.5"
                    max="3.0"
                    step="0.1"
                    value={realism}
                    onChange={(e) => setRealism(Number(e.target.value))}
                    style={{ "--pct": `${realismPct}%` }}
                    className="studio-slider"
                  />
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-[12px]">
                    <span className="flex items-center gap-1.5 text-[#c8c3b8]">
                      <span>Live Texture</span>
                      <span className="rounded bg-[#dfa958]/12 px-1.5 py-0.5 font-mono-num text-[9.5px] text-[#dfa958] whitespace-nowrap">
                        {skinResult ? `${skinResult.recomp_ms} ms` : "0 GPU"}
                      </span>
                    </span>
                    <span className="font-mono-num text-[#dfa958]">{texture.toFixed(2)}</span>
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
                    style={{ "--pct": `${texturePct}%` }}
                    className="studio-slider"
                  />
                  <div className="mt-1 text-[10.5px] text-[#6b675f]">
                    Re-blends pore micro-detail live without rerunning GPU
                  </div>
                </div>
              </div>

              {/* Protected Regions (Smart Collapsible Semantic Mask) */}
              <div className="p-4">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c]">
                    <Shield className="h-3 w-3 text-[#dfa958]" />
                    <span>Protected Regions</span>
                  </span>
                  <span className="font-mono-num text-[10.5px] text-[#a49f94] whitespace-nowrap">
                    {locked.size}/19 locked
                  </span>
                </div>

                <div className="mt-2.5 grid grid-cols-2 gap-1.5">
                  <button
                    onClick={() => applyLockPreset("portrait")}
                    className="rounded-md border border-white/[0.08] bg-[#171715] px-2 py-1.5 text-[11px] font-medium text-[#d8d3c8] hover:border-white/[0.16] whitespace-nowrap cursor-pointer"
                  >
                    Portrait Default
                  </button>
                  <button
                    onClick={() => applyLockPreset("skin_only")}
                    className="rounded-md border border-white/[0.08] bg-[#171715] px-2 py-1.5 text-[11px] font-medium text-[#d8d3c8] hover:border-white/[0.16] whitespace-nowrap cursor-pointer"
                  >
                    Face &amp; Neck Only
                  </button>
                </div>

                <button
                  onClick={() => setMaskDrawerOpen((v) => !v)}
                  className="mt-2 flex w-full items-center justify-between rounded-md border border-white/[0.06] bg-[#0e0e0d] px-2.5 py-1.5 text-[11px] font-medium text-[#a49f94] hover:text-[#f5f1e8] cursor-pointer"
                >
                  <span className="flex items-center gap-1.5 whitespace-nowrap">
                    <Sliders className="h-3 w-3" />
                    <span>Customize 19 Mask Classes</span>
                  </span>
                  {maskDrawerOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                </button>

                {maskDrawerOpen && (
                  <div className="mt-3 flex flex-col gap-3">
                    {REGION_GROUPS.map((grp) => (
                      <div key={grp.label}>
                        <div className="mb-1.5 text-[9.5px] font-semibold uppercase tracking-[0.12em] text-[#6b675f]">
                          {grp.label}
                        </div>
                        <div className="flex flex-wrap gap-1">
                          {grp.keys.map((k) => {
                            const c = classMap[k];
                            if (!c) return null;
                            const on = locked.has(k);
                            return (
                              <button
                                key={k}
                                onClick={() => toggleLockClass(k)}
                                onMouseEnter={() => hoverLockClass(k)}
                                onMouseLeave={() => setMaskHoverUri(null)}
                                className={`rounded-md border px-2 py-0.5 text-[10.5px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,border-color,color] duration-150 ${
                                  on
                                    ? "border-[#dfa958]/45 bg-[#dfa958]/14 text-[#f3d49e]"
                                    : "border-white/[0.07] bg-[#171715] text-[#7a756c] hover:text-[#d8d3c8]"
                                }`}
                              >
                                {c.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Pinned Bottom Action Dock */}
            <div className="shrink-0 border-t border-white/[0.08] bg-[#10100f] p-4">
              {skinRunning && (
                <div className="mb-2.5">
                  <div className="mb-1 flex items-center justify-between text-[10.5px] text-[#a49f94]">
                    <span className="truncate">{progress.detail || "Running local GPU..."}</span>
                    <span className="ml-2 font-mono-num text-[#dfa958]">{progress.pct}%</span>
                  </div>
                  <div className="h-[2px] overflow-hidden rounded-full bg-white/[0.08]">
                    <div
                      className="h-full bg-[#dfa958] transition-[width] duration-200"
                      style={{ width: `${progress.pct}%` }}
                    />
                  </div>
                </div>
              )}
              <button
                onClick={runSkinGenerate}
                disabled={!skinInput || skinRunning || isDownloading}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#f5f1e8] py-2.5 text-[12.5px] font-semibold text-[#0d0d0c] hover:bg-white enabled:active:scale-[0.96] disabled:opacity-35 whitespace-nowrap cursor-pointer transition-[background-color,opacity,transform] duration-150"
              >
                {skinRunning ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span>Enhancing Skin...</span>
                  </>
                ) : selectedModelSpec && !selectedModelSpec.installed ? (
                  <>
                    <Download className="h-3.5 w-3.5" />
                    <span>Download Weights ({selectedModelSpec.est_gb} GB)</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="h-3.5 w-3.5" />
                    <span>Enhance Skin · $0 Local</span>
                  </>
                )}
              </button>
            </div>
          </ResizableInspector>
        </div>
      )}

      {/* ================================================================= */}
      {/* WORKSPACE 2: GENERATIVE EXPAND                                    */}
      {/* ================================================================= */}
      {tab === "expand" && (
        <div className="flex flex-1 min-h-0 overflow-hidden">
          {expHistory.length > 0 && (
            <aside className="studio-scroll flex w-[84px] shrink-0 flex-col gap-2 overflow-y-auto border-r border-white/[0.07] bg-[#10100f] p-2">
              <div className="pt-1 text-center text-[9.5px] font-semibold uppercase tracking-[0.14em] text-[#6b675f] whitespace-nowrap">
                Expands
              </div>
              {expHistory.map((item) => {
                const active = expResult?.job_id === item.job_id;
                return (
                  <button
                    key={item.job_id}
                    onClick={() => setExpResult(item)}
                    className={`overflow-hidden rounded-md border text-left cursor-pointer transition-[border-color] duration-150 ${
                      active ? "border-[#dfa958]" : "border-white/[0.08] hover:border-white/25"
                    }`}
                  >
                    <img src={item.preview_uri} alt="Expand" className="h-16 w-full object-cover" />
                    <div className="bg-[#171715] px-1.5 py-0.5 font-mono-num text-[9.5px] text-[#a49f94] truncate">
                      {item.out_dims}
                    </div>
                  </button>
                );
              })}
            </aside>
          )}

          {/* Center Darkroom Stage */}
          <section
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              readFileInto(e.dataTransfer.files?.[0], (p) => {
                setExpInput(p);
                setExpResult(null);
              });
            }}
            className="darkroom-stage relative flex flex-1 min-w-0 min-h-0 flex-col"
          >
            <GenerationOverlay
              active={expRunning}
              mode="expand"
              progress={progress}
              modelLabel="FLUX.2 klein 4B + Outpaint LoRA"
              badges={[expAspect, ...(expZoomOut > 0 ? [`Zoom ${expZoomOut}%`] : [])]}
            />
            {expResult ? (
              <CompareCanvas
                leftSrc={expResult.before_canvas_uri}
                rightSrc={expResult.preview_uri}
                leftLabel={`Original · ${expResult.orig_dims}`}
                rightLabel={`Expanded · ${expResult.out_dims}`}
                toolbarLeft={
                  <span className="font-mono-num text-[11px] text-[#a49f94] whitespace-nowrap">
                    {expResult.orig_dims} &#8594; {expResult.out_dims} · {expResult.warm_s}s · $0
                  </span>
                }
                toolbarRight={
                  <HandoffBar
                    currentTab="expand"
                    onSend={(dest) =>
                      sendImageToTab(dest, expResult.full_uri, `expand_${expResult.job_id}.png`)
                    }
                  />
                }
              />
            ) : expInput ? (
              <div className="flex flex-1 min-h-0 flex-col">
                <div className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-white/[0.07] bg-[#121211]/90 px-4">
                  <span className="text-[11.5px] font-medium text-[#c8c3b8] truncate">
                    Source: <span className="text-[#f5f1e8]">{expInput.name}</span>
                  </span>
                  <HandoffBar
                    currentTab="expand"
                    onSend={(dest) => sendImageToTab(dest, expInput.uri, expInput.name)}
                  />
                </div>
                <div className="flex flex-1 min-h-0 items-center justify-center p-8">
                  <img
                    src={expInput.uri}
                    alt="Ready to expand"
                    className="max-h-full max-w-full rounded-lg object-contain outline outline-1 -outline-offset-1 outline-white/10 shadow-[0_24px_70px_rgba(0,0,0,0.65)]"
                  />
                </div>
              </div>
            ) : (
              <div className="darkroom-grid relative flex flex-1 flex-col items-center justify-center p-10">
                <div className="pointer-events-none absolute inset-10">
                  <div className="absolute top-0 left-0 h-5 w-5 border-t border-l border-white/15" />
                  <div className="absolute top-0 right-0 h-5 w-5 border-t border-r border-white/15" />
                  <div className="absolute bottom-0 left-0 h-5 w-5 border-b border-l border-white/15" />
                  <div className="absolute bottom-0 right-0 h-5 w-5 border-b border-r border-white/15" />
                </div>

                <div className="relative z-10 flex max-w-[440px] flex-col items-center text-center">
                  <div className="mb-5 flex h-11 w-11 items-center justify-center rounded-xl border border-[#dfa958]/35 bg-[#171614] text-[#dfa958]">
                    <Expand className="h-5 w-5" />
                  </div>
                  <h1 className="font-editorial text-[42px] leading-[1.04] tracking-[-0.01em] text-[#f5f1e8]">
                    Expand the frame, <span className="italic text-[#dfa958]">locally.</span>
                  </h1>
                  <p className="mt-3 text-[13px] leading-relaxed text-[#9e998e]">
                    Reuses FLUX.2 klein 4B plus a 72.5 MB Apache 2.0 Outpaint LoRA. Original center pixels stay untouched with Lab seam matching.
                  </p>
                  <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
                    <button
                      onClick={() => pickImageForTab("expand")}
                      className="flex items-center gap-2 rounded-lg bg-[#f5f1e8] px-4 py-2 text-[12.5px] font-semibold text-[#0d0d0c] hover:bg-white enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
                    >
                      <Upload className="h-3.5 w-3.5" />
                      <span>Open Image</span>
                    </button>
                    {activePhoto && (
                      <button
                        onClick={() => setInputForTab("expand", activePhoto)}
                        className="flex items-center gap-1.5 rounded-lg border border-[#dfa958]/40 bg-[#dfa958]/10 px-3.5 py-2 text-[12.5px] font-medium text-[#f1d5a5] hover:bg-[#dfa958]/18 enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
                      >
                        <ImagePlus className="h-3.5 w-3.5 text-[#dfa958]" />
                        <span>Use Active Photo</span>
                      </button>
                    )}
                    {health?.demo_available && (
                      <button
                        onClick={() => loadDemoPortrait("expand")}
                        className="flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#171715] px-3.5 py-2 text-[12.5px] font-medium text-[#e6e1d7] hover:border-[#dfa958]/50 hover:text-[#dfa958] enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[border-color,color,transform] duration-150"
                      >
                        <Expand className="h-3.5 w-3.5 text-[#dfa958]" />
                        <span>Try Demo Portrait</span>
                      </button>
                    )}
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* Right Expand Inspector (Draggable Width) */}
          <ResizableInspector width={inspectorWidth} onChangeWidth={setInspectorWidth}>
            <div className="studio-scroll flex-1 overflow-y-auto divide-y divide-white/[0.07]">
              <div className="p-4">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c]">
                    Source Image
                  </span>
                  {expInput && (
                    <button
                      onClick={() => pickImageForTab("expand")}
                      className="text-[11px] font-medium text-[#dfa958] hover:text-[#f0c780] whitespace-nowrap cursor-pointer"
                    >
                      Replace
                    </button>
                  )}
                </div>
                <button
                  onClick={() => pickImageForTab("expand")}
                  className="flex w-full items-center gap-3 rounded-lg border border-white/[0.08] bg-[#171715] p-2 text-left hover:border-white/[0.16] cursor-pointer transition-[border-color] duration-150"
                >
                  {expInput ? (
                    <img
                      src={expInput.uri}
                      alt="Source"
                      className="h-10 w-10 shrink-0 rounded object-cover outline outline-1 -outline-offset-1 outline-white/10"
                    />
                  ) : (
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded bg-[#0e0e0d] text-[#7a756c]">
                      <Expand className="h-4 w-4" />
                    </div>
                  )}
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[12px] font-medium text-[#f5f1e8]">
                      {expInput ? expInput.name : "Choose image..."}
                    </div>
                    <div className="text-[10.5px] text-[#7a756c] whitespace-nowrap">
                      FLUX.2 klein + 72.5 MB LoRA
                    </div>
                  </div>
                </button>
              </div>

              <div className="p-4">
                <div className="mb-2.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c]">
                  Target Frame Ratio
                </div>
                <div className="grid grid-cols-3 gap-1.5">
                  {ASPECT_OPTIONS.map((ar) => {
                    const active = expAspect === ar.id;
                    return (
                      <button
                        key={ar.id}
                        onClick={() => setExpAspect(ar.id)}
                        className={`flex flex-col items-center justify-center gap-1.5 rounded-lg border py-2.5 cursor-pointer transition-[background-color,border-color,color] duration-150 ${
                          active
                            ? "border-[#dfa958]/60 bg-[#dfa958]/12 text-[#f5f1e8]"
                            : "border-white/[0.07] bg-[#171715] text-[#8e897f] hover:text-[#e6e1d7]"
                        }`}
                      >
                        <span
                          className={`block rounded-[2px] border ${
                            active ? "border-[#dfa958]" : "border-[#6b675f]"
                          }`}
                          style={{ width: `${ar.w}px`, height: `${ar.h}px` }}
                        />
                        <span className="font-mono-num text-[11px] font-medium">{ar.id}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="flex flex-col gap-4 p-4">
                <div>
                  <div className="mb-1 flex items-center justify-between text-[12px]">
                    <span className="text-[#c8c3b8]">Zoom-Out Margin</span>
                    <span className="font-mono-num text-[#f5f1e8]">{expZoomOut}%</span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="35"
                    step="5"
                    value={expZoomOut}
                    onChange={(e) => setExpZoomOut(Number(e.target.value))}
                    style={{ "--pct": `${zoomOutPct}%` }}
                    className="studio-slider"
                  />
                </div>

                <div>
                  <label className="mb-1.5 block text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c]">
                    Scene Guidance (Optional)
                  </label>
                  <input
                    type="text"
                    value={expPrompt}
                    onChange={(e) => setExpPrompt(e.target.value)}
                    placeholder="Auto natural continuation"
                    className="w-full rounded-lg border border-white/[0.09] bg-[#171715] px-2.5 py-2 text-[12px] text-[#f5f1e8] placeholder:text-[#6b675f] focus:border-[#dfa958]/60 focus:outline-none"
                  />
                </div>

                <div className="rounded-lg border border-white/[0.06] bg-[#0e0e0d] p-3 text-[11px] leading-relaxed text-[#8e897f]">
                  Original pixels stay byte-locked in the center. Only the expanded margins run through local diffusion (~7s on RTX 4090).
                </div>
              </div>
            </div>

            <div className="shrink-0 border-t border-white/[0.08] bg-[#10100f] p-4">
              {expRunning && (
                <div className="mb-2.5">
                  <div className="mb-1 flex items-center justify-between text-[10.5px] text-[#a49f94]">
                    <span className="truncate">{progress.detail || "Generating expanded margins..."}</span>
                    <span className="ml-2 font-mono-num text-[#dfa958]">{progress.pct}%</span>
                  </div>
                  <div className="h-[2px] overflow-hidden rounded-full bg-white/[0.08]">
                    <div
                      className="h-full bg-[#dfa958] transition-[width] duration-200"
                      style={{ width: `${progress.pct}%` }}
                    />
                  </div>
                </div>
              )}
              <button
                onClick={runExpandGenerate}
                disabled={!expInput || expRunning || isDownloading}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#f5f1e8] py-2.5 text-[12.5px] font-semibold text-[#0d0d0c] hover:bg-white enabled:active:scale-[0.96] disabled:opacity-35 whitespace-nowrap cursor-pointer transition-[background-color,opacity,transform] duration-150"
              >
                {expRunning ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span>Expanding Frame...</span>
                  </>
                ) : (
                  <>
                    <Expand className="h-3.5 w-3.5" />
                    <span>Expand to {expAspect} · $0 Local</span>
                  </>
                )}
              </button>
            </div>
          </ResizableInspector>
        </div>
      )}

      {/* ================================================================= */}
      {/* WORKSPACE 3: MODELS & GPU TELEMETRY                               */}
      {/* ================================================================= */}
      {tab === "models" && (() => {
        const storage = health?.storage || {};
        const totalCachedGb = models.reduce((acc, m) => acc + (Number(m.cached_gb) || 0), 0);
        const vramPct = gpu.vram_total_mib
          ? Math.min(100, Math.round(((gpu.vram_used_mib || 0) / gpu.vram_total_mib) * 100))
          : 0;
        return (
          <main className="studio-scroll flex-1 overflow-y-auto">
            <div className="mx-auto flex w-full max-w-[1180px] flex-col gap-6 p-6">
              {/* Header */}
              <div className="flex flex-wrap items-end justify-between gap-4">
                <div>
                  <div className="text-[10px] font-semibold uppercase tracking-[0.16em] text-[#dfa958]">
                    Local GPU Runtime &amp; Weights
                  </div>
                  <h1 className="font-editorial mt-1 text-[34px] leading-none text-[#f5f1e8]">
                    Models &amp; Hardware
                  </h1>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={refreshState}
                    className="flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-[#171715] px-3 py-1.5 text-[12px] font-medium text-[#d8d3c8] hover:bg-[#22211e] enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    <span>Refresh</span>
                  </button>
                  <button
                    onClick={() => setAddOpen((v) => !v)}
                    className="flex items-center gap-1.5 rounded-lg bg-[#f5f1e8] px-3.5 py-1.5 text-[12px] font-semibold text-[#0d0d0c] hover:bg-white enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    <span>Add Future Model</span>
                  </button>
                </div>
              </div>

              {/* Desktop Build & Auto-Updater Strip */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/[0.08] bg-[#121211] px-4 py-3">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px]">
                  <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c] whitespace-nowrap">
                    App Build
                  </span>
                  <span className="font-mono-num font-semibold text-[#f5f1e8] whitespace-nowrap">
                    v{appUpdate.currentVersion || health?.version || "1.3.0"}
                    {appUpdate.build ? ` (build ${appUpdate.build})` : ""}
                  </span>
                  {appUpdate.sha && (
                    <span className="font-mono-num text-[11px] text-[#7a756c] whitespace-nowrap">
                      {appUpdate.sha}
                    </span>
                  )}
                  <span className="rounded border border-white/[0.08] bg-[#171715] px-1.5 py-0.5 font-mono-num text-[10px] uppercase text-[#a49f94] whitespace-nowrap">
                    {appUpdate.installKind || "desktop"}
                  </span>
                  {appUpdate.state === "up_to_date" && (
                    <span className="text-[11px] text-[#5ec28d] whitespace-nowrap">Up to date</span>
                  )}
                  {appUpdate.state === "available" && appUpdate.availableVersion && (
                    <span className="text-[11px] font-medium text-[#dfa958] whitespace-nowrap">
                      v{appUpdate.availableVersion} ready to install
                    </span>
                  )}
                  {appUpdate.state === "downloading" && (
                    <span className="font-mono-num text-[11px] text-[#dfa958] whitespace-nowrap">
                      Downloading {appUpdate.pct}% · {appUpdate.gotMb}/{appUpdate.totalMb} MB
                    </span>
                  )}
                  {appUpdate.state === "error" && appUpdate.error && (
                    <span className="text-[11px] text-[#c99b70]">{appUpdate.error}</span>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  {desktop?.checkForUpdates && (
                    <button
                      type="button"
                      disabled={appUpdate.state === "checking" || appUpdate.state === "downloading"}
                      onClick={handleCheckUpdate}
                      className="flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-[#171715] px-3 py-1 text-[11.5px] font-medium text-[#d8d3c8] hover:border-white/[0.18] hover:text-[#f5f1e8] disabled:opacity-40 whitespace-nowrap cursor-pointer"
                    >
                      <RefreshCw className={`h-3 w-3 ${appUpdate.state === "checking" ? "animate-spin" : ""}`} />
                      <span>{appUpdate.state === "checking" ? "Checking..." : "Check for Updates"}</span>
                    </button>
                  )}
                  {appUpdate.state === "available" && appUpdate.availableVersion && desktop?.applyUpdate && (
                    <button
                      type="button"
                      onClick={handleApplyUpdate}
                      className="flex items-center gap-1.5 rounded-lg bg-[#dfa958] px-3 py-1 text-[11.5px] font-semibold text-[#0d0d0c] hover:bg-[#eab96d] whitespace-nowrap cursor-pointer"
                    >
                      <Download className="h-3 w-3" />
                      <span>Install v{appUpdate.availableVersion} &amp; Restart</span>
                    </button>
                  )}
                </div>
              </div>

              {/* Seamless 4-Column Hardware Telemetry Strip */}
              <div className="grid grid-cols-1 divide-y divide-white/[0.07] rounded-xl border border-white/[0.08] bg-[#121211] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x">
                <div className="flex flex-col justify-between p-4">
                  <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-[0.13em] text-[#7a756c]">
                    <span>GPU Backend</span>
                    <span className="font-mono-num text-[#5ec28d]">{(gpu.backend || "cpu").toUpperCase()}</span>
                  </div>
                  <div className="mt-2 truncate text-[13.5px] font-semibold text-[#f5f1e8]" title={gpu.name}>
                    {gpuShort}
                  </div>
                  <div className="mt-2.5">
                    <div className="flex items-center justify-between text-[11px] text-[#8e897f]">
                      <span>VRAM</span>
                      <span className="font-mono-num text-[#d8d3c8]">
                        {gpu.vram_used_mib || 0} / {gpu.vram_total_mib || 0} MiB
                      </span>
                    </div>
                    <div className="mt-1 h-[3px] overflow-hidden rounded-full bg-white/[0.08]">
                      <div className="h-full bg-[#dfa958] transition-[width] duration-300" style={{ width: `${vramPct}%` }} />
                    </div>
                  </div>
                </div>

                <div className="flex flex-col justify-between p-4">
                  <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-[0.13em] text-[#7a756c]">
                    <span>Active Engine</span>
                    <span className="font-mono-num text-[#8e897f]">Auto {health?.idle_unload_s || 300}s</span>
                  </div>
                  <div className="mt-2 truncate text-[13.5px] font-semibold text-[#f5f1e8]">
                    {health?.loaded_engine || "Idle · 0 MiB loaded"}
                  </div>
                  <div className="mt-2.5 flex items-center justify-between">
                    <span className="text-[11px] text-[#8e897f] whitespace-nowrap">
                      {health?.idle_remaining_s != null ? `Unloads in ${health.idle_remaining_s}s` : "On-demand only"}
                    </span>
                    <button
                      onClick={handleUnload}
                      disabled={!health?.loaded_engine}
                      className="rounded border border-[#dfa958]/35 bg-[#dfa958]/10 px-2 py-0.5 text-[10.5px] font-medium text-[#e8bd78] disabled:opacity-35 whitespace-nowrap cursor-pointer"
                    >
                      Unload
                    </button>
                  </div>
                </div>

                <div className="flex flex-col justify-between p-4">
                  <div className="text-[10px] font-semibold uppercase tracking-[0.13em] text-[#7a756c]">
                    Weight Storage
                  </div>
                  <div className="mt-2 font-mono-num text-[13.5px] font-semibold text-[#f5f1e8] whitespace-nowrap">
                    {totalCachedGb.toFixed(2)} GB · {storage.disk_free_gb ?? "?"} GB free
                  </div>
                  <div
                    className="mt-2.5 truncate font-mono-num text-[10.5px] text-[#6b675f]"
                    title={storage.cache_dir || ""}
                  >
                    {storage.cache_dir || "Local Hugging Face cache"}
                  </div>
                </div>

                <div className="flex flex-col justify-between p-4">
                  <div className="text-[10px] font-semibold uppercase tracking-[0.13em] text-[#7a756c]">
                    Face Segmentation
                  </div>
                  <div className="mt-2 text-[13.5px] font-semibold text-[#f5f1e8] whitespace-nowrap">
                    BiSeNet 19-Class ONNX
                  </div>
                  <div className="mt-2.5 flex items-center justify-between text-[11px]">
                    <span className={storage.bisenet_installed ? "font-medium text-[#5ec28d]" : "text-[#8e897f]"}>
                      {storage.bisenet_installed ? "Verified · 53 MB" : "Auto-fetches on first run"}
                    </span>
                    <span className="font-mono-num text-[10px] text-[#6b675f]">SHA-256</span>
                  </div>
                </div>
              </div>

              {statusNotice && (
                <div className="flex items-center justify-between rounded-lg border border-[#5ec28d]/30 bg-[#5ec28d]/10 px-4 py-2 text-[12px] text-[#a7e6c3]">
                  <span>{statusNotice}</span>
                  <button onClick={() => setStatusNotice("")} className="text-[11px] font-semibold cursor-pointer">
                    Dismiss
                  </button>
                </div>
              )}

              {/* Collapsible Add Future Model Drawer */}
              {addOpen && (
                <form
                  onSubmit={handleRegisterCustomModel}
                  className="rounded-xl border border-[#dfa958]/35 bg-[#151411] p-5"
                >
                  <div className="mb-3.5 flex items-center justify-between">
                    <div>
                      <div className="text-[12px] font-semibold text-[#f5f1e8]">
                        Register Hugging Face Diffusers Model
                      </div>
                      <div className="mt-0.5 text-[11.5px] text-[#8e897f]">
                        Saves to custom_models.json and integrates with the Retouch selector and resumable downloader.
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setAddOpen(false)}
                      className="text-[11.5px] font-medium text-[#8e897f] hover:text-[#f5f1e8] cursor-pointer"
                    >
                      Close
                    </button>
                  </div>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
                    <label className="flex flex-col gap-1 text-[11px] text-[#9e998e] lg:col-span-2">
                      <span>Repository ID</span>
                      <input
                        required
                        value={newRepo}
                        onChange={(e) => setNewRepo(e.target.value)}
                        placeholder="owner/model-name"
                        className="rounded-lg border border-white/[0.1] bg-[#0c0c0b] px-2.5 py-1.5 font-mono-num text-[12px] text-[#f5f1e8] focus:border-[#dfa958]/60 focus:outline-none"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-[11px] text-[#9e998e]">
                      <span>Display Name</span>
                      <input
                        value={newLabel}
                        onChange={(e) => setNewLabel(e.target.value)}
                        placeholder="Custom Skin Model"
                        className="rounded-lg border border-white/[0.1] bg-[#0c0c0b] px-2.5 py-1.5 text-[12px] text-[#f5f1e8] focus:border-[#dfa958]/60 focus:outline-none"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-[11px] text-[#9e998e]">
                      <span>Architecture</span>
                      <select
                        value={newArch}
                        onChange={(e) => setNewArch(e.target.value)}
                        className="rounded-lg border border-white/[0.1] bg-[#0c0c0b] px-2.5 py-1.5 text-[12px] text-[#f5f1e8]"
                      >
                        <option value="flux2_klein">FLUX.2 Klein (4-step)</option>
                        <option value="sdxl_img2img">SDXL Img2Img (20-step)</option>
                      </select>
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      <label className="flex flex-col gap-1 text-[11px] text-[#9e998e]">
                        <span>Est. GB</span>
                        <input
                          type="number"
                          step="0.1"
                          min="0.2"
                          max="100"
                          value={newEstGb}
                          onChange={(e) => setNewEstGb(e.target.value)}
                          className="rounded-lg border border-white/[0.1] bg-[#0c0c0b] px-2 py-1.5 font-mono-num text-[12px] text-[#f5f1e8]"
                        />
                      </label>
                      <label className="flex flex-col gap-1 text-[11px] text-[#9e998e]">
                        <span>License</span>
                        <input
                          value={newLicense}
                          onChange={(e) => setNewLicense(e.target.value)}
                          className="rounded-lg border border-white/[0.1] bg-[#0c0c0b] px-2 py-1.5 text-[12px] text-[#f5f1e8]"
                        />
                      </label>
                    </div>
                  </div>
                  <div className="mt-4 flex justify-end">
                    <button
                      type="submit"
                      className="rounded-lg bg-[#f5f1e8] px-4 py-1.5 text-[12px] font-semibold text-[#0d0d0c] hover:bg-white cursor-pointer"
                    >
                      Register Model
                    </button>
                  </div>
                </form>
              )}

              {/* Model Catalog Cards */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                {models.map((m) => {
                  const activeDl = isDownloading && download.model_key === m.key;
                  const partialCached = !m.installed && (Number(m.cached_gb) || 0) > 0.05;
                  return (
                    <div
                      key={m.key}
                      className={`flex flex-col justify-between gap-4 rounded-xl border bg-[#121211] p-5 ${
                        m.recommended ? "border-[#dfa958]/35" : "border-white/[0.08]"
                      }`}
                    >
                      <div className="flex flex-col gap-3.5">
                        <div className="flex items-start justify-between gap-3">
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="text-[15px] font-semibold tracking-[-0.01em] text-[#f5f1e8] whitespace-nowrap">
                                {m.label}
                              </span>
                              {m.recommended && (
                                <span className="rounded bg-[#dfa958]/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-[0.08em] text-[#dfa958] whitespace-nowrap">
                                  Default
                                </span>
                              )}
                              {m.custom && (
                                <span className="rounded bg-white/[0.08] px-2 py-0.5 text-[10px] font-semibold uppercase tracking-[0.08em] text-[#d8d3c8] whitespace-nowrap">
                                  Custom
                                </span>
                              )}
                            </div>
                            <div className="mt-0.5 truncate font-mono-num text-[11px] text-[#6b675f]" title={m.repo_id}>
                              {m.repo_id}
                            </div>
                          </div>

                          <span
                            className={`flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono-num text-[10.5px] font-medium whitespace-nowrap ${
                              activeDl
                                ? "border-[#dfa958]/40 bg-[#dfa958]/12 text-[#f1d5a5]"
                                : m.installed
                                  ? "border-[#5ec28d]/30 bg-[#5ec28d]/10 text-[#5ec28d]"
                                  : partialCached
                                    ? "border-[#dfa958]/30 bg-[#dfa958]/10 text-[#dfa958]"
                                    : "border-white/[0.08] bg-[#181816] text-[#8e897f]"
                            }`}
                          >
                            {m.installed && <Check className="h-3 w-3" />}
                            {activeDl
                              ? `${(download.pct || 0).toFixed(0)}%`
                              : m.installed
                                ? "Installed"
                                : partialCached
                                  ? `Partial ${m.cached_gb} GB`
                                  : "On Demand"}
                          </span>
                        </div>

                        <p className="text-[12.5px] leading-relaxed text-[#9e998e]">{m.description}</p>

                        {/* 6-Cell Benchmark Matrix */}
                        <div className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-white/[0.07] bg-white/[0.07] sm:grid-cols-3">
                          {[
                            ["Disk Size", m.installed ? `${m.cached_gb || m.est_gb} GB` : `${m.est_gb} GB`, "text-[#f5f1e8]"],
                            ["Peak VRAM", `${m.vram_gb_est} GB`, "text-[#f5f1e8]"],
                            [
                              "Identity · Steps",
                              `${m.identity_cos_est ? `${m.identity_cos_est}% · ` : ""}${m.steps || 4} steps`,
                              "text-[#5ec28d]",
                            ],
                            ["RTX 4090 / 4080", `${m.eta_4090_s || "~9s"} / ${m.eta_4080_s || "~13s"}`, "text-[#dfa958]"],
                            ["Mac M1 Pro 16 GB", m.eta_m1_pro_s || "~45s", "text-[#e6e1d7]"],
                            ["License", m.license, "text-[#c8c3b8]"],
                          ].map(([lbl, val, tone]) => (
                            <div key={lbl} className="bg-[#0e0e0d] px-3 py-2">
                              <div className="text-[9.5px] font-semibold uppercase tracking-[0.11em] text-[#6b675f] whitespace-nowrap">
                                {lbl}
                              </div>
                              <div className={`mt-0.5 truncate font-mono-num text-[11.5px] font-medium ${tone}`} title={val}>
                                {val}
                              </div>
                            </div>
                          ))}
                        </div>

                        {/* Inline Per-Card Live Download Progress */}
                        {activeDl && (
                          <div className="rounded-lg border border-[#dfa958]/30 bg-[#191611] p-3">
                            <div className="flex items-center justify-between gap-2 font-mono-num text-[11px] text-[#f1d5a5]">
                              <span>
                                {(download.pct || 0).toFixed(1)}% · {download.downloaded_mb}/{download.total_mb} MB
                              </span>
                              <span>
                                {download.speed_mbps} MB/s {fmtEta(download.eta_s)}
                              </span>
                            </div>
                            <div className="mt-1.5 h-[3px] overflow-hidden rounded-full bg-white/[0.08]">
                              <div
                                className="h-full bg-[#dfa958] transition-[width] duration-300"
                                style={{ width: `${Math.min(100, download.pct || 0)}%` }}
                              />
                            </div>
                            <div className="mt-1.5 flex items-center justify-between gap-2 text-[10.5px] text-[#9e998e]">
                              <span className="truncate font-mono-num" title={download.current_file || ""}>
                                File {download.done_files || 0}/{download.total_files || "?"}: {download.current_file || "Starting..."}
                              </span>
                              <button
                                onClick={() => apiPost(baseUrl, "/v1/models/download/cancel")}
                                className="flex items-center gap-1 rounded border border-[#dfa958]/35 px-2 py-0.5 text-[#f1d5a5] hover:bg-[#dfa958]/15 whitespace-nowrap cursor-pointer"
                              >
                                <Pause className="h-3 w-3" />
                                <span>Pause</span>
                              </button>
                            </div>
                          </div>
                        )}
                      </div>

                      {/* Card Footer Actions */}
                      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.07] pt-3.5 text-[11.5px]">
                        <span className="text-[#7a756c] whitespace-nowrap">
                          Mac 16 GB: <span className="text-[#c8c3b8]">{m.mac_16gb_fit}</span>
                        </span>
                        <div className="flex items-center gap-2">
                          {m.installed && m.role === "skin" && (
                            <button
                              onClick={() => {
                                setSkinModel(m.key);
                                setTab("skin");
                              }}
                              className="flex items-center gap-1 rounded-lg border border-white/[0.12] bg-[#1b1a18] px-3 py-1.5 text-[11.5px] font-medium text-[#f5f1e8] hover:border-[#dfa958]/50 hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
                            >
                              <span>Use in Retouch</span>
                              <ArrowRight className="h-3 w-3" />
                            </button>
                          )}
                          {m.installed && m.role === "expand_lora" && (
                            <button
                              onClick={() => setTab("expand")}
                              className="flex items-center gap-1 rounded-lg border border-white/[0.12] bg-[#1b1a18] px-3 py-1.5 text-[11.5px] font-medium text-[#f5f1e8] hover:border-[#dfa958]/50 hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
                            >
                              <span>Open Expand</span>
                              <ArrowRight className="h-3 w-3" />
                            </button>
                          )}
                          {!m.installed && !activeDl && (
                            <button
                              onClick={() => triggerModelDownload(m.key)}
                              disabled={isDownloading}
                              className="flex items-center gap-1.5 rounded-lg bg-[#f5f1e8] px-3 py-1.5 text-[11.5px] font-semibold text-[#0d0d0c] hover:bg-white disabled:opacity-40 whitespace-nowrap cursor-pointer"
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
                                  className="rounded-lg border border-red-500/40 bg-red-950/60 px-2.5 py-1.5 text-[11px] font-semibold text-red-200 hover:bg-red-900/70 whitespace-nowrap cursor-pointer"
                                >
                                  Confirm Remove
                                </button>
                                <button
                                  onClick={() => setConfirmDeleteKey(null)}
                                  className="rounded-lg border border-white/[0.1] bg-[#181816] px-2.5 py-1.5 text-[11px] text-[#a49f94] whitespace-nowrap cursor-pointer"
                                >
                                  Cancel
                                </button>
                              </div>
                            ) : (
                              <button
                                onClick={() => setConfirmDeleteKey(m.key)}
                                disabled={isDownloading}
                                title="Remove cached weights to reclaim disk space"
                                className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#161614] px-2.5 py-1.5 text-[11px] text-[#8e897f] hover:border-red-500/40 hover:text-red-300 disabled:opacity-35 whitespace-nowrap cursor-pointer"
                              >
                                <Trash2 className="h-3 w-3" />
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
            </div>
          </main>
        );
      })()}

      {/* Persistent Bottom Studio Photo Strip (Source + All Outputs + Compare Any 2) */}
      {tab !== "models" && (
        <PhotoStrip
          items={gallery}
          collapsed={stripCollapsed}
          onToggleCollapse={() => setStripCollapsed((v) => !v)}
          compareMode={compareMode}
          compareIds={compareIds}
          onToggleCompareMode={() => {
            setCompareMode((v) => {
              if (v) setCompareIds([]);
              return !v;
            });
          }}
          onToggleSelectCompare={(id) => {
            setCompareIds((prev) => {
              if (prev.includes(id)) return prev.filter((x) => x !== id);
              const next = [...prev, id].slice(-2);
              if (next.length === 2) setCompareOpen(true);
              return next;
            });
          }}
          onOpenCompareView={() => {
            if (compareIds.length === 2) setCompareOpen(true);
          }}
          onLoadItem={(item) => {
            const payload = { name: item.name, uri: item.uri, path: item.sourcePath || "" };
            setInputForTab(tab, payload);
            setStatusNotice(`Loaded ${item.label || item.name} into workspace.`);
          }}
          onSaveItem={(item) =>
            savePhotoSmart(
              { uri: item.uri, filename: item.filename || item.name, sourcePath: item.sourcePath || "" },
              { askFolder: false }
            )
          }
          onSaveItemToFolder={(item) =>
            savePhotoSmart(
              { uri: item.uri, filename: item.filename || item.name, sourcePath: item.sourcePath || "" },
              { askFolder: true }
            )
          }
          onRemoveItem={(id) => {
            setGallery((prev) => prev.filter((x) => x.id !== id));
            setCompareIds((prev) => prev.filter((x) => x !== id));
          }}
          onClearAll={() => {
            setGallery([]);
            setCompareIds([]);
            setCompareMode(false);
          }}
          onAddPhotos={addPhotosToStrip}
          onDropFiles={readFilesIntoStrip}
          autoSave={autoSaveBeside}
          onToggleAutoSave={setAutoSaveBeside}
        />
      )}

      {/* Full-Stage Any-2 Strip Compare Modal */}
      {compareOpen && compareItemA && compareItemB && (
        <GalleryCompareModal
          itemA={compareItemA}
          itemB={compareItemB}
          onSwap={() => setCompareIds([compareIds[1], compareIds[0]])}
          onClose={() => setCompareOpen(false)}
          onSaveItem={(item) =>
            savePhotoSmart(
              { uri: item.uri, filename: item.filename || item.name, sourcePath: item.sourcePath || "" },
              { askFolder: false }
            )
          }
          onSaveItemToFolder={(item) =>
            savePhotoSmart(
              { uri: item.uri, filename: item.filename || item.name, sourcePath: item.sourcePath || "" },
              { askFolder: true }
            )
          }
        />
      )}
    </div>
  );
}
