import React, { useEffect, useRef, useState } from "react";
import { Eye, Maximize, Minus, Plus, SlidersHorizontal } from "lucide-react";

const MIN_ZOOM = 1;
const MAX_ZOOM = 8;
const SPLIT_GRAB_PX = 18; // when zoomed, a drag this close to the split line moves the line; farther away it pans
const RESET_VIEW = { z: 1, x: 0, y: 0 };

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// Pan limit: the image is object-contain, so a portrait in a wide pane is narrower than the pane.
// Clamp against the drawn image box, so panning never slides the photo past its own edge.
// `img` = natural size; an axis where the zoomed image still fits the pane stays centred.
// x / y are fractions of the pane size, so a pane resize keeps the same framing.
const clampView = (z, x, y, w, h, img) => {
  if (z <= 1.001) return RESET_VIEW; // snap: no "100%" label over a hidden 1.0005x zoom
  const aspect = img?.w && img?.h ? img.w / img.h : w / h;
  const cw = Math.min(w, h * aspect);
  const ch = Math.min(h, w / aspect);
  const mx = Math.max(0, (z * cw - w) / 2) / w;
  const my = Math.max(0, (z * ch - h) / 2) / h;
  return { z, x: clamp(x, -mx, mx), y: clamp(y, -my, my) };
};

const MODES = [
  ["split", "Split"],
  ["side", "2-Up"],
  ["overlay", "Overlay"],
  ["diff", "Diff"],
];

const LABEL_CLS =
  "pointer-events-none absolute top-3 rounded-md border bg-[#0a0a09]/75 px-2.5 py-1 text-[10.5px] font-medium tracking-[0.08em] uppercase backdrop-blur-md whitespace-nowrap";

export default function CompareCanvas({
  leftSrc,
  rightSrc,
  leftLabel = "BEFORE",
  rightLabel = "AFTER",
  overlayHintSrc = null,
  toolbarLeft = null,
  toolbarRight = null,
}) {
  const [mode, setMode] = useState("split"); // split | side | overlay | diff
  const [split, setSplit] = useState(50);
  const [gain, setGain] = useState(3.0);
  const [heatmap, setHeatmap] = useState(false);
  const [opacity, setOpacity] = useState(50);
  const [peeking, setPeeking] = useState(false);
  const [diffStats, setDiffStats] = useState("");
  const [zv, setZv] = useState(RESET_VIEW); // zoom + pan, one state so wheel updates stay atomic
  const [panning, setPanning] = useState(false);
  const viewportRef = useRef(null);
  const stageRef = useRef(null);
  const leftImgRef = useRef(null);
  const rightImgRef = useRef(null);
  const canvasRef = useRef(null);
  const dragRef = useRef(null); // { kind: "split" } | { kind: "pan", sx, sy, ox, oy, w, h }
  const movedRef = useRef(false); // a drag moved: the next dblclick is two drags, not a fit request
  const naturalSize = () => {
    const el = leftImgRef.current;
    return el?.naturalWidth ? { w: el.naturalWidth, h: el.naturalHeight } : null;
  };

  // No result yet (or the same image on both sides): show one plain image, no before/after curtain.
  // hasAfter: an edit exists (drives the compare buttons). The mask preview only swaps the view, so a
  // hover over the mask chips does not flash the buttons disabled or reload the result image.
  const hasAfter = Boolean(rightSrc) && rightSrc !== leftSrc;
  const view = hasAfter && !overlayHintSrc ? mode : "single";
  const zoomed = zv.z > 1.001;

  const renderDiff = () => {
    const l = leftImgRef.current;
    const r = rightImgRef.current;
    const cvs = canvasRef.current;
    if (!l || !r || !cvs || !l.complete || !r.complete || !l.naturalWidth || !r.naturalWidth) return;
    const w = Math.min(900, l.naturalWidth);
    const h = Math.round(w * (l.naturalHeight / l.naturalWidth));
    cvs.width = w;
    cvs.height = h;
    const ctx = cvs.getContext("2d", { willReadFrequently: true });
    const c1 = document.createElement("canvas");
    c1.width = w;
    c1.height = h;
    c1.getContext("2d").drawImage(l, 0, 0, w, h);
    const d1 = c1.getContext("2d").getImageData(0, 0, w, h).data;

    const c2 = document.createElement("canvas");
    c2.width = w;
    c2.height = h;
    c2.getContext("2d").drawImage(r, 0, 0, w, h);
    const d2 = c2.getContext("2d").getImageData(0, 0, w, h).data;

    const out = ctx.createImageData(w, h);
    const o = out.data;
    let sum = 0;
    let maxD = 0;
    for (let i = 0; i < d1.length; i += 4) {
      const dr = Math.abs(d1[i] - d2[i]);
      const dg = Math.abs(d1[i + 1] - d2[i + 1]);
      const db = Math.abs(d1[i + 2] - d2[i + 2]);
      const lum = (dr + dg + db) / 3;
      sum += lum;
      if (lum > maxD) maxD = lum;
      if (heatmap) {
        const v = Math.min(255, lum * gain);
        o[i] = Math.min(255, v * 1.65);
        o[i + 1] = Math.min(255, Math.max(0, (v - 70) * 1.55));
        o[i + 2] = Math.min(255, Math.max(0, 125 - Math.abs(v - 90) * 1.5));
        o[i + 3] = 255;
      } else {
        o[i] = Math.min(255, dr * gain);
        o[i + 1] = Math.min(255, dg * gain);
        o[i + 2] = Math.min(255, db * gain);
        o[i + 3] = 255;
      }
    }
    ctx.putImageData(out, 0, 0);
    setDiffStats(`Δ ${(sum / (w * h)).toFixed(1)} · Max ${Math.round(maxD)}`);
  };

  useEffect(() => {
    if (view === "diff") {
      const t = setTimeout(renderDiff, 35);
      return () => clearTimeout(t);
    }
  }, [view, gain, heatmap, leftSrc, rightSrc]);

  // A new image (or loupe crop) starts at fit.
  useEffect(() => setZv(RESET_VIEW), [leftSrc]);

  // The pane changes shape (Split <-> 2-Up, window or inspector resize): keep the pan inside the new bounds.
  useEffect(() => {
    const pane = stageRef.current;
    if (!pane) return undefined;
    const reclamp = () => {
      const rect = pane.getBoundingClientRect();
      if (rect.width) setZv((v) => (v.z > 1 ? clampView(v.z, v.x, v.y, rect.width, rect.height, naturalSize()) : v));
    };
    reclamp();
    const ro = new ResizeObserver(reclamp);
    ro.observe(pane);
    return () => ro.disconnect();
  }, [view]);

  // Zoom by `factor`, keeping the point under (clientX, clientY) fixed. No point = pane centre.
  const zoomBy = (factor, pane = stageRef.current, clientX = null, clientY = null) => {
    if (!pane) return;
    const rect = pane.getBoundingClientRect();
    const cx = clientX == null ? 0 : (clientX - rect.left) / rect.width - 0.5;
    const cy = clientY == null ? 0 : (clientY - rect.top) / rect.height - 0.5;
    setZv((v) => {
      const z = clamp(v.z * factor, MIN_ZOOM, MAX_ZOOM);
      const k = z / v.z;
      return clampView(z, cx - (cx - v.x) * k, cy - (cy - v.y) * k, rect.width, rect.height, naturalSize());
    });
  };

  // Wheel / trackpad pinch zoom. Native listener: React's onWheel is passive and cannot stop page scroll.
  useEffect(() => {
    const vp = viewportRef.current;
    if (!vp) return undefined;
    const onWheel = (e) => {
      const pane = e.target.closest?.("[data-zoom-pane]");
      if (!pane) return;
      e.preventDefault();
      const px = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? pane.clientHeight : 1);
      zoomBy(Math.exp(-px * (e.ctrlKey ? 0.01 : 0.0015)), pane, e.clientX, e.clientY);
    };
    vp.addEventListener("wheel", onWheel, { passive: false });
    return () => vp.removeEventListener("wheel", onWheel);
  }, []);

  const splitFromClientX = (clientX) => {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect) return;
    setSplit(clamp(((clientX - rect.left) / rect.width) * 100, 0, 100));
  };

  const onPanePointerDown = (e) => {
    if (e.button !== 0) return;
    movedRef.current = false;
    const rect = e.currentTarget.getBoundingClientRect();
    if (view === "split") {
      const lineX = rect.left + (rect.width * split) / 100;
      if (!zoomed || Math.abs(e.clientX - lineX) <= SPLIT_GRAB_PX) {
        dragRef.current = { kind: "split" };
        splitFromClientX(e.clientX);
        return;
      }
    }
    if (zoomed) {
      e.preventDefault();
      dragRef.current = { kind: "pan", sx: e.clientX, sy: e.clientY, ox: zv.x, oy: zv.y, w: rect.width, h: rect.height, img: naturalSize() };
      setPanning(true);
    }
  };

  useEffect(() => {
    const onMove = (e) => {
      const d = dragRef.current;
      if (!d) return;
      movedRef.current = true;
      if (d.kind === "split") {
        splitFromClientX(e.clientX);
      } else {
        setZv((v) => clampView(v.z, d.ox + (e.clientX - d.sx) / d.w, d.oy + (e.clientY - d.sy) / d.h, d.w, d.h, d.img));
      }
    };
    const onUp = () => {
      dragRef.current = null;
      setPanning(false);
    };
    const onKeyDown = (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      // Ctrl/Cmd/Alt + key belongs to the app (page zoom etc.), not the canvas.
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      // Keys go only to the canvas the user can see: not one hidden under the Gallery compare modal.
      const vp = viewportRef.current?.getBoundingClientRect();
      if (!vp || !vp.width || !viewportRef.current.contains(document.elementFromPoint(vp.left + vp.width / 2, vp.top + vp.height / 2))) return;
      if (e.key === "+" || e.key === "=") {
        zoomBy(1.25);
      } else if (e.key === "-" || e.key === "_") {
        zoomBy(0.8);
      } else if (e.key === "0") {
        setZv(RESET_VIEW);
      } else if (!hasAfter) {
        return;
      } else if (e.code === "Space") {
        e.preventDefault();
        setPeeking(true);
      } else if (e.key === "d" || e.key === "D") {
        setMode((m) => (m === "diff" ? "split" : "diff"));
      } else if (e.key === "ArrowLeft") {
        setSplit((s) => Math.max(0, s - (e.shiftKey ? 10 : 2)));
      } else if (e.key === "ArrowRight") {
        setSplit((s) => Math.min(100, s + (e.shiftKey ? 10 : 2)));
      }
    };
    const onKeyUp = (e) => {
      if (e.code === "Space") setPeeking(false);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [hasAfter]);

  const activeRight = rightSrc || leftSrc;
  const effSplit = peeking ? 100 : split;
  const gainPct = ((gain - 1) / 7) * 100;
  const zStyle = {
    transform: `translate(${zv.x * 100}%, ${zv.y * 100}%) scale(${zv.z})`, // % of the pane-sized element
    transformOrigin: "center",
  };
  const imgCls = "absolute inset-0 h-full w-full object-contain pointer-events-none";
  const paneCls =
    "relative h-full w-full overflow-hidden rounded-lg bg-[#080807] select-none outline outline-1 -outline-offset-1 outline-white/10 shadow-[0_24px_70px_rgba(0,0,0,0.65)]";
  const paneCursor = panning
    ? "cursor-grabbing"
    : zoomed
      ? "cursor-grab"
      : view === "split"
        ? "cursor-ew-resize"
        : "cursor-default";
  const paneProps = {
    "data-zoom-pane": true,
    onPointerDown: onPanePointerDown,
    style: { touchAction: "none" }, // finger drag moves the split / pans instead of scrolling the page
    onDoubleClick: () => {
      if (movedRef.current) return;
      setZv(RESET_VIEW);
      if (view === "split") setSplit(50);
    },
  };

  const hudBtn =
    "flex items-center justify-center rounded-md px-1.5 py-1 text-[#bdb7aa] hover:text-[#f5f1e8] disabled:opacity-35 disabled:hover:text-[#bdb7aa] cursor-pointer disabled:cursor-default transition-[color] duration-150";

  return (
    <div className="flex h-full w-full flex-col min-h-0">
      {/* Main Full-Bleed Darkroom Stage */}
      <div ref={viewportRef} className="relative flex flex-1 min-h-0 items-center justify-center p-5">
        {view === "side" ? (
          <div className="grid h-full w-full max-w-[1120px] grid-cols-2 gap-3">
            <div ref={stageRef} {...paneProps} className={`${paneCls} ${paneCursor}`}>
              <img ref={leftImgRef} src={leftSrc} alt="Before" draggable={false} className={imgCls} style={zStyle} />
              <div className={`${LABEL_CLS} left-3 border-white/10 text-[#e6e1d7]`}>{leftLabel}</div>
            </div>
            <div {...paneProps} className={`${paneCls} ${paneCursor}`}>
              <img ref={rightImgRef} src={activeRight} alt="After" draggable={false} className={imgCls} style={zStyle} />
              <div className={`${LABEL_CLS} right-3 border-[#dfa958]/30 text-[#dfa958]`}>{rightLabel}</div>
            </div>
          </div>
        ) : (
          <div ref={stageRef} {...paneProps} className={`${paneCls} max-w-[920px] ${paneCursor}`}>
            <img
              ref={leftImgRef}
              src={overlayHintSrc || leftSrc}
              alt="Before"
              draggable={false}
              onLoad={() => view === "diff" && renderDiff()}
              className={imgCls}
              style={zStyle}
            />

            {hasAfter && (
              <div
                className="absolute inset-0 overflow-hidden"
                style={{
                  // Diff + Peek: the canvas hides and the original shows. Single (mask preview): stay mounted, hidden.
                  display: view === "diff" || view === "single" ? "none" : "block",
                  clipPath: view === "split" ? `inset(0 0 0 ${effSplit}%)` : "none",
                  opacity: view === "overlay" ? (peeking ? 0 : opacity / 100) : 1,
                }}
              >
                <img
                  ref={rightImgRef}
                  src={activeRight}
                  alt="After"
                  draggable={false}
                  onLoad={() => view === "diff" && renderDiff()}
                  className={imgCls}
                  style={zStyle}
                />
              </div>
            )}

            <canvas
              ref={canvasRef}
              className={imgCls}
              style={{ ...zStyle, display: view === "diff" && !peeking ? "block" : "none" }}
            />

            {/* Precision Split Curtain */}
            {view === "split" && (
              <>
                <div
                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-[#f5f1e8]/90 shadow-[0_0_12px_rgba(0,0,0,0.95)]"
                  style={{ left: `${effSplit}%` }}
                />
                <div
                  className="pointer-events-none absolute top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-[#f5f1e8]/60 bg-[#121211]/85 text-[11px] font-semibold tracking-tighter text-[#f5f1e8] backdrop-blur-md shadow-[0_6px_22px_rgba(0,0,0,0.75)]"
                  style={{ left: `${effSplit}%` }}
                >
                  &#8249;&#8250;
                </div>
              </>
            )}

            {/* Minimal Corner Labels */}
            <div className={`${LABEL_CLS} left-3 border-white/10 text-[#e6e1d7]`}>
              {overlayHintSrc ? "Mask Preview" : leftLabel}
            </div>
            {view !== "single" && (
              <div className={`${LABEL_CLS} right-3 border-[#dfa958]/30 text-[#dfa958]`}>{rightLabel}</div>
            )}
          </div>
        )}

        {/* Mode-specific controls float over the stage, so the bottom HUD never changes width between modes */}
        {view === "diff" && (
          <div data-testid="float-diff" className="absolute bottom-8 left-1/2 z-10 flex -translate-x-1/2 items-center gap-2.5 rounded-lg border border-white/[0.1] bg-[#121211]/90 px-2.5 py-1 text-[11px] text-[#cbc5b8] backdrop-blur-md shadow-[0_8px_24px_rgba(0,0,0,0.6)]">
            <SlidersHorizontal className="h-3 w-3 text-[#dfa958]" />
            <span className="font-mono-num text-[#f5f1e8] whitespace-nowrap">{gain.toFixed(1)}x</span>
            <input
              type="range"
              min="1"
              max="8"
              step="0.5"
              value={gain}
              onChange={(e) => setGain(Number(e.target.value))}
              style={{ "--pct": `${gainPct}%` }}
              className="studio-slider w-20"
            />
            <label className="flex items-center gap-1 cursor-pointer whitespace-nowrap">
              <input
                type="checkbox"
                checked={heatmap}
                onChange={(e) => setHeatmap(e.target.checked)}
                className="accent-[#dfa958]"
              />
              <span>Heat</span>
            </label>
            <span className="min-w-[112px] font-mono-num text-[#dfa958] whitespace-nowrap">{diffStats}</span>
          </div>
        )}

        {view === "overlay" && (
          <div data-testid="float-overlay" className="absolute bottom-8 left-1/2 z-10 flex -translate-x-1/2 items-center gap-2 rounded-lg border border-white/[0.1] bg-[#121211]/90 px-2.5 py-1 text-[11px] text-[#cbc5b8] backdrop-blur-md shadow-[0_8px_24px_rgba(0,0,0,0.6)]">
            <span className="whitespace-nowrap">Blend</span>
            <span className="w-[32px] font-mono-num text-[#f5f1e8] whitespace-nowrap">{opacity}%</span>
            <input
              type="range"
              min="0"
              max="100"
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
              style={{ "--pct": `${opacity}%` }}
              className="studio-slider w-24"
            />
          </div>
        )}
      </div>

      {/* Bottom HUD: same controls in every mode, so nothing shifts when the mode changes */}
      <div data-testid="compare-hud" className="shrink-0 border-t border-white/[0.07] bg-[#10100f]/95 px-4 py-2">
        <div className="mx-auto flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-1.5">{toolbarLeft}</div>

          <div className="ml-auto flex flex-wrap items-center justify-end gap-2">
            {/* Mode Segmented Control (disabled until there is an edit to compare) */}
            <div className="flex items-center rounded-lg border border-white/[0.08] bg-[#0a0a09] p-0.5">
              {MODES.map(([k, lbl]) => (
                <button
                  key={k}
                  disabled={!hasAfter}
                  onClick={() => setMode(k)}
                  title={hasAfter ? undefined : "Run an edit to compare"}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-medium whitespace-nowrap cursor-pointer disabled:cursor-default disabled:opacity-35 transition-[background-color,color] duration-150 ${
                    hasAfter && mode === k
                      ? "bg-[#242320] text-[#f5f1e8]"
                      : "text-[#bdb7aa] enabled:hover:text-[#f5f1e8]"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            {/* Zoom */}
            <div className="flex items-center rounded-lg border border-white/[0.08] bg-[#0a0a09] p-0.5">
              <button
                type="button"
                onClick={() => zoomBy(0.8)}
                disabled={!zoomed}
                title="Zoom out (-)"
                aria-label="Zoom out"
                className={hudBtn}
              >
                <Minus className="h-3 w-3" />
              </button>
              <button
                type="button"
                onClick={() => setZv(RESET_VIEW)}
                title="Fit (0 or double-click)"
                className="w-[44px] rounded-md py-1 text-center font-mono-num text-[11px] text-[#e6e1d7] hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
              >
                {Math.round(zv.z * 100)}%
              </button>
              <button
                type="button"
                onClick={() => zoomBy(1.25)}
                disabled={zv.z >= MAX_ZOOM}
                title="Zoom in (+ or mouse wheel)"
                aria-label="Zoom in"
                className={hudBtn}
              >
                <Plus className="h-3 w-3" />
              </button>
              <button
                type="button"
                onClick={() => setZv(RESET_VIEW)}
                disabled={!zoomed}
                title="Fit to view (0)"
                aria-label="Fit to view"
                className={hudBtn}
              >
                <Maximize className="h-3 w-3" />
              </button>
            </div>

            <button
              disabled={!hasAfter}
              onMouseDown={() => setPeeking(true)}
              onMouseUp={() => setPeeking(false)}
              onMouseLeave={() => setPeeking(false)}
              className="flex items-center gap-1.5 rounded-lg border border-white/[0.09] bg-[#171715] px-2.5 py-1 text-[11px] font-medium text-[#d8d3c8] enabled:hover:bg-[#21201d] enabled:active:scale-[0.96] disabled:opacity-35 whitespace-nowrap cursor-pointer disabled:cursor-default transition-[background-color,transform] duration-150"
              title="Hold Spacebar to peek original"
            >
              <Eye className="h-3.5 w-3.5 text-[#cbc5b8]" />
              <span>Peek</span>
            </button>

            {toolbarRight}
          </div>
        </div>
      </div>
    </div>
  );
}
