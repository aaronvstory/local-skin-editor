import React, { useEffect, useRef, useState } from "react";
import { Eye, SlidersHorizontal } from "lucide-react";

export default function CompareCanvas({
  leftSrc,
  rightSrc,
  leftLabel = "BEFORE",
  rightLabel = "AFTER",
  overlayHintSrc = null,
  toolbarLeft = null,
  toolbarRight = null,
}) {
  const [mode, setMode] = useState("split"); // split | overlay | diff
  const [split, setSplit] = useState(50);
  const [gain, setGain] = useState(3.0);
  const [heatmap, setHeatmap] = useState(false);
  const [opacity, setOpacity] = useState(50);
  const [peeking, setPeeking] = useState(false);
  const [diffStats, setDiffStats] = useState("");
  const stageRef = useRef(null);
  const leftImgRef = useRef(null);
  const rightImgRef = useRef(null);
  const canvasRef = useRef(null);
  const draggingRef = useRef(false);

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
    if (mode === "diff") {
      const t = setTimeout(renderDiff, 35);
      return () => clearTimeout(t);
    }
  }, [mode, gain, heatmap, leftSrc, rightSrc]);

  useEffect(() => {
    const onMove = (e) => {
      if (!draggingRef.current || mode !== "split" || !stageRef.current) return;
      const rect = stageRef.current.getBoundingClientRect();
      const cx = e.touches ? e.touches[0].clientX : e.clientX;
      setSplit(Math.max(0, Math.min(100, ((cx - rect.left) / rect.width) * 100)));
    };
    const onUp = () => {
      draggingRef.current = false;
    };
    const onKeyDown = (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      if (e.code === "Space") {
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
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    window.addEventListener("touchmove", onMove, { passive: true });
    window.addEventListener("touchend", onUp);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      window.removeEventListener("touchmove", onMove);
      window.removeEventListener("touchend", onUp);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [mode]);

  const activeRight = rightSrc || leftSrc;
  const effSplit = peeking ? 100 : split;
  const gainPct = ((gain - 1) / 7) * 100;

  return (
    <div className="flex h-full w-full flex-col min-h-0">
      {/* Main Full-Bleed Darkroom Stage */}
      <div className="relative flex flex-1 min-h-0 items-center justify-center p-5">
        {mode === "side" && !overlayHintSrc ? (
          <div className="grid h-full w-full max-w-[1120px] grid-cols-2 gap-3">
            <div className="relative h-full w-full overflow-hidden rounded-lg bg-[#080807] outline outline-1 -outline-offset-1 outline-white/10 shadow-[0_24px_70px_rgba(0,0,0,0.65)]">
              <img
                ref={leftImgRef}
                src={leftSrc}
                alt="Before"
                className="absolute inset-0 h-full w-full object-contain pointer-events-none"
              />
              <div className="pointer-events-none absolute top-3 left-3 rounded-md border border-white/10 bg-[#0a0a09]/75 px-2.5 py-1 text-[10.5px] font-medium tracking-[0.08em] uppercase text-[#e6e1d7] backdrop-blur-md whitespace-nowrap">
                {leftLabel}
              </div>
            </div>
            <div className="relative h-full w-full overflow-hidden rounded-lg bg-[#080807] outline outline-1 -outline-offset-1 outline-white/10 shadow-[0_24px_70px_rgba(0,0,0,0.65)]">
              <img
                ref={rightImgRef}
                src={activeRight}
                alt="After"
                className="absolute inset-0 h-full w-full object-contain pointer-events-none"
              />
              <div className="pointer-events-none absolute top-3 right-3 rounded-md border border-[#dfa958]/30 bg-[#0a0a09]/75 px-2.5 py-1 text-[10.5px] font-medium tracking-[0.08em] uppercase text-[#dfa958] backdrop-blur-md whitespace-nowrap">
                {rightLabel}
              </div>
            </div>
          </div>
        ) : (
        <div
          ref={stageRef}
          onDoubleClick={() => mode === "split" && setSplit(50)}
          onMouseDown={(e) => {
            if (mode !== "split") return;
            draggingRef.current = true;
            const rect = stageRef.current.getBoundingClientRect();
            setSplit(Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100)));
          }}
          className={`relative h-full w-full max-w-[920px] overflow-hidden rounded-lg bg-[#080807] select-none outline outline-1 -outline-offset-1 outline-white/10 shadow-[0_24px_70px_rgba(0,0,0,0.65)] ${
            mode === "split" ? "cursor-ew-resize" : "cursor-default"
          }`}
        >
          <img
            ref={leftImgRef}
            src={overlayHintSrc || leftSrc}
            alt="Before"
            onLoad={() => mode === "diff" && renderDiff()}
            className="absolute inset-0 h-full w-full object-contain pointer-events-none"
          />

          {!overlayHintSrc && (
            <div
              className="absolute inset-0 overflow-hidden"
              style={{
                display: mode === "diff" && !peeking ? "none" : "block",
                clipPath: mode === "split" ? `inset(0 0 0 ${effSplit}%)` : "none",
                opacity: mode === "overlay" ? (peeking ? 0 : opacity / 100) : 1,
              }}
            >
              <img
                ref={rightImgRef}
                src={activeRight}
                alt="After"
                onLoad={() => mode === "diff" && renderDiff()}
                className="absolute inset-0 h-full w-full object-contain pointer-events-none"
              />
            </div>
          )}

          <canvas
            ref={canvasRef}
            className="absolute inset-0 h-full w-full object-contain pointer-events-none"
            style={{ display: mode === "diff" && !peeking && !overlayHintSrc ? "block" : "none" }}
          />

          {/* Precision Split Curtain */}
          {mode === "split" && !overlayHintSrc && (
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
          <div className="pointer-events-none absolute top-3 left-3 rounded-md border border-white/10 bg-[#0a0a09]/75 px-2.5 py-1 text-[10.5px] font-medium tracking-[0.08em] uppercase text-[#e6e1d7] backdrop-blur-md whitespace-nowrap">
            {overlayHintSrc ? "Mask Preview" : leftLabel}
          </div>
          {!overlayHintSrc && (
            <div className="pointer-events-none absolute top-3 right-3 rounded-md border border-[#dfa958]/30 bg-[#0a0a09]/75 px-2.5 py-1 text-[10.5px] font-medium tracking-[0.08em] uppercase text-[#dfa958] backdrop-blur-md whitespace-nowrap">
              {rightLabel}
            </div>
          )}
        </div>
        )}
      </div>

      {/* Calibrated Floating Bottom Darkroom HUD */}
      <div className="shrink-0 border-t border-white/[0.07] bg-[#10100f]/95 px-4 py-2">
        <div className="mx-auto flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-1.5">
            {toolbarLeft}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Mode Segmented Control */}
            <div className="flex items-center rounded-lg border border-white/[0.08] bg-[#0a0a09] p-0.5">
              {[
                ["split", "Split"],
                ["side", "2-Up"],
                ["overlay", "Overlay"],
                ["diff", "Diff"],
              ].map(([k, lbl]) => (
                <button
                  key={k}
                  onClick={() => setMode(k)}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,color] duration-150 ${
                    mode === k
                      ? "bg-[#242320] text-[#f5f1e8]"
                      : "text-[#8e897f] hover:text-[#f5f1e8]"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            {mode === "diff" && (
              <div className="flex items-center gap-2.5 rounded-lg border border-white/[0.08] bg-[#161614] px-2.5 py-1 text-[11px] text-[#a49f94]">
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
                {diffStats && (
                  <span className="font-mono-num text-[#dfa958] whitespace-nowrap">{diffStats}</span>
                )}
              </div>
            )}

            {mode === "overlay" && (
              <div className="flex items-center gap-2 rounded-lg border border-white/[0.08] bg-[#161614] px-2.5 py-1 text-[11px] text-[#a49f94]">
                <span className="whitespace-nowrap">Blend</span>
                <span className="font-mono-num text-[#f5f1e8] whitespace-nowrap">{opacity}%</span>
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

            <button
              onMouseDown={() => setPeeking(true)}
              onMouseUp={() => setPeeking(false)}
              onMouseLeave={() => setPeeking(false)}
              className="flex items-center gap-1.5 rounded-lg border border-white/[0.09] bg-[#171715] px-2.5 py-1 text-[11px] font-medium text-[#d8d3c8] hover:bg-[#21201d] enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
              title="Hold Spacebar to peek original"
            >
              <Eye className="h-3.5 w-3.5 text-[#a49f94]" />
              <span>Peek</span>
            </button>

            {toolbarRight}
          </div>
        </div>
      </div>
    </div>
  );
}
