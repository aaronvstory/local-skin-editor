import React, { useEffect, useRef, useState } from "react";

export default function CompareCanvas({
  leftSrc,
  rightSrc,
  leftLabel = "BEFORE",
  rightLabel = "AFTER",
  overlayHintSrc = null,
  aspectClass = "aspect-square max-w-[740px]",
}) {
  const [mode, setMode] = useState("split"); // split | diff | overlay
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
    const w = Math.min(880, l.naturalWidth);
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
        o[i] = Math.min(255, v * 1.6);
        o[i + 1] = Math.min(255, Math.max(0, (v - 75) * 1.6));
        o[i + 2] = Math.min(255, Math.max(0, 140 - Math.abs(v - 90) * 1.6));
        o[i + 3] = 255;
      } else {
        o[i] = Math.min(255, dr * gain);
        o[i + 1] = Math.min(255, dg * gain);
        o[i + 2] = Math.min(255, db * gain);
        o[i + 3] = 255;
      }
    }
    ctx.putImageData(out, 0, 0);
    setDiffStats(`Mean Δ ${(sum / (w * h)).toFixed(1)} · Max Δ ${Math.round(maxD)}`);
  };

  useEffect(() => {
    if (mode === "diff") {
      const t = setTimeout(renderDiff, 40);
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

  return (
    <div className="flex flex-col gap-3 w-full">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#272733] bg-[#17171e] px-3 py-2">
        <div className="flex flex-wrap items-center gap-1.5">
          {[
            ["split", "Split Curtain"],
            ["diff", "Difference"],
            ["overlay", "Overlay"],
          ].map(([k, lbl]) => (
            <button
              key={k}
              onClick={() => setMode(k)}
              className={`rounded-lg border px-2.5 py-1 text-xs font-semibold whitespace-nowrap cursor-pointer transition ${
                mode === k
                  ? k === "diff"
                    ? "border-violet-400 bg-violet-600 text-white"
                    : "border-blue-400 bg-blue-600 text-white"
                  : "border-[#272733] bg-[#111116] text-zinc-400 hover:text-white"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-400">
          {mode === "diff" && (
            <>
              <label className="flex items-center gap-1.5 whitespace-nowrap">
                <span>Gain</span>
                <b className="text-zinc-100 tabular-nums">{gain.toFixed(1)}x</b>
                <input
                  type="range"
                  min="1"
                  max="8"
                  step="0.5"
                  value={gain}
                  onChange={(e) => setGain(Number(e.target.value))}
                  className="w-24"
                />
              </label>
              <label className="flex items-center gap-1 cursor-pointer whitespace-nowrap">
                <input type="checkbox" checked={heatmap} onChange={(e) => setHeatmap(e.target.checked)} />
                <span>Heatmap</span>
              </label>
              {diffStats && <span className="text-violet-300 font-semibold whitespace-nowrap">{diffStats}</span>}
            </>
          )}
          {mode === "overlay" && (
            <label className="flex items-center gap-1.5 whitespace-nowrap">
              <span>After Opacity</span>
              <b className="text-zinc-100 tabular-nums">{opacity}%</b>
              <input
                type="range"
                min="0"
                max="100"
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-28"
              />
            </label>
          )}
          <button
            onMouseDown={() => setPeeking(true)}
            onMouseUp={() => setPeeking(false)}
            onMouseLeave={() => setPeeking(false)}
            className="rounded-lg border border-[#3b3b4c] bg-[#1e1e28] px-2.5 py-1 text-xs font-semibold text-zinc-200 hover:bg-[#272735] whitespace-nowrap cursor-pointer"
          >
            Hold Space: Peek Before
          </button>
        </div>
      </div>

      <div className="flex items-center justify-center rounded-xl border border-[#272733] bg-[#060608] p-2.5">
        <div
          ref={stageRef}
          onMouseDown={(e) => {
            if (mode !== "split") return;
            draggingRef.current = true;
            const rect = stageRef.current.getBoundingClientRect();
            setSplit(Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100)));
          }}
          className={`relative w-full ${aspectClass} overflow-hidden rounded-lg bg-[#09090c] select-none ${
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

          {mode === "split" && !overlayHintSrc && (
            <>
              <div
                className="absolute top-0 bottom-0 w-[2px] bg-white shadow-[0_0_10px_rgba(0,0,0,0.85)] pointer-events-none"
                style={{ left: `${effSplit}%`, transform: "translateX(-1px)" }}
              />
              <div
                className="absolute top-1/2 flex h-10 w-10 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-white text-xs font-extrabold text-zinc-900 shadow-xl pointer-events-none"
                style={{ left: `${effSplit}%` }}
              >
                &lt; &gt;
              </div>
            </>
          )}

          <div className="pointer-events-none absolute top-3 left-3 rounded-lg border border-white/15 bg-black/80 px-2.5 py-1 text-xs font-semibold text-blue-300 backdrop-blur">
            {overlayHintSrc ? "MASK PREVIEW" : leftLabel}
          </div>
          {!overlayHintSrc && (
            <div className="pointer-events-none absolute top-3 right-3 rounded-lg border border-white/15 bg-black/80 px-2.5 py-1 text-xs font-semibold text-emerald-300 backdrop-blur">
              {rightLabel}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
