import React, { useEffect, useState } from "react";

const MODE_HEADLINES = {
  portrait: "Generating Portrait",
  edit: "Applying AI Edit",
  expand: "Expanding Canvas",
  skin: "Synthesizing Natural Skin",
};

export default function GenerationOverlay({
  active,
  mode = "skin",
  progress = { stage: "", pct: 0, detail: "" },
  modelLabel = "FLUX.2 klein 4B",
  badges = [],
}) {
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    if (!active) {
      setElapsedSec(0);
      return undefined;
    }
    const start = performance.now();
    const id = setInterval(() => {
      setElapsedSec((performance.now() - start) / 1000);
    }, 100);
    return () => clearInterval(id);
  }, [active]);

  if (!active) return null;

  const pct = Math.max(4, Math.min(100, Math.round(Number(progress?.pct || 0))));
  const radius = 23;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - pct / 100);
  const headline = MODE_HEADLINES[mode] || "Processing Locally";

  return (
    <div
      className="pointer-events-none absolute inset-0 z-30 flex flex-col items-center justify-center overflow-hidden bg-[#080807]/60 backdrop-blur-[3px] animate-stage-enter"
      role="status"
      aria-live="polite"
    >
      {/* Optical sweeping laser scanline across the active darkroom stage */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        <div
          className="animate-scan-sweep absolute left-0 right-0 h-[140px]"
          style={{
            background:
              "linear-gradient(180deg, rgba(223,169,88,0) 0%, rgba(223,169,88,0.09) 46%, rgba(245,241,232,0.42) 50%, rgba(223,169,88,0.12) 54%, rgba(223,169,88,0) 100%)",
          }}
        >
          <div className="absolute top-1/2 left-0 right-0 h-[1.5px] -translate-y-1/2 bg-gradient-to-r from-transparent via-[#dfa958] to-transparent shadow-[0_0_22px_rgba(223,169,88,0.9)]" />
        </div>
      </div>

      {/* Breathing optical viewfinder corner reticles */}
      <div className="animate-ambient-pulse pointer-events-none absolute inset-7">
        <div className="absolute top-0 left-0 h-7 w-7 border-t-2 border-l-2 border-[#dfa958]/70 rounded-tl-sm" />
        <div className="absolute top-0 right-0 h-7 w-7 border-t-2 border-r-2 border-[#dfa958]/70 rounded-tr-sm" />
        <div className="absolute bottom-0 left-0 h-7 w-7 border-b-2 border-l-2 border-[#dfa958]/70 rounded-bl-sm" />
        <div className="absolute bottom-0 right-0 h-7 w-7 border-b-2 border-r-2 border-[#dfa958]/70 rounded-br-sm" />
      </div>

      {/* Center floating frosted-glass telemetry capsule */}
      <div className="relative z-10 w-[min(390px,calc(100%-36px))] rounded-2xl border border-[#dfa958]/30 bg-[#121210]/90 p-5 shadow-[0_28px_80px_rgba(0,0,0,0.85),inset_0_1px_0_rgba(255,250,240,0.08)] backdrop-blur-xl">
        <div className="flex items-center gap-4">
          {/* Orbital Precision Progress Ring */}
          <div className="relative flex h-14 w-14 shrink-0 items-center justify-center">
            <svg className="animate-orbit-spin absolute inset-0 h-14 w-14" viewBox="0 0 56 56" fill="none">
              <circle
                cx="28"
                cy="28"
                r="26"
                stroke="rgba(223,169,88,0.28)"
                strokeWidth="1"
                strokeDasharray="18 32 8 32"
                strokeLinecap="round"
              />
            </svg>
            <svg className="h-14 w-14 -rotate-90" viewBox="0 0 56 56" fill="none">
              <circle cx="28" cy="28" r={radius} stroke="rgba(255,250,240,0.09)" strokeWidth="2.6" />
              <circle
                cx="28"
                cy="28"
                r={radius}
                stroke="#dfa958"
                strokeWidth="2.8"
                strokeLinecap="round"
                strokeDasharray={circumference}
                strokeDashoffset={dashOffset}
                style={{ transition: "stroke-dashoffset 260ms cubic-bezier(0.2, 0.8, 0.2, 1)" }}
              />
            </svg>
            <span className="absolute font-mono-num text-[11.5px] font-semibold text-[#f5f1e8]">
              {pct}%
            </span>
          </div>

          <div className="min-w-0 flex-1">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13.5px] font-semibold tracking-[-0.01em] text-[#f5f1e8] truncate">
                {headline}
              </span>
              <span className="font-mono-num text-[11px] text-[#dfa958] whitespace-nowrap">
                {elapsedSec.toFixed(1)}s
              </span>
            </div>
            <div className="mt-1 truncate text-[11.5px] text-[#cbc5b8]">
              {progress?.detail || "Warming local GPU pipeline..."}
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono-num text-[10px] text-[#d8d3c8] whitespace-nowrap">
                {modelLabel}
              </span>
              {badges.map((b) => (
                <span
                  key={b}
                  className="rounded border border-[#dfa958]/30 bg-[#dfa958]/10 px-1.5 py-0.5 font-mono-num text-[9.5px] text-[#f1d5a5] whitespace-nowrap"
                >
                  {b}
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Shimmering darkroom progress rail */}
        <div className="relative mt-4 h-1 overflow-hidden rounded-full bg-white/[0.08]">
          <div
            className="relative h-full overflow-hidden rounded-full bg-gradient-to-r from-[#b88437] via-[#dfa958] to-[#f4d299]"
            style={{
              width: `${pct}%`,
              transition: "width 280ms cubic-bezier(0.2, 0.8, 0.2, 1)",
            }}
          >
            <div className="animate-shimmer-slide absolute inset-y-0 w-1/2 bg-gradient-to-r from-transparent via-white/60 to-transparent" />
          </div>
        </div>
      </div>
    </div>
  );
}
