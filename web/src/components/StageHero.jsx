import React from "react";
import { ImagePlus, Sparkles, Upload } from "lucide-react";

/**
 * Shared empty-state darkroom hero used across Generate, AI Edit, Expand, and Skin Retouch.
 * Fixed slot heights ensure switching tabs produces zero vertical headline shift.
 */
export default function StageHero({
  icon,
  titleLead,
  titleAccent,
  description,
  primaryLabel,
  onPrimary,
  activePhoto,
  onUseActivePhoto,
  demoAvailable,
  onLoadDemo,
  specs = [],
}) {
  return (
    <div className="darkroom-grid relative flex flex-1 flex-col items-center justify-center p-8 animate-stage-enter">
      {/* Optical Corner Viewfinder Reticles */}
      <div className="pointer-events-none absolute inset-8">
        <div className="absolute top-0 left-0 h-5 w-5 border-t border-l border-white/15" />
        <div className="absolute top-0 right-0 h-5 w-5 border-t border-r border-white/15" />
        <div className="absolute bottom-0 left-0 h-5 w-5 border-b border-l border-white/15" />
        <div className="absolute bottom-0 right-0 h-5 w-5 border-b border-r border-white/15" />
      </div>

      {/* Fixed-height centered editorial block: identical top/bottom geometry across all 4 tabs */}
      <div className="relative z-10 flex w-full max-w-[520px] flex-col items-center text-center">
        <div className="mb-4 flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-[#dfa958]/35 bg-[#171614] text-[#dfa958] shadow-[inset_0_1px_0_rgba(255,250,240,0.08),0_8px_24px_rgba(0,0,0,0.45)]">
          {icon}
        </div>

        <h1 className="font-editorial m-0 flex h-[48px] items-center justify-center text-[40px] leading-none tracking-[-0.015em] text-[#f5f1e8] whitespace-nowrap">
          <span>{titleLead}&nbsp;</span>
          <span className="italic text-[#dfa958]">{titleAccent}</span>
        </h1>

        <p className="mt-3 mb-0 flex h-[42px] max-w-[440px] items-start justify-center text-[13px] leading-[1.55] text-[#c7c1b4]">
          {description}
        </p>

        <div className="mt-5 flex min-h-[38px] flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            onClick={onPrimary}
            className="flex items-center gap-2 rounded-lg bg-[#f5f1e8] px-4 py-2 text-[12.5px] font-semibold text-[#0d0d0c] shadow-[0_6px_20px_rgba(0,0,0,0.35)] hover:bg-white enabled:active:scale-[0.97] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>{primaryLabel}</span>
          </button>

          {activePhoto && (
            <button
              type="button"
              onClick={onUseActivePhoto}
              className="flex items-center gap-1.5 rounded-lg border border-[#dfa958]/40 bg-[#dfa958]/10 px-3.5 py-2 text-[12.5px] font-medium text-[#f1d5a5] hover:bg-[#dfa958]/18 enabled:active:scale-[0.97] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
            >
              <ImagePlus className="h-3.5 w-3.5 text-[#dfa958]" />
              <span>Use Active Photo</span>
            </button>
          )}

          {demoAvailable && (
            <button
              type="button"
              onClick={onLoadDemo}
              className="flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#171715] px-3.5 py-2 text-[12.5px] font-medium text-[#e6e1d7] hover:border-[#dfa958]/50 hover:text-[#dfa958] enabled:active:scale-[0.97] whitespace-nowrap cursor-pointer transition-[border-color,color,transform] duration-150"
            >
              <Sparkles className="h-3.5 w-3.5 text-[#dfa958]" />
              <span>Try Demo Portrait</span>
            </button>
          )}
        </div>

        <div className="mt-7 flex h-[36px] w-full flex-wrap items-center justify-center gap-x-3.5 gap-y-1 border-t border-white/[0.08] pt-3.5 text-[11px] text-[#a8a296]">
          {specs.map((item, idx) => (
            <React.Fragment key={item}>
              {idx > 0 && <span aria-hidden="true">·</span>}
              <span className="whitespace-nowrap">{item}</span>
            </React.Fragment>
          ))}
        </div>
      </div>
    </div>
  );
}
