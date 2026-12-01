import React, { useState } from "react";
import { ChevronDown, ChevronRight, Shield } from "lucide-react";

// Where the new skin texture goes. A lit pill = that area GETS texture. The engine still takes a
// "locked" (= keep unchanged) set, so this component only inverts the meaning for the reader.
// Keys are the engine's BiSeNet keys (engine/skin_pipeline.py BISENET_CLASSES).
const SKIN_AREAS = [
  { label: "Face skin", keys: ["skin"] },
  { label: "Neck", keys: ["neck"] },
  { label: "Nose", keys: ["nose"] },
  { label: "Lips", keys: ["u_lip", "l_lip"] },
  { label: "Left ear", keys: ["l_ear"] },
  { label: "Right ear", keys: ["r_ear"] },
];
const SKIN_KEYS = new Set(SKIN_AREAS.flatMap((a) => a.keys));

const PRESETS = [
  { label: "Skin + nose + ears", gets: ["skin", "neck", "nose", "l_ear", "r_ear"] },
  { label: "Skin + neck only", gets: ["skin", "neck"] },
];

const pillCls = (on) =>
  `truncate rounded-md border px-2 py-1 text-left text-[11px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,border-color,color] duration-150 ${
    on
      ? "border-[#dfa958]/45 bg-[#dfa958]/14 text-[#f3d49e]"
      : "border-white/[0.07] bg-[#171715] text-[#a8a296] hover:text-[#d8d3c8]"
  }`;

export default function RegionPicker({ classes = [], locked, onChange, onHover, onHoverEnd, disabled = false }) {
  const [moreOpen, setMoreOpen] = useState(false);
  const allKeys = classes.map((c) => c.key);
  const gets = (keys) => keys.every((k) => !locked.has(k));
  const toggle = (keys) => {
    const next = new Set(locked);
    const turnOn = !gets(keys);
    for (const k of keys) {
      if (turnOn) next.delete(k);
      else next.add(k);
    }
    onChange(next);
  };
  // Until the engine lists its classes, a preset would build an empty lock set (= texture everywhere).
  const ready = allKeys.length > 0 && !disabled;
  const applyPreset = (p) => ready && onChange(new Set(allKeys.filter((k) => !p.gets.includes(k))));
  const presetActive = (p) => allKeys.length > 0 && allKeys.every((k) => locked.has(k) === !p.gets.includes(k));
  const extras = classes.filter((c) => !SKIN_KEYS.has(c.key));
  const count = SKIN_AREAS.filter((a) => gets(a.keys)).length + extras.filter((c) => !locked.has(c.key)).length;

  const hoverProps = (key) => ({ onMouseEnter: () => onHover?.(key), onMouseLeave: () => onHoverEnd?.() });

  return (
    <div className="p-4">
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296] whitespace-nowrap">
          <Shield className="h-3 w-3 text-[#dfa958]" />
          <span>Texture goes on</span>
        </span>
        <span className="font-mono-num text-[10.5px] text-[#cbc5b8] whitespace-nowrap">
          {count} {count === 1 ? "area" : "areas"}
        </span>
      </div>

      <div className="mt-2.5 grid grid-cols-2 gap-1.5">
        {PRESETS.map((p) => (
          <button
            key={p.label}
            type="button"
            onClick={() => applyPreset(p)}
            disabled={!ready}
            className={`truncate disabled:opacity-40 rounded-md border px-2 py-1.5 text-[11px] font-medium whitespace-nowrap cursor-pointer ${
              presetActive(p)
                ? "border-[#dfa958]/50 bg-[#dfa958]/10 text-[#f5dca8]"
                : "border-white/[0.08] bg-[#171715] text-[#d8d3c8] hover:border-white/[0.16]"
            }`}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="mt-2 grid grid-cols-2 gap-1">
        {SKIN_AREAS.map((a) => (
          <button key={a.label} type="button" disabled={!ready} onClick={() => toggle(a.keys)} className={`${pillCls(ready && gets(a.keys))} disabled:opacity-40`} {...hoverProps(a.keys[0])}>
            {a.label}
          </button>
        ))}
      </div>

      <button
        type="button"
        onClick={() => setMoreOpen((v) => !v)}
        className="mt-2 flex w-full items-center justify-between rounded-md border border-white/[0.06] bg-[#0e0e0d] px-2.5 py-1.5 text-[11px] font-medium text-[#cbc5b8] hover:text-[#f5f1e8] cursor-pointer"
      >
        <span className="truncate whitespace-nowrap">More areas · usually left as is</span>
        {moreOpen ? <ChevronDown className="h-3.5 w-3.5 shrink-0" /> : <ChevronRight className="h-3.5 w-3.5 shrink-0" />}
      </button>

      {moreOpen && (
        <div className="mt-2 grid grid-cols-2 gap-1">
          {extras.map((c) => (
            <button key={c.key} type="button" disabled={!ready} onClick={() => toggle([c.key])} title={c.label} className={`${pillCls(!locked.has(c.key))} disabled:opacity-40`} {...hoverProps(c.key)}>
              {c.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
