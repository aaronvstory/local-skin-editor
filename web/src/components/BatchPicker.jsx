import React from "react";
import { Layers } from "lucide-react";

// Pick several looks x intensities; one Enhance click runs every combination into Takes.
// "Current" = the dials as they are now. The Realism strength is shared by all runs.
const chip = (on) =>
  `truncate rounded-md border px-2 py-1 text-[11px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,border-color,color] duration-150 ${
    on ? "border-[#dfa958]/50 bg-[#dfa958]/14 text-[#f3d49e]" : "border-white/[0.08] bg-[#171715] text-[#a8a296] hover:text-[#d8d3c8]"
  }`;

export const BATCH_MODES = [
  ["standard", "Standard"],
  ["heavy", "Heavy"],
];

export default function BatchPicker({ looks, selLooks, selModes, onToggleLook, onToggleMode }) {
  const n = selLooks.size * selModes.size;
  return (
    <div data-testid="batch-picker" className="mb-2.5 rounded-lg border border-white/[0.08] bg-[#0e0e0d] p-2.5">
      <div className="mb-1.5 flex items-center justify-between">
        <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296] whitespace-nowrap">
          <Layers className="h-3 w-3 text-[#dfa958]" />
          <span>Batch</span>
        </span>
        <span className="font-mono-num text-[10.5px] text-[#cbc5b8] whitespace-nowrap">
          {n} {n === 1 ? "take" : "takes"}
        </span>
      </div>
      <div className="grid grid-cols-2 gap-1">
        {[["current", "Current"], ...looks.map((l) => [l.key, l.label])].map(([k, lbl]) => (
          <button key={k} type="button" onClick={() => onToggleLook(k)} className={chip(selLooks.has(k))}>
            {lbl}
          </button>
        ))}
      </div>
      <div className="mt-1 grid grid-cols-2 gap-1">
        {BATCH_MODES.map(([k, lbl]) => (
          <button key={k} type="button" onClick={() => onToggleMode(k)} className={chip(selModes.has(k))}>
            {lbl}
          </button>
        ))}
      </div>
    </div>
  );
}
