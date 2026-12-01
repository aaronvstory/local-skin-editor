import React from "react";

// Left rail of Skin takes. Click a take to open it (original vs take).
// "vs" on another take compares the two takes directly (open take = A, left; that take = B, right).
export const takeTitle = (t) => t.lookLabel || "Custom";
export const takeSub = (t) => `${t.mode === "heavy" ? "Heavy" : "Std"} ${Number(t.realism ?? 1.3).toFixed(1)}`;

export default function TakesRail({ takes, activeId, compareId, onSelect, onCompare }) {
  if (!takes.length) return null;
  return (
    <aside className="studio-scroll flex w-[84px] shrink-0 flex-col gap-2 overflow-y-auto border-r border-white/[0.07] bg-[#10100f] p-2">
      <div className="pt-1 text-center text-[9.5px] font-semibold uppercase tracking-[0.14em] text-[#969084] whitespace-nowrap">
        Takes
      </div>
      {takes.map((t) => {
        const active = t.job_id === activeId;
        const isB = t.job_id === compareId;
        return (
          <div
            key={t.job_id}
            data-testid="take"
            className={`relative overflow-hidden rounded-md border transition-[border-color] duration-150 ${
              active ? "border-[#dfa958]" : isB ? "border-[#8fb8e8]" : "border-white/[0.08] hover:border-white/25"
            }`}
          >
            <button type="button" onClick={() => onSelect(t)} className="block w-full text-left cursor-pointer" title={`${takeTitle(t)} · ${takeSub(t)}`}>
              <img src={t.face_uri} alt="Take" className="h-16 w-full object-cover" />
              <div className="bg-[#171715] px-1.5 py-0.5">
                <div className="truncate text-[9.5px] font-medium text-[#e6e1d7]">{takeTitle(t)}</div>
                <div className="truncate font-mono-num text-[9px] text-[#a8a296]">{takeSub(t)}</div>
              </div>
            </button>
            {compareId && (active || isB) && (
              <span
                className={`pointer-events-none absolute top-1 left-1 rounded px-1 text-[9px] font-bold ${
                  active ? "bg-[#dfa958] text-[#0a0a09]" : "bg-[#8fb8e8] text-[#0a0a09]"
                }`}
              >
                {active ? "A" : "B"}
              </span>
            )}
            {activeId && !active && (
              <button
                type="button"
                onClick={() => onCompare(isB ? null : t)}
                title={isB ? "Stop comparing" : "Compare with the open take"}
                className={`absolute top-1 right-1 rounded px-1 text-[9px] font-semibold cursor-pointer ${
                  isB ? "bg-[#8fb8e8] text-[#0a0a09]" : "bg-[#0a0a09]/80 text-[#e6e1d7] hover:text-[#8fb8e8]"
                }`}
              >
                {isB ? "×" : "vs"}
              </button>
            )}
          </div>
        );
      })}
    </aside>
  );
}
