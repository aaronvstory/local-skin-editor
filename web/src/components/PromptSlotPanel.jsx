import React from "react";
import { Check, RotateCcw, Save, Shuffle } from "lucide-react";

const WILDCARD_RE = /\{[^{}]*\|[^{}]*\}/;

export default function PromptSlotPanel({
  label,
  slots,
  activeSlot,
  onSelectSlot,
  titleValue,
  onChangeTitle,
  promptValue,
  onChangePrompt,
  dirty,
  saving,
  justSaved,
  onSave,
  onResetSlot,
  placeholder,
  lastPicks = [],
}) {
  const hasWildcards = WILDCARD_RE.test(promptValue || "");

  return (
    <div className="flex flex-col gap-2.5 p-4">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c] whitespace-nowrap">
          {label}
        </span>
        <div className="flex items-center gap-1.5">
          {hasWildcards && (
            <span
              className="flex items-center gap-1 rounded bg-[#dfa958]/14 px-1.5 py-0.5 text-[9.5px] font-medium text-[#dfa958] whitespace-nowrap"
              title="Brace groups like {a|b|c} pick a random option each run"
            >
              <Shuffle className="h-2.5 w-2.5" />
              <span>Wildcards</span>
            </span>
          )}
          <button
            type="button"
            onClick={onResetSlot}
            title="Reset this slot to default selfie-gen-ultimate prompt"
            className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-[#7a756c] hover:bg-white/[0.06] hover:text-[#e6e1d7] whitespace-nowrap cursor-pointer"
          >
            <RotateCcw className="h-2.5 w-2.5" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {/* 10-slot selector grid (5 x 2) */}
      <div className="grid grid-cols-5 gap-1">
        {(slots || []).map((s) => {
          const active = s.slot === activeSlot;
          return (
            <button
              key={s.slot}
              type="button"
              onClick={() => onSelectSlot(s.slot)}
              title={`${s.slot}. ${s.title}`}
              className={`rounded-md border py-1 text-center font-mono-num text-[11px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,border-color,color] duration-150 ${
                active
                  ? "border-[#dfa958]/65 bg-[#dfa958]/16 text-[#f5f1e8]"
                  : "border-white/[0.07] bg-[#171715] text-[#8e897f] hover:border-white/[0.15] hover:text-[#e6e1d7]"
              }`}
            >
              {s.slot}
            </button>
          );
        })}
      </div>

      {/* Editable slot title + Save button */}
      <div className="flex items-center gap-1.5">
        <input
          type="text"
          value={titleValue}
          onChange={(e) => onChangeTitle(e.target.value)}
          placeholder={`Slot ${activeSlot} label`}
          className="min-w-0 flex-1 rounded-lg border border-white/[0.09] bg-[#171715] px-2.5 py-1.5 text-[11.5px] font-medium text-[#f5f1e8] placeholder:text-[#6b675f] focus:border-[#dfa958]/60 focus:outline-none"
        />
        <button
          type="button"
          onClick={onSave}
          disabled={saving}
          title="Save changes to this prompt slot"
          className={`flex shrink-0 items-center gap-1 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,border-color,color] duration-150 ${
            justSaved
              ? "border-[#5ec28d]/50 bg-[#5ec28d]/15 text-[#5ec28d]"
              : dirty
                ? "border-[#dfa958]/60 bg-[#dfa958]/16 text-[#f1d5a5] hover:bg-[#dfa958]/24"
                : "border-white/[0.09] bg-[#171715] text-[#a49f94] hover:border-white/[0.18] hover:text-[#f5f1e8]"
          }`}
        >
          {justSaved ? <Check className="h-3 w-3" /> : <Save className="h-3 w-3" />}
          <span>{justSaved ? "Saved" : "Save"}</span>
        </button>
      </div>

      {/* Editable prompt body */}
      <textarea
        value={promptValue}
        onChange={(e) => onChangePrompt(e.target.value)}
        rows={7}
        placeholder={placeholder}
        className="studio-scroll w-full resize-y rounded-lg border border-white/[0.09] bg-[#0e0e0d] p-2.5 text-[11.5px] leading-relaxed text-[#e6e1d7] placeholder:text-[#6b675f] focus:border-[#dfa958]/60 focus:outline-none"
      />

      {lastPicks && lastPicks.length > 0 && (
        <div className="rounded-md border border-white/[0.06] bg-[#0e0e0d] px-2.5 py-1.5 text-[10.5px] text-[#9e998e]">
          <span className="font-semibold text-[#dfa958]">Rolled: </span>
          <span>{lastPicks.join(" · ")}</span>
        </div>
      )}
    </div>
  );
}
