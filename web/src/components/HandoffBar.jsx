import React from "react";
import { ArrowRight, Camera, Expand, Sparkles, Wand2 } from "lucide-react";

const DESTS = [
  { id: "portrait", label: "Portrait Ref", Icon: Camera },
  { id: "edit", label: "AI Edit", Icon: Wand2 },
  { id: "expand", label: "Expand", Icon: Expand },
  { id: "skin", label: "Retouch", Icon: Sparkles },
];

export default function HandoffBar({ currentTab, onSend }) {
  const items = DESTS.filter((d) => d.id !== currentTab);
  return (
    <div className="flex items-center gap-1">
      <span className="mr-0.5 hidden 2xl:inline text-[10px] font-semibold uppercase tracking-[0.12em] text-[#7a756c] whitespace-nowrap">
        Send to
      </span>
      {items.map(({ id, label, Icon }) => (
        <button
          key={id}
          type="button"
          onClick={() => onSend(id)}
          title={`Send active image to ${label}`}
          className="flex items-center gap-1 rounded-lg border border-white/[0.1] bg-[#181816] px-2 py-1 text-[11px] font-medium text-[#e6e1d7] hover:border-[#dfa958]/55 hover:text-[#dfa958] enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[border-color,color,transform] duration-150"
        >
          <Icon className="h-3 w-3 text-[#dfa958]" />
          <span>{label}</span>
          <ArrowRight className="h-2.5 w-2.5 opacity-70" />
        </button>
      ))}
    </div>
  );
}
