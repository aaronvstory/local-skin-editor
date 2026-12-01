import React from "react";
import { ArrowLeftRight, FolderOpen, Save, X } from "lucide-react";
import CompareCanvas from "./CompareCanvas.jsx";

export default function GalleryCompareModal({
  itemA,
  itemB,
  onSwap,
  onClose,
  onSaveItem,
  onSaveItemToFolder,
}) {
  if (!itemA || !itemB) return null;

  return (
    <div className="fixed inset-0 z-50 flex flex-col bg-[#080807]/96 backdrop-blur-md animate-stage-enter">
      <div className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-white/[0.08] bg-[#121211] px-4">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="rounded bg-[#dfa958]/16 px-2 py-0.5 text-[11px] font-semibold text-[#dfa958] whitespace-nowrap">
            Strip Compare
          </span>
          <span className="truncate text-[12.5px] font-medium text-[#f5f1e8]">
            {itemA.label || itemA.name}
          </span>
          <span className="text-[11px] text-[#6b675f]">vs</span>
          <span className="truncate text-[12.5px] font-medium text-[#f1d5a5]">
            {itemB.label || itemB.name}
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onSwap}
            className="flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-[#171715] px-2.5 py-1 text-[11.5px] font-medium text-[#e6e1d7] hover:border-[#dfa958]/50 hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
          >
            <ArrowLeftRight className="h-3.5 w-3.5" />
            <span>Swap A / B</span>
          </button>
          <button
            type="button"
            onClick={() => onSaveItem(itemB)}
            className="flex items-center gap-1.5 rounded-lg bg-[#f5f1e8] px-3 py-1 text-[11.5px] font-semibold text-[#0d0d0c] hover:bg-white whitespace-nowrap cursor-pointer"
          >
            <Save className="h-3.5 w-3.5" />
            <span>Save B</span>
          </button>
          <button
            type="button"
            onClick={() => onSaveItemToFolder(itemB)}
            title="Save B to chosen folder..."
            className="flex items-center gap-1 rounded-lg border border-white/[0.1] bg-[#171715] px-2.5 py-1 text-[11.5px] font-medium text-[#e6e1d7] hover:border-white/25 whitespace-nowrap cursor-pointer"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            <span>Folder...</span>
          </button>
          <button
            type="button"
            onClick={onClose}
            className="flex h-7 w-7 items-center justify-center rounded-lg border border-white/[0.1] bg-[#171715] text-[#a49f94] hover:text-white cursor-pointer"
            title="Close comparison (Esc)"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="flex flex-1 min-h-0 flex-col">
        <CompareCanvas
          leftSrc={itemA.uri}
          rightSrc={itemB.uri}
          leftLabel={`A · ${itemA.label || itemA.name}`}
          rightLabel={`B · ${itemB.label || itemB.name}`}
          toolbarLeft={
            <span className="text-[11px] text-[#8e897f] whitespace-nowrap">
              Drag split line · Hold Space to peek A · Press D for 4x pixel diff
            </span>
          }
        />
      </div>
    </div>
  );
}
