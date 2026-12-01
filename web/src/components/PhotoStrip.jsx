import React, { useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Columns2,
  FolderOpen,
  ImagePlus,
  Save,
  Trash2,
  X,
} from "lucide-react";

// Card detail lines: what this image is, when it was made, how big it is.
const fmtTime = (ts) => {
  if (!ts) return "";
  const d = new Date(ts);
  const sameDay = d.toDateString() === new Date().toDateString();
  const hm = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
  return sameDay ? hm : `${d.toLocaleDateString([], { month: "short", day: "numeric" })} ${hm}`;
};
const fmtDims = (dims) => (dims ? String(dims).replace("x", "×") : "");
// Card line: time · size. GPU seconds and the rest live in the hover tooltip (a 136 px card fits ~22 chars).
const metaLine = (item, dims) => [fmtTime(item.createdAt), fmtDims(dims)].filter(Boolean).join(" · ");
const tooltip = (item, dims) =>
  [
    item.name,
    item.settings,
    item.createdAt ? `Created ${new Date(item.createdAt).toLocaleString()}` : "",
    dims ? `Size ${fmtDims(dims)} px` : "",
    item.seconds ? `GPU ${item.seconds}s` : "",
    item.identityCos != null ? `Identity match ${(item.identityCos * 100).toFixed(1)}%` : "",
    item.sourcePath,
  ]
    .filter(Boolean)
    .join("\n");

const KIND_BADGE = {
  source: { label: "Source", cls: "bg-white/10 text-[#e6e1d7]" },
  edit: { label: "AI Edit", cls: "bg-[#6aa8e8]/20 text-[#b7d9fb]" },
  expand: { label: "Expand", cls: "bg-[#a586e8]/20 text-[#d3c2fa]" },
  skin: { label: "Skin", cls: "bg-[#5ec28d]/20 text-[#a0e6bf]" },
};

export default function PhotoStrip({
  items = [],
  collapsed,
  onToggleCollapse,
  compareMode,
  compareIds = [],
  onToggleCompareMode,
  onToggleSelectCompare,
  onOpenCompareView,
  onLoadItem,
  onSaveItem,
  onSaveItemToFolder,
  onRemoveItem,
  onClearAll,
  onAddPhotos,
  onDropFiles,
  autoSave,
  onToggleAutoSave,
}) {
  const [dragging, setDragging] = useState(false);
  const [measured, setMeasured] = useState({}); // id -> "WxH" for sources (thumb = the full image)

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!dragging) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (e.dataTransfer.files?.length) onDropFiles(Array.from(e.dataTransfer.files));
      }}
      className={`shrink-0 border-t border-white/[0.08] bg-[#10100f] transition-[background-color,box-shadow] duration-150 ${
        dragging ? "ring-2 ring-inset ring-[#dfa958]/70 bg-[#171510]" : ""
      }`}
    >
      {/* Compact Header Rail */}
      <div className="flex h-9 items-center justify-between gap-2 px-3">
        <div className="flex items-center gap-2 min-w-0">
          <button
            type="button"
            onClick={onToggleCollapse}
            className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.12em] text-[#cbc5b8] hover:text-[#f5f1e8] whitespace-nowrap cursor-pointer"
          >
            {collapsed ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            <span>Studio Strip</span>
            <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono-num text-[10px] text-[#dfa958]">
              {items.length}
            </span>
          </button>

          <button
            type="button"
            onClick={onAddPhotos}
            className="flex items-center gap-1 rounded-md border border-white/[0.09] bg-[#171715] px-2 py-0.5 text-[11px] font-medium text-[#e6e1d7] hover:border-[#dfa958]/50 hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
          >
            <ImagePlus className="h-3 w-3" />
            <span>Add Photos</span>
          </button>

          <button
            type="button"
            onClick={onToggleCompareMode}
            disabled={items.length < 2}
            className={`flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-medium whitespace-nowrap cursor-pointer disabled:opacity-35 transition-colors ${
              compareMode
                ? "border-[#dfa958]/60 bg-[#dfa958]/16 text-[#f5d8a6]"
                : "border-white/[0.09] bg-[#171715] text-[#c8c3b8] hover:border-white/20"
            }`}
          >
            <Columns2 className="h-3 w-3" />
            <span>
              {compareMode ? `Select 2 (${compareIds.length}/2)` : "Compare Any 2"}
            </span>
          </button>

          {compareMode && compareIds.length === 2 && (
            <button
              type="button"
              onClick={onOpenCompareView}
              className="rounded-md bg-[#dfa958] px-2.5 py-0.5 text-[11px] font-semibold text-[#0d0d0c] hover:bg-[#e8bd78] whitespace-nowrap cursor-pointer"
            >
              Open Compare
            </button>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => onToggleAutoSave(!autoSave)}
            title="Automatically save every generated output right next to its source photo"
            className={`flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10.5px] font-medium whitespace-nowrap cursor-pointer transition-colors ${
              autoSave
                ? "border-[#5ec28d]/45 bg-[#5ec28d]/12 text-[#9be0b8]"
                : "border-white/[0.08] bg-[#171715] text-[#bdb7aa] hover:text-[#e6e1d7]"
            }`}
          >
            <Save className="h-3 w-3" />
            <span>Auto-save beside source: {autoSave ? "ON" : "OFF"}</span>
          </button>

          {items.length > 0 && (
            <button
              type="button"
              onClick={onClearAll}
              title="Clear studio strip"
              className="rounded-md border border-white/[0.07] bg-[#171715] px-1.5 py-0.5 text-[10.5px] text-[#a8a296] hover:text-red-300 cursor-pointer"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          )}
        </div>
      </div>

      {/* Horizontal Filmstrip */}
      {!collapsed && (
        <div className="studio-scroll flex h-[124px] items-center gap-2.5 overflow-x-auto border-t border-white/[0.06] px-3 py-2">
          {items.length === 0 ? (
            <div className="flex w-full items-center justify-center gap-2 text-[11.5px] text-[#969084]">
              <span>Drop photos here or click Add Photos. Every generated output lands here for instant loading, saving, or 2-up comparison.</span>
            </div>
          ) : (
            items.map((item) => {
              const badge = KIND_BADGE[item.kind] || KIND_BADGE.source;
              const cmpIdx = compareIds.indexOf(item.id);
              const isSelectedCmp = cmpIdx >= 0;
              const dims = item.dims || measured[item.id];
              return (
                <div
                  key={item.id}
                  onClick={() => {
                    if (compareMode) onToggleSelectCompare(item.id);
                    else onLoadItem(item);
                  }}
                  title={tooltip(item, dims)}
                  data-testid="strip-card"
                  className={`animate-thumb-pop group relative flex h-[106px] w-[136px] shrink-0 cursor-pointer flex-col overflow-hidden rounded-lg border bg-[#161614] transition-[border-color,transform] duration-150 hover:-translate-y-0.5 ${
                    isSelectedCmp
                      ? "border-[#dfa958] ring-1 ring-[#dfa958]/70"
                      : "border-white/[0.09] hover:border-white/30"
                  }`}
                >
                  <img
                    src={item.thumbUri || item.uri}
                    alt={item.name}
                    className="h-[62px] w-full object-cover"
                    onLoad={(e) => {
                      // Sources show the full image as the thumb, so its natural size is the photo size.
                      if (!item.dims && !item.thumbUri && !measured[item.id]) {
                        const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
                        if (w) setMeasured((m) => ({ ...m, [item.id]: `${w}x${h}` }));
                      }
                    }}
                  />

                  {/* Top-left Mode / Compare Tag */}
                  <div className="pointer-events-none absolute top-1 left-1 flex items-center gap-1">
                    {isSelectedCmp ? (
                      <span className="rounded bg-[#dfa958] px-1.5 py-0.5 font-mono-num text-[9.5px] font-bold text-[#0d0d0c]">
                        {cmpIdx === 0 ? "A" : "B"}
                      </span>
                    ) : (
                      <span className={`rounded px-1 py-0.5 text-[9px] font-semibold backdrop-blur-sm ${badge.cls}`}>
                        {badge.label}
                      </span>
                    )}
                    {item.identityCos != null && (
                      <span className="rounded bg-black/70 px-1 py-0.5 font-mono-num text-[9px] text-[#9be0b8]">
                        {Math.round(item.identityCos * 100)}%
                      </span>
                    )}
                  </div>

                  {/* Top-right Quick Hover Actions */}
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="absolute top-1 right-1 flex items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100"
                  >
                    <button
                      type="button"
                      onClick={() => onSaveItem(item)}
                      title={item.sourcePath ? "Save beside source photo" : "Save PNG"}
                      className="flex h-5 w-5 items-center justify-center rounded bg-black/75 text-[#f5f1e8] hover:bg-[#dfa958] hover:text-[#0d0d0c] cursor-pointer"
                    >
                      <Save className="h-2.5 w-2.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => onSaveItemToFolder(item)}
                      title="Save to chosen folder..."
                      className="flex h-5 w-5 items-center justify-center rounded bg-black/75 text-[#f5f1e8] hover:bg-[#dfa958] hover:text-[#0d0d0c] cursor-pointer"
                    >
                      <FolderOpen className="h-2.5 w-2.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => onRemoveItem(item.id)}
                      title="Remove from strip"
                      className="flex h-5 w-5 items-center justify-center rounded bg-black/75 text-[#cbc5b8] hover:bg-red-500/80 hover:text-white cursor-pointer"
                    >
                      <X className="h-2.5 w-2.5" />
                    </button>
                  </div>

                  {/* Bottom detail: what it is, then when · size · GPU seconds */}
                  <div className="flex flex-1 flex-col justify-center gap-px bg-[#141412] px-1.5">
                    <span className="truncate text-[9.5px] font-medium text-[#e6e1d7]">{item.label || item.name}</span>
                    <span className="truncate font-mono-num text-[9px] text-[#a8a296]">
                      {item.settings && item.kind !== "source" ? item.settings : metaLine(item, dims)}
                    </span>
                    {item.kind !== "source" && (
                      <span className="truncate font-mono-num text-[9px] text-[#8f897d]">{metaLine(item, dims)}</span>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      )}
    </div>
  );
}
