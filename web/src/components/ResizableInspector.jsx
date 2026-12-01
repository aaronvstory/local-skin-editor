import React, { useEffect, useRef, useState } from "react";

const MIN_W = 280;
const MAX_W = 560;
const DEFAULT_W = 340;

export default function ResizableInspector({ width, onChangeWidth, children }) {
  const [dragging, setDragging] = useState(false);
  const startRef = useRef({ x: 0, w: DEFAULT_W });

  useEffect(() => {
    if (!dragging) return undefined;
    const onMove = (e) => {
      const dx = startRef.current.x - e.clientX;
      const next = Math.max(MIN_W, Math.min(MAX_W, Math.round(startRef.current.w + dx)));
      onChangeWidth(next);
    };
    const onUp = () => setDragging(false);
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [dragging, onChangeWidth]);

  return (
    <aside
      style={{ width: `${width}px` }}
      className="relative flex shrink-0 flex-col border-l border-white/[0.08] bg-[#121211]"
    >
      {/* Left vertical drag handle (double-click resets width) */}
      <div
        role="separator"
        aria-orientation="vertical"
        title="Drag to resize inspector · Double-click to reset"
        onPointerDown={(e) => {
          e.preventDefault();
          startRef.current = { x: e.clientX, w: width };
          setDragging(true);
        }}
        onDoubleClick={() => onChangeWidth(DEFAULT_W)}
        className={`group absolute inset-y-0 -left-[3px] z-20 w-[7px] cursor-col-resize select-none transition-colors ${
          dragging ? "bg-[#dfa958]/40" : "hover:bg-[#dfa958]/25"
        }`}
      >
        <div
          className={`mx-auto h-full w-[1.5px] transition-colors ${
            dragging ? "bg-[#dfa958]" : "bg-transparent group-hover:bg-[#dfa958]/70"
          }`}
        />
      </div>
      {children}
    </aside>
  );
}
