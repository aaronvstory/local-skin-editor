import React from "react";
import ReactDOM from "react-dom/client";
import { flushSync } from "react-dom";
import CompareCanvas from "../../src/components/CompareCanvas.jsx";
import HandoffBar from "../../src/components/HandoffBar.jsx";
import "./harness.css";

// Stage widths the real app produces: window 1080..1920 minus the 280..560 inspector and 84 px takes rail.
const WIDTHS = [560, 760, 1000, 1300, 1640];
const MODES = ["Split", "2-Up", "Overlay", "Diff"];

const makeImage = (seed) => {
  const c = document.createElement("canvas");
  c.width = 300;
  c.height = 400;
  const g = c.getContext("2d");
  const grad = g.createLinearGradient(0, 0, 300, 400);
  grad.addColorStop(0, seed ? "#c89070" : "#b08060");
  grad.addColorStop(1, seed ? "#402820" : "#302018");
  g.fillStyle = grad;
  g.fillRect(0, 0, 300, 400);
  if (seed) {
    g.fillStyle = "#ffffff";
    g.fillRect(100, 100, 60, 60);
  }
  return c.toDataURL("image/png");
};

// The Skin tab's real toolbarLeft: five loupe buttons.
const SkinLoupes = () => (
  <div className="flex items-center rounded-lg border border-white/[0.08] bg-[#0a0a09] p-0.5">
    {["Face", "Cheek 200%", "Eye 200%", "Lips 200%", "Full"].map((l) => (
      <button key={l} className="rounded-md px-2.5 py-1 text-[11px] font-medium whitespace-nowrap">
        {l}
      </button>
    ))}
  </div>
);

const wait = (ms = 80) => new Promise((r) => setTimeout(r, ms));

const mount = (width, left, right) => {
  const host = document.createElement("div");
  host.style.cssText = `width:${width}px;height:640px;display:flex;flex-direction:column;margin-bottom:8px`;
  document.getElementById("roots").appendChild(host);
  const root = ReactDOM.createRoot(host);
  flushSync(() =>
    root.render(
      <CompareCanvas
        leftSrc={left}
        rightSrc={right}
        leftLabel="Original"
        rightLabel="Result"
        toolbarLeft={<SkinLoupes />}
        toolbarRight={
          <div data-testid="handoff">
            <HandoffBar currentTab="skin" onSend={() => {}} />
          </div>
        }
      />
    )
  );
  return { host, root };
};

const buttonByText = (host, text) =>
  [...host.querySelectorAll("button")].find((b) => b.textContent.trim() === text);

const rel = (el, host) => {
  const r = el.getBoundingClientRect();
  const h = host.getBoundingClientRect();
  return { x: Math.round(r.left - h.left), y: Math.round(r.top - h.top), w: Math.round(r.width) };
};

// Clipped text, or any HUD element that sticks out past the HUD's right edge.
const overflowIn = (hud) => {
  const out = [];
  const edge = hud.getBoundingClientRect().right + 0.5;
  for (const el of hud.querySelectorAll("*")) {
    const r = el.getBoundingClientRect();
    if (!r.width) continue;
    if (el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).overflow !== "visible") {
      out.push(`clipped: ${el.tagName} "${el.textContent.trim().slice(0, 30)}"`);
    }
    if (r.right > edge) out.push(`past edge: ${el.tagName} "${el.textContent.trim().slice(0, 30)}"`);
  }
  return out;
};

const result = { shift: [], overflow: [], zoom: {}, single: {} };

async function run() {
  const before = makeImage(0);
  const after = makeImage(1);

  for (const width of WIDTHS) {
    const { host, root } = mount(width, before, after);
    await wait(150);
    const hud = host.querySelector(".border-t");
    const handoff = host.querySelector('[data-testid="handoff"]');
    const positions = {};
    for (const mode of MODES) {
      buttonByText(host, mode).click();
      await wait();
      positions[mode] = rel(handoff, host);
      for (const o of overflowIn(hud)) result.overflow.push(`${width}px ${mode}: ${o}`);
    }
    const base = JSON.stringify(positions.Split);
    for (const mode of MODES) {
      if (JSON.stringify(positions[mode]) !== base) {
        result.shift.push(`${width}px: Send-to bar moved in ${mode}: ${JSON.stringify(positions[mode])} vs Split ${base}`);
      }
    }
    root.unmount();
    host.remove();
  }

  // Zoom: wheel over the image zooms, double-click fits again.
  {
    const { host, root } = mount(1000, before, after);
    await wait(150);
    const pane = host.querySelector("[data-zoom-pane]");
    const r = pane.getBoundingClientRect();
    pane.dispatchEvent(
      new WheelEvent("wheel", { deltaY: -400, clientX: r.left + r.width / 4, clientY: r.top + r.height / 4, bubbles: true, cancelable: true })
    );
    await wait();
    const label = () => [...host.querySelectorAll("button")].find((b) => /^\d+%$/.test(b.textContent.trim()))?.textContent.trim();
    result.zoom.afterWheel = label();
    result.zoom.transform = pane.querySelector("img").style.transform;
    buttonByText(host, "2-Up").click();
    await wait();
    result.zoom.keptIn2Up = label();
    host.querySelector("[data-zoom-pane]").dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
    await wait();
    result.zoom.afterDblClick = label();
    root.unmount();
    host.remove();
  }

  // No edit yet: same image on both sides = one plain image, no curtain, compare modes disabled.
  {
    const { host, root } = mount(1000, before, before);
    await wait(150);
    const pane = host.querySelector("[data-zoom-pane]");
    result.single.imgCount = pane.querySelectorAll("img").length;
    result.single.splitHandle = pane.textContent.includes("‹›");
    result.single.rightLabel = pane.textContent.includes("Result");
    result.single.modesDisabled = MODES.every((m) => buttonByText(host, m).disabled);
    result.single.cursor = getComputedStyle(pane).cursor;
    root.unmount();
    host.remove();
  }

  document.getElementById("result").textContent = JSON.stringify(result);
}

run().catch((e) => {
  // Keep what was measured before the failure, so a layout regression still shows its numbers.
  document.getElementById("result").textContent = JSON.stringify({ ...result, error: String(e && e.stack ? e.stack : e) });
});
