import React from "react";
import ReactDOM from "react-dom/client";
import { flushSync } from "react-dom";
import CompareCanvas from "../../src/components/CompareCanvas.jsx";
import HandoffBar from "../../src/components/HandoffBar.jsx";
import "./harness.css";

// Stage widths the real app produces: window 1080..1920 minus the 280..560 inspector and 84 px takes rail
// (smallest: 1080 - 560 - 84 = 436).
const WIDTHS = [436, 560, 760, 1000, 1300, 1640];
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

// Clipped text, or any element that sticks out past either edge of its box.
const overflowIn = (box) => {
  const out = [];
  const b = box.getBoundingClientRect();
  for (const el of box.querySelectorAll("*")) {
    const r = el.getBoundingClientRect();
    if (!r.width) continue;
    if (el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).overflow !== "visible") {
      out.push(`clipped: ${el.tagName} "${el.textContent.trim().slice(0, 30)}"`);
    }
    if (r.right > b.right + 0.5 || r.left < b.left - 0.5) out.push(`past edge: ${el.tagName} "${el.textContent.trim().slice(0, 30)}"`);
  }
  return out;
};

const result = { shift: [], overflow: [], modeFail: [], zoom: {}, pan: {}, peek: {}, single: {} };

// Proof that a mode click really switched the view (a disabled button would no-op and hide a regression).
const MODE_PROOF = {
  Split: (h) => h.querySelector("[data-zoom-pane]").textContent.includes("‹›"),
  "2-Up": (h) => h.querySelectorAll("[data-zoom-pane]").length === 2,
  Overlay: (h) => Boolean(h.querySelector('[data-testid="float-overlay"]')),
  Diff: (h) => Boolean(h.querySelector('[data-testid="float-diff"]')),
};

async function run() {
  const before = makeImage(0);
  const after = makeImage(1);

  for (const width of WIDTHS) {
    const { host, root } = mount(width, before, after);
    await wait(150);
    const hud = host.querySelector('[data-testid="compare-hud"]');
    const handoff = host.querySelector('[data-testid="handoff"]');
    const positions = {};
    for (const mode of MODES) {
      const btn = buttonByText(host, mode);
      if (btn.disabled) result.modeFail.push(`${width}px: ${mode} button disabled with an edit`);
      btn.click();
      await wait();
      if (!MODE_PROOF[mode](host)) result.modeFail.push(`${width}px: click on ${mode} did not switch the view`);
      positions[mode] = rel(handoff, host);
      for (const o of overflowIn(hud)) result.overflow.push(`${width}px ${mode}: ${o}`);
      const float = host.querySelector('[data-testid^="float-"]');
      if (float) {
        const f = float.getBoundingClientRect();
        const h = host.getBoundingClientRect();
        if (f.left < h.left || f.right > h.right) result.overflow.push(`${width}px ${mode}: floating bar past the stage`);
        for (const o of overflowIn(float)) result.overflow.push(`${width}px ${mode} floating: ${o}`);
      }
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

  // Pan: zoom in hard, drag far right. The photo (3:4 portrait, letterboxed) must still cover the pane edge,
  // never slide past it into the side bars.
  {
    const { host, root } = mount(1000, before, after);
    await wait(150);
    const pane = host.querySelector("[data-zoom-pane]");
    const r = pane.getBoundingClientRect();
    for (let i = 0; i < 6; i++) {
      pane.dispatchEvent(new WheelEvent("wheel", { deltaY: -400, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, bubbles: true, cancelable: true }));
      await wait(20);
    }
    const x0 = r.left + r.width * 0.2; // far from the split line at 50%
    pane.dispatchEvent(new PointerEvent("pointerdown", { button: 0, clientX: x0, clientY: r.top + 100, bubbles: true }));
    window.dispatchEvent(new PointerEvent("pointermove", { clientX: x0 + 3000, clientY: r.top + 100, bubbles: true }));
    window.dispatchEvent(new PointerEvent("pointerup", { bubbles: true }));
    await wait();
    const img = pane.querySelector("img");
    const ir = img.getBoundingClientRect(); // transformed element box; the photo is centred in it
    const z = ir.width / r.width;
    const photoW = Math.min(r.width, r.height * 0.75) * z;
    const photoLeft = ir.left + ir.width / 2 - photoW / 2;
    result.pan.zoom = Math.round(z * 100) / 100;
    result.pan.translateX = Number(/translate\((-?[\d.]+)%/.exec(img.style.transform)?.[1] ?? 0);
    result.pan.gapPx = Math.round(photoLeft - r.left); // > 0 = background bar revealed on the left
    result.pan.splitAt = pane.querySelector(".w-px").style.left;
    // Switch to the narrower 2-Up panes while panned: the photo must still cover the pane edge.
    buttonByText(host, "2-Up").click();
    await wait(150);
    const p2 = host.querySelector("[data-zoom-pane]");
    const r2 = p2.getBoundingClientRect();
    const i2 = p2.querySelector("img").getBoundingClientRect();
    const z2 = i2.width / r2.width;
    const w2 = Math.min(r2.width, r2.height * 0.75) * z2;
    result.pan.gap2UpPx = Math.round(i2.left + i2.width / 2 - w2 / 2 - r2.left);
    root.unmount();
    host.remove();
  }

  // Diff + Peek must show the ORIGINAL (left) image, not the result.
  {
    const { host, root } = mount(1000, before, after);
    await wait(150);
    buttonByText(host, "Diff").click();
    await wait();
    window.dispatchEvent(new KeyboardEvent("keydown", { code: "Space", key: " ", bubbles: true }));
    await wait();
    const pane = host.querySelector("[data-zoom-pane]");
    const visible = (el) => el && getComputedStyle(el).display !== "none";
    const afterLayer = pane.querySelector('img[alt="After"]')?.parentElement;
    result.peek.afterVisible = visible(afterLayer);
    result.peek.canvasVisible = visible(pane.querySelector("canvas"));
    window.dispatchEvent(new KeyboardEvent("keyup", { code: "Space", key: " ", bubbles: true }));
    await wait();
    result.peek.canvasBack = visible(pane.querySelector("canvas"));
    root.unmount();
    host.remove();
  }

  // Mask preview hover over an edit: mask shown, but compare buttons stay enabled (no flash).
  {
    const { host, root } = mount(1000, before, after);
    await wait(150);
    root.render(
      <CompareCanvas leftSrc={before} rightSrc={after} overlayHintSrc={before} leftLabel="Original" rightLabel="Result" />
    );
    await wait();
    result.mask = {
      modesEnabled: MODES.every((m) => !buttonByText(host, m).disabled),
      label: host.querySelector("[data-zoom-pane]").textContent.includes("Mask Preview"),
    };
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
