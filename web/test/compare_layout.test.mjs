// Layout guard for CompareCanvas, measured in headless Chrome (no GPU).
// - The bottom HUD (Send-to bar) must not move when the view mode changes.
// - No HUD text is clipped or sticks out past the HUD edge, at every real stage width.
// - Wheel zoom works, survives a mode switch, and double-click fits again.
// - With no edit yet, the stage shows one plain image with no before/after curtain.
// Skips cleanly when no Chrome is installed (set CHROME_PATH to override).
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, isAbsolute, join, normalize, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";

const here = dirname(fileURLToPath(import.meta.url));
const harnessRoot = join(here, "layout");

const CHROME_CANDIDATES = [
  process.env.CHROME_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
].filter(Boolean);
const chrome = CHROME_CANDIDATES.find((p) => existsSync(p));

const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css" };
const CHROME_TIMEOUT_MS = 90_000;

// Async on purpose: a sync spawn blocks this process, so the harness server here could never answer Chrome.
// On timeout, kill the whole Chrome tree (renderer/GPU children too), not only the parent.
const runChrome = (args) =>
  new Promise((resolve, reject) => {
    const child = spawn(chrome, args, { stdio: ["ignore", "pipe", "pipe"] });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d));
    child.stderr.on("data", (d) => (err = (err + d).slice(-2000)));
    const timer = setTimeout(() => {
      if (process.platform === "win32") {
        try {
          execFileSync("taskkill", ["/T", "/F", "/PID", String(child.pid)], { stdio: "ignore" });
        } catch {
          // already gone
        }
      } else {
        child.kill("SIGKILL");
      }
      reject(new Error(`Chrome timed out after ${CHROME_TIMEOUT_MS} ms`));
    }, CHROME_TIMEOUT_MS);
    child.on("error", (e) => {
      clearTimeout(timer);
      reject(e);
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0 && !out) reject(new Error(`Chrome exited ${code}: ${err}`));
      else resolve(out);
    });
  });

test("CompareCanvas layout, zoom and single-image view", { skip: !chrome && "no Chrome found" }, async () => {
  // Temp output stays inside the repo volume (project rule: no temp on C:).
  const work = mkdtempSync(join(here, ".layout-run-"));
  const outDir = join(work, "dist");
  const server = createServer((req, res) => {
    const urlPath = decodeURIComponent(req.url.split("?")[0]);
    const path = normalize(join(outDir, urlPath === "/" ? "index.html" : urlPath));
    const inside = relative(outDir, path);
    if (inside.startsWith("..") || isAbsolute(inside) || !existsSync(path)) {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, { "content-type": MIME[extname(path)] || "application/octet-stream" }).end(readFileSync(path));
  });
  try {
    await build({ configFile: join(harnessRoot, "vite.config.js"), build: { outDir } });
    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const url = `http://127.0.0.1:${server.address().port}/`;
    const dom = await runChrome([
        "--headless=new",
        "--disable-gpu",
        "--disable-software-rasterizer",
        "--no-first-run",
        `--user-data-dir=${join(work, "profile")}`,
        "--window-size=1800,1000",
        "--virtual-time-budget=20000",
        "--dump-dom",
        url,
      ]);
    const m = dom.match(/<pre id="result">([\s\S]*?)<\/pre>/);
    assert.ok(m, "harness wrote no result");
    const raw = m[1].replace(/&quot;/g, '"').replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
    assert.notEqual(raw, "pending", "harness did not finish inside the virtual time budget");
    const r = JSON.parse(raw);
    // Layout checks first: they still hold numbers when a later harness step failed.
    assert.deepEqual(r.shift, [], "HUD moved between view modes");
    assert.deepEqual(r.overflow, [], "HUD or floating bar text clipped or past the edge");
    assert.deepEqual(r.modeFail, [], "a mode button did not switch the view");
    assert.equal(r.error, undefined, r.error);

    assert.notEqual(r.zoom.afterWheel, "100%", "wheel did not zoom");
    assert.match(r.zoom.transform, /scale\((?!1\))/, "image has no zoom transform");
    assert.equal(r.zoom.keptIn2Up, r.zoom.afterWheel, "zoom lost on mode switch");
    assert.equal(r.zoom.afterDblClick, "100%", "double-click did not fit");

    assert.ok(r.pan.zoom > 2, `wheel zoom too small for the pan check: ${r.pan.zoom}`);
    assert.ok(r.pan.translateX > 0, "drag did not pan");
    assert.ok(r.pan.gapPx <= 1, `pan slid the photo ${r.pan.gapPx} px past its edge`);
    assert.equal(r.pan.splitAt, "50%", "a pan drag moved the split line");
    assert.ok(r.pan.gap2UpPx <= 1, `after Split -> 2-Up the photo slid ${r.pan.gap2UpPx} px past its edge`);

    assert.equal(r.mask.label, true, "mask preview not shown");
    assert.equal(r.mask.modesEnabled, true, "mask hover disabled the compare buttons");

    assert.equal(r.peek.afterVisible, false, "Diff + Peek shows the result, not the original");
    assert.equal(r.peek.canvasVisible, false, "Diff + Peek still shows the diff");
    assert.equal(r.peek.canvasBack, true, "diff did not come back after Peek");

    assert.equal(r.single.imgCount, 1, "no-edit view must show one image");
    assert.equal(r.single.splitHandle, false, "no-edit view shows a split handle");
    assert.equal(r.single.rightLabel, false, "no-edit view shows the after label");
    assert.equal(r.single.modesDisabled, true, "compare modes must be disabled with no edit");
    assert.notEqual(r.single.cursor, "ew-resize", "no-edit view still offers the split drag");
  } finally {
    server.closeAllConnections?.();
    server.close();
    // Chrome helpers can hold the profile for a moment after exit on Windows.
    rmSync(work, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
});
