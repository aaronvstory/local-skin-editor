// Standalone Electron shell for Local Skin Editor (Windows + macOS).
// Spawns the on-demand Python engine on a free loopback port, waits for /v1/health,
// opens the dark studio UI, and cleans up the child tree on exit with zero orphans.

const { app, BrowserWindow, dialog, ipcMain, nativeImage, shell } = require("electron");
const { spawn } = require("child_process");
const crypto = require("crypto");
const http = require("http");
const net = require("net");
const path = require("path");
const fs = require("fs");
const os = require("os");
const selfupdate = require("./selfupdate");

const ROOT = path.resolve(__dirname, "..");
const HOST = "127.0.0.1";
const WAIT_INTERVAL_MS = 250;
const WAIT_ATTEMPTS = 240;

function readBuildInfo() {
  try {
    const raw = fs.readFileSync(path.join(__dirname, "build-info.json"), "utf8");
    const parsed = JSON.parse(raw);
    return {
      version: parsed.version || app.getVersion(),
      build: Number(parsed.build || 0) || 0,
      sha: String(parsed.sha || ""),
      builtAt: String(parsed.builtAt || ""),
    };
  } catch {
    return { version: app.getVersion(), build: 0, sha: "", builtAt: "" };
  }
}

let mainWindow = null;
let sidecar = null;
let enginePort = null;
let pendingUpdate = null;
let updateState = {
  state: "idle", // idle | checking | available | up_to_date | downloading | error
  currentVersion: "",
  build: 0,
  sha: "",
  installKind: "",
  availableVersion: null,
  releaseUrl: null,
  pct: 0,
  gotMb: 0,
  totalMb: 0,
  error: "",
};
const sessionToken = crypto.randomBytes(24).toString("hex");

function pushUpdateState(patch) {
  updateState = { ...updateState, ...patch };
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send("updater:event", updateState);
  }
}

async function runUpdateCheck() {
  const info = readBuildInfo();
  const kind = app.isPackaged ? selfupdate.installKind() || "packaged" : "dev";
  pushUpdateState({
    state: "checking",
    currentVersion: info.version,
    build: info.build,
    sha: info.sha,
    installKind: kind,
    error: "",
  });
  const r = await selfupdate.checkLatest({ current: info.version });
  if (r && r.error) {
    pendingUpdate = null;
    pushUpdateState({ state: "error", availableVersion: null, error: r.error });
    return updateState;
  }
  if (!r) {
    pendingUpdate = null;
    pushUpdateState({ state: "up_to_date", availableVersion: null, error: "" });
    return updateState;
  }
  pendingUpdate = r;
  pushUpdateState({
    state: "available",
    availableVersion: r.version,
    releaseUrl: r.releaseUrl || null,
    sourceOnly: Boolean(r.sourceOnly || !app.isPackaged),
    error: "",
  });
  return updateState;
}

async function runApplyUpdate() {
  if (!pendingUpdate) {
    return { ok: false, error: "No update cached. Check for updates first." };
  }
  if (!app.isPackaged || pendingUpdate.sourceOnly) {
    const url = pendingUpdate.releaseUrl || `https://github.com/${selfupdate.REPO}/releases/latest`;
    shell.openExternal(url);
    return {
      ok: true,
      openedRelease: true,
      message: !app.isPackaged
        ? `Opened v${pendingUpdate.version} on GitHub. Run git pull in the repo folder to update source.`
        : `Opened v${pendingUpdate.version} on GitHub Releases.`,
    };
  }
  pushUpdateState({ state: "downloading", pct: 0, gotMb: 0, totalMb: 0, error: "" });
  const err = await selfupdate.downloadAndApply(
    pendingUpdate,
    () => {
      stopSidecar();
      app.quit();
    },
    {
      onProgress: (got, total) => {
        const pct = total > 0 ? Math.min(100, Math.round((got / total) * 100)) : 0;
        pushUpdateState({
          state: "downloading",
          pct,
          gotMb: Number((got / (1024 * 1024)).toFixed(1)),
          totalMb: Number((total / (1024 * 1024)).toFixed(1)),
        });
      },
    }
  );
  if (err) {
    pushUpdateState({ state: "error", error: err });
    return { ok: false, error: err };
  }
  return { ok: true };
}

ipcMain.handle("updater:state", () => updateState);
ipcMain.handle("updater:check", () => runUpdateCheck());
ipcMain.handle("updater:apply", () => runApplyUpdate());

function mimeForExt(filePath) {
  const ext = path.extname(filePath || "").toLowerCase();
  if (ext === ".jpg" || ext === ".jpeg") return "image/jpeg";
  if (ext === ".webp") return "image/webp";
  if (ext === ".bmp") return "image/bmp";
  return "image/png";
}

function decodeDataUriToBuffer(dataUri) {
  const s = String(dataUri || "");
  const comma = s.indexOf(",");
  const b64 = comma >= 0 ? s.slice(comma + 1) : s;
  return Buffer.from(b64, "base64");
}

function uniqueOutputPath(dir, filename) {
  const cleanName = String(filename || "output.png").replace(/[<>:"/\\|?*\x00-\x1f]/g, "_");
  const ext = path.extname(cleanName) || ".png";
  const stem = path.basename(cleanName, ext);
  let cand = path.join(dir, `${stem}${ext}`);
  if (!fs.existsSync(cand)) return cand;
  for (let i = 1; i <= 999; i++) {
    const suffix = String(i).padStart(3, "0");
    cand = path.join(dir, `${stem}_${suffix}${ext}`);
    if (!fs.existsSync(cand)) return cand;
  }
  return path.join(dir, `${stem}_${Date.now()}${ext}`);
}

ipcMain.handle("fs:open-images", async (_ev, opts = {}) => {
  const win = mainWindow && !mainWindow.isDestroyed() ? mainWindow : undefined;
  const props = ["openFile"];
  if (opts.multiple) props.push("multiSelections");
  const res = await dialog.showOpenDialog(win, {
    title: opts.multiple ? "Add Photos to Studio Strip" : "Open Portrait Image",
    properties: props,
    filters: [{ name: "Images", extensions: ["png", "jpg", "jpeg", "webp", "bmp"] }],
  });
  if (res.canceled || !res.filePaths?.length) return { canceled: true, files: [] };
  const files = [];
  for (const fp of res.filePaths) {
    try {
      const buf = fs.readFileSync(fp);
      const mime = mimeForExt(fp);
      files.push({
        name: path.basename(fp),
        path: fp,
        uri: `data:${mime};base64,${buf.toString("base64")}`,
      });
    } catch {
      // skip unreadable file
    }
  }
  return { canceled: false, files };
});

ipcMain.handle("fs:pick-folder", async (_ev, opts = {}) => {
  const win = mainWindow && !mainWindow.isDestroyed() ? mainWindow : undefined;
  const def = opts.defaultPath && fs.existsSync(opts.defaultPath) ? opts.defaultPath : app.getPath("pictures");
  const res = await dialog.showOpenDialog(win, {
    title: "Choose Save Folder",
    defaultPath: def,
    properties: ["openDirectory", "createDirectory"],
  });
  if (res.canceled || !res.filePaths?.length) return { canceled: true, folder: "" };
  return { canceled: false, folder: res.filePaths[0] };
});

ipcMain.handle("fs:save-image", async (_ev, payload = {}) => {
  try {
    const { dataUri, sourcePath, folderPath, filename } = payload;
    if (!dataUri) return { ok: false, error: "No image data to save." };
    let targetDir = "";
    if (folderPath && fs.existsSync(folderPath)) {
      targetDir = folderPath;
    } else if (sourcePath) {
      const parent = path.dirname(sourcePath);
      if (fs.existsSync(parent)) targetDir = parent;
    }
    if (!targetDir) {
      const win = mainWindow && !mainWindow.isDestroyed() ? mainWindow : undefined;
      const pick = await dialog.showSaveDialog(win, {
        title: "Save Output Image",
        defaultPath: path.join(app.getPath("pictures"), filename || "local_skin_output.png"),
        filters: [
          { name: "PNG Image", extensions: ["png"] },
          { name: "JPEG Image", extensions: ["jpg", "jpeg"] },
        ],
      });
      if (pick.canceled || !pick.filePath) return { ok: false, canceled: true };
      fs.writeFileSync(pick.filePath, decodeDataUriToBuffer(dataUri));
      return { ok: true, savedPath: pick.filePath, folder: path.dirname(pick.filePath) };
    }
    const outPath = uniqueOutputPath(targetDir, filename || "local_skin_output.png");
    fs.writeFileSync(outPath, decodeDataUriToBuffer(dataUri));
    return { ok: true, savedPath: outPath, folder: targetDir };
  } catch (err) {
    return { ok: false, error: String(err?.message || err) };
  }
});

ipcMain.handle("fs:save-as", async (_ev, payload = {}) => {
  try {
    const { dataUri, defaultDir, sourcePath, filename } = payload;
    if (!dataUri) return { ok: false, error: "No image data to save." };
    const win = mainWindow && !mainWindow.isDestroyed() ? mainWindow : undefined;
    let baseDir = app.getPath("pictures");
    if (defaultDir && fs.existsSync(defaultDir)) baseDir = defaultDir;
    else if (sourcePath && fs.existsSync(path.dirname(sourcePath))) baseDir = path.dirname(sourcePath);
    const pick = await dialog.showSaveDialog(win, {
      title: "Save Image To Folder",
      defaultPath: path.join(baseDir, filename || "local_skin_output.png"),
      filters: [
        { name: "PNG Image", extensions: ["png"] },
        { name: "JPEG Image", extensions: ["jpg", "jpeg"] },
      ],
    });
    if (pick.canceled || !pick.filePath) return { ok: false, canceled: true };
    fs.writeFileSync(pick.filePath, decodeDataUriToBuffer(dataUri));
    return { ok: true, savedPath: pick.filePath, folder: path.dirname(pick.filePath) };
  } catch (err) {
    return { ok: false, error: String(err?.message || err) };
  }
});

ipcMain.handle("fs:reveal-file", (_ev, filePath) => {
  if (!filePath || !fs.existsSync(filePath)) return false;
  shell.showItemInFolder(filePath);
  return true;
});

ipcMain.handle("fs:pick-lora", async () => {
  const win = mainWindow && !mainWindow.isDestroyed() ? mainWindow : undefined;
  const res = await dialog.showOpenDialog(win, {
    title: "Select Local LoRA (.safetensors)",
    properties: ["openFile"],
    filters: [{ name: "Safetensors LoRA", extensions: ["safetensors"] }],
  });
  if (res.canceled || !res.filePaths?.length) return { canceled: true, path: "" };
  return { canceled: false, path: res.filePaths[0] };
});

function candidateRoots() {
  const roots = [];
  if (process.env.LOCAL_SKIN_EDITOR_DIR) {
    roots.push(path.resolve(process.env.LOCAL_SKIN_EDITOR_DIR));
  }
  roots.push(ROOT);
  if (app.isPackaged) {
    let cur = path.dirname(app.getPath("exe"));
    for (let i = 0; i < 4; i++) {
      roots.push(cur);
      const next = path.resolve(cur, "..");
      if (next === cur) break;
      cur = next;
    }
    if (process.resourcesPath) {
      roots.push(process.resourcesPath);
    }
  }
  const home = os.homedir();
  const standard =
    process.platform === "win32"
      ? [
          "C:\\claude\\local-enhancor",
          "F:\\claude\\local-enhancor",
          "C:\\claude\\local-skin-editor",
          "F:\\claude\\local-skin-editor",
          path.join(home, "local-skin-editor"),
          path.join(home, "local-enhancor"),
        ]
      : [
          path.join(home, "claude", "local-skin-editor"),
          path.join(home, "claude", "local-enhancor"),
          path.join(home, "local-skin-editor"),
          path.join(home, "local-enhancor"),
          path.join(home, "code", "local-skin-editor"),
          path.join(home, "code", "local-enhancor"),
        ];
  roots.push(...standard);
  return [...new Set(roots)];
}

function managedVenvDir() {
  if (process.platform === "win32") {
    return path.join(process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local"), "LocalSkinEditor", "venv");
  }
  if (process.platform === "darwin") {
    return path.join(os.homedir(), "Library", "Application Support", "LocalSkinEditor", "venv");
  }
  return path.join(os.homedir(), ".local", "share", "LocalSkinEditor", "venv");
}

function managedVenvPython() {
  const v = managedVenvDir();
  return process.platform === "win32"
    ? path.join(v, "Scripts", "python.exe")
    : path.join(v, "bin", "python");
}

function resolveEngineAndPython() {
  const pyRel =
    process.platform === "win32"
      ? [
          [".venv", "Scripts", "python.exe"],
          ["venv", "Scripts", "python.exe"],
        ]
      : [
          [".venv-macos", "bin", "python"],
          [".venv", "bin", "python"],
          ["venv", "bin", "python"],
        ];

  for (const root of candidateRoots()) {
    const serverPy = path.join(root, "engine", "server.py");
    if (!fs.existsSync(serverPy)) continue;
    for (const parts of pyRel) {
      const py = path.join(root, ...parts);
      if (fs.existsSync(py)) {
        return { root, python: py, serverPy };
      }
    }
  }

  // Packaged standalone fallback: managed venv + bundled resources/engine/server.py (for friends on clean PCs).
  const mPy = managedVenvPython();
  const bundledRoot = process.resourcesPath && fs.existsSync(path.join(process.resourcesPath, "engine", "server.py"))
    ? process.resourcesPath
    : ROOT;
  const bundledServer = path.join(bundledRoot, "engine", "server.py");
  if (fs.existsSync(mPy) && fs.existsSync(bundledServer)) {
    return { root: bundledRoot, python: mPy, serverPy: bundledServer };
  }
  return null;
}

function runCmdStream(cmd, args, opts, onLine) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { windowsHide: true, ...opts });
    const pump = (buf) => {
      String(buf)
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean)
        .forEach((line) => onLine && onLine(line));
    };
    if (child.stdout) child.stdout.on("data", pump);
    if (child.stderr) child.stderr.on("data", pump);
    child.on("error", reject);
    child.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`${cmd} exited with code ${code}`));
    });
  });
}

function findUvBinary() {
  const cands =
    process.platform === "win32"
      ? [
          "uv",
          path.join(os.homedir(), ".local", "bin", "uv.exe"),
          path.join(os.homedir(), ".cargo", "bin", "uv.exe"),
          path.join(process.env.LOCALAPPDATA || "", "uv", "uv.exe"),
        ]
      : [
          "uv",
          path.join(os.homedir(), ".local", "bin", "uv"),
          "/opt/homebrew/bin/uv",
          "/usr/local/bin/uv",
        ];
  for (const c of cands) {
    if (c === "uv") continue;
    if (fs.existsSync(c)) return c;
  }
  return "uv";
}

async function ensureUv(emit) {
  let uvBin = findUvBinary();
  try {
    await runCmdStream(uvBin, ["--version"], {}, () => {});
    return uvBin;
  } catch {
    emit("Installing uv Python manager...", 8, "uv not found on PATH; bootstrapping standalone uv...");
  }
  if (process.platform === "win32") {
    await runCmdStream(
      "powershell.exe",
      ["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "irm https://astral.sh/uv/install.ps1 | iex"],
      {},
      (line) => emit(null, null, line)
    );
  } else {
    await runCmdStream("/bin/sh", ["-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"], {}, (line) =>
      emit(null, null, line)
    );
  }
  uvBin = findUvBinary();
  await runCmdStream(uvBin, ["--version"], {}, (line) => emit(null, null, `uv ready: ${line}`));
  return uvBin;
}

let setupBusy = false;
ipcMain.handle("setup:install-runtime", async () => {
  if (setupBusy) return { ok: false, error: "Install already running." };
  setupBusy = true;
  const emit = (stage, pct, line) => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send("setup:event", {
        ...(stage ? { stage } : {}),
        ...(typeof pct === "number" ? { pct } : {}),
        ...(line ? { line } : {}),
      });
    }
  };
  try {
    const uvBin = await ensureUv(emit);
    const venvDir = managedVenvDir();
    fs.mkdirSync(path.dirname(venvDir), { recursive: true });

    emit("Creating Python 3.11 environment...", 20, `Creating venv at ${venvDir}`);
    await runCmdStream(uvBin, ["venv", venvDir, "--python", "3.11"], {}, (line) => emit(null, null, line));

    const py = managedVenvPython();
    emit("Installing PyTorch GPU runtime...", 40, "Installing PyTorch + TorchVision...");
    if (process.platform === "win32") {
      await runCmdStream(
        uvBin,
        ["pip", "install", "--python", py, "--index-url", "https://download.pytorch.org/whl/cu124", "torch", "torchvision"],
        {},
        (line) => emit(null, null, line)
      );
    } else {
      await runCmdStream(uvBin, ["pip", "install", "--python", py, "torch", "torchvision"], {}, (line) =>
        emit(null, null, line)
      );
    }

    emit("Installing Diffusers & studio engine...", 72, "Installing diffusers, transformers, FastAPI, OpenCV...");
    await runCmdStream(
      uvBin,
      [
        "pip",
        "install",
        "--python",
        py,
        "https://github.com/huggingface/diffusers/archive/refs/heads/main.zip",
        "transformers>=4.50.0",
        "accelerate>=1.0.0",
        "peft>=0.14.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
        "onnxruntime>=1.19.0",
        "opencv-python>=4.10.0",
        "pillow>=10.4.0",
        "scipy>=1.13.0",
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.32.0",
        "python-multipart>=0.0.12",
        // Apple Silicon runs klein through MLX 4-bit (engine/mlx_klein.py); keep in sync with requirements.txt.
        ...(process.platform === "darwin" && process.arch === "arm64" ? ["mflux>=0.24.0,<0.25"] : []),
      ],
      {},
      (line) => emit(null, null, line)
    );

    emit("Optional identity scorer (InsightFace)...", 90, "Attempting InsightFace install (optional)...");
    try {
      await runCmdStream(uvBin, ["pip", "install", "--python", py, "insightface>=0.7.3"], {}, (line) =>
        emit(null, null, line)
      );
    } catch {
      emit(null, null, "Skipped InsightFace (no C++ build tools) — studio works normally with built-in face parser.");
    }

    emit("Launching Local Skin Studio...", 98, "Runtime ready! Starting local GPU engine...");
    const found = resolveEngineAndPython();
    if (!found) throw new Error("Runtime installed, but bundled engine/server.py was not found.");
    const port = await findFreePort();
    const engineUrl = `http://${HOST}:${port}`;
    process.env.LOCAL_SKIN_ENGINE_URL = engineUrl;
    startSidecar(found, port);
    const ok = await waitForHealth(port);
    if (!ok) throw new Error("Local GPU engine did not respond after setup.");
    if (mainWindow && !mainWindow.isDestroyed()) {
      await mainWindow.loadURL(engineUrl);
      mainWindow.show();
      mainWindow.focus();
    }
    return { ok: true };
  } catch (e) {
    const msg = e && e.message ? e.message : String(e);
    emit("Setup failed", 0, msg);
    return { ok: false, error: msg };
  } finally {
    setupBusy = false;
  }
});

function findFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, HOST, () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

function startSidecar(cfg, port) {
  enginePort = port;
  const env = {
    ...process.env,
    LOCAL_SKIN_USER_DATA: app.getPath("userData"),
    LOCAL_SKIN_TOKEN: sessionToken,
    LOCAL_SKIN_IDLE_UNLOAD: "300",
    PYTHONIOENCODING: "utf-8",
    HF_HUB_DISABLE_XET: "1",
  };
  sidecar = spawn(cfg.python, ["-u", cfg.serverPy, "--host", HOST, "--port", String(port), "--idle-unload", "300"], {
    cwd: cfg.root,
    env,
    stdio: ["ignore", "pipe", "pipe"],
    windowsHide: true,
  });

  sidecar.stdout.on("data", (d) => process.stdout.write(`[engine] ${d}`));
  sidecar.stderr.on("data", (d) => process.stderr.write(`[engine] ${d}`));
  sidecar.on("exit", (code, sig) => {
    console.log(`[engine] exited code=${code} signal=${sig || "none"}`);
    sidecar = null;
  });
}

function stopSidecar() {
  if (!sidecar) return;
  const child = sidecar;
  sidecar = null;
  try {
    if (enginePort) {
      const req = http.request({
        hostname: HOST,
        port: enginePort,
        path: "/v1/shutdown",
        method: "POST",
        headers: { "X-Local-Skin-Token": sessionToken },
        timeout: 400,
      });
      req.on("error", () => {});
      req.end();
    }
  } catch {
    // ignore
  }
  try {
    if (process.platform === "win32") {
      spawn("taskkill", ["/pid", String(child.pid), "/f", "/t"], { windowsHide: true });
    } else {
      child.kill("SIGTERM");
    }
  } catch {
    // ignore
  }
}

function waitForHealth(port) {
  return new Promise((resolve) => {
    const url = `http://${HOST}:${port}/v1/health`;
    const probe = (attempt) => {
      if (!mainWindow || mainWindow.isDestroyed()) return resolve(false);
      const req = http.get(url, (res) => {
        res.resume();
        if (res.statusCode === 200) return resolve(true);
        retry(attempt);
      });
      req.on("error", () => retry(attempt));
      req.setTimeout(1000, () => {
        req.destroy();
        retry(attempt);
      });
    };
    const retry = (attempt) => {
      if (attempt >= WAIT_ATTEMPTS) return resolve(false);
      setTimeout(() => probe(attempt + 1), WAIT_INTERVAL_MS);
    };
    probe(0);
  });
}

async function createWindow() {
  const buildInfo = readBuildInfo();
  const kind = app.isPackaged ? selfupdate.installKind() || "packaged" : "dev";
  updateState = {
    ...updateState,
    currentVersion: buildInfo.version,
    build: buildInfo.build,
    sha: buildInfo.sha,
    installKind: kind,
  };

  const found = resolveEngineAndPython();
  const port = found ? await findFreePort() : 8742;
  const engineUrl = `http://${HOST}:${port}`;
  process.env.LOCAL_SKIN_ENGINE_URL = engineUrl;
  process.env.LOCAL_SKIN_DESKTOP_TOKEN = sessionToken;
  process.env.LOCAL_SKIN_APP_VERSION = buildInfo.version;
  process.env.LOCAL_SKIN_APP_BUILD = String(buildInfo.build || 0);
  process.env.LOCAL_SKIN_APP_SHA = buildInfo.sha || "";
  process.env.LOCAL_SKIN_INSTALL_KIND = kind;

  if (process.platform === "win32") {
    app.setAppUserModelId("com.aaronvstory.localskineditor");
  }

  // Load icon from real unpacked filesystem path (Windows BrowserWindow cannot read .ico inside app.asar).
  const iconFile = process.platform === "win32" ? "icon.ico" : "icon.png";
  const iconCandidates = [
    process.resourcesPath ? path.join(process.resourcesPath, "assets", iconFile) : null,
    path.join(__dirname, "assets", iconFile),
    process.resourcesPath ? path.join(process.resourcesPath, "assets", "icon.png") : null,
    path.join(__dirname, "assets", "icon.png"),
  ].filter(Boolean);
  let appIcon;
  for (const cand of iconCandidates) {
    if (fs.existsSync(cand)) {
      const img = nativeImage.createFromPath(cand);
      if (!img.isEmpty()) {
        appIcon = img;
        break;
      }
    }
  }

  mainWindow = new BrowserWindow({
    width: 1440,
    height: 920,
    minWidth: 1080,
    minHeight: 700,
    backgroundColor: "#0a0a09",
    title: "Local Skin Studio",
    icon: appIcon,
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  if (appIcon && process.platform === "win32") {
    mainWindow.setIcon(appIcon);
  }

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: "deny" };
  });

  mainWindow.on("closed", () => {
    mainWindow = null;
    stopSidecar();
  });

  if (!found) {
    await mainWindow.loadFile(path.join(__dirname, "setup.html"));
    return;
  }

  await mainWindow.loadFile(path.join(__dirname, "setup.html"), { query: { booting: "1" } });
  startSidecar(found, port);
  const ok = await waitForHealth(port);
  if (!ok) {
    dialog.showErrorBox(
      "Engine startup timed out",
      "The local Python GPU engine did not respond on loopback. Check the console log and restart."
    );
    return;
  }
  if (mainWindow && !mainWindow.isDestroyed()) {
    await mainWindow.loadURL(engineUrl);
    mainWindow.show();
    mainWindow.focus();
    // Quiet update check on ALL installs (packaged + Mac/Windows source mode), 4s after launch + every 24h.
    setTimeout(() => {
      runUpdateCheck().catch(() => {});
    }, 4000);
    setInterval(() => {
      runUpdateCheck().catch(() => {});
    }, 24 * 60 * 60 * 1000).unref();
  }
}

const gotSingleLock = app.requestSingleInstanceLock();
if (!gotSingleLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    }
  });
  app.whenReady().then(createWindow);
}
app.on("before-quit", stopSidecar);
app.on("will-quit", stopSidecar);
app.on("window-all-closed", () => {
  stopSidecar();
  app.quit();
});
