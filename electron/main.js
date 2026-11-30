// Standalone Electron shell for Local Skin Editor (Windows + macOS).
// Spawns the on-demand Python engine on a free loopback port, waits for /v1/health,
// opens the dark studio UI, and cleans up the child tree on exit with zero orphans.

const { app, BrowserWindow, dialog, nativeImage, shell } = require("electron");
const { spawn } = require("child_process");
const crypto = require("crypto");
const http = require("http");
const net = require("net");
const path = require("path");
const fs = require("fs");
const os = require("os");

const ROOT = path.resolve(__dirname, "..");
const HOST = "127.0.0.1";
const WAIT_INTERVAL_MS = 250;
const WAIT_ATTEMPTS = 240;

let mainWindow = null;
let sidecar = null;
let enginePort = null;
const sessionToken = crypto.randomBytes(24).toString("hex");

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
  return null;
}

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
  const found = resolveEngineAndPython();
  const port = found ? await findFreePort() : 8742;
  const engineUrl = `http://${HOST}:${port}`;
  process.env.LOCAL_SKIN_ENGINE_URL = engineUrl;
  process.env.LOCAL_SKIN_DESKTOP_TOKEN = sessionToken;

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
  }
}

app.whenReady().then(createWindow);
app.on("before-quit", stopSidecar);
app.on("will-quit", stopSidecar);
app.on("window-all-closed", () => {
  stopSidecar();
  app.quit();
});
