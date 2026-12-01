"use strict";
// In-app self-update from GitHub Releases (ported from VNCManager's selfupdate.js).
// Staged swap, not Squirrel: ad-hoc signed macOS builds update the same way as Windows.
//
// Safety: nothing of the running install is touched until the new build is downloaded and
// verified. Every failure returns an error string (never throws) and removes the stage dir.
// Only this repo's release URLs are trusted; a URL from the renderer is never accepted.
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { Readable } = require("node:stream");
const { pipeline } = require("node:stream/promises");
const childProcess = require("node:child_process");

const REPO = "aaronvstory/local-skin-editor";
const API = `https://api.github.com/repos/${REPO}/releases/latest`;
const DL_PREFIX = `https://github.com/${REPO}/releases/download/`;
const ASSET_API_PREFIX = `https://api.github.com/repos/${REPO}/releases/assets/`;
const EXE = "Local Skin Editor.exe";
const UNINSTALLER = "Uninstall Local Skin Editor.exe";

const trusted = (url) =>
  typeof url === "string" && (url.startsWith(DL_PREFIX) || url.startsWith(ASSET_API_PREFIX));

function cmpVer(a, b) {
  const clean = (v) => String(v || "").replace(/^v/i, "").split("+")[0].split("-")[0];
  const x = clean(a).split(".");
  const y = clean(b).split(".");
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    const d = (parseInt(x[i], 10) || 0) - (parseInt(y[i], 10) || 0);
    if (d) return d;
  }
  return 0;
}

const headers = (token, accept = "application/vnd.github+json") => ({
  "User-Agent": "LocalSkinEditor",
  Accept: accept,
  ...(token ? { Authorization: `Bearer ${token}` } : {}),
});

// electron-builder artifactName: LocalSkinEditor-${version}-${os}-${arch}.${ext}
function assetName(version, platform, arch, ext) {
  return `LocalSkinEditor-${version}-${platform === "win32" ? "win" : "mac"}-${arch}.${ext}`;
}

function pickAsset(assets, name, token) {
  const a = (Array.isArray(assets) ? assets : []).find((x) => x && x.name === name);
  if (!a) return null;
  const url = token ? a.url : a.browser_download_url;
  return trusted(url) ? { name, url, size: a.size || 0 } : null;
}

// -> null (up to date) | {version, tag, releaseUrl, notes, installer, zip} | {error}
async function checkLatest({
  current,
  platform = process.platform,
  arch = process.arch,
  token = "",
  fetch = globalThis.fetch,
}) {
  let o;
  try {
    const res = await fetch(API, { headers: headers(token), signal: AbortSignal.timeout(20000) });
    if (res.status === 404) return { error: "no published release yet" };
    if (res.status === 403 || res.status === 429) {
      return { error: "GitHub rate-limited update checks. Try again later." };
    }
    if (!res.ok) return { error: `update server answered HTTP ${res.status}` };
    o = await res.json();
  } catch {
    return { error: "could not reach GitHub Releases" };
  }
  const tag = String((o && o.tag_name) || "").trim();
  const version = tag.replace(/^v/i, "").trim();
  if (!version) return { error: "no published release yet" };
  if (cmpVer(version, current) <= 0) return null;
  const installer =
    platform === "win32" ? pickAsset(o.assets, assetName(version, platform, arch, "exe"), token) : null;
  const zip = pickAsset(o.assets, assetName(version, platform, arch, "zip"), token);
  if (!installer && !zip) return { error: `no ${platform}/${arch} download attached to v${version}` };
  return {
    version,
    tag,
    releaseUrl: (o && o.html_url) || `https://github.com/${REPO}/releases/tag/${tag}`,
    notes: String((o && o.body) || "").slice(0, 800),
    installer,
    zip,
  };
}

async function download(url, dest, { fetch = globalThis.fetch, token = "", onProgress } = {}) {
  if (!trusted(url)) throw new Error("untrusted update source");
  const res = await fetch(url, {
    headers: headers(token, "application/octet-stream"),
    redirect: "follow",
    signal: AbortSignal.timeout(600000),
  });
  if (!res.ok || !res.body) throw new Error(`download failed: HTTP ${res.status}`);
  const expect = Number(res.headers.get("content-length")) || 0;
  let got = 0;
  const body = Readable.fromWeb(res.body);
  body.on("data", (d) => {
    got += d.length;
    if (onProgress) onProgress(got, expect);
  });
  await pipeline(body, fs.createWriteStream(dest));
  if (expect && got !== expect) throw new Error(`short download (${got}/${expect})`);
  if (got < 1024) throw new Error("downloaded file is empty");
}

function macAppRoot(execPath) {
  let p = execPath;
  for (let i = 0; i < 6 && p && p !== path.dirname(p); i++) {
    if (p.endsWith(".app")) return p;
    p = path.dirname(p);
  }
  return null;
}

// 'nsis' | 'portable' | 'mac' | null
function installKind({ platform = process.platform, execPath = process.execPath, exists = fs.existsSync } = {}) {
  if (platform === "win32") return exists(path.join(path.dirname(execPath), UNINSTALLER)) ? "nsis" : "portable";
  if (platform === "darwin") return macAppRoot(execPath) ? "mac" : null;
  return null;
}

const canWrite = (dir) => {
  const p = path.join(dir, `.lse-wtest-${process.pid}`);
  try {
    fs.writeFileSync(p, "");
    fs.unlinkSync(p);
    return true;
  } catch {
    return false;
  }
};

function run(cmd, args) {
  return new Promise((resolve, reject) => {
    childProcess.execFile(cmd, args, { windowsHide: true }, (err, so) =>
      err ? reject(err) : resolve(String(so || ""))
    );
  });
}

function detach(spawn, cmd, args, extra = {}) {
  try {
    const c = spawn(cmd, args, { detached: true, stdio: "ignore", windowsHide: true, ...extra });
    if (c && c.on) c.on("error", () => {});
    if (c && c.unref) c.unref();
    return true;
  } catch {
    return false;
  }
}

function findRoot(dir, marker) {
  if (fs.existsSync(path.join(dir, marker))) return dir;
  for (const f of fs.readdirSync(dir)) {
    const p = path.join(dir, f);
    if (fs.statSync(p).isDirectory() && fs.existsSync(path.join(p, marker))) return p;
  }
  return null;
}

async function waitFor(check, ms, sleep) {
  for (let waited = 0; ; waited += 100) {
    if (check()) return true;
    if (waited >= ms) return false;
    await sleep(100);
  }
}

const bq = (x) => String(x).replace(/%/g, "%%");
const shq = (s) => `'${String(s).replace(/'/g, "'\\''")}'`;

async function downloadAndApply(rel, quit, deps = {}) {
  const platform = deps.platform || process.platform;
  const execPath = deps.execPath || process.execPath;
  const spawn = deps.spawn || childProcess.spawn;
  const sleep = deps.sleep || ((t) => new Promise((r) => setTimeout(r, t)));
  const kind = installKind({ platform, execPath, exists: deps.exists });
  if (!kind) return `self-update is not supported on ${platform}`;
  const asset = kind === "nsis" ? rel && rel.installer : rel && rel.zip;
  if (!asset || !trusted(asset.url)) return "untrusted update source";

  let target = null;
  if (kind === "portable") {
    target = path.dirname(execPath);
    if (!(deps.canWrite || canWrite)(path.dirname(target))) {
      return "Local Skin Editor is in a read-only folder. Move it to a writable folder, then update.";
    }
  } else if (kind === "mac") {
    target = macAppRoot(execPath);
    if (!(deps.canWrite || canWrite)(path.dirname(target))) {
      return `Local Skin Editor is running from ${
        target.startsWith("/Volumes/") ? "the disk image" : "a read-only location"
      }. Move it to Applications, then update.`;
    }
  }

  const stage = fs.mkdtempSync(path.join(deps.tmpdir || os.tmpdir(), "lse-update-"));
  const rm = () => {
    try {
      fs.rmSync(stage, { recursive: true, force: true });
    } catch {
      /* best effort */
    }
  };

  try {
    const file = path.join(stage, path.basename(asset.name));
    await (deps.download || download)(asset.url, file, {
      fetch: deps.fetch,
      token: deps.token,
      onProgress: deps.onProgress,
    });
    const runner = deps.run || run;

    if (kind === "nsis") {
      // --updated preserves taskbar/Start Menu shortcuts; --force-run relaunches after silent install.
      if (!detach(spawn, file, ["/S", "--updated", "--force-run"])) {
        rm();
        return "could not start the installer";
      }
      if (quit) quit();
      return null;
    }

    const unpacked = path.join(stage, "new");
    fs.mkdirSync(unpacked);

    if (kind === "portable") {
      await runner("tar", ["-xf", file, "-C", unpacked]);
      const root = findRoot(unpacked, EXE);
      if (!root) {
        rm();
        return "no app found in the update package";
      }
      const pid = deps.pid || process.pid;
      const token = path.basename(stage);
      const T = bq(target);
      const N = bq(root);
      const S = bq(stage);
      const OLD = bq(`${target}.old-${token}`);
      const logF = bq(`${target}.update.log`);
      const L = (m) => `echo %date% %time% ${m} >> "${logF}"`;
      const bat =
        [
          "@echo off",
          "chcp 65001 >NUL",
          L(`update start ${token}`),
          "set /a n=0",
          ":wait",
          `tasklist /FI "PID eq ${pid}" 2>NUL | find "${pid}" >NUL`,
          "if errorlevel 1 goto swap",
          "set /a n+=1",
          "if %n% GEQ 120 goto fail",
          "ping -n 2 127.0.0.1 >NUL",
          "goto wait",
          ":swap",
          "set /a m=0",
          ":move",
          `move /Y "${T}" "${OLD}" >NUL 2>&1`,
          "if not errorlevel 1 goto place",
          "set /a m+=1",
          "if %m% GEQ 10 goto fail",
          "ping -n 3 127.0.0.1 >NUL",
          "goto move",
          ":place",
          `move /Y "${N}" "${T}" >NUL 2>&1`,
          "if errorlevel 1 goto restore",
          L("swapped"),
          `start "" "${T}\\${EXE}"`,
          `rd /s /q "${OLD}" >NUL 2>&1`,
          "goto cleanup",
          ":restore",
          `move /Y "${OLD}" "${T}" >NUL 2>&1`,
          ":fail",
          L("update failed - starting the old version"),
          `start "" "${T}\\${EXE}"`,
          ":cleanup",
          `rd /s /q "${S}" >NUL 2>&1`,
          "exit",
        ].join("\r\n") + "\r\n";
      const batFile = path.join(stage, "apply.bat");
      fs.writeFileSync(batFile, bat, "utf8");
      const vbs = path.join(stage, "apply.vbs");
      const vq = (x) => `"${String(x).replace(/"/g, '""')}"`;
      fs.writeFileSync(
        vbs,
        Buffer.concat([
          Buffer.from([0xff, 0xfe]),
          Buffer.from(`CreateObject("WScript.Shell").Run ${vq(`cmd.exe /c ""${batFile}""`)}, 0, False\r\n`, "utf16le"),
        ])
      );
      const started = () =>
        waitFor(
          () => {
            try {
              return fs.readFileSync(`${target}.update.log`, "utf8").includes(token);
            } catch {
              return false;
            }
          },
          deps.startTimeoutMs ?? 6000,
          sleep
        );
      detach(spawn, "wscript.exe", ["//B", "//Nologo", vbs]);
      if (!(await started())) {
        detach(spawn, "cmd.exe", [`/c ""${batFile}""`], { windowsVerbatimArguments: true });
        if (!(await started())) {
          rm();
          return "the update helper could not start. Download the new version from GitHub Releases.";
        }
      }
      if (quit) quit();
      return null;
    }

    // macOS: unzip, then detached script swaps .app atomically with .bak rollback.
    await runner("ditto", ["-x", "-k", file, unpacked]);
    const appDir = fs.readdirSync(unpacked).find((f) => f.endsWith(".app"));
    if (!appDir) {
      rm();
      return "no .app bundle found in the update package";
    }
    const pid = deps.pid || process.pid;
    const dir = path.dirname(target);
    const NEW = path.join(unpacked, appDir);
    const BAK = path.join(dir, ".LocalSkinEditor.bak.app");
    const sh = path.join(stage, "apply.sh");
    fs.writeFileSync(
      sh,
      [
        "#!/bin/bash",
        "set -u",
        `exec >${shq(path.join(dir, ".LocalSkinEditor.update.log"))} 2>&1`,
        `n=0; while kill -0 ${pid} 2>/dev/null && [ $n -lt 120 ]; do sleep 0.5; n=$((n+1)); done`,
        `if [ -f ${shq(path.join(NEW, "Contents", "Info.plist"))} ]; then`,
        `  rm -rf ${shq(BAK)}`,
        `  if mv ${shq(target)} ${shq(BAK)}; then`,
        `    if mv ${shq(NEW)} ${shq(target)}; then rm -rf ${shq(BAK)}; else mv ${shq(BAK)} ${shq(target)}; fi`,
        "  fi",
        "fi",
        `xattr -dr com.apple.quarantine ${shq(target)} 2>/dev/null`,
        `rm -rf ${shq(stage)}`,
        `open ${shq(target)}`,
      ].join("\n") + "\n",
      "utf8"
    );
    fs.chmodSync(sh, 0o755);
    if (!detach(spawn, "/bin/bash", [sh])) {
      rm();
      return "could not start the macOS update helper";
    }
    if (quit) quit();
    return null;
  } catch (e) {
    rm();
    return `update failed: ${e && e.message ? e.message : e}`;
  }
}

module.exports = {
  checkLatest,
  downloadAndApply,
  download,
  cmpVer,
  assetName,
  pickAsset,
  installKind,
  macAppRoot,
  trusted,
  REPO,
  API,
  DL_PREFIX,
};
