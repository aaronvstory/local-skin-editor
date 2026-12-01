#!/usr/bin/env node
// Stamps electron/build-info.json with package version + monotonic git commit build number + short SHA.
import { execSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");
const pkgPath = path.join(root, "electron", "package.json");
const outPath = path.join(root, "electron", "build-info.json");
const pkg = JSON.parse(fs.readFileSync(pkgPath, "utf8"));

function git(cmd, fallback) {
  try {
    return execSync(cmd, { cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
  } catch {
    return fallback;
  }
}

const build = Number.parseInt(git("git rev-list --count HEAD", "1"), 10) || 1;
const sha = git("git rev-parse --short HEAD", "dev");
const info = {
  version: pkg.version || "1.3.0",
  build,
  sha,
  builtAt: new Date().toISOString(),
};

fs.writeFileSync(outPath, JSON.stringify(info, null, 2) + "\n", "utf8");
console.log(`[stamp_build] v${info.version} (build ${info.build}, ${info.sha}) -> ${outPath}`);
