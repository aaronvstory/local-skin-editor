"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const su = require("../selfupdate");

test("cmpVer handles semver and v-prefixed tags", () => {
  assert.equal(su.cmpVer("1.3.0", "1.3.0"), 0);
  assert.equal(su.cmpVer("v1.4.0", "1.3.0") > 0, true);
  assert.equal(su.cmpVer("1.3.1", "1.3.0") > 0, true);
  assert.equal(su.cmpVer("1.2.9", "1.3.0") < 0, true);
  assert.equal(su.cmpVer("1.3.0+build.15", "1.3.0"), 0);
});

test("assetName and trusted URL allowlist enforce repo boundary", () => {
  assert.equal(su.assetName("1.4.0", "win32", "x64", "exe"), "LocalSkinEditor-1.4.0-win-x64.exe");
  assert.equal(su.assetName("1.4.0", "darwin", "arm64", "zip"), "LocalSkinEditor-1.4.0-mac-arm64.zip");
  assert.equal(
    su.trusted("https://github.com/aaronvstory/local-skin-editor/releases/download/v1.4.0/LocalSkinEditor-1.4.0-win-x64.exe"),
    true
  );
  assert.equal(su.trusted("https://evil.example.com/LocalSkinEditor-1.4.0-win-x64.exe"), false);
});

test("checkLatest detects newer release and rejects older/equal release", async () => {
  const fakeFetch = async () => ({
    ok: true,
    status: 200,
    json: async () => ({
      tag_name: "v1.4.0",
      html_url: "https://github.com/aaronvstory/local-skin-editor/releases/tag/v1.4.0",
      body: "New features",
      assets: [
        {
          name: "LocalSkinEditor-1.4.0-win-x64.exe",
          browser_download_url:
            "https://github.com/aaronvstory/local-skin-editor/releases/download/v1.4.0/LocalSkinEditor-1.4.0-win-x64.exe",
          size: 95000000,
        },
        {
          name: "LocalSkinEditor-1.4.0-win-x64.zip",
          browser_download_url:
            "https://github.com/aaronvstory/local-skin-editor/releases/download/v1.4.0/LocalSkinEditor-1.4.0-win-x64.zip",
          size: 98000000,
        },
      ],
    }),
  });

  const upd = await su.checkLatest({ current: "1.3.0", platform: "win32", arch: "x64", fetch: fakeFetch });
  assert.equal(upd.version, "1.4.0");
  assert.equal(upd.installer.name, "LocalSkinEditor-1.4.0-win-x64.exe");

  const same = await su.checkLatest({ current: "1.4.0", platform: "win32", arch: "x64", fetch: fakeFetch });
  assert.equal(same, null);

  // macOS/source checkout should still receive sourceOnly update notification when only Windows assets exist
  const macUpd = await su.checkLatest({ current: "1.3.0", platform: "darwin", arch: "arm64", fetch: fakeFetch });
  assert.equal(macUpd.version, "1.4.0");
  assert.equal(macUpd.sourceOnly, true);
  assert.equal(macUpd.installer, null);
  assert.equal(macUpd.zip, null);
});

test("installKind distinguishes nsis, portable, and mac", () => {
  assert.equal(
    su.installKind({
      platform: "win32",
      execPath: "C:\\Users\\x\\AppData\\Local\\Programs\\Local Skin Editor\\Local Skin Editor.exe",
      exists: (p) => p.endsWith("Uninstall Local Skin Editor.exe"),
    }),
    "nsis"
  );
  assert.equal(
    su.installKind({
      platform: "win32",
      execPath: "C:\\Portable\\Local Skin Editor.exe",
      exists: () => false,
    }),
    "portable"
  );
  assert.equal(
    su.installKind({
      platform: "darwin",
      execPath: "/Applications/Local Skin Editor.app/Contents/MacOS/Local Skin Editor",
    }),
    "mac"
  );
});
