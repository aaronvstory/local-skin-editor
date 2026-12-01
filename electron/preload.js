const { contextBridge, ipcRenderer, webUtils } = require("electron");

contextBridge.exposeInMainWorld("localSkinDesktop", {
  engineUrl: process.env.LOCAL_SKIN_ENGINE_URL || "http://127.0.0.1:8742",
  token: process.env.LOCAL_SKIN_DESKTOP_TOKEN || "",
  platform: process.platform,
  version: process.env.LOCAL_SKIN_APP_VERSION || "",
  build: Number(process.env.LOCAL_SKIN_APP_BUILD || 0) || 0,
  sha: process.env.LOCAL_SKIN_APP_SHA || "",
  installKind: process.env.LOCAL_SKIN_INSTALL_KIND || "",
  getPathForFile: (file) => {
    try {
      if (!file) return "";
      if (webUtils && typeof webUtils.getPathForFile === "function") {
        return webUtils.getPathForFile(file) || "";
      }
      return typeof file.path === "string" ? file.path : "";
    } catch {
      return "";
    }
  },
  openImageFiles: (opts) => ipcRenderer.invoke("fs:open-images", opts || {}),
  pickSaveFolder: (defaultPath) => ipcRenderer.invoke("fs:pick-folder", { defaultPath: defaultPath || "" }),
  saveImageBesideSource: (payload) => ipcRenderer.invoke("fs:save-image", payload || {}),
  saveImageDialog: (payload) => ipcRenderer.invoke("fs:save-as", payload || {}),
  revealFile: (filePath) => ipcRenderer.invoke("fs:reveal-file", filePath || ""),
  pickLoraFile: () => ipcRenderer.invoke("fs:pick-lora"),
  getUpdateState: () => ipcRenderer.invoke("updater:state"),
  checkForUpdates: () => ipcRenderer.invoke("updater:check"),
  applyUpdate: () => ipcRenderer.invoke("updater:apply"),
  onUpdateEvent: (cb) => {
    if (typeof cb !== "function") return () => {};
    const handler = (_ev, payload) => cb(payload);
    ipcRenderer.on("updater:event", handler);
    return () => ipcRenderer.removeListener("updater:event", handler);
  },
  installRuntime: () => ipcRenderer.invoke("setup:install-runtime"),
  onSetupEvent: (cb) => {
    if (typeof cb !== "function") return () => {};
    const handler = (_ev, payload) => cb(payload);
    ipcRenderer.on("setup:event", handler);
    return () => ipcRenderer.removeListener("setup:event", handler);
  },
});
