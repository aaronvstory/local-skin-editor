const { contextBridge } = require("electron");

contextBridge.exposeInMainWorld("localSkinDesktop", {
  engineUrl: process.env.LOCAL_SKIN_ENGINE_URL || "http://127.0.0.1:8742",
  token: process.env.LOCAL_SKIN_DESKTOP_TOKEN || "",
  platform: process.platform,
});
