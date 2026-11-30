/**
 * Local GPU Engine HTTP + WebSocket client.
 * Works inside Electron (same-origin loopback), local browser, or hosted Companion mode.
 */

export function defaultBaseUrl() {
  if (typeof window !== "undefined") {
    if (window.localSkinDesktop?.engineUrl) return window.localSkinDesktop.engineUrl;
    if (window.location.protocol === "http:" && (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost")) {
      return window.location.origin;
    }
  }
  return "http://127.0.0.1:8742";
}

function authHeaders() {
  const tok = typeof window !== "undefined" ? window.localSkinDesktop?.token : "";
  return tok ? { "X-Local-Skin-Token": tok } : {};
}

export async function apiGet(base, path) {
  const res = await fetch(`${base}${path}`, { headers: authHeaders() });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function apiPost(base, path, body = {}) {
  const res = await fetch(`${base}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    const e = new Error(err.detail || `HTTP ${res.status}`);
    e.status = res.status;
    throw e;
  }
  return res.json();
}

export function openEngineWs(base, onMessage, onStateChange) {
  const wsUrl = base.replace(/^http/, "ws") + "/v1/ws";
  let ws = null;
  let closed = false;
  let retryTimer = null;

  function connect() {
    if (closed) return;
    try {
      ws = new WebSocket(wsUrl);
      ws.onopen = () => onStateChange?.(true);
      ws.onmessage = (ev) => {
        try {
          onMessage?.(JSON.parse(ev.data));
        } catch {
          // ignore malformed event
        }
      };
      ws.onclose = () => {
        onStateChange?.(false);
        if (!closed) retryTimer = setTimeout(connect, 2500);
      };
      ws.onerror = () => ws?.close();
    } catch {
      onStateChange?.(false);
      if (!closed) retryTimer = setTimeout(connect, 2500);
    }
  }
  connect();

  return () => {
    closed = true;
    if (retryTimer) clearTimeout(retryTimer);
    try {
      ws?.close();
    } catch {
      // ignore
    }
  };
}
