// Tagged filename and source-folder helpers matching selfie-gen-ultimate conventions.

export function shortEngineTag(engineKey) {
  const map = {
    flux2_klein: "klein4b",
    flux2_klein_base: "klein4b-base",
    flux2_klein_9b: "klein9b",
    qwen_image_21_turbo: "qwen21",
    realvisxl: "realvisxl",
  };
  return map[engineKey] || String(engineKey || "local").replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 16) || "local";
}

export function cleanStem(filename) {
  const base = String(filename || "image").split(/[\\/]/).pop() || "image";
  const dot = base.lastIndexOf(".");
  const stem = dot > 0 ? base.slice(0, dot) : base;
  return stem.replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 48) || "image";
}

export function dirnameFromPath(filePath) {
  if (!filePath) return "";
  const s = String(filePath);
  const idx = Math.max(s.lastIndexOf("\\"), s.lastIndexOf("/"));
  return idx > 0 ? s.slice(0, idx) : "";
}

export function shortFolderLabel(folderPath) {
  if (!folderPath) return "";
  const parts = String(folderPath).split(/[\\/]/).filter(Boolean);
  if (parts.length <= 2) return folderPath;
  return `.../${parts[parts.length - 2]}/${parts[parts.length - 1]}`;
}

export function buildTaggedFilename({
  sourceName = "photo",
  mode = "skin",
  engineKey = "flux2_klein",
  sigmaLie = false,
  idGuidance = false,
  loraId = "",
  identityCos = null,
  seed = null,
  aspect = "",
  ext = "png",
}) {
  const stem = cleanStem(sourceName);
  const parts = [stem, mode, shortEngineTag(engineKey)];
  if (aspect) parts.push(String(aspect).replace(":", "x"));
  if (sigmaLie) parts.push("sl");
  if (idGuidance) parts.push("id");
  if (loraId && loraId !== "none") {
    const lt = String(loraId).replace(/^local:/, "").replace(/\.safetensors$/i, "").replace(/[^a-zA-Z0-9]+/g, "").slice(0, 12);
    if (lt) parts.push(`lora-${lt}`);
  }
  if (identityCos != null && Number.isFinite(identityCos)) {
    parts.push(`${Math.round(identityCos * 100)}id`);
  }
  if (seed != null && seed !== "") {
    parts.push(`s${seed}`);
  }
  return `${parts.join("_")}.${ext}`;
}
