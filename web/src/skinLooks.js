// One place for the Skin "look": two plain dials mapped onto the engine's real knobs.
// - Pore detail (0-100) -> Sigma-Lie factor (more negative = more micro-texture); at >= 70 the
//   detail LoRA joins in when it is installed.
// - Face lock (0-100)   -> ID Lock strength + release step; 0 = ID Lock off.
// The chips (Natural / Crisp / Max likeness) and the batch picker are just named dial positions.

export const LORA_PORE_THRESHOLD = 70;
export const DETAIL_LORA_IDS = ["hf_f2k_4b_consist"];

export const SKIN_LOOKS = [
  { key: "natural", label: "Natural", short: "Natural", pore: 40, lock: 62.5, tip: "Balanced pores, medium face lock" },
  { key: "crisp", label: "Crisp", short: "Crisp", pore: 80, lock: 0, tip: "Strongest pores + detail LoRA, face lock off" },
  { key: "likeness", label: "Max likeness", short: "Likeness", pore: 20, lock: 87.5, tip: "Gentle pores, strongest face lock" },
];

// AI Edit has no pore dial: only the face lock matters there.
export const EDIT_LOOKS = [
  { key: "camera", label: "Real camera", lock: 0, tip: "Free edit, no face lock" },
  { key: "strict", label: "Strict identity", lock: 75, tip: "Hold the face shape close to the photo" },
];

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const round = (v, d) => Math.round(v * 10 ** d) / 10 ** d;

export const poreToSigma = (pore) => round(-0.03 - (0.05 * clamp(pore, 0, 100)) / 100, 4);
export const sigmaToPore = (sigma) => clamp(Math.round(((-0.03 - sigma) / 0.05) * 100), 0, 100);

export const lockToId = (lock) =>
  lock <= 0
    ? { enabled: false }
    : { enabled: true, strength: round((0.4 * clamp(lock, 0, 100)) / 100, 3), end: lock >= 80 ? 0.8 : 0.75 }; // strong lock holds longer
export const idToLock = (enabled, strength) => (enabled ? clamp(Math.round((strength / 0.4) * 100), 0, 100) : 0);

export const poreLabel = (pore, loraOn) =>
  pore < 25 ? "gentle" : pore < 55 ? "balanced" : loraOn ? "strong + LoRA" : "strong";
export const lockLabel = (lock) => (lock <= 0 ? "off" : lock < 40 ? "light" : lock < 75 ? "medium" : "strong");

// Which named look the dials sit on (within 3 points), or null for a custom mix.
export const matchLook = (looks, pore, lock) =>
  looks.find((l) => (l.pore == null || Math.abs(l.pore - pore) <= 3) && Math.abs(l.lock - lock) <= 3)?.key || null;

// The installed detail LoRA that fits this model, or null.
export const findDetailLora = (loras, modelKey) =>
  loras.find((lr) => lr.installed && (lr.compatible_models || []).includes(modelKey) && DETAIL_LORA_IDS.includes(lr.id)) || null;

// Full engine params for a named look (used by the batch runner).
export const lookParams = (look, detailLora) => {
  const id = lockToId(look.lock);
  const withLora = look.pore >= LORA_PORE_THRESHOLD && detailLora;
  return {
    sigma_lie_enabled: true,
    sigma_lie_factor: poreToSigma(look.pore),
    id_guidance_enabled: id.enabled,
    ...(id.enabled ? { id_guidance_strength: id.strength, id_guidance_end: id.end } : {}),
    lora_id: withLora ? detailLora.id : null,
    ...(withLora ? { lora_scale: detailLora.default_weight || 0.65 } : {}),
  };
};
