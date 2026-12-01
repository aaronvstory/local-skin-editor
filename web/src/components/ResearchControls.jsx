import React, { useState } from "react";
import { ChevronDown, ChevronRight, FolderPlus, SlidersHorizontal, Sparkles } from "lucide-react";
import {
  DETAIL_LORA_IDS,
  EDIT_LOOKS,
  LORA_PORE_THRESHOLD,
  SKIN_LOOKS,
  findDetailLora,
  idToLock,
  lockLabel,
  lockToId,
  matchLook,
  poreLabel,
  poreToSigma,
  sigmaToPore,
} from "../skinLooks.js";

export default function ResearchControls({
  mode = "skin", // "skin" | "edit"
  advancedMode = false,
  onToggleAdvanced,
  models = [],
  selectedModel,
  onSelectModel,
  onOpenCatalog,
  loras = [],
  loraId,
  onChangeLoraId,
  loraScale,
  onChangeLoraScale,
  onImportLora,
  sigmaLieEnabled,
  onToggleSigmaLie,
  sigmaLieFactor,
  onChangeSigmaLieFactor,
  idGuidanceEnabled,
  onToggleIdGuidance,
  idGuidanceStrength,
  onChangeIdGuidanceStrength,
  idGuidanceEnd,
  onChangeIdGuidanceEnd,
  showModelSelector = true,
}) {
  const [tuningOpen, setTuningOpen] = useState(false);

  const curSpec = models.find((m) => m.key === selectedModel);
  const supportsSigma = curSpec ? curSpec.supports_sigma_lie !== false : true;
  const supportsId = (mode === "skin" || mode === "edit") && (curSpec ? curSpec.supports_id_guidance !== false : true);
  const supportsLora = curSpec ? curSpec.pipeline_type === "flux2_klein" : true;
  // Say so when the engine lacks Sigma-Lie / ID Lock (MLX on Mac), in Simple and Advanced mode.
  const unsupportedNote =
    curSpec && (mode === "skin" || mode === "edit") && (!supportsSigma || !supportsId) ? (
      <p className="text-[10.5px] leading-snug text-[#8f897d]">
        {[!supportsSigma && "Sigma-Lie", !supportsId && "ID Lock"].filter(Boolean).join(" and ")} off:{" "}
        {curSpec.label} does not support {!supportsSigma && !supportsId ? "them" : "it"}.
      </p>
    ) : null;

  const detailLora = findDetailLora(loras, selectedModel);

  // ── SIMPLE MODE (Default): two plain dials + named chips that move them ──
  if (!advancedMode) {
    const isSkin = mode === "skin";
    const looks = (isSkin ? SKIN_LOOKS : EDIT_LOOKS).filter((l) => supportsId || (isSkin ? l.key !== "likeness" : l.lock === 0));
    const pore = sigmaLieEnabled ? sigmaToPore(sigmaLieFactor) : -100; // Sigma-Lie off matches no named look
    const lock = supportsId ? idToLock(idGuidanceEnabled, idGuidanceStrength) : 0;
    // Without ID Lock (MLX on Mac) only the pore dial tells the looks apart.
    const active = supportsId
      ? matchLook(looks, isSkin ? pore : 0, lock)
      : matchLook(looks.map((l) => ({ ...l, lock: 0 })), isSkin ? pore : 0, 0);
    const activeLook = looks.find((l) => l.key === active);

    const setPore = (p) => {
      onToggleSigmaLie(true);
      onChangeSigmaLieFactor(poreToSigma(p));
      // The detail LoRA follows the pore dial; a LoRA picked by hand in Advanced is left alone.
      if (detailLora && p >= LORA_PORE_THRESHOLD && !loraId) {
        onChangeLoraId(detailLora.id);
        onChangeLoraScale(detailLora.default_weight || 0.65);
      } else if (p < LORA_PORE_THRESHOLD && DETAIL_LORA_IDS.includes(loraId)) {
        // Also when this model has no detail LoRA: do not carry one over from another model.
        onChangeLoraId("");
      }
    };
    const setLock = (q) => {
      const id = lockToId(q);
      onToggleIdGuidance(id.enabled);
      if (id.enabled) {
        onChangeIdGuidanceStrength(id.strength);
        onChangeIdGuidanceEnd(id.end);
      }
    };
    const applyLook = (l) => {
      if (isSkin) setPore(l.pore);
      else {
        onToggleSigmaLie(true);
        onChangeSigmaLieFactor(-0.05);
      }
      if (supportsId) setLock(l.lock);
    };

    const dial = (label, value, text, onChange, disabled = false) => (
      <div className={disabled ? "opacity-40" : ""}>
        <div className="mb-1 flex items-center justify-between text-[12px]">
          <span className="text-[#c8c3b8] whitespace-nowrap">{label}</span>
          <span className="font-mono-num text-[11px] text-[#f5f1e8] whitespace-nowrap">{text}</span>
        </div>
        <input
          type="range"
          min="0"
          max="100"
          step="1"
          value={value}
          disabled={disabled}
          onChange={(e) => onChange(Number(e.target.value))}
          style={{ "--pct": `${value}%` }}
          className="studio-slider"
        />
      </div>
    );

    return (
      <div className="flex flex-col gap-2.5 p-4">
        <div className="flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296] whitespace-nowrap">
            <Sparkles className="h-3 w-3 text-[#dfa958]" />
            <span>Look</span>
          </span>
          {curSpec && (
            <span className="truncate font-mono-num text-[10.5px] text-[#bdb7aa]" title={curSpec.label}>
              {curSpec.label.replace(" (Fast Default)", "").replace(" (Apache 2.0)", "")}
            </span>
          )}
        </div>

        <div className={`grid gap-1.5 ${looks.length === 3 ? "grid-cols-3" : looks.length === 2 ? "grid-cols-2" : "grid-cols-1"}`}>
          {looks.map((l) => (
            <button
              key={l.key}
              type="button"
              onClick={() => applyLook(l)}
              title={l.tip}
              className={`truncate rounded-lg border px-2 py-1.5 text-center text-[11.5px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,border-color,color] duration-150 ${
                active === l.key
                  ? "border-[#dfa958]/60 bg-[#dfa958]/16 text-[#f5dca8]"
                  : "border-white/[0.08] bg-[#171715] text-[#c7c1b4] hover:border-white/[0.16] hover:text-[#f5f1e8]"
              }`}
            >
              {l.label}
            </button>
          ))}
        </div>
        <p className="truncate text-[10.5px] text-[#969084]" title={activeLook?.tip}>
          {activeLook ? activeLook.tip : "Custom mix · chips are starting points"}
        </p>

        {isSkin &&
          dial(
            "Pore detail",
            Math.max(0, pore),
            supportsSigma || supportsLora ? poreLabel(pore, supportsLora && DETAIL_LORA_IDS.includes(loraId)) : "n/a",
            setPore,
            !supportsSigma && !supportsLora
          )}
        {dial("Face lock", lock, supportsId ? lockLabel(lock) : "n/a", setLock, !supportsId)}

        {onToggleAdvanced && (
          <button
            type="button"
            onClick={() => onToggleAdvanced(true)}
            className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-[#121211] px-2.5 py-1.5 text-[11px] text-[#a8a296] hover:border-white/[0.14] hover:text-[#e6e1d7] cursor-pointer transition-colors"
          >
            <span className="flex items-center gap-1.5 whitespace-nowrap">
              <SlidersHorizontal className="h-3 w-3" />
              <span>Advanced (Models, LoRAs, Sigma)</span>
            </span>
            <ChevronRight className="h-3 w-3 shrink-0" />
          </button>
        )}
        {unsupportedNote}
      </div>
    );
  }

  // ── ADVANCED MODE: Full model, LoRA, Sigma-Lie, and ID Lock controls ──
  const sigmaPct = ((sigmaLieFactor - -0.12) / 0.14) * 100;
  const idStrPct = (idGuidanceStrength / 0.6) * 100;
  const idEndPct = ((idGuidanceEnd - 0.3) / 0.65) * 100;
  const loraPct = (loraScale / 1.4) * 100;

  return (
    <div className="flex flex-col gap-3 p-4">
      {showModelSelector && models.length > 0 && (
        <div>
          <div className="mb-1.5 flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296]">
              Model Engine
            </span>
            {onOpenCatalog && (
              <button
                type="button"
                onClick={onOpenCatalog}
                className="text-[11px] font-medium text-[#cbc5b8] hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
              >
                Catalog
              </button>
            )}
          </div>
          <select
            value={selectedModel}
            onChange={(e) => onSelectModel(e.target.value)}
            className="w-full rounded-lg border border-white/[0.09] bg-[#171715] px-2.5 py-2 text-[12px] font-medium text-[#f5f1e8] focus:border-[#dfa958]/60 focus:outline-none"
          >
            {models.map((m) => (
              <option key={m.key} value={m.key} className="bg-[#171715]">
                {m.label} {m.installed ? "· Ready" : `· ${m.est_gb} GB`}
              </option>
            ))}
          </select>
        </div>
      )}

      {/* Quick Toggle Pills: Sigma-Lie & Late-Release ID Lock */}
      {(supportsSigma || supportsId) && (
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296]">
              Precision Controls
            </span>
            <button
              type="button"
              onClick={() => setTuningOpen((v) => !v)}
              className="flex items-center gap-1 text-[10.5px] font-medium text-[#bdb7aa] hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
            >
              <SlidersHorizontal className="h-3 w-3" />
              <span>Tune</span>
              {tuningOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
            </button>
          </div>

          <div className={`grid gap-1.5 ${supportsSigma && supportsId ? "grid-cols-2" : "grid-cols-1"}`}>
            {supportsSigma && (
              <button
                type="button"
                onClick={() => onToggleSigmaLie(!sigmaLieEnabled)}
                title="Lowers model-facing sigma mid-schedule so pores and micro-texture stay crisp instead of plastic"
                className={`flex items-center justify-between rounded-lg border px-2.5 py-1.5 text-[11px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,border-color,color] duration-150 ${
                  sigmaLieEnabled
                    ? "border-[#dfa958]/50 bg-[#dfa958]/14 text-[#f5d8a6]"
                    : "border-white/[0.08] bg-[#171715] text-[#bdb7aa] hover:text-[#e6e1d7]"
                }`}
              >
                <span>Sigma-Lie</span>
                <span className="font-mono-num text-[10px]">{sigmaLieEnabled ? "ON" : "OFF"}</span>
              </button>
            )}
            {supportsId && (
              <button
                type="button"
                onClick={() => onToggleIdGuidance(!idGuidanceEnabled)}
                title="Anchors structure to the reference latent until 75% of steps, then releases for final pore refinement"
                className={`flex items-center justify-between rounded-lg border px-2.5 py-1.5 text-[11px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,border-color,color] duration-150 ${
                  idGuidanceEnabled
                    ? "border-[#5ec28d]/45 bg-[#5ec28d]/12 text-[#9be0b8]"
                    : "border-white/[0.08] bg-[#171715] text-[#bdb7aa] hover:text-[#e6e1d7]"
                }`}
              >
                <span>ID Lock</span>
                <span className="font-mono-num text-[10px]">{idGuidanceEnabled ? "ON" : "OFF"}</span>
              </button>
            )}
          </div>

          {tuningOpen && (
            <div className="flex flex-col gap-2.5 rounded-lg border border-white/[0.07] bg-[#0e0e0d] p-2.5 animate-stage-enter">
              {supportsSigma && sigmaLieEnabled && (
                <div>
                  <div className="mb-0.5 flex items-center justify-between text-[11px]">
                    <span className="text-[#cbc5b8]">Sigma-Lie Boost</span>
                    <span className="font-mono-num text-[#dfa958]">{sigmaLieFactor.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min="-0.12"
                    max="0.02"
                    step="0.01"
                    value={sigmaLieFactor}
                    onChange={(e) => onChangeSigmaLieFactor(Number(e.target.value))}
                    style={{ "--pct": `${Math.max(0, Math.min(100, sigmaPct))}%` }}
                    className="studio-slider"
                  />
                </div>
              )}
              {supportsId && idGuidanceEnabled && (
                <>
                  <div>
                    <div className="mb-0.5 flex items-center justify-between text-[11px]">
                      <span className="text-[#cbc5b8]">ID Pull Strength</span>
                      <span className="font-mono-num text-[#9be0b8]">{idGuidanceStrength.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min="0.05"
                      max="0.60"
                      step="0.05"
                      value={idGuidanceStrength}
                      onChange={(e) => onChangeIdGuidanceStrength(Number(e.target.value))}
                      style={{ "--pct": `${Math.max(0, Math.min(100, idStrPct))}%` }}
                      className="studio-slider"
                    />
                  </div>
                  <div>
                    <div className="mb-0.5 flex items-center justify-between text-[11px]">
                      <span className="text-[#cbc5b8]">Release Step %</span>
                      <span className="font-mono-num text-[#9be0b8]">{Math.round(idGuidanceEnd * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      min="0.30"
                      max="0.95"
                      step="0.05"
                      value={idGuidanceEnd}
                      onChange={(e) => onChangeIdGuidanceEnd(Number(e.target.value))}
                      style={{ "--pct": `${Math.max(0, Math.min(100, idEndPct))}%` }}
                      className="studio-slider"
                    />
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      )}

      {unsupportedNote}

      {/* Optional LoRA Adapter Selector + Local .safetensors Import */}
      {supportsLora && (
        <div>
          <div className="mb-1.5 flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296]">
              LoRA Adapter
            </span>
            {onImportLora && (
              <button
                type="button"
                onClick={onImportLora}
                title="Import a local .safetensors LoRA file"
                className="flex items-center gap-1 text-[10.5px] font-medium text-[#dfa958] hover:text-[#f0c780] whitespace-nowrap cursor-pointer"
              >
                <FolderPlus className="h-3 w-3" />
                <span>Add .safetensors</span>
              </button>
            )}
          </div>
          <select
            value={loraId || "none"}
            onChange={(e) => onChangeLoraId(e.target.value === "none" ? "" : e.target.value)}
            className="w-full rounded-lg border border-white/[0.09] bg-[#171715] px-2.5 py-1.5 text-[11.5px] text-[#e6e1d7] focus:border-[#dfa958]/60 focus:outline-none"
          >
            <option value="none" className="bg-[#171715]">
              None (Base Model Only)
            </option>
            {loras.map((lr) => (
              <option key={lr.id} value={lr.id} className="bg-[#171715]">
                {lr.label} {lr.installed ? "· Local" : `· ${Math.round(lr.est_mb)} MB`}
              </option>
            ))}
          </select>
          {loraId && loraId !== "none" && (
            <div className="mt-2">
              <div className="mb-0.5 flex items-center justify-between text-[11px]">
                <span className="text-[#cbc5b8]">LoRA Weight</span>
                <span className="font-mono-num text-[#f5f1e8]">{loraScale.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.1"
                max="1.4"
                step="0.05"
                value={loraScale}
                onChange={(e) => onChangeLoraScale(Number(e.target.value))}
                style={{ "--pct": `${Math.max(0, Math.min(100, loraPct))}%` }}
                className="studio-slider"
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
