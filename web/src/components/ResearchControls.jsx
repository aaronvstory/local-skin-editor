import React, { useState } from "react";
import { ChevronDown, ChevronRight, FolderPlus, SlidersHorizontal, Sparkles } from "lucide-react";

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

  // Pick the best installed detail LoRA compatible with the active model (for Crisp Pores preset)
  const preferredDetailLora =
    loras.find(
      (lr) =>
        lr.installed &&
        (lr.compatible_models || []).includes(selectedModel) &&
        ["hf_f2k_4b_consist"].includes(lr.id)
    ) || null;

  const activeSimplePreset = (() => {
    if (mode === "skin") {
      if (loraId || (sigmaLieEnabled && !idGuidanceEnabled && sigmaLieFactor <= -0.06)) return "crisp";
      if (idGuidanceEnabled && idGuidanceStrength >= 0.32) return "fidelity";
      return "natural";
    }
    if (supportsId && idGuidanceEnabled && idGuidanceStrength >= 0.25) return "strict";
    return "camera";
  })();

  const applySimplePreset = (presetKey) => {
    if (mode === "skin") {
      if (presetKey === "natural") {
        onToggleSigmaLie(true);
        onChangeSigmaLieFactor(-0.05);
        onToggleIdGuidance(true);
        onChangeIdGuidanceStrength(0.25);
        onChangeIdGuidanceEnd(0.75);
        onChangeLoraId("");
      } else if (presetKey === "crisp") {
        onToggleSigmaLie(true);
        onChangeSigmaLieFactor(-0.07);
        onToggleIdGuidance(false);
        if (preferredDetailLora) {
          onChangeLoraId(preferredDetailLora.id);
          onChangeLoraScale(preferredDetailLora.default_weight || 0.65);
        } else {
          onChangeLoraId("");
        }
      } else if (presetKey === "fidelity") {
        onToggleSigmaLie(true);
        onChangeSigmaLieFactor(-0.04);
        onToggleIdGuidance(true);
        onChangeIdGuidanceStrength(0.35);
        onChangeIdGuidanceEnd(0.8);
        onChangeLoraId("");
      }
      return;
    }
    if (presetKey === "camera") {
      onToggleSigmaLie(true);
      onChangeSigmaLieFactor(-0.05);
      onToggleIdGuidance(false);
      onChangeLoraId("");
    } else if (presetKey === "strict") {
      onToggleSigmaLie(true);
      onChangeSigmaLieFactor(-0.05);
      onToggleIdGuidance(true);
      onChangeIdGuidanceStrength(0.3);
      onChangeIdGuidanceEnd(0.75);
      onChangeLoraId("");
    }
  };

  // ── SIMPLE MODE (Default): Clean 1-click presets, zero jargon ──
  if (!advancedMode) {
    const presetList =
      mode === "skin"
        ? [
            ["natural", "Natural Camera", "Balanced pores and locked likeness"],
            [
              "crisp",
              "Crisp Pores",
              preferredDetailLora
                ? `Stronger skin texture with ${preferredDetailLora.label}`
                : "Stronger skin texture and micro-detail",
            ],
            ["fidelity", "Max Fidelity", "Strictest face lock with gentle pores"],
          ]
        : [
            ["camera", "Real Camera", "Candid natural smartphone look"],
            ["strict", "Strict Identity", "Hold reference facial geometry tighter"],
          ];
    // These two presets only change ID Lock settings; offer them only where ID Lock runs.
    const shownPresets = presetList.filter(([key]) => supportsId || (key !== "fidelity" && key !== "strict"));

    return (
      <div className="flex flex-col gap-2.5 p-4">
        <div className="flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296] whitespace-nowrap">
            <Sparkles className="h-3 w-3 text-[#dfa958]" />
            <span>Look Preset</span>
          </span>
          {curSpec && (
            <span className="truncate font-mono-num text-[10.5px] text-[#bdb7aa]" title={curSpec.label}>
              {curSpec.label.replace(" (Fast Default)", "").replace(" (Apache 2.0)", "")}
            </span>
          )}
        </div>

        <div className={`grid gap-1.5 ${shownPresets.length === 3 ? "grid-cols-3" : "grid-cols-2"}`}>
          {shownPresets.map(([k, lbl, tip]) => {
            const active = activeSimplePreset === k;
            return (
              <button
                key={k}
                type="button"
                onClick={() => applySimplePreset(k)}
                title={tip}
                className={`rounded-lg border px-2 py-2 text-center text-[11.5px] font-medium whitespace-nowrap cursor-pointer transition-[background-color,border-color,color] duration-150 ${
                  active
                    ? "border-[#dfa958]/60 bg-[#dfa958]/16 text-[#f5dca8]"
                    : "border-white/[0.08] bg-[#171715] text-[#c7c1b4] hover:border-white/[0.16] hover:text-[#f5f1e8]"
                }`}
              >
                {lbl}
              </button>
            );
          })}
        </div>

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
