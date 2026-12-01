import React, { useState } from "react";
import { Dices, ImagePlus, Layers, Loader2, RefreshCw, Sparkles, Upload, Wand2, X } from "lucide-react";
import CompareCanvas from "./CompareCanvas.jsx";
import GenerationOverlay from "./GenerationOverlay.jsx";
import HandoffBar from "./HandoffBar.jsx";
import PromptSlotPanel from "./PromptSlotPanel.jsx";
import ResearchControls from "./ResearchControls.jsx";
import ResizableInspector from "./ResizableInspector.jsx";

export default function EditWorkspace({
  srcInput,
  ref2Input,
  onPickSrc,
  onDropSrc,
  onPickRef2,
  onDropRef2,
  onClearRef2,
  onLoadDemo,
  demoAvailable,
  activePhoto,
  onUseActivePhoto,
  slots,
  activeSlot,
  onSelectSlot,
  titleValue,
  onChangeTitle,
  promptValue,
  onChangePrompt,
  dirty,
  savingSlot,
  justSaved,
  onSaveSlot,
  onResetSlot,
  steps,
  onChangeSteps,
  seedText,
  onChangeSeedText,
  running,
  isDownloading,
  progress,
  result,
  history,
  onSelectHistory,
  onChainOutput,
  onRun,
  onSendImage,
  inspectorWidth,
  onChangeInspectorWidth,
  models,
  selectedModel,
  onSelectModel,
  onOpenCatalog,
  loras,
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
}) {
  const [dragging, setDragging] = useState(false);

  const stageImage = result?.full_uri || srcInput?.uri || null;
  const stageName = result ? `edit_${result.job_id}.png` : srcInput?.name || "edit.png";
  const curModelSpec = (models || []).find((m) => m.key === selectedModel);
  const maxSteps = curModelSpec?.steps > 8 ? 32 : 8;
  const genBadges = [
    ...(sigmaLieEnabled && curModelSpec?.supports_sigma_lie !== false ? ["Sigma-Lie"] : []),
    ...(idGuidanceEnabled && curModelSpec?.supports_id_guidance !== false ? ["ID Lock"] : []),
    ...(loraId ? ["LoRA"] : []),
  ];

  return (
    <div className="flex flex-1 min-h-0 overflow-hidden">
      {history.length > 0 && (
        <aside className="studio-scroll flex w-[84px] shrink-0 flex-col gap-2 overflow-y-auto border-r border-white/[0.07] bg-[#10100f] p-2">
          <div className="pt-1 text-center text-[9.5px] font-semibold uppercase tracking-[0.14em] text-[#6b675f] whitespace-nowrap">
            Edits
          </div>
          {history.map((item) => {
            const active = result?.job_id === item.job_id;
            return (
              <button
                key={item.job_id}
                type="button"
                onClick={() => onSelectHistory(item)}
                className={`overflow-hidden rounded-md border text-left cursor-pointer transition-[border-color] duration-150 ${
                  active ? "border-[#dfa958]" : "border-white/[0.08] hover:border-white/25"
                }`}
              >
                <img src={item.preview_uri} alt="Edit" className="h-16 w-full object-cover" />
                <div className="bg-[#171715] px-1.5 py-0.5 font-mono-num text-[9.5px] text-[#a49f94] truncate">
                  {item.identity_cos ? `${(item.identity_cos * 100).toFixed(0)}% ID` : item.out_dims}
                </div>
              </button>
            );
          })}
        </aside>
      )}

      {/* Center Darkroom Stage */}
      <section
        onDragOver={(e) => {
          e.preventDefault();
          if (!dragging) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          onDropSrc(e.dataTransfer.files?.[0]);
        }}
        className={`darkroom-stage relative flex flex-1 min-w-0 min-h-0 flex-col ${
          dragging ? "ring-2 ring-inset ring-[#dfa958]/70" : ""
        }`}
      >
        <GenerationOverlay
          active={running}
          mode="edit"
          progress={progress}
          modelLabel={curModelSpec?.label || "FLUX.2 klein 4B"}
          badges={genBadges}
        />
        {result ? (
          <CompareCanvas
            leftSrc={result.orig_uri}
            rightSrc={result.preview_uri}
            leftLabel="Original"
            rightLabel={`AI Edit · ${result.out_dims}`}
            toolbarLeft={
              <div className="flex items-center gap-2">
                <span className="font-mono-num text-[11px] text-[#a49f94] whitespace-nowrap">
                  {result.warm_s}s · {result.out_dims}
                </span>
                {result.identity_cos != null && (
                  <span className="rounded bg-[#5ec28d]/12 px-1.5 py-0.5 font-mono-num text-[10.5px] font-medium text-[#5ec28d] whitespace-nowrap">
                    {(result.identity_cos * 100).toFixed(1)}% ID
                  </span>
                )}
                <button
                  type="button"
                  onClick={onChainOutput}
                  title="Promote this edit result to become the new source image for another pass"
                  className="flex items-center gap-1 rounded-lg border border-[#dfa958]/40 bg-[#dfa958]/10 px-2 py-1 text-[11px] font-medium text-[#f1d5a5] hover:bg-[#dfa958]/18 whitespace-nowrap cursor-pointer"
                >
                  <RefreshCw className="h-3 w-3" />
                  <span>Chain Edit</span>
                </button>
              </div>
            }
            toolbarRight={
              <HandoffBar
                currentTab="edit"
                onSend={(dest) => onSendImage(dest, result.full_uri, `edit_${result.job_id}.png`)}
              />
            }
          />
        ) : srcInput ? (
          <div className="flex flex-1 min-h-0 flex-col">
            <div className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-white/[0.07] bg-[#121211]/90 px-4">
              <span className="text-[11.5px] font-medium text-[#c8c3b8] truncate">
                Editing: <span className="text-[#f5f1e8]">{srcInput.name}</span>
              </span>
              {stageImage && (
                <HandoffBar
                  currentTab="edit"
                  onSend={(dest) => onSendImage(dest, stageImage, stageName)}
                />
              )}
            </div>
            <div className="flex flex-1 min-h-0 items-center justify-center p-8">
              <img
                src={srcInput.uri}
                alt="Ready to edit"
                className="max-h-full max-w-full rounded-lg object-contain outline outline-1 -outline-offset-1 outline-white/10 shadow-[0_24px_70px_rgba(0,0,0,0.65)]"
              />
            </div>
          </div>
        ) : (
          <div className="darkroom-grid relative flex flex-1 flex-col items-center justify-center p-10">
            <div className="pointer-events-none absolute inset-10">
              <div className="absolute top-0 left-0 h-5 w-5 border-t border-l border-white/15" />
              <div className="absolute top-0 right-0 h-5 w-5 border-t border-r border-white/15" />
              <div className="absolute bottom-0 left-0 h-5 w-5 border-b border-l border-white/15" />
              <div className="absolute bottom-0 right-0 h-5 w-5 border-b border-r border-white/15" />
            </div>

            <div className="relative z-10 flex max-w-[460px] flex-col items-center text-center">
              <div className="mb-5 flex h-11 w-11 items-center justify-center rounded-xl border border-[#dfa958]/35 bg-[#171614] text-[#dfa958]">
                <Wand2 className="h-5 w-5" />
              </div>
              <h1 className="font-editorial text-[42px] leading-[1.04] tracking-[-0.01em] text-[#f5f1e8]">
                Edit by instruction, <span className="italic text-[#dfa958]">offline.</span>
              </h1>
              <p className="mt-3 text-[13px] leading-relaxed text-[#9e998e]">
                Remove glasses, swap outfits, adjust lighting, or clean up backgrounds with FLUX.2 klein 4B. Pre-seeded with your AI Studio presets.
              </p>
              <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
                <button
                  type="button"
                  onClick={onPickSrc}
                  className="flex items-center gap-2 rounded-lg bg-[#f5f1e8] px-4 py-2 text-[12.5px] font-semibold text-[#0d0d0c] hover:bg-white enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
                >
                  <Upload className="h-3.5 w-3.5" />
                  <span>Open Photo</span>
                </button>
                {activePhoto && (
                  <button
                    type="button"
                    onClick={onUseActivePhoto}
                    className="flex items-center gap-1.5 rounded-lg border border-[#dfa958]/40 bg-[#dfa958]/10 px-3.5 py-2 text-[12.5px] font-medium text-[#f1d5a5] hover:bg-[#dfa958]/18 enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[background-color,transform] duration-150"
                  >
                    <ImagePlus className="h-3.5 w-3.5 text-[#dfa958]" />
                    <span>Use Active Photo</span>
                  </button>
                )}
                {demoAvailable && (
                  <button
                    type="button"
                    onClick={onLoadDemo}
                    className="flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#171715] px-3.5 py-2 text-[12.5px] font-medium text-[#e6e1d7] hover:border-[#dfa958]/50 hover:text-[#dfa958] enabled:active:scale-[0.96] whitespace-nowrap cursor-pointer transition-[border-color,color,transform] duration-150"
                  >
                    <Sparkles className="h-3.5 w-3.5 text-[#dfa958]" />
                    <span>Try Demo Portrait</span>
                  </button>
                )}
              </div>
              <div className="mt-8 flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 border-t border-white/[0.08] pt-4 text-[11px] text-[#7a756c]">
                <span className="whitespace-nowrap">FLUX.2 klein 4B</span>
                <span>·</span>
                <span className="whitespace-nowrap">Multi-Image Ref</span>
                <span>·</span>
                <span className="whitespace-nowrap">Chain Edits</span>
                <span>·</span>
                <span className="whitespace-nowrap">$0 Offline</span>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Right Precision Inspector (Draggable Width) */}
      <ResizableInspector width={inspectorWidth} onChangeWidth={onChangeInspectorWidth}>
        <div className="studio-scroll flex-1 overflow-y-auto divide-y divide-white/[0.07]">
          {/* Source Image Strip */}
          <div className="flex flex-col gap-2.5 p-4">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c]">
                Source Photo
              </span>
              {srcInput && (
                <button
                  type="button"
                  onClick={onPickSrc}
                  className="text-[11px] font-medium text-[#dfa958] hover:text-[#f0c780] whitespace-nowrap cursor-pointer"
                >
                  Replace
                </button>
              )}
            </div>
            <button
              type="button"
              onClick={onPickSrc}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                e.stopPropagation();
                onDropSrc(e.dataTransfer.files?.[0]);
              }}
              className="flex w-full items-center gap-3 rounded-lg border border-white/[0.08] bg-[#171715] p-2 text-left hover:border-white/[0.16] cursor-pointer transition-[border-color] duration-150"
            >
              {srcInput ? (
                <img
                  src={srcInput.uri}
                  alt="Source"
                  className="h-10 w-10 shrink-0 rounded object-cover outline outline-1 -outline-offset-1 outline-white/10"
                />
              ) : (
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded bg-[#0e0e0d] text-[#7a756c]">
                  <Wand2 className="h-4 w-4" />
                </div>
              )}
              <div className="min-w-0 flex-1">
                <div className="truncate text-[12px] font-medium text-[#f5f1e8]">
                  {srcInput ? srcInput.name : "Choose photo to edit..."}
                </div>
                <div className="text-[10.5px] text-[#7a756c] whitespace-nowrap">
                  Drag &amp; drop · Ctrl+V · 100% local
                </div>
              </div>
            </button>

            {/* Optional 2nd Reference Image */}
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onPickRef2}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  onDropRef2(e.dataTransfer.files?.[0]);
                }}
                className="flex min-w-0 flex-1 items-center gap-2 rounded-lg border border-dashed border-white/[0.1] bg-[#0e0e0d] px-2.5 py-1.5 text-left hover:border-[#dfa958]/40 cursor-pointer"
              >
                {ref2Input ? (
                  <img
                    src={ref2Input.uri}
                    alt="Ref 2"
                    className="h-6 w-6 shrink-0 rounded object-cover"
                  />
                ) : (
                  <Layers className="h-3.5 w-3.5 shrink-0 text-[#7a756c]" />
                )}
                <span className="truncate text-[11px] text-[#a49f94]">
                  {ref2Input ? `Ref 2: ${ref2Input.name}` : "+ Optional 2nd reference (outfit/style)"}
                </span>
              </button>
              {ref2Input && (
                <button
                  type="button"
                  onClick={onClearRef2}
                  title="Remove 2nd reference"
                  className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-white/[0.08] bg-[#171715] text-[#8e897f] hover:text-[#f5f1e8] cursor-pointer"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          </div>

          {/* 10 Editable Edit Presets / Slots */}
          <PromptSlotPanel
            label="Edit Presets & Slots"
            slots={slots}
            activeSlot={activeSlot}
            onSelectSlot={onSelectSlot}
            titleValue={titleValue}
            onChangeTitle={onChangeTitle}
            promptValue={promptValue}
            onChangePrompt={onChangePrompt}
            dirty={dirty}
            saving={savingSlot}
            justSaved={justSaved}
            onSave={onSaveSlot}
            onResetSlot={onResetSlot}
            placeholder="Describe the edit instruction (e.g. remove glasses, swap shirt to navy hoodie, soften harsh shadow)..."
            lastPicks={result?.wildcard_picks || []}
          />

          {/* Model Engine, Sigma-Lie, ID Lock & LoRA */}
          <ResearchControls
            mode="edit"
            models={models}
            selectedModel={selectedModel}
            onSelectModel={onSelectModel}
            onOpenCatalog={onOpenCatalog}
            loras={loras}
            loraId={loraId}
            onChangeLoraId={onChangeLoraId}
            loraScale={loraScale}
            onChangeLoraScale={onChangeLoraScale}
            onImportLora={onImportLora}
            sigmaLieEnabled={sigmaLieEnabled}
            onToggleSigmaLie={onToggleSigmaLie}
            sigmaLieFactor={sigmaLieFactor}
            onChangeSigmaLieFactor={onChangeSigmaLieFactor}
            idGuidanceEnabled={idGuidanceEnabled}
            onToggleIdGuidance={onToggleIdGuidance}
            idGuidanceStrength={idGuidanceStrength}
            onChangeIdGuidanceStrength={onChangeIdGuidanceStrength}
            idGuidanceEnd={idGuidanceEnd}
            onChangeIdGuidanceEnd={onChangeIdGuidanceEnd}
          />

          {/* Steps & Seed */}
          <div className="flex flex-col gap-3 p-4">
            <div>
              <div className="mb-1 flex items-center justify-between text-[12px]">
                <span className="text-[#c8c3b8]">Inference Steps</span>
                <span className="font-mono-num text-[#f5f1e8]">{steps}</span>
              </div>
              <input
                type="range"
                min="2"
                max={maxSteps}
                step="1"
                value={Math.min(maxSteps, steps)}
                onChange={(e) => onChangeSteps(Number(e.target.value))}
                style={{ "--pct": `${((Math.min(maxSteps, steps) - 2) / Math.max(1, maxSteps - 2)) * 100}%` }}
                className="studio-slider"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-[10px] font-semibold uppercase tracking-[0.14em] text-[#7a756c]">
                Seed (Empty = Random)
              </label>
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  inputMode="numeric"
                  value={seedText}
                  onChange={(e) => onChangeSeedText(e.target.value.replace(/[^0-9]/g, ""))}
                  placeholder="Random each run"
                  className="min-w-0 flex-1 rounded-lg border border-white/[0.09] bg-[#171715] px-2.5 py-1.5 font-mono-num text-[12px] text-[#f5f1e8] placeholder:text-[#6b675f] focus:border-[#dfa958]/60 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => onChangeSeedText("")}
                  title="Switch back to random seed"
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-white/[0.09] bg-[#171715] text-[#a49f94] hover:border-[#dfa958]/50 hover:text-[#dfa958] cursor-pointer"
                >
                  <Dices className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* Pinned Primary Action */}
        <div className="shrink-0 border-t border-white/[0.08] bg-[#10100f] p-4">
          {running && (
            <div className="mb-2.5">
              <div className="mb-1 flex items-center justify-between text-[10.5px] text-[#a49f94]">
                <span className="truncate">{progress.detail || "Applying local AI edit..."}</span>
                <span className="ml-2 font-mono-num text-[#dfa958]">{progress.pct}%</span>
              </div>
              <div className="h-[2px] overflow-hidden rounded-full bg-white/[0.08]">
                <div
                  className="h-full bg-[#dfa958] transition-[width] duration-200"
                  style={{ width: `${progress.pct}%` }}
                />
              </div>
            </div>
          )}
          <button
            type="button"
            onClick={onRun}
            disabled={!srcInput || !promptValue.trim() || running || isDownloading}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#f5f1e8] py-2.5 text-[12.5px] font-semibold text-[#0d0d0c] hover:bg-white enabled:active:scale-[0.96] disabled:opacity-35 whitespace-nowrap cursor-pointer transition-[background-color,opacity,transform] duration-150"
          >
            {running ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Applying AI Edit...</span>
              </>
            ) : (
              <>
                <Wand2 className="h-3.5 w-3.5" />
                <span>Apply AI Edit · $0 Local</span>
              </>
            )}
          </button>
        </div>
      </ResizableInspector>
    </div>
  );
}
