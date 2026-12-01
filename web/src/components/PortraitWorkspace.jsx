import React, { useState } from "react";
import { Camera, Dices, Loader2, X } from "lucide-react";
import CompareCanvas from "./CompareCanvas.jsx";
import GenerationOverlay from "./GenerationOverlay.jsx";
import HandoffBar from "./HandoffBar.jsx";
import PromptSlotPanel from "./PromptSlotPanel.jsx";
import ResearchControls from "./ResearchControls.jsx";
import ResizableInspector from "./ResizableInspector.jsx";
import StageHero from "./StageHero.jsx";

export default function PortraitWorkspace({
  refInput,
  onPickFile,
  onDropFile,
  onClearRef,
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
  aspectOptions,
  aspect,
  onChangeAspect,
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
  advancedMode = false,
  onToggleAdvanced,
}) {
  const [dragging, setDragging] = useState(false);

  const stageImage = result?.full_uri || refInput?.uri || null;
  const stageName = result ? `portrait_${result.job_id}.png` : refInput?.name || "portrait.png";
  const curModelSpec = (models || []).find((m) => m.key === selectedModel);
  const maxSteps = curModelSpec?.steps > 8 ? 32 : 8;
  const genBadges = [
    ...(sigmaLieEnabled && curModelSpec?.supports_sigma_lie !== false ? ["Sigma-Lie"] : []),
    ...(loraId ? ["LoRA"] : []),
  ];

  return (
    <div className="flex flex-1 min-h-0 overflow-hidden">
      {history.length > 0 && (
        <aside className="studio-scroll flex w-[84px] shrink-0 flex-col gap-2 overflow-y-auto border-r border-white/[0.07] bg-[#10100f] p-2">
          <div className="pt-1 text-center text-[9.5px] font-semibold uppercase tracking-[0.14em] text-[#969084] whitespace-nowrap">
            Takes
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
                <img src={item.preview_uri} alt="Take" className="h-16 w-full object-cover" />
                <div className="bg-[#171715] px-1.5 py-0.5 font-mono-num text-[9.5px] text-[#cbc5b8] truncate">
                  {item.identity_cos ? `${(item.identity_cos * 100).toFixed(0)}% ID` : `#${item.seed % 10000}`}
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
          onDropFile(e.dataTransfer.files?.[0]);
        }}
        className={`darkroom-stage relative flex flex-1 min-w-0 min-h-0 flex-col ${
          dragging ? "ring-2 ring-inset ring-[#dfa958]/70" : ""
        }`}
      >
        <GenerationOverlay
          active={running}
          mode="portrait"
          progress={progress}
          modelLabel={curModelSpec?.label || "FLUX.2 klein 4B"}
          badges={genBadges}
        />
        {result && result.ref_uri ? (
          <CompareCanvas
            leftSrc={result.ref_uri}
            rightSrc={result.preview_uri}
            leftLabel="Reference"
            rightLabel={`Generated · ${result.dims}`}
            toolbarLeft={
              <div className="flex items-center gap-2">
                <span className="font-mono-num text-[11px] text-[#cbc5b8] whitespace-nowrap">
                  {result.warm_s}s · {result.dims}
                </span>
                {result.identity_cos != null && (
                  <span className="rounded bg-[#5ec28d]/12 px-1.5 py-0.5 font-mono-num text-[10.5px] font-medium text-[#5ec28d] whitespace-nowrap">
                    {(result.identity_cos * 100).toFixed(1)}% ID
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => onChangeSeedText(String(result.seed))}
                  title="Lock this exact seed"
                  className="rounded border border-white/[0.08] bg-[#171715] px-1.5 py-0.5 font-mono-num text-[10.5px] text-[#c8c3b8] hover:border-[#dfa958]/50 hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
                >
                  seed {result.seed}
                </button>
              </div>
            }
            toolbarRight={
              <HandoffBar
                currentTab="portrait"
                onSend={(dest) => onSendImage(dest, result.full_uri, `portrait_${result.job_id}.png`)}
              />
            }
          />
        ) : result ? (
          <div className="flex flex-1 min-h-0 flex-col">
            <div className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-white/[0.07] bg-[#121211]/90 px-4">
              <div className="flex items-center gap-2">
                <span className="font-mono-num text-[11px] text-[#cbc5b8] whitespace-nowrap">
                  Text-to-Portrait · {result.warm_s}s · {result.dims}
                </span>
                <button
                  type="button"
                  onClick={() => onChangeSeedText(String(result.seed))}
                  title="Lock this exact seed"
                  className="rounded border border-white/[0.08] bg-[#171715] px-1.5 py-0.5 font-mono-num text-[10.5px] text-[#c8c3b8] hover:border-[#dfa958]/50 hover:text-[#dfa958] whitespace-nowrap cursor-pointer"
                >
                  seed {result.seed}
                </button>
              </div>
              <HandoffBar
                currentTab="portrait"
                onSend={(dest) => onSendImage(dest, result.full_uri, `portrait_${result.job_id}.png`)}
              />
            </div>
            <div className="flex flex-1 min-h-0 items-center justify-center p-6">
              <img
                src={result.preview_uri}
                alt="Generated portrait"
                className="max-h-full max-w-full rounded-lg object-contain outline outline-1 -outline-offset-1 outline-white/10 shadow-[0_24px_70px_rgba(0,0,0,0.65)]"
              />
            </div>
          </div>
        ) : refInput ? (
          <div className="flex flex-1 min-h-0 flex-col">
            <div className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-white/[0.07] bg-[#121211]/90 px-4">
              <span className="text-[11.5px] font-medium text-[#c8c3b8] truncate">
                Reference loaded: <span className="text-[#f5f1e8]">{refInput.name}</span>
              </span>
              {stageImage && (
                <HandoffBar
                  currentTab="portrait"
                  onSend={(dest) => onSendImage(dest, stageImage, stageName)}
                />
              )}
            </div>
            <div className="flex flex-1 min-h-0 items-center justify-center p-8">
              <img
                src={refInput.uri}
                alt="Reference portrait"
                className="max-h-full max-w-full rounded-lg object-contain outline outline-1 -outline-offset-1 outline-white/10 shadow-[0_24px_70px_rgba(0,0,0,0.65)]"
              />
            </div>
          </div>
        ) : (
          <StageHero
            icon={<Camera className="h-5 w-5" />}
            titleLead="Generate portraits,"
            titleAccent="locally."
            description="Turn one reference face into a new candid selfie in any scene, or generate from text alone with your saved prompt slots."
            primaryLabel="Open Reference"
            onPrimary={onPickFile}
            activePhoto={activePhoto}
            onUseActivePhoto={onUseActivePhoto}
            demoAvailable={demoAvailable}
            onLoadDemo={onLoadDemo}
            specs={["FLUX.2 klein 4B", "10 Saved Slots", "Wildcards", "$0 Offline"]}
          />
        )}
      </section>

      {/* Right Precision Inspector (Draggable Width) */}
      <ResizableInspector width={inspectorWidth} onChangeWidth={onChangeInspectorWidth}>
        <div className="studio-scroll flex-1 overflow-y-auto divide-y divide-white/[0.07]">
          {/* Reference Photo Strip */}
          <div className="p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296]">
                Reference Photo
              </span>
              <div className="flex items-center gap-2">
                {refInput && (
                  <>
                    <button
                      type="button"
                      onClick={onPickFile}
                      className="text-[11px] font-medium text-[#dfa958] hover:text-[#f0c780] whitespace-nowrap cursor-pointer"
                    >
                      Replace
                    </button>
                    <button
                      type="button"
                      onClick={onClearRef}
                      title="Clear reference for text-only generation"
                      className="text-[#a8a296] hover:text-[#f5f1e8] cursor-pointer"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </>
                )}
              </div>
            </div>
            <button
              type="button"
              onClick={onPickFile}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                e.stopPropagation();
                onDropFile(e.dataTransfer.files?.[0]);
              }}
              className="flex w-full items-center gap-3 rounded-lg border border-white/[0.08] bg-[#171715] p-2 text-left hover:border-white/[0.16] cursor-pointer transition-[border-color] duration-150"
            >
              {refInput ? (
                <img
                  src={refInput.uri}
                  alt="Reference"
                  className="h-10 w-10 shrink-0 rounded object-cover outline outline-1 -outline-offset-1 outline-white/10"
                />
              ) : (
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded bg-[#0e0e0d] text-[#a8a296]">
                  <Camera className="h-4 w-4" />
                </div>
              )}
              <div className="min-w-0 flex-1">
                <div className="truncate text-[12px] font-medium text-[#f5f1e8]">
                  {refInput ? refInput.name : "Drop or pick reference..."}
                </div>
                <div className="text-[10.5px] text-[#a8a296] whitespace-nowrap">
                  {refInput ? "Identity reference active" : "Optional · empty = text-only"}
                </div>
              </div>
            </button>
          </div>

          {/* 10 Editable Saved Prompt Slots */}
          <PromptSlotPanel
            label="Saved Prompt Slots"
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
            placeholder="Describe the candid selfie scene, lighting, wardrobe, and realism instructions..."
            lastPicks={result?.wildcard_picks || []}
          />

          {/* Output Ratio */}
          <div className="p-4">
            <div className="mb-2.5 text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296]">
              Output Frame Ratio
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {aspectOptions.map((ar) => {
                const active = aspect === ar.id;
                return (
                  <button
                    key={ar.id}
                    type="button"
                    onClick={() => onChangeAspect(ar.id)}
                    className={`flex flex-col items-center justify-center gap-1.5 rounded-lg border py-2 cursor-pointer transition-[background-color,border-color,color] duration-150 ${
                      active
                        ? "border-[#dfa958]/60 bg-[#dfa958]/12 text-[#f5f1e8]"
                        : "border-white/[0.07] bg-[#171715] text-[#bdb7aa] hover:text-[#e6e1d7]"
                    }`}
                  >
                    <span
                      className={`block rounded-[2px] border ${
                        active ? "border-[#dfa958]" : "border-[#969084]"
                      }`}
                      style={{ width: `${ar.w}px`, height: `${ar.h}px` }}
                    />
                    <span className="font-mono-num text-[11px] font-medium">{ar.id}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Model Engine, Sigma-Lie & LoRA (Simple presets by default, full knobs in Advanced) */}
          <ResearchControls
            mode="portrait"
            advancedMode={advancedMode}
            onToggleAdvanced={onToggleAdvanced}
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
            idGuidanceEnabled={false}
            onToggleIdGuidance={() => {}}
            idGuidanceStrength={0}
            onChangeIdGuidanceStrength={() => {}}
            idGuidanceEnd={0.75}
            onChangeIdGuidanceEnd={() => {}}
          />

          {/* Steps & Seed (Advanced Mode only) */}
          {advancedMode && (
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
              <div className="mt-1 text-[10.5px] text-[#969084]">
                {curModelSpec?.steps === 24
                  ? "24 steps recommended for undistilled Base"
                  : curModelSpec?.steps === 8
                    ? "Qwen-Image-2.1-Turbo uses its 8-step schedule"
                    : "4 steps is FLUX.2 klein optimal (~9s on RTX 4090)"}
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-[10px] font-semibold uppercase tracking-[0.14em] text-[#a8a296]">
                Seed (Empty = Random)
              </label>
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  inputMode="numeric"
                  value={seedText}
                  onChange={(e) => onChangeSeedText(e.target.value.replace(/[^0-9]/g, ""))}
                  placeholder="Random each run"
                  className="min-w-0 flex-1 rounded-lg border border-white/[0.09] bg-[#171715] px-2.5 py-1.5 font-mono-num text-[12px] text-[#f5f1e8] placeholder:text-[#969084] focus:border-[#dfa958]/60 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => onChangeSeedText("")}
                  title="Switch back to random seed"
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-white/[0.09] bg-[#171715] text-[#cbc5b8] hover:border-[#dfa958]/50 hover:text-[#dfa958] cursor-pointer"
                >
                  <Dices className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>
          )}
        </div>

        {/* Pinned Primary Action */}
        <div className="shrink-0 border-t border-white/[0.08] bg-[#10100f] p-4">
          {running && (
            <div className="mb-2.5">
              <div className="mb-1 flex items-center justify-between text-[10.5px] text-[#cbc5b8]">
                <span className="truncate">{progress.detail || "Generating portrait..."}</span>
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
            disabled={!promptValue.trim() || running || isDownloading}
            className={`studio-cta flex w-full items-center justify-center gap-2 rounded-lg py-2.5 text-[12.5px] font-semibold disabled:opacity-40 whitespace-nowrap cursor-pointer ${running ? "is-running" : ""}`}
          >
            {running ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Generating Portrait...</span>
              </>
            ) : (
              <>
                <Camera className="h-3.5 w-3.5" />
                <span>{refInput ? "Generate Portrait · $0 Local" : "Generate Text-Only · $0"}</span>
              </>
            )}
          </button>
        </div>
      </ResizableInspector>
    </div>
  );
}
