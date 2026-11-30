# UI direction: Local Skin Editor (WebApp and Electron)

Date: 2026-11-30.
Primary focus: turn an AI-looking portrait into a real, authentic photograph locally for `$0`.

## Reference lessons from Enhancor V4

Keep what works:

- **Hero draggable Before/After viewer**:
  - Full-height vertical split divider with a centered circular `< >` drag handle.
  - Clear `BEFORE` and `AFTER` corner pills and a subtle `Click and drag to compare` hint.
  - Fullscreen toggle button (`Expand`) in the top-right corner plus synced 400% zoom and pan.
- **Right-side `Last Generations` vertical filmstrip**:
  - Click any previous take to compare instantly without file browsing.
- **Clean output quality selector**:
  - `Native` (lossless delta paste-back), `2K`, and `4K` (local `spandrel` upscale).
- **Modular top navigation**:
  - Ship `Skin Editor`, `Upscaler`, and `Models & GPU` first.
  - Keep a modular tool structure so future local tools (`Retouch Portrait`, `Remove Light`, `Change Expression`, `Expand Image`) can plug in later without clutter.

Remove all noise and beat the commercial site:

- Zero promo banners, zero credit counters, zero plan upsells, zero unrelated video-model sidebars.
- Live `Skin Texture Adjuster` and 19 `Keep Certain Areas Unchanged` toggles recomposite from cache in under `200 ms` with zero GPU re-run.
- Hover on any of the 19 region toggles highlights that exact BiSeNet face class on the canvas.
- First-class Electron desktop apps for both Windows and macOS (`RealVisXL` on Apple Silicon MPS + BiSeNet ONNX on CPU).
