# Local Skin Editor

Free, 100% local skin texture restoration and portrait upscale engine.
Zero cloud APIs.
Zero paid credits.
Photos never leave the local machine.

## Architecture

One local GPU engine serves three surfaces:

- Local Python engine and FastAPI server on `127.0.0.1:8742`.
- Standalone web app and Electron desktop shell (Windows and macOS).
- Local Skin Editor section inside `selfie-gen-ultimate` AI Studio.

## Current status

- Phase 0 (4-engine local GPU bake-off) is active in `bakeoff/run_bakeoff.py`.
- Product engine and UI code begin after Phase 0 engine selection.
- Full specification: `docs/local-skin-editor-final-plan.md`.

## Phase 0 bake-off usage

Provide local portrait images via `--faces-dir` or a gitignored `bakeoff/faces.local.json` file:

```bash
python bakeoff/run_bakeoff.py --faces-dir /path/to/portraits --max-faces 6
```

The script writes a self-contained HTML comparison report to `bakeoff/report.html`.
