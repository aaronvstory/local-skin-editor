"""Regenerate engine/default_prompts.json from selfie-gen-ultimate's committed prompt template.

Portrait slots 1-10 = the Selfie tab (selfie_wildcard_saved_prompts + selfie_prompt_titles).
Edit slots 1-8 = AI Studio presets; 9-10 stay empty custom slots.

Usage: python scripts/import_sgu_prompts.py [path/to/selfie-gen-ultimate/default_config_template.json]
Bump DEFAULTS_REV in engine/prompts_store.py after a re-import so installs reseed unedited slots.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "engine" / "default_prompts.json"
DEFAULT_SRC = ROOT.parent / "selfie-gen-ultimate" / "default_config_template.json"
SLOTS = 10


def build(template: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    prompts = template["selfie_wildcard_saved_prompts"]
    titles = template.get("selfie_prompt_titles", {})
    presets = template.get("ai_studio_presets", [])
    portrait = [
        {
            "slot": i,
            "title": (str(titles.get(str(i)) or "").strip() or f"Prompt {i}")[:80],
            "prompt": str(prompts.get(str(i)) or ""),
        }
        for i in range(1, SLOTS + 1)
    ]
    edit = []
    for i in range(1, SLOTS + 1):
        preset = presets[i - 1] if i <= len(presets) else {}
        edit.append(
            {
                "slot": i,
                "title": (str(preset.get("name") or "").strip() or f"Custom Edit Slot {i}")[:80],
                "prompt": str(preset.get("prompt") or ""),
            }
        )
    return {"portrait_slots": portrait, "edit_slots": edit}


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
    if not src.is_file():
        print(f"Template not found: {src}", file=sys.stderr)
        return 1
    data = build(json.loads(src.read_text(encoding="utf-8")))
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}
    old_rev = int(old.pop("rev", 1))
    # Any content change bumps rev, so existing installs reseed their unedited slots.
    rev = old_rev if old == data else old_rev + 1
    OUT.write_text(json.dumps({"rev": rev, **data}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} (rev {rev}) from {src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
