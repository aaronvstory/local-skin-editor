"""Persistent editable prompt slots for Portrait Gen and AI Edit workspaces.

Pre-seeded with the real selfie & AI Studio prompts from selfie-gen-ultimate so users
can immediately run local FLUX.2 klein 4B generations and customize/save any slot.
"""

from __future__ import annotations

import copy
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engine.settings import data_home

_PROMPTS_FILE = "studio_prompts.json"
_WILDCARD_RE = re.compile(r"\{([^{}]*\|[^{}]*)\}")

DEFAULT_PORTRAIT_SLOTS: List[Dict[str, Any]] = [
    {
        "slot": 1,
        "title": "Car Selfie · Sunlight Band",
        "prompt": (
            "Generate an ultra-realistic, front-facing selfie taken inside a parked car from the driver's seat perspective. "
            "Camera held at arm's length, centered framing with head-and-shoulders composition, eye-level angle, slightly wide "
            "perspective typical of a smartphone front camera (24-28mm equivalent focal length).\n\n"
            "Strong natural sunlight entering from the right side (passenger side window), creating a sharp vertical band of "
            "light across the center of the face and torso, with the opposite side in softer shadow. High contrast lighting "
            "with crisp highlight falloff and defined shadow edges. Subtle catchlights and reflections visible in the eyes "
            "(or eyewear, if present) from bright outdoor light.\n\n"
            "Interior shows a clean, modern car cabin with beige upholstery, visible headrests, and soft-touch surfaces. "
            "Background includes rear seats and side windows. Through the windows: bright sunny environment with clear blue "
            "sky, palm trees, and landscaped roadside or parking area. The entire scene, including the background, is in sharp focus.\n\n"
            "Color temperature is warm and natural daylight. Deep depth of field with both the subject and the background "
            "remaining sharp. Captured as an unedited, raw smartphone photo with realistic detail rendering.\n\n"
            "Realism and Identity instructions: Strictly preserve the exact facial structure, identity, age, and features of "
            "the input subject. Maintain natural skin texture with visible pores and micro-imperfections, subtle uneven tones, "
            "and no skin smoothing or airbrushing. Do not apply any beauty filters, portrait mode blur, or shallow depth of field. "
            "ONLY PUT GLASSES IF THE ORIGINAL IMAGE HAS GLASSES ON, OTHERWISE DO NOT ADD ANY EYEWEAR."
        ),
    },
    {
        "slot": 2,
        "title": "Wildcard Candid Rooms (v9)",
        "prompt": (
            "Edit the reference photo into a casual, candid smartphone selfie of the exact same individual.\n\n"
            "IDENTITY (highest priority):\n"
            "This is the same person from the reference photo. Keep their facial structure, bone structure, jawline, nose, "
            "eyes, eyebrows, lips, natural asymmetry, hairline, hairstyle, hair color, and skin tone identical. Preserve any "
            "glasses, jewelry, or personal items visible in the source. Leave their identity untouched: no beautifying, smoothing, "
            "slimming, de-aging, reshaping, or color grading.\n\n"
            "SKIN AND HAIR (equal priority):\n"
            "Skin as an honest camera records it. Clearly visible pores, slight surface roughness, uneven tone, faint redness "
            "across the nose and cheeks, the forehead a slightly different tone from the cheeks. Fine vellus hair on the cheeks "
            "and jawline where light catches it. A few stray flyaway hairs lifting from the hairline. Matte skin, soft broken-up "
            "highlights, no waxy or airbrushed rendering anywhere.\n\n"
            "FRAMING (wide shot, not a tight head shot):\n"
            "A front-facing phone camera selfie taken at arm's length, phone at roughly eye level, about 60cm from the face. "
            "Both shoulders fully inside the frame with open room visible on both sides and wall or ceiling visible above the head. "
            "The phone and the arm holding it are off-camera. Focus is flat and even front to back, no portrait mode blur.\n\n"
            "WARDROBE:\n"
            "A plain casual {t-shirt|long-sleeve top|button-down shirt|hoodie|sweatshirt} in {grey|navy|black|white|olive|burgundy}, "
            "no text, logos, or patterns.\n\n"
            "SETTING:\n"
            "{a lived-in kitchen in the mid-morning, lit by daylight from a window off-camera with dishes stacked in the sink, a crumpled tea towel on the counter, and a mug left out"
            "|a cluttered living room in the early evening, lit by one warm side lamp plus the ceiling light with a throw blanket bunched on the sofa and mugs on the coffee table"
            "|a home office in the afternoon under flat daylight from a side window with paper stacks, cables, a coffee mug, and a jacket slung over a chair"
            "|a bedroom at night lit only by a bedside lamp and dim ceiling light with an unmade bed and a water bottle on the nightstand"
            "|a narrow hallway in the late afternoon under overhead lights with shoes by the wall and coats on hooks"
            "|a dining room at dusk under a warm pendant with window light, mail and keys on the table, and a chair pulled out}.\n\n"
            "CAPTURE:\n"
            "Raw, unedited phone photo. Grain heavier in shadows and corners, slight chromatic fringing at edges, imperfect auto white balance."
        ),
    },
    {
        "slot": 3,
        "title": "Car Selfie · Arms Length + Shoulders",
        "prompt": (
            "Generate an ultra-realistic, front-facing selfie taken inside a parked car from the driver's seat perspective. "
            "Camera held at arm's length, centered framing with head-and-shoulders composition, eye-level angle, slightly wide "
            "perspective typical of a smartphone front camera (24-28mm equivalent focal length). Both shoulders clearly visible. "
            "No awkward arm obstructing image.\n\n"
            "Strong natural sunlight entering from the passenger side window, creating a natural vertical band of light across "
            "the face and torso with softer shadow on the opposite side. Subtle catchlights in the eyes.\n\n"
            "Clean modern car cabin with beige upholstery, visible headrests, rear seats, and side windows showing sunny blue "
            "sky, palm trees, and parking area in sharp focus. Deep depth of field, raw smartphone capture, visible skin pores "
            "and micro-imperfections, strict identity preservation, no beauty filter or bokeh. Only include glasses if present "
            "in the reference photo."
        ),
    },
    {
        "slot": 4,
        "title": "Car Selfie · Compact High-Contrast",
        "prompt": (
            "Ultra-realistic raw smartphone selfie, front-facing camera, 24mm focal length, infinite focus. "
            "Subject sitting in driver's seat of parked car. Strong natural sunlight from passenger window, high contrast "
            "split lighting, crisp shadow edges, catchlights in eyes. Clean modern car interior, beige upholstery, visible "
            "headrests. Background through windows: bright blue sky, palm trees, parking lot. Sharp focus from foreground "
            "to background. Unedited, visible skin pores, natural uneven skin tone, micro-imperfections. Strict identity "
            "preservation. No beauty filters, no skin smoothing, no portrait mode blur, no shallow depth of field. "
            "Image taken at arm's length, both shoulders clearly visible."
        ),
    },
    {
        "slot": 5,
        "title": "Car Selfie · Flat Overcast (Raw)",
        "prompt": (
            "Ultra-realistic raw smartphone selfie, front-facing camera, 24mm focal length, infinite focus. "
            "Subject sitting in driver's seat of parked car. Flat, even, overcast daylight, minimal shadows, natural exposure. "
            "Clean modern car interior, beige upholstery, visible headrests. Background through windows: overcast sky, palm "
            "trees, parking lot. Sharp focus from foreground to background. Unedited, visible skin pores, natural uneven skin "
            "tone, micro-imperfections. Strict identity preservation. Image taken at arm's length, both shoulders clearly visible. "
            "No beauty filters, no skin smoothing, no portrait mode blur, no shallow depth of field, raw sensor output."
        ),
    },
    {
        "slot": 6,
        "title": "Car Selfie · Identity-Locked Soft Sunbeam",
        "prompt": (
            "Edit the reference image while preserving the exact identity of the person.\n\n"
            "IDENTITY: Keep the exact same person. Preserve facial structure, jawline, nose shape, eyes, eyebrows, lips, "
            "skin texture, pores, facial asymmetry, and all identifying features. Preserve all source-visible accessories.\n\n"
            "EXPRESSION: Make it look like the same person photographed a few seconds later with slightly softer eyes and a "
            "faint relaxed neutral expression.\n\n"
            "COMPOSITION: Front-facing smartphone selfie inside a parked modern car from the driver's seat perspective, "
            "camera held at stretched arm's length, eye-level angle, centered head-and-shoulders framing, 24-28mm perspective.\n\n"
            "WARDROBE: Simple plain casual {t-shirt|crewneck|polo|henley} in {grey|navy|charcoal|olive|white}, no logos.\n\n"
            "LIGHTING & FOCUS: Natural daytime sunlight entering through the passenger-side window creating a soft-edged "
            "sunbeam across part of the face and shoulder. Flat even focus across the entire frame, deep depth of field, "
            "no bokeh, plain basic iPhone front-camera look with fine sensor noise."
        ),
    },
    {
        "slot": 7,
        "title": "Wildcard Candid Rooms · Split Gaze (v10)",
        "prompt": (
            "Edit the reference photo into a casual, candid smartphone selfie of the exact same individual.\n\n"
            "IDENTITY (highest priority): Keep their facial structure, bone structure, jawline, nose, eyes, eyebrows, lips, "
            "natural asymmetry, hairline, hairstyle, hair color, and skin tone identical. Preserve any glasses or jewelry.\n\n"
            "EXPRESSION: A subtle, believable look of {slight annoyance|mild boredom|subtle skepticism|faint amusement|quiet contemplation|faint curiosity}, "
            "with eyes slightly off lens axis as if looking at the phone screen.\n\n"
            "CAMERA & FRAMING: Front-facing phone camera selfie taken at arm's length, eye level, wide field of view from "
            "chest up, both shoulders inside frame with clear headroom and room visible around the subject. Flat even focus "
            "front to back, no bokeh.\n\n"
            "WARDROBE: Plain casual {t-shirt|long-sleeve top|button-down shirt|hoodie|sweatshirt} in {grey|navy|black|white|olive|burgundy}.\n\n"
            "SETTING: {a lived-in kitchen in the mid-morning with daylight from a side window|a cluttered living room in early evening under a warm lamp and ceiling light|a home office in afternoon daylight with cables and a coffee mug|a bedroom at night lit by a bedside lamp|a narrow hallway under overhead lights|a dining room at dusk under a warm pendant light}.\n\n"
            "CAPTURE: Raw unedited phone photo with shadow grain, slight edge chromatic aberration, imperfect auto white balance."
        ),
    },
    {
        "slot": 8,
        "title": "Casual Living Room Selfie",
        "prompt": (
            "The exact same person from the reference photo taking a casual smartphone selfie in a naturally lit living room. "
            "Wide-angle front-facing perspective at arm's length, upper torso visible with open room around the subject. "
            "Candid natural expression, matte unretouched skin texture with visible pores, amateur smartphone camera quality, "
            "deep depth of field with background in sharp focus. Maintain exact facial features, hair, and identity."
        ),
    },
    {
        "slot": 9,
        "title": "Outdoor Daylight · Quick Candid",
        "prompt": (
            "Raw front-facing smartphone selfie of the exact same person from the reference photo outdoors in "
            "{overcast afternoon daylight on a residential sidewalk|open shade on a backyard patio|a bright suburban parking lot|a quiet neighborhood street with trees and parked cars}. "
            "Camera held at arm's length at eye level, wearing a plain casual {grey t-shirt|navy hoodie|black crewneck|olive jacket}. "
            "Deep focus front to back, natural wind-tousled hair, real skin pores and slight uneven tone, unedited phone camera look, "
            "strict identity preservation, no portrait mode blur or beauty filters."
        ),
    },
    {
        "slot": 10,
        "title": "Custom Portrait Slot 10",
        "prompt": (
            "Candid raw front-facing smartphone selfie of the exact same person from the reference photo in a naturally lit "
            "everyday setting. Keep exact facial structure, identity, hair, and skin pores. Deep focus, no beauty filters."
        ),
    },
]

DEFAULT_EDIT_SLOTS: List[Dict[str, Any]] = [
    {
        "slot": 1,
        "title": "De-AI / Natural Skin",
        "prompt": (
            "Edit this photo to make the skin and hair look like an unretouched photograph from a real camera. "
            "This is a subtle texture edit only.\n\n"
            "ADD (face and visible skin only):\n"
            "- Fine, realistic skin texture: visible pores, slight roughness, and natural unevenness in skin tone.\n"
            "- Fine vellus hair on cheeks and jawline where light catches it; a few stray hairs at the hairline.\n"
            "- Individually defined hair strands in eyebrows and eyelashes.\n"
            "- Matte natural finish; soften waxy or plastic-looking smoothness.\n\n"
            "DO NOT CHANGE: Face geometry, identity, expression, eye gaze, hairstyle, skin tone, pose, framing, clothing, "
            "lighting direction, or background. Reconstruct nothing."
        ),
    },
    {
        "slot": 2,
        "title": "Remove Glasses",
        "prompt": (
            "Remove the eyeglasses from the subject's face. Preserve every other feature exactly: identity, eye shape and "
            "color, skin texture, hair, expression, pose, lighting, and background. Naturally reconstruct the eyes and "
            "surrounding skin. Change nothing else."
        ),
    },
    {
        "slot": 3,
        "title": "More Authentic / Candid",
        "prompt": (
            "Make this look like a real, candid, un-staged photo of the same person. Keep their identity and features "
            "identical. Add natural, slightly imperfect realism and remove any over-polished, studio, or AI-generated look."
        ),
    },
    {
        "slot": 4,
        "title": "Improve Lighting & Contrast",
        "prompt": (
            "Improve the lighting and contrast for a flattering, natural result: even out harsh shadows, balance exposure, "
            "keep skin tones realistic. Do not change the person's identity, features, pose, or background."
        ),
    },
    {
        "slot": 5,
        "title": "Older iPhone Candid Look",
        "prompt": (
            "Re-render as if shot casually on an older, cheaper smartphone (early iPhone): slightly soft focus, mild noise "
            "and grain, flatter dynamic range, candid framing. Keep the same person and scene; only change the camera look."
        ),
    },
    {
        "slot": 6,
        "title": "Change Clothing",
        "prompt": (
            "Change the subject's clothing to a plain worn {navy crewneck t-shirt|charcoal hoodie|olive henley|heather grey sweatshirt} "
            "with no logos or text. Keep the person's face, identity, hair, pose, lighting, and background completely unchanged."
        ),
    },
    {
        "slot": 7,
        "title": "Clean Up Background",
        "prompt": (
            "Replace the background with a clean, neutral, natural-looking indoor wall with realistic soft daylight. "
            "Keep the subject, their pose, the lighting on their face, hair, clothing, and all features unchanged."
        ),
    },
    {
        "slot": 8,
        "title": "Subtle Skin Cleanup",
        "prompt": (
            "Lightly clean up the skin: reduce temporary blemishes and harsh shine while keeping natural skin texture, "
            "visible pores, and the person's real features. Do not smooth into a plastic look or change identity."
        ),
    },
    {
        "slot": 9,
        "title": "Custom Edit Slot 9",
        "prompt": (
            "Edit this photo while keeping the person's exact identity, facial features, and natural skin texture unchanged: "
        ),
    },
    {
        "slot": 10,
        "title": "Custom Edit Slot 10",
        "prompt": (
            "Edit this photo while keeping the person's exact identity, facial features, and natural skin texture unchanged: "
        ),
    },
]


def _prompts_path() -> Path:
    return data_home() / _PROMPTS_FILE


def _defaults_payload() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "portrait_slots": copy.deepcopy(DEFAULT_PORTRAIT_SLOTS),
        "edit_slots": copy.deepcopy(DEFAULT_EDIT_SLOTS),
    }


def _normalize_slot_list(
    raw: Any, defaults: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    by_slot: Dict[int, Dict[str, Any]] = {
        int(item["slot"]): copy.deepcopy(item) for item in defaults
    }
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                slot_num = int(item.get("slot", 0))
            except (TypeError, ValueError):
                continue
            if 1 <= slot_num <= 10:
                title = str(item.get("title") or f"Slot {slot_num}").strip()[:80]
                prompt = str(item.get("prompt") or "")
                by_slot[slot_num] = {
                    "slot": slot_num,
                    "title": title or f"Slot {slot_num}",
                    "prompt": prompt,
                }
    return [by_slot[i] for i in range(1, 11)]


def load_prompts() -> Dict[str, List[Dict[str, Any]]]:
    """Load persisted prompt slots, seeding from defaults on first access."""
    p = _prompts_path()
    if not p.is_file():
        data = _defaults_payload()
        save_prompts_payload(data)
        return data
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _defaults_payload()
        return {
            "portrait_slots": _normalize_slot_list(
                raw.get("portrait_slots"), DEFAULT_PORTRAIT_SLOTS
            ),
            "edit_slots": _normalize_slot_list(
                raw.get("edit_slots"), DEFAULT_EDIT_SLOTS
            ),
        }
    except Exception:
        return _defaults_payload()


def save_prompts_payload(data: Dict[str, List[Dict[str, Any]]]) -> None:
    """Atomically persist studio_prompts.json to data_home()."""
    p = _prompts_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def save_prompt_slot(
    *, kind: str, slot: int, title: str, prompt: str
) -> Dict[str, List[Dict[str, Any]]]:
    """Update one portrait or edit slot (1..10) and persist atomically."""
    if kind not in ("portrait", "edit"):
        raise ValueError("kind must be 'portrait' or 'edit'")
    slot_i = int(slot)
    if not (1 <= slot_i <= 10):
        raise ValueError("slot must be between 1 and 10")
    data = load_prompts()
    key = "portrait_slots" if kind == "portrait" else "edit_slots"
    clean_title = (title or "").strip()[:80] or f"Slot {slot_i}"
    for item in data[key]:
        if item["slot"] == slot_i:
            item["title"] = clean_title
            item["prompt"] = str(prompt or "")
            break
    save_prompts_payload(data)
    return data


def reset_prompt_slots(
    *, kind: str, slot: Optional[int] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Reset one slot or all 10 slots of kind back to selfie-gen-ultimate defaults."""
    if kind not in ("portrait", "edit"):
        raise ValueError("kind must be 'portrait' or 'edit'")
    data = load_prompts()
    key = "portrait_slots" if kind == "portrait" else "edit_slots"
    defaults = DEFAULT_PORTRAIT_SLOTS if kind == "portrait" else DEFAULT_EDIT_SLOTS
    if slot is None:
        data[key] = copy.deepcopy(defaults)
    else:
        slot_i = int(slot)
        if not (1 <= slot_i <= 10):
            raise ValueError("slot must be between 1 and 10")
        default_entry = next(d for d in defaults if d["slot"] == slot_i)
        for idx, item in enumerate(data[key]):
            if item["slot"] == slot_i:
                data[key][idx] = copy.deepcopy(default_entry)
                break
    save_prompts_payload(data)
    return data


def resolve_wildcards(prompt: str, seed: int) -> Tuple[str, List[str]]:
    """Expand {a|b|c} wildcard groups deterministically from seed and clean #Image1 tags."""
    rng = random.Random(int(seed))
    picks: List[str] = []

    def _pick(match: re.Match[str]) -> str:
        opts = [part.strip() for part in match.group(1).split("|") if part.strip()]
        if not opts:
            return match.group(0)
        chosen = rng.choice(opts)
        picks.append(chosen)
        return chosen

    resolved = _WILDCARD_RE.sub(_pick, str(prompt or ""))
    resolved = resolved.replace("#Image1", "the reference photo")
    return resolved.strip(), picks
