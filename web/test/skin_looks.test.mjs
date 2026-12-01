// Unit test for web/src/skinLooks.js: the dial <-> engine mapping behind the Skin look chips and batch.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  EDIT_LOOKS,
  SKIN_LOOKS,
  idToLock,
  lockToId,
  lookParams,
  matchLook,
  poreToSigma,
  sigmaToPore,
} from "../src/skinLooks.js";

const look = (k) => SKIN_LOOKS.find((l) => l.key === k);
const LORA = { id: "hf_f2k_4b_consist", default_weight: 0.65 };

test("named looks keep the old preset values", () => {
  // The three former presets: Natural sigma -0.05 / ID 0.25, Crisp -0.07 / ID off + LoRA, Fidelity -0.04 / ID 0.35.
  const n = lookParams(look("natural"), LORA);
  assert.equal(n.sigma_lie_factor, -0.05);
  assert.equal(n.id_guidance_strength, 0.25);
  assert.equal(n.id_guidance_end, 0.75);
  assert.equal(n.lora_id, null);

  const c = lookParams(look("crisp"), LORA);
  assert.equal(c.sigma_lie_factor, -0.07);
  assert.equal(c.id_guidance_enabled, false);
  assert.equal(c.lora_id, LORA.id);
  assert.equal(c.lora_scale, 0.65);

  const f = lookParams(look("likeness"), LORA);
  assert.equal(f.sigma_lie_factor, -0.04);
  assert.equal(f.id_guidance_strength, 0.35);
  assert.equal(f.id_guidance_end, 0.8);
});

test("AI Edit strict identity keeps its old values", () => {
  const id = lockToId(EDIT_LOOKS.find((l) => l.key === "strict").lock);
  assert.deepEqual(id, { enabled: true, strength: 0.3, end: 0.75 });
});

test("crisp without an installed detail LoRA runs without one", () => {
  assert.equal(lookParams(look("crisp"), null).lora_id, null);
});

test("dials round-trip through engine values", () => {
  for (let p = 0; p <= 100; p += 5) assert.equal(sigmaToPore(poreToSigma(p)), p);
  for (let q = 5; q <= 100; q += 5) {
    const id = lockToId(q);
    assert.equal(idToLock(id.enabled, id.strength), q);
  }
  assert.equal(lockToId(0).enabled, false);
  assert.equal(idToLock(false, 0.3), 0);
});

test("engine defaults land on Natural, and a custom mix matches nothing", () => {
  // App defaults: sigma -0.05, ID Lock on at 0.25.
  assert.equal(matchLook(SKIN_LOOKS, sigmaToPore(-0.05), idToLock(true, 0.25)), "natural");
  assert.equal(matchLook(SKIN_LOOKS, 70, 40), null);
});

test("dial values stay inside the engine's accepted ranges", () => {
  // engine/server.py SkinEnhanceReq: sigma -0.15..0.10, ID strength 0..0.65, ID end 0.25..0.95.
  for (let p = 0; p <= 100; p++) {
    const s = poreToSigma(p);
    assert.ok(s >= -0.15 && s <= 0.1, `sigma ${s}`);
  }
  for (let q = 1; q <= 100; q++) {
    const id = lockToId(q);
    assert.ok(id.strength >= 0 && id.strength <= 0.65, `strength ${id.strength}`);
    assert.ok(id.end >= 0.25 && id.end <= 0.95, `end ${id.end}`);
  }
});
