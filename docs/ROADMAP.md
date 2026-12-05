# Qwen4-35B-A3B on RG406V — Roadmap

**Only target:** Qwen4-35B-A3B on Anbernic RG406V. No smaller-model fallback.

## Current baseline (2026-12-05)

- 1,466 source tensors / 56,823,261,843 logical elements mapped.
- Latest recovered compressed coverage: 26.59%.
- Latest recovered forward execution: 18/40 layers.
- Latest reported available RAM: 5.39 GB.
- QSA/GDN small-sequence tests and one 36-token PLE lookup test passed their limited comparisons.
- Full 40-layer forward and end-to-end text generation are incomplete.

See PROJECT_STATE_2026-12-05.md for the full timeline and evidence boundaries.

## Phase 1 — Make the codec reproducible

- [ ] Extract exact LCQPK12 and LCQEX18 encoder/decoder source into the public repository.
- [ ] Publish byte-level format specification, version, block layout, scales, packing, offsets and checksums.
- [ ] Add deterministic encoded-byte test vectors and decoder round-trip tests.
- [ ] Verify all source tensor IDs, shapes and logical element ranges.
- [ ] Verify all 256 expert IDs and PLE address regions remain represented.
- [ ] Add resumable checkpoints and recovery tests for interrupted batches.

## Phase 2 — Reach complete compressed-weight coverage

- [ ] Continue the existing blockwise compression and independent Rust audit.
- [ ] Prioritize addresses required by the incomplete forward layers.
- [ ] Use bounded batch sizes and persist every verified checkpoint.
- [ ] Reach 100% logical-element coverage with no missing or duplicate mappings.
- [ ] Run a full integrity audit and checksum verification after 100%.

Coverage completion is a structural gate only. It does not prove numerical fidelity.

## Phase 3 — Complete direct compressed forward execution

- [ ] Complete all 40 layers from compressed storage.
- [ ] Validate the three GDN layers and one QSA layer in each repeated block.
- [ ] Validate all MoE routing decisions and selected expert reads.
- [ ] Validate all PLE lookups and n-gram address paths.
- [ ] Preserve the four-branch gated residual/hyper-connection operations.
- [ ] Complete final norm, LM head and logits.
- [ ] Compare each layer and end-to-end logits with the Qwen4 reference.

## Phase 4 — Complete text generation

- [ ] Implement sampling and supported Qwen4 generation controls.
- [ ] Implement stop/EOS handling and streaming.
- [ ] Integrate recurrent GDN state and QSA KV-cache lifecycle.
- [ ] Verify generation without an artificial token cap (n_predict=-1, reasoning_budget=-1).
- [ ] Run long generations and multi-turn conversations.
- [ ] Add MTP only after standard generation is correct.

## Phase 5 — Minimize storage without losing task quality

- [ ] Use importance-matrix / activation-aware calibration for Qwen4-specific tensor groups.
- [ ] Preserve quality-sensitive tensors at BF16 initially: hc_*, ssm_beta, ssm_alpha and ple_conv1d.
- [ ] Use the official Q5_0 PLE/per-layer token-embedding recipe as a reference baseline.
- [ ] Compare 6-bit, 4-bit and lower-bit expert blocks using held-out logits and task tests.
- [ ] Allocate precision per tensor/expert using measured distortion per byte.
- [ ] Reject candidates that fail reasoning, coding, Vietnamese or English parity gates.
- [ ] Publish compression ratio only together with quality and memory results.

## Phase 6 — Make RG406V a persistent local AI VPS

- [ ] Finish the local authenticated API and model-readiness checks.
- [ ] Keep the service rootless on the locked Android device.
- [ ] Add bounded mmap/LRU expert and PLE caches.
- [ ] Add resource admission using live RAM, storage, temperature and battery readings.
- [ ] Verify runit/watchdog restart and checkpoint recovery.
- [ ] Run sustained screen-off and reconnect tests.
- [ ] Verify ADB maintenance and local-only API security.

## Phase 7 — Final validation and xAI release

- [ ] Run 50–100 fixed Vietnamese/English reasoning and coding prompts.
- [ ] Compare against the Qwen4 BF16 reference on the same prompts.
- [ ] Publish tensor coverage, KL/top-1 agreement, task scores, latency, RAM and thermal results.
- [ ] Publish exact codec source, test vectors and reproducible commands.
- [ ] Label the RG406V build DEVICE-VALIDATED only after all gates pass.

## Release labels

- MAPPED: source tensor names and logical addresses are indexed.
- COVERAGE-VERIFIED: all source logical elements have encoded representations.
- DECODE-VERIFIED: all encoded blocks pass deterministic decoder tests.
- FORWARD-VERIFIED: all 40 layers match reference tolerances.
- GENERATION-VERIFIED: complete text generation works end-to-end.
- QUALITY-VALIDATED: held-out task-quality gates pass.
- DEVICE-VALIDATED: sustained RG406V operation passes memory, thermal, battery and recovery tests.

Never use one label as a substitute for another.
