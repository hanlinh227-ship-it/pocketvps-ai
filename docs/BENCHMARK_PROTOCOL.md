# Qwen4-35B-A3B — Benchmark and Quality Protocol

## 1. Purpose

Measure whether the compressed Qwen4 model retains the original model's behavior while becoming feasible on RG406V. No compression ratio is accepted without structural, numerical, task and device measurements.

## 2. Reference and candidate

For each experiment record:
- exact Qwen4 source revision and model file hashes;
- tokenizer revision;
- source precision (BF16 reference);
- codec profile and version;
- tensor precision map;
- calibration corpus hash and language/task composition;
- RG406V Android build and runtime commit;
- thread count, batch size and context length.

Compare each candidate against the same BF16 Qwen4 reference on identical inputs and decoding settings.

## 3. Structural tests

- 1,466 source tensors represented.
- 56,823,261,843 logical elements represented.
- All 256 expert IDs retained.
- All PLE address ranges represented.
- No missing/duplicate tensor or block mappings.
- Checksums and byte ranges verified.

Coverage must reach 100%. This proves representation coverage only.

## 4. Numerical tests

For each tensor/layer:
- maximum, mean and RMS reconstruction error;
- relative matrix-output error;
- activation-weighted output error;
- layer-output relative error;
- reference/compressed logits KL divergence;
- top-1 token agreement.

QSA and GDN short tests must be extended to long sequences and repeated state updates. PLE must be tested on collisions, boundaries, random access and long prompt sequences.

## 5. Task-quality tests

Use a fixed held-out set of 50–100 prompts covering:
- Vietnamese reasoning;
- English reasoning;
- mathematics;
- coding;
- multi-step tool planning;
- instruction following and format adherence.

Record task success, correctness, output truncation/repetition and answer consistency. Do not use calibration prompts as held-out test prompts.

The goal is to find the smallest bit allocation that remains within predeclared Qwen4 reference-quality tolerances. If a candidate fails, restore precision to the sensitive tensor group and rerun.

## 6. Device performance tests

Measure on RG406V:
- cold start and model initialization;
- first-token latency;
- per-layer latency;
- sustained tokens/s once generation works;
- peak RSS and available-memory floor;
- PLE page-in latency and expert page-in latency;
- cache hit rate and storage bandwidth;
- QSA KV and GDN state memory;
- temperature and throttling over a sustained run;
- battery drain;
- screen-off service survival;
- restart/recovery behavior.

A short peak speed is not a sustained benchmark.

## 7. Release gates

- MAPPED: all tensor names and logical addresses indexed.
- COVERAGE-VERIFIED: 100% logical elements represented.
- DECODE-VERIFIED: all blocks pass decoder and integrity tests.
- FORWARD-VERIFIED: 40/40 layers pass reference comparison.
- GENERATION-VERIFIED: end-to-end text generation works.
- QUALITY-VALIDATED: held-out task gates pass.
- DEVICE-VALIDATED: sustained RG406V service passes memory, thermal and recovery tests.

Never infer a later gate from an earlier one.
