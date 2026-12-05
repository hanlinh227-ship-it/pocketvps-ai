# Qwen4-35B-A3B — Full-Coverage Compression Pipeline

## Objective

Compress the full Qwen4-35B-A3B weight inventory to the lowest measured storage cost that still passes reference-quality tests, then execute it on the RG406V without loading the complete model into RAM.

This pipeline does not replace Qwen4 with a smaller model. It must preserve all source tensor identities, logical element ranges, PLE entries and MoE expert IDs.

## 1. Source inventory

The recovered project manifest contains:
- 1,466 tensors;
- 56,823,261,843 logical elements;
- 248,320 BPE vocabulary entries;
- 256 routed expert IDs plus the shared expert path;
- PLE n-gram embedding regions.

For every tensor, retain source name, logical shape, element count, layer, tensor role, expert ID where applicable, source hash and stable address.

## 2. Reference baselines

Use the original Qwen4 BF16 checkpoint as the quality reference. Use the public Qwen4 GGUF quantized release as a practical quantization baseline.

The public Q4_K_M reference is about 36.0 GB on disk and about 21.9 GB resident. It is too large to load conventionally into RG406V RAM.

The public Q4 recipe is importance-matrix calibrated and uses mixed tensor precision:
- per-layer token embedding tensor at Q5_0;
- hc_* tensors at BF16;
- ssm_beta and ssm_alpha at BF16;
- ple_conv1d at BF16.

The public maintainer reports that keeping these sensitive tensors at BF16 reduces KL divergence by about 25–29% for less than 1% storage overhead. This is an external baseline, not a PocketVPS measurement.

## 3. Candidate compression strategy

### 3.1 Sensitivity-aware mixed precision

Do not assign the same bit width to every tensor. Estimate per-tensor sensitivity from calibration activations, reconstruction error and downstream layer-output error.

Initial candidate set:
- BF16 for known quality-sensitive control/residual tensors;
- Q8/Q6 for high-sensitivity matrix groups;
- Q6/Q5/Q4 for expert matrix groups;
- Q3/Q2 only as experimental candidates after the Q4/Q6 baselines pass.

The smallest bit width is accepted only when the same model passes the quality gates. No fixed compression ratio overrides quality.

### 3.2 Expert blocks

- Keep all 256 expert IDs in the manifest.
- Compress expert matrices in independently addressable blocks.
- Store block offsets, logical shape, encoding metadata and checksums.
- Load only the top-8 routed experts plus the shared expert needed by the current token.
- Do not delete inactive experts or claim that active-parameter count is total model storage.

### 3.3 PLE table

- Preserve the complete PLE table and every source address.
- Partition it into indexed blocks.
- Read required n-gram entries on demand.
- Cache hot blocks under a fixed byte budget.
- Prefetch only when measured storage and RAM headroom justify it.
- Verify each returned embedding against the reference path.

### 3.4 Direct compressed execution

The Rust/LCQE path should operate on compressed blocks or bounded decoded tiles:

\[
Y = XW \approx \sum_{k=1}^{K} X_{[:,I_k]}\,\mathrm{DecodeBlock}(B_k).
\]

The full W matrix must not be expanded into RAM. The exact fused kernel, accumulator precision and rounding behavior must be tested against the reference implementation.

## 4. LCQPK12 / LCQEX18

These are the current internal names used by the project. The public byte-level format is not yet specified in this repository. Before calling either format reproducible, extract from the actual encoder/decoder:
- header and version;
- block size and packing order;
- code width and signed range;
- scale and zero-point representation;
- alignment and byte offsets;
- decode equation and rounding;
- checksum and corruption behavior;
- deterministic test vectors.

Do not infer the meaning of the numeric suffixes from the names.

## 5. Compression stages

### Stage A — Manifest
- Read the source model metadata.
- Build the full 1,466-tensor map.
- Verify total logical element count.
- Record every expert and PLE region.

### Stage B — Calibration
- Use approved Vietnamese and English calibration text representative of intended use.
- Collect importance statistics using the Qwen4 reference path.
- Keep calibration, validation and held-out test data separate.
- Do not use private user prompts as public data.

### Stage C — Candidate encoding
- Generate Q8/Q6/Q5/Q4 candidates for supported tensor groups.
- Test lower bit widths only as controlled experiments.
- Preserve high-sensitivity tensors at higher precision.
- Record exact source/output hashes and metadata.

### Stage D — Coverage audit
- Every source tensor must map to encoded storage.
- Every logical element must be represented.
- All 256 expert IDs and PLE address ranges must remain.
- No missing, duplicated or silently skipped tensor is accepted.

### Stage E — Numerical audit
- Compare decoded block values with source values.
- Compare matrix outputs and layer outputs.
- Measure activation-weighted error and logits KL.
- Compare top-1 token agreement and held-out tasks.

### Stage F — Device execution
- Read compressed blocks directly.
- Keep only current layer/active expert/required PLE blocks hot.
- Track peak RSS, page-in latency and cache hit rate.
- Pause background compression under memory or thermal pressure.

## 6. Coverage equations

\[
C_{\mathrm{tensor}}=
\frac{\#\mathrm{represented\ source\ tensors}}
{\#\mathrm{source\ tensors}},
\qquad
C_{\mathrm{element}}=
\frac{\#\mathrm{represented\ logical\ elements}}
{\#\mathrm{source\ logical\ elements}}.
\]

The structural release gate requires both to equal 1.0. This does not prove numerical fidelity.

## 7. Release rule

A compressed candidate is not accepted because it is smaller. It must pass:
1. 100% structural coverage;
2. decoder and integrity tests;
3. all 40-layer forward comparison;
4. end-to-end generation comparison;
5. held-out reasoning/coding/Vietnamese/English quality gates;
6. RG406V memory, speed, temperature and battery tests.

See MATHEMATICAL_DESIGN.md, LCQPK12_LCQEX18_STATUS.md and BENCHMARK_PROTOCOL.md.
