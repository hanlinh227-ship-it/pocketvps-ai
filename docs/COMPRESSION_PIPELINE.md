# Full-Coverage Adaptive Compression Pipeline

## Purpose

Build compact model artifacts that remain useful on constrained devices while preserving the complete logical tensor and expert inventory. The first implementation target is post-training quantization (PTQ) for supported GGUF models. More advanced transformations remain research tracks until measured.

## Non-negotiable invariants

1. No tensor may silently disappear during conversion.
2. No MoE expert may be pruned or renumbered in the full-coverage profile.
3. Every source tensor must map to one or more encoded tensors or factors.
4. Logical source shape and element count must be recoverable from the manifest.
5. Every artifact must record model source, licence, hashes, tool versions and quantization parameters.
6. Structural coverage and numerical quality are independent acceptance gates.
7. No model weights are committed to Git.

## Pipeline stages

### Stage A — Model intake

- Record model identifier, source, revision, licence, architecture and tokenizer revision.
- Verify the source files and calculate SHA-256 hashes.
- Record parameter count, layer count, vocabulary, context limit, KV-head count, head dimension and MoE expert inventory where applicable.
- Generate a source tensor manifest before transformation.
- Reject unknown or unsupported tensor types rather than silently skipping them.

### Stage B — Baseline

- Run the original or highest-precision supported model on a fixed, documented evaluation set.
- Record perplexity, task scores, logits where practical, load time, peak RSS and tokens/s.
- Keep calibration and held-out evaluation data separate.
- Save the exact commands and hardware profile.

### Stage C — Calibration

- Use representative, licence-compatible text from the intended workloads.
- Collect activation statistics and, where supported, an importance matrix.
- Avoid private user prompts by default.
- Keep the calibration set deterministic and versioned.
- Ensure it includes the languages and task types the model is expected to handle.

llama.cpp provides an importance-matrix utility. Its current command-line options should be checked with the version's help output before use; see [llama.cpp imatrix documentation](REFERENCES.md).

### Stage D — Generate candidate encodings

Use tools/gguf_quantize.py to invoke llama-imatrix and llama-quantize reproducibly. It accepts either a local calibration text file or an existing importance matrix, records input/output hashes and file sizes, and refuses to overwrite output by default. Generate a controlled set of candidate formats supported by the architecture and backend, for example:
- 8-bit and 6-bit variants for quality-sensitive tensors;
- 5-bit and 4-bit group-wise variants for general dense matrices;
- 3-bit or 2-bit variants only as experimental candidates requiring stronger validation.

Do not assume every model architecture supports every quantization type. Do not assume a smaller file is faster on a CPU-only device.

### Stage E — Sensitivity-aware allocation

For each layer/tensor group:
1. Measure calibration-weighted reconstruction distortion.
2. Measure held-out task or perplexity regression for representative candidates.
3. Estimate storage including scale and block metadata.
4. Compute marginal quality improvement per additional byte.
5. Allocate precision under the weight-memory budget.
6. Preserve a machine-readable per-tensor precision map.

The initial planner is in tools/compression_planner.py. It requires measured distortion curves for mixed-bit allocation; it does not invent them.

### Stage F — Structural audit

Create a coverage manifest that maps every source tensor to its encoded representation. Run:

~~~
python tools/coverage_audit.py source_manifest.json coverage_manifest.json
~~~

The audit must report:
- source tensor count;
- represented tensor count;
- source logical element count;
- represented logical element count;
- missing, duplicate or extra tensor mappings;
- expert ID mismatches, if present.

A 100% manifest result is necessary but not sufficient: it does not prove the encoded values are accurate. Run numerical validation separately.

### Stage G — Numerical and task validation

For each candidate:
- calculate layer output error on held-out activations;
- compare logits and KL divergence;
- measure perplexity delta;
- run instruction-following, coding and reasoning test sets;
- compare answer consistency and refusal/safety behavior where applicable;
- record tokens/s, first-token latency, peak RAM, temperature and battery drain.

Reject candidates that cross the project's quality thresholds, even if their compression ratio is attractive.

### Stage H — Packaging

Package only:
- model files permitted by their licence;
- tokenizer/configuration files as permitted;
- tensor/quantization manifest;
- hashes and provenance;
- benchmark report;
- runtime compatibility metadata.

Do not upload third-party model weights to this repository unless redistribution rights are explicit.

## MoE-specific handling

A sparse MoE model can activate only a subset of experts per token, but the complete expert bank may still be required on disk. PocketVPS should use:
- stable expert IDs;
- expert-to-file offset indexes;
- lazy loading or memory mapping;
- a bounded hot-expert cache;
- prefetch only when router confidence and resource headroom justify it;
- a fallback when an expert cannot be loaded.

A model with 35B total parameters and 3B active parameters is not a 3B-parameter file. At 4 bits, 35B parameters require roughly 17.5 GB for raw weight payload before metadata; 3B active parameters describe per-token compute, not total storage. On a phone, this requires disk-backed paging or a smaller model, and paging may be too slow for interactive generation.

## Research tracks after PTQ

- AWQ-style activation-aware scaling.
- GPTQ-style approximate second-order reconstruction.
- SmoothQuant-style equivalent channel scaling for compatible W8A8 backends.
- Low-rank plus quantized residual representation.
- Optional distillation or quantization-aware fine-tuning where training resources exist.
- KV-cache quantization, evaluated independently from weight compression.

## Release gate

A compressed model may be labelled device-ready only after:
- 100% logical tensor and expert coverage;
- reproducible hashes and conversion metadata;
- held-out quality regression within declared thresholds;
- memory fit with reserve;
- sustained performance without unsafe thermal behavior;
- clean restart and recovery tests on the target device.
