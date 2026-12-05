# Qwen4-Specific Low-Bit Research Directions

## Scope

This document covers compression choices for Qwen4-35B-A3B on RG406V only. It does not introduce alternate model families or student-model distillation.

## 1. Start from the Qwen4 mixed-precision reference

The public Qwen4 Q4_K_M recipe provides a strong starting point:
- importance-matrix calibrated Q4_K_M;
- per-layer token embedding tensor at Q5_0;
- hc_* retained at BF16;
- ssm_beta and ssm_alpha retained at BF16;
- ple_conv1d retained at BF16.

The published model card reports that retaining these sensitive tensors at BF16 reduces KL divergence by about 25–29% for less than 1% storage overhead. PocketVPS should reproduce this as a baseline before changing the precision map.

## 2. Per-tensor sensitivity allocation

For each Qwen4 tensor group, measure:
- activation energy and distribution;
- reconstruction error;
- layer-output error;
- logits KL divergence;
- top-1 token agreement;
- downstream task regression.

Allocate precision based on quality improvement per extra byte. Do not assign Q4 to every tensor just to obtain a lower file size.

## 3. Expert matrix precision

An early PocketVPS expert-matrix experiment measured:
- 4-bit: 73.41% storage reduction vs BF16, 9.76–9.84% output matmul error;
- 6-bit: 60.90% reduction, 2.85–2.88% output matmul error.

This supports a mixed-precision investigation. It does not prove 4-bit or 6-bit whole-model quality. Each expert class and layer must be measured.

## 4. Lower-than-4-bit experiments

Q3 and Q2 may be explored only after:
- the codec is reproducible;
- the Q4/Q6 baseline passes full forward tests;
- sensitive tensors are isolated;
- held-out logits and task evaluations are available.

A lower bit width is rejected if it degrades reasoning, coding or multilingual performance beyond the predeclared tolerance.

## 5. PLE and expert storage

The full PLE table and all expert weights must remain addressable. Reduce resident memory through block indexing, mmap/on-demand reads, bounded caching and prefetch. Do not confuse sparse activation with weight pruning.

## 6. Direct compressed execution

The intended LCQE path computes from compressed blocks or bounded decoded tiles, avoiding full-model decompression. Validate each kernel against the reference path, including batch tails, accumulation order and state updates.

## 7. Optional MTP

MTP is a separate one-layer head used for speculative decoding. It must not be used to hide errors in the base forward path. Integrate it only after all 40 base layers and ordinary generation pass.

## 7. External algorithms to benchmark on Qwen4

Use the detailed comparison and formulas in [QWEN4_ULTRA_LOW_BIT_RESEARCH.md](QWEN4_ULTRA_LOW_BIT_RESEARCH.md). The principal candidates are SpQR-style outlier residuals, QuIP#-style Hadamard/E8 vector quantization, AQLM additive codebooks and KIVI-style 2-bit QSA KV-cache quantization. They are unverified on Qwen4-35B-A3B and the RG406V until the exact tensors, decoder and ARM64 kernel pass reference tests.

## 8. Acceptance

The goal is the lowest precision that passes:
- full structural coverage;
- decoder correctness;
- all 40 layer comparisons;
- full logits and generation tests;
- held-out reasoning/coding/Vietnamese/English quality;
- RG406V memory and sustained thermal tests.

No “lossless” label is justified without those measurements.
