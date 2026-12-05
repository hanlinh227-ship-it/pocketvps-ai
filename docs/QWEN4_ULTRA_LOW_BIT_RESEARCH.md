# Qwen4 on RG406V: ultra-low-bit research and execution record

Scope: Qwen4-35B-A3B only. This record supplements the existing project state and xAI brief. Historical session reports are not fresh device telemetry or independently reproduced benchmarks.

## Recovered engineering history (2026-12-05)

- LCQE V19: 1,466 tensor names and 56,823,261,843 logical element addresses mapped. Earlier session reported 550.32 million elements verified, 393/393 files, and 51.97 million elements/s in a verification workload. A 131,072-weight read reportedly took 2.38 ms in Rust versus 668.27 ms in Python; this is an isolated read benchmark, not token throughput.
- V20: four layers integrated; reported relative errors for layers 0–3 were 0.801%, 0.821%, 0.820%, 0.883%; router agreement 96/96. Partial three-token workload took 4.71 s; this is not full-model generation.
- V21/V22: parallel compression, inference and Rust audit lanes; reported 14.2448% coverage, 4/40 layers, and independent audit of 147.85 million elements at one checkpoint.
- Later LCQPK12/LCQEX18 checkpoint: 22.98% coverage and 13/40 layers; a historical Rust MATBATCH 2 failure at input_mix_weight_down.weight was reported. Do not assume the failure persists or is resolved without a current test.
- Subsequent recovered reports include 26.15% / 17 layers and 26.59% / 18 layers. The latter is the snapshot already recorded in the repository. No later live checkpoint is asserted here.
- The reported worker layout included compression on CPU 4–6, inference on 0–1 and Rust audit on 2; later reports mention three compression workers and eight download workers. The requested 40 logical work lanes are not evidence of 40 simultaneous CPU threads or independent reasoning models.

See [historical progress](PROJECT_STATE_2026-12-05.md) and [codec evidence](LCQPK12_LCQEX18_STATUS.md). Exact source commits, raw logs and binary codec layouts must be recovered and sanitized before independent reproduction.

## Research objective: retain the model, not merely imitate it

No substitution, expert deletion or smaller student. Quantization and optional same-architecture quality recovery are distinct from architecture-changing distillation. For N = 56,823,261,843 logical elements, the theoretical packed payload at average b bits is Nb/8. At 0.5, 1, 1.58, 2, 3 and 4 bits this is respectively 3.55, 7.10, 11.22, 14.21, 21.31 and 28.41 GB (decimal), excluding scales, codebooks, indexes, residuals, padding and other assets. These are arithmetic targets, not achieved compression. Sub-bit average coding requires exploitable structure; arbitrary weights cannot be represented losslessly at arbitrary rates.

Define the actual effective rate:

$$b_{\rm eff}=8(S_{\rm payload}+S_{\rm metadata}+S_{\rm residual})/N.$$

Optimize the measured rate rather than nominal codec labels:

$$\min_{q,r,g} b_{\rm eff} \quad \text{subject to } C=1,\;D_{\rm task}\le\epsilon,\;M_{\rm peak}\le M_{\rm budget},\;L_{\rm token}\le L_{\rm budget}.$$

Thresholds must be declared before experiments. No claim of zero intelligence loss is established.

## Candidate research, not yet demonstrated LCQPK12/LCQEX18 internals

1. Activation-weighted block reconstruction: minimize the error of XW rather than just W, using held-out inputs.
2. Adaptive scalar or vector codes with per-block scale, codebook and optional high-precision outlier residual. Compare 4/6-bit tested baselines to 3/2/1-bit and sub-bit candidates only where representable.
3. Structured orthogonal rotations or low-rank plus residual representations; retain only if measured rate, output quality and ARM execution improve.
4. Independently indexed entropy-coded blocks, not one sequential compressed stream. Include random-access decoding cost and metadata in every comparison.
5. Same-architecture teacher/reference-guided calibration or optional recovery training. Use original Qwen4 as the reference; no student architecture replacement. Training is a separate experiment, not a prerequisite for inference.
6. Preserve routers, recurrent gates, residual gates and sensitive PLE operators at reference precision until data supports lowering them. Evaluate each expert and representative routed input, not merely the frequent experts.

For a block B, a possible objective is:

$$D_B=\|X_B(W_B-\hat W_B)\|_F^2/n,\quad J_B=D_B+\lambda S_B+\mu t_B.$$

For a low-rank/codebook candidate, use a base plus correction representation, with every logical coordinate defined. A missing region is a failed coverage check, not compression.

## Execution design

Tokenizer -> indexed embedding/PLE lookup -> 40-layer hybrid GDN/QSA and MoE stack -> final normalization -> LM head -> logits -> sampler -> next token/EOS. For each layer preserve original operator order and routing. The active expert list selects indexed regions from flash; decode bounded tiles or fuse decode with GEMV/GEMM. Accumulate with reference-compatible precision. All 256 routed experts and the shared expert remain available at each applicable layer. PLE address resolution must follow the original model's hash/index semantics, not an invented approximation.

$$y_j=\sum_k \sum_{i\in I_k}x_i \hat W_{ij}.$$

Measure QSA block selection and GDN recurrent-state parity separately, then full-layer and full-model parity. A short zero-error unit test does not demonstrate long-context parity. Complete base generation before optional MTP acceleration.

For cache selection, compare measured avoided I/O time per resident byte, accounting for reuse, cache eviction and read amplification. A first-order decode lower bound is bytes actually fetched per token divided by effective storage bandwidth; add compute and scheduling overhead. Low RAM residency alone is not evidence of interactive speed.

## Parallel operation and recovery

Separate work queues for download, compression, checksum/decode audit, forward integration and service monitoring. Atomic block commits: verify source identity, encode to temporary artifact, verify decoded shape and numerical test, record checksum, then publish index entry and coverage checkpoint. Deduplicate logical coordinates; do not count failed/retried work twice. Forward execution must stop at unsupported or missing operators rather than fabricate outputs. Use resource admission and OS thermal controls; no overclock requirement.

A local API and watchdog were historically reported; gateway liveness is not model readiness. Keep the service on loopback by default and authenticate any trusted-network exposure. No paid cloud dependency.

## xAI review questions and acceptance gates

- Can sensitivity-aware ultra-low-rate encoding preserve reference task scores with every source element represented?
- Can fused Rust kernels and expert/PLE paging meet a sustainable token latency on the RG406V?
- Can the quality gate distinguish local layer error from actual reasoning degradation?

Publish per-tensor actual bytes, effective bits, coverage, hashes and operator parity; full 40-layer generation; held-out Vietnamese/English, coding, mathematics and tool-format accuracy; reference logits KL and top-token agreement; sustained throughput, flash reads, peak memory, thermal/battery and recovery results. Report uncertainty and failed candidates. No full-model quality, record compression or 24/7 VPS claim until measured.

## Research lineage

Existing project references: [mathematical design](MATHEMATICAL_DESIGN.md), [advanced transforms](ADVANCED_TRANSFORMS.md), [LCQE execution](LCQE_EXECUTION_ENGINE.md), [benchmark protocol](BENCHMARK_PROTOCOL.md), [references](REFERENCES.md). AWQ, GPTQ, SmoothQuant and quantization-aware recovery are external research foundations, not claimed inventions or verified implementations of our internal codecs. The public model and exact revision/licence must be verified before publishing any derived weights.


## Low-bit methods to test specifically on Qwen4

The following are established external methods. They are candidates for Qwen4 tensor groups, not proof that their published results transfer to Qwen4 or the RG406V. Do not import a GPU-only kernel into the T820 runtime without a compatible ARM implementation.

| Method | Published mechanism | Qwen4 experiment | Current status |
|---|---|---|---|
| AWQ | Activation-aware channel scaling and low-bit weight quantization | Compare calibrated Q4/Q3 expert and projection groups | External reference; Qwen4/RG406V parity not tested |
| GPTQ | Approximate second-order reconstruction during post-training quantization | Use sensitivity/Hessian-informed allocation for expert matrices | External reference; custom LCQE integration not verified |
| SpQR | Quantize most weights to 3–4 bits and store outlier weights separately at higher precision | Isolate Qwen4 expert and projection outliers into sparse high-precision residual blocks | External reference; no Qwen4 result yet |
| QuIP# | Randomized Hadamard incoherence processing plus E8 lattice vector codebooks at extreme low bit rates | Test transformed Qwen4 matrix blocks with indexed codebooks and fused inverse transform | Research candidate; ARM decode cost unknown |
| AQLM | Additive vector codebooks; groups of 8–16 weights represented as sums of code vectors | Test 2-bit/1-bit effective-rate codebooks on selected expert matrices | Research candidate; upstream documented model-family support does not establish Qwen4 compatibility |
| HQQ | Half-quadratic quantization with 1/2/3/4/8-bit options | Reference only for candidate low-bit parameter fitting | Published Transformers support lists CUDA/XPU; no T820 ARM kernel assumed |
| KIVI | Asymmetric 2-bit KV quantization: keys per-channel, values per-token | Evaluate only the QSA KV cache; preserve GDN recurrent state separately | External KV-cache method; Qwen4 adaptation and ARM implementation unverified |

### Candidate mathematical forms

**SpQR-style outlier residual**

\[
W \approx Q(W\odot(1-M)) + R_{\mathrm{outlier}},
\]

where M marks outlier coordinates, Q is the low-bit quantizer and R_outlier stores selected values at higher precision. The sparse index and residual bytes must be included in the effective rate.

**QuIP#-style transform and vector codebook**

\[
\tilde W=H W,\qquad
\hat W=H^{-1}Q_{\mathrm{codebook}}(\tilde W),
\]

where H is a compatible orthogonal/Hadamard transform. The transform must be fused or amortized; otherwise the extra matrix operations may make ARM decode slower than it saves in storage.

**AQLM-style additive codebooks**

For a vector group g:

\[
W_g\approx\sum_{m=1}^{M}c_{m,k_m}.
\]

The storage rate must include all codebook indices, codebook tables, group headers and alignment. A nominal 1–2 bit label is not the true effective rate unless all metadata is counted.

**KIVI-style asymmetric QSA cache**

Keys are grouped and quantized per channel; values are grouped and quantized per token. The Qwen4 GDN layers use recurrent state and are not the same cache. Measure QSA cache error, attention output error and end-to-end logits independently.

### Integration order

1. Reproduce the Qwen4 public Q4_K_M + imatrix baseline.
2. Reproduce the current LCQE 4-bit and 6-bit expert-matrix tests.
3. Add SpQR-style outlier isolation to the same tensor groups and compare effective rate/error.
4. Test QuIP#-style transforms or AQLM-style vector codebooks on a small fixed set of Qwen4 matrices.
5. Test KIVI only on QSA KV cache, not on GDN recurrent state.
6. Port only the winning decoder/kernel to ARM64 and benchmark on the RG406V.
7. Lower the effective bit rate only when held-out reasoning, coding and Vietnamese/English quality remains within the declared Qwen4 reference threshold.

No method in this table is currently claimed as implemented inside LCQPK12 or LCQEX18.

## External papers and implementations

- AWQ paper: https://arxiv.org/abs/2306.00978
- GPTQ paper: https://arxiv.org/abs/2210.17323
- SpQR paper / ICLR 2024: https://arxiv.org/abs/2306.03078
- SpQR implementation: https://github.com/Vahe1994/SpQR
- QuIP# paper: https://arxiv.org/abs/2402.04396
- QuIP# implementation: https://github.com/Cornell-RelaxML/quip-sharp
- AQLM paper: https://arxiv.org/abs/2401.06118
- AQLM implementation: https://github.com/Vahe1994/AQLM
- AQLM Transformers documentation: https://huggingface.co/docs/transformers/main/quantization/aqlm
- HQQ Transformers documentation: https://huggingface.co/docs/transformers/main/quantization/hqq
- KIVI paper: https://arxiv.org/abs/2402.02750
- KIVI implementation: https://github.com/jy-yuan/KIVI

