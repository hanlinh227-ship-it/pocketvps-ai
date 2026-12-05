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
