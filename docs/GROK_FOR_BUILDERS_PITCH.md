# PocketVPS AI — xAI / Grok for Builders Technical Brief

**Project:** Qwen4-35B-A3B on Anbernic RG406V  
**Repository:** https://github.com/hanlinh227-ship-it/pocketvps-ai  
**Builder:** Han Linh  
**Snapshot:** 2026-12-05  
**Stage:** active prototype; partial compression coverage and partial forward execution

## 1. Executive summary

PocketVPS AI is an attempt to run the complete open-weight Qwen4-35B-A3B as a local AI VPS on an Anbernic RG406V handheld (Unisoc T820, Android 13, 8 GB nominal RAM).

The project does not replace Qwen4 with a smaller student model. Its research objective is to compress, address, page and execute the full Qwen4 tensor inventory at the lowest practical storage cost while preserving the model's reasoning and task quality.

The core engineering challenge is that Qwen4's sparse activation does not remove its total storage requirement. It has 35B main parameters, around 3.8B active parameters per token in the Hugging Face release blog (the model card rounds this to 3B), around 20.5B PLE n-gram embedding parameters and around 2B MTP parameters. A normal Q4_K_M GGUF is documented at about 36 GB on disk and 21.9 GB resident, which is beyond the RG406V's RAM. PocketVPS therefore investigates direct execution from compressed blocks, on-demand expert/PLE reads and a bounded memory cache.

## 2. Why Qwen4-35B-A3B

The official Qwen release notice is dated 2026-12-04. Qwen4-35B-A3B is a causal language model with a vision encoder and native text, image and video input. The recovered RG406V prototype currently validates the text path; vision encoder, multimodal projector and image/video preprocessing have not yet been integrated on the device. The model's architecture is particularly relevant to edge execution:

- 40 layers arranged as ten repeats of three Gated DeltaNet (GDN) layers followed by one Qwen Sparse Attention (QSA) layer.
- 256 routed MoE experts, with top-8 routed experts and one shared expert selected per token.
- PLE n-gram embedding table of about 20.5B parameters.
- Four gated residual branches with rank-256 gates.
- 248,320 padded token vocabulary.
- Native 1,048,576-token context window.
- One MTP layer.

The model specification is documented in [QWEN4_MODEL_SPEC.md](QWEN4_MODEL_SPEC.md).

## 3. The RG406V constraint

The RG406V has 8 GB nominal RAM. The recovered project sessions report roughly 4.78 GiB usable memory in an earlier run and 5.39 GB available in the latest progress snapshot; available memory is dynamic and must be measured at runtime.

A standard Q4_K_M model that requires about 21.9 GB resident cannot simply be loaded into the handheld. The project must:
1. store compressed tensor blocks outside RAM;
2. map every source tensor and logical element to a stable address;
3. read only the blocks required by the current layer and selected experts;
4. compute directly from compressed blocks or decode only a bounded working tile;
5. page PLE n-gram blocks from local storage;
6. maintain a bounded hot-block cache and strict Android memory reserve;
7. preserve all 256 expert identities and all source tensor elements.

## 4. Compression research

### 4.1 Reference quantization evidence

The public Qwen4 GGUF reference provides a useful baseline:
- BF16: about 111.1 GB file, about 70.1 GB resident.
- Q8_0: about 59.4 GB file, about 37.6 GB resident.
- Q6_K: about 51.0 GB file, about 29.2 GB resident.
- Q4_K_M: about 36.0 GB file, about 21.9 GB resident.

The reference Q4_K_M uses an importance matrix and keeps selected quality-sensitive tensors at higher precision. The documented recipe uses Q5_0 for the per-layer token embedding tensor and keeps hc_*, ssm_beta, ssm_alpha and ple_conv1d at BF16. The maintainer reports a 25–29% reduction in KL divergence for less than 1% storage overhead from retaining these sensitive tensors at BF16.

The reported KL divergence against BF16 is 0.0359 for Q8_0, 0.0479 for Q6_K and 0.1252 for Q4_K_M. Reported top-token agreement is 94.0%, 92.9% and 87.9%, respectively. These are reference quantization measurements, not PocketVPS results and not a complete reasoning benchmark.

### 4.2 PocketVPS LCQE path

The project has used the internal names LCQPK12 and LCQEX18 for its current compressed storage profiles. Rust/LCQE work targets:
- complete tensor/expert address maps;
- blockwise compressed reads;
- direct matrix operations without expanding the full model;
- on-demand expert and PLE loading;
- checkpoint/resume, integrity checks and independent Rust audits.

The exact byte-level LCQPK12/LCQEX18 format has not yet been documented from the active encoder/decoder source. The repository explicitly records this gap rather than inventing a codec specification.

### 4.3 Early measured expert tests

An isolated expert matrix with 2,097,152 parameters produced:
- BF16: 4.194 MB;
- 4-bit test: 1.115 MB, 73.41% reduction, 9.76–9.84% output matmul error;
- 6-bit test: 1.640 MB, 60.90% reduction, 2.85–2.88% output matmul error.

These results show the storage/error trade-off for that test matrix only. They do not establish whole-model intelligence preservation.

A separate V20 partial forward report recorded a maximum tested layer error of 0.883% and 48.06% weight reduction in that tested scope. These two experiments use different scopes and must not be combined into one metric.

### 4.4 Ultra-low-bit target and research hypotheses

The current source inventory contains N = 56,823,261,843 logical elements. The ideal packed payload at average b bits per element is:

\[
S_{\mathrm{raw}}=\frac{Nb}{8}.
\]

| Average rate target | Ideal raw payload |
|---:|---:|
| 0.5 bit/element | 3.55 GB |
| 1.0 bit/element | 7.10 GB |
| 1.58 bits/element | 11.22 GB |
| 2.0 bits/element | 14.21 GB |
| 3.0 bits/element | 21.31 GB |
| 4.0 bits/element | 28.41 GB |

These are arithmetic lower-bound targets before scales, codebooks, indexes, residuals, alignment, PLE metadata and high-precision tensors. They are not achieved PocketVPS compression results. Sub-bit average coding requires exploitable structure; arbitrary weights cannot be represented losslessly at arbitrary rates.

The effective rate to optimize is:

\[
b_{\mathrm{eff}}=
\frac{8(S_{\mathrm{payload}}+S_{\mathrm{metadata}}+S_{\mathrm{residual}})}{N}.
\]

The constrained objective is to minimize b_eff while keeping full logical coverage, reference-quality task behavior, peak memory and token latency within declared limits.

Candidate research to test against the BF16 Qwen4 reference:
1. Activation-weighted block reconstruction, minimizing the effect of quantization on XW rather than weight-only MSE.
2. Adaptive scalar/vector codebooks with per-block metadata and optional high-precision outlier residuals.
3. Structured orthogonal rotations or low-rank-plus-residual representations, retained only if the measured total rate and ARM execution improve.
4. Independently indexed entropy-coded blocks so PLE and expert regions remain randomly addressable.
5. Sensitivity-aware mixed precision across experts, PLE, recurrent-state tensors, routers and gated residuals.
6. Optional same-architecture Qwen4 calibration/recovery training only if inference-only quantization cannot meet the quality gate. This is not a smaller student-model replacement and is not yet a trained result.

For a block B, a candidate objective is:

\[
D_B=\frac{1}{n}\|X_B(W_B-\hat W_B)\|_F^2,
\qquad
J_B=D_B+\lambda S_B+\mu t_B.
\]

The 4-bit and 6-bit expert-matrix experiments are the current low-bit evidence. The 0.5–3-bit rates remain research targets, not demonstrated LCQPK12/LCQEX18 capabilities.

### 4.5 External low-bit algorithms under evaluation

The Qwen4 ultra-low-bit research record compares established methods that may help lower effective bits-per-weight while protecting outlier and sensitive tensors:

- **SpQR:** 3–4-bit quantized weights plus sparse high-precision outlier corrections.
- **QuIP#:** randomized Hadamard incoherence processing and E8 lattice vector codebooks for extreme low-bit weight-only quantization.
- **AQLM:** additive vector codebooks that represent groups of weights as sums of code vectors, with published 2-bit and 1-bit configurations.
- **KIVI:** asymmetric 2-bit KV-cache quantization, to be tested only on Qwen4 QSA KV cache; GDN recurrent state is a separate structure.
- **HQQ:** 1–2-bit quantization research reference, but its documented CUDA/XPU hardware support is not assumed to work on T820.

These are external research candidates, not LCQPK12/LCQEX18 implementations and not Qwen4/RG406V results. The compatibility and validation plan is in [QWEN4_ULTRA_LOW_BIT_RESEARCH.md](QWEN4_ULTRA_LOW_BIT_RESEARCH.md).

## 5. Qwen4-specific execution design

### 5.1 Tensor inventory and address map

The working inventory contains 1,466 tensors and 56,823,261,843 logical elements. Every tensor needs a stable source ID, logical shape, element count, block offsets, encoding metadata and checksum. Coverage is measured independently from numerical reconstruction error.

### 5.2 MoE routing and expert paging

Each token routes to eight of 256 routed experts plus one shared expert. The active expert set determines which compressed expert regions are brought into the bounded cache. Inactive experts remain indexed and stored; they are not removed.

A V20 partial integration reported 96/96 expert selections matched. A later 36-token prompt test reported 102 unique experts and 114 expert regions. These are limited test results, not proof that all expert regions have been validated.

### 5.3 QSA and GDN

The QSA path groups tokens in blocks of four and selects up to 512 blocks, about 2,048 tokens, plus the current partial block. The GDN path carries recurrent state across tokens. Short project tests reported zero observed difference between the custom QSA/GDN paths and their reference paths. Long-context and full-model parity remain unverified.

### 5.4 PLE

The 20.5B PLE table is a central storage challenge. The 36-token project test resolved 576 PLE addresses and matched the reference lookup. Full-table address coverage, paging correctness and sustained flash performance remain open.

### 5.5 Full generation

The current recovered state has reached 18/40 forward layers. The final normalization, LM head, full logits path, sampling, stop/EOS and complete text generation remain incomplete. The public repository currently contains the technical specifications, project-state evidence, helper utilities and a Rust gateway prototype; the active RG406V LCQE encoder/kernel source has not yet been published here as a reproducible build. The runtime requirement is no artificial generation cap (n_predict=-1, reasoning_budget=-1), subject to physical memory and context limits.

## 6. Progress snapshot

Latest recovered project state (2026-12-05):

| Metric | Result |
|---|---:|
| Tensor inventory | 1,466 |
| Logical elements | 56,823,261,843 |
| Coverage | 26.59% |
| Forward layers | 18 / 40 |
| Available RAM reported | 5.39 GB |
| Full generation | Not complete |

Progress history and scope notes are maintained in [PROJECT_STATE_2026-12-05.md](PROJECT_STATE_2026-12-05.md).

## 7. Runtime and VPS operations

The recovered working sessions report a rootless PRoot/Linux environment on Android, with the bootloader still locked. A local API bound to 127.0.0.1 with Bearer-token protection, runit/watchdog supervision and ADB connectivity were operating in the reported setup.

The intended service lifecycle is:
1. verify model manifest and compressed block checksums;
2. probe available RAM, storage, CPU and thermal state;
3. load tokenizer and model index;
4. start the Rust/LCQE inference path;
5. admit only tasks that fit the measured resource budget;
6. page selected expert/PLE blocks on demand;
7. expose the local API only after model readiness;
8. checkpoint state and recover safely after a process restart.

A gateway process being alive is not the same as a model being ready or generation working.

## 8. Quality and completion gates

PocketVPS will not claim “no intelligence loss” from compression ratio alone. The candidate must be compared against the Qwen4 BF16 reference on identical inputs.

Required evidence:
- 100% tensor and logical-element coverage;
- all 256 expert IDs and PLE regions represented;
- deterministic decode and block-integrity tests;
- layer-output relative error and activation-weighted error;
- logits KL divergence and top-1 agreement;
- held-out reasoning, coding, Vietnamese and English task results;
- end-to-end generation through all 40 layers;
- sustained tokens/s, peak RAM, page-in latency, temperature and battery drain;
- restart/recovery and local API tests.

The target is the smallest representation that passes these quality and device gates. If a lower-bit candidate fails them, it is not accepted even if its storage ratio is attractive.

## 9. What we want to discuss with xAI

We would value technical feedback on:
- low-bit direct execution for hybrid GDN/QSA + MoE models;
- sensitivity-aware bit allocation across experts, PLE, hyper-connections and recurrent-state tensors;
- memory-mapped paging and cache policies for constrained ARM64 devices;
- how to evaluate reasoning parity when logits and output tokens diverge under quantization;
- robust long-running local-agent service supervision and tool permissions.

The project is not asking to redistribute proprietary xAI model weights. Qwen4-35B-A3B is the sole model being compressed and deployed in this work.

## 10. Primary sources

- Qwen4 official repository: https://github.com/QwenLM/Qwen4
- Qwen4 model: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Qwen4 architecture / vLLM: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- Qwen4 GGUF reference and quantization measurements: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
- llama.cpp Android build: https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md
- llama.cpp quantizer: https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize
- llama.cpp importance matrix: https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix

## Appendix — Ultra-low-bit Qwen4 research and execution record

See [Qwen4 ultra-low-bit research and execution record](QWEN4_ULTRA_LOW_BIT_RESEARCH.md) for recovered LCQE V19–V22 measurements, historical codec integration blockers, actual bits-per-weight objectives, same-architecture quality recovery hypotheses, and parallel execution/recovery. Qwen4 remains the sole target; smaller-model distillation is outside the active scope. The proposed ultra-low-bit targets are not achieved results.
