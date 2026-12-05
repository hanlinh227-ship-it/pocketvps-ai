# PocketVPS AI — Grok for Builders Project Brief

**Project:** PocketVPS AI  
**Tagline:** Local AI. Any Device. Your Own VPS.  
**Repository:** https://github.com/hanlinh227-ship-it/pocketvps-ai  
**Builder:** Han Linh  
**Stage:** Early-stage open-source prototype and research project

> This brief is precise about maturity. The repository contains working reference utilities, a Rust gateway prototype, tests, mathematical design and implementation specifications. It does not yet contain a production Android VPS, a complete custom inference engine, or device-validated compression results.

---

## 1. Executive summary

PocketVPS AI is an open-source effort to make local AI agents practical on phones and ordinary computers. The project combines knowledge distillation, model quantization, sensitivity-aware precision allocation, low-memory block execution, resource-aware scheduling and a self-hosted API.

The central idea is to treat a constrained device as a small, self-hosted AI node rather than as a thin client that must always call a cloud model. The device should be able to load a supported compact model, serve local inference, coordinate bounded agent tasks and expose a controlled API to other devices on the same trusted network.

The difficult part is not simply shrinking a model file. It is finding a useful balance between:
- model quality and reasoning capability;
- weight storage and peak RAM;
- KV-cache and activation memory;
- flash bandwidth and inference latency;
- CPU utilization, battery consumption and thermal stability;
- completeness of tensor and expert representation.

PocketVPS therefore separates **structural coverage**, **numerical fidelity**, **task quality** and **device performance** into distinct validation gates.

## 2. Problem

Most powerful AI systems are consumed through remote services. This creates practical constraints for users who want private, persistent and low-cost AI services:
- network access and provider availability become dependencies;
- recurring API costs can limit continuous agent workflows;
- sensitive prompts and files may need to leave the device;
- ordinary phones have limited RAM, storage bandwidth and thermal headroom;
- running multiple agents naively can multiply memory use and cause the operating system to terminate processes.

A phone cannot run every large model merely because its weights have been quantized. In particular, a sparse Mixture-of-Experts model may activate only a small number of experts for each token while still requiring the complete expert bank to be stored or paged from disk.

PocketVPS is designed to measure and manage these constraints rather than hide them.

## 3. Proposed solution

PocketVPS has five cooperating layers:

1. **Model optimization:** teacher-to-student knowledge distillation, supported GGUF conversion, importance-matrix-guided quantization, mixed-precision planning and provenance tracking.
2. **Low-memory inference:** llama.cpp as the initial reference runtime, with a future Rust LCQE execution path for independently addressable blocks and expert paging.
3. **Local API:** a Rust gateway that forwards OpenAI-compatible requests to a local inference backend.
4. **Agent supervisor:** bounded task graphs, sequential or carefully admitted concurrent agent stages, explicit tool permissions and cancellation.
5. **Device operations:** memory, CPU, temperature, battery, service readiness and recovery monitoring.

The default architecture is local-first. Cloud services are optional and must be explicitly enabled; private prompts must not be silently sent to a remote provider.

## 4. Research and engineering contribution

PocketVPS is not claiming to have invented AWQ, GPTQ, SmoothQuant or GGUF. It aims to integrate established compression research with an edge-device execution and operations layer, then evaluate whether that combination improves the quality/latency/memory trade-off on ordinary hardware.

### 4.1 Adaptive rate-distortion objective

For tensor groups or layers \(l\), select bit-widths \(b_l\) to minimize measured, sensitivity-weighted distortion:

\[
\min_{\{b_l\}}\sum_l \lambda_l N_lD_l(b_l)
\]

subject to a weight-storage budget:

\[
\sum_l S_l(b_l)\le B_W.
\]

The total device constraint is broader:

\[
M_{\mathrm{weights}}+M_{\mathrm{KV}}+
M_{\mathrm{activations}}+M_{\mathrm{runtime}}+
M_{\mathrm{reserve}}\le M_{\mathrm{available}}.
\]

This avoids optimizing the compressed file size while ignoring the memory required to generate tokens.

### 4.2 Activation-aware error

For a linear layer \(Y=XW\), with quantization error \(\Delta W=\hat W-W\), expected output distortion can be estimated as:

\[
D_X=\frac{1}{n}\|X\Delta W\|_F^2
=\operatorname{tr}(\Delta W^TC_X\Delta W),
\quad C_X=\frac{X^TX}{n}.
\]

This is more task-relevant than treating every weight error as equally important. Calibration and held-out sets must remain separate.

### 4.3 Second-order sensitivity

A local loss approximation is:

\[
\Delta\mathcal L\approx
g^T\Delta w+\frac12\Delta w^TH\Delta w.
\]

Where compute is limited, an empirical Fisher approximation can be explored:

\[
F_i=\mathbb E_x\left[
\left(\frac{\partial\log p_\theta(x)}{\partial w_i}\right)^2
\right],
\qquad
D_F\approx\sum_iF_i(w_i-\hat w_i)^2.
\]

This is a research path; the project will not label a diagonal heuristic as an exact Hessian calculation.

### 4.4 Mixed-precision allocation

A candidate precision upgrade can be ranked by measured distortion reduction per added byte:

\[
\rho_l=
\frac{\lambda_lN_l[D_l(b)-D_l(b+\Delta b)]}
{S_l(b+\Delta b)-S_l(b)}.
\]

High-sensitivity tensors receive more bits only when the measured quality improvement justifies their storage cost.

### 4.5 Full logical coverage

The full-coverage profile requires every source tensor and MoE expert to remain represented:

\[
C_{\mathrm{tensor}}=
\frac{\#\text{represented source tensors}}
{\#\text{source tensors}},
\qquad
C_{\mathrm{element}}=
\frac{\#\text{represented logical elements}}
{\#\text{source logical elements}}.
\]

Both must equal 1.0 for a structure-verified artifact. This is a metadata/structure check, not proof that decoded values are numerically exact. Numerical and task-quality tests remain separate.

### 4.6 Low-memory block execution

The proposed LCQE path stores independently addressable tensor blocks. For a partition of the input dimension:

\[
Y=XW\approx\sum_{k=1}^{K}
X_{[:,I_k]}\hat W_{[I_k,:]}.
\]

A bounded hot-block cache loads the blocks required by the current layer or selected MoE experts. The full logical model remains indexed on disk; inactive experts are not deleted or renumbered.

The cache constraint is:

\[
M_{\mathrm{hot}}\le M_{\mathrm{cache-budget}}.
\]

The future Rust implementation must be compared layer-by-layer against llama.cpp before it can replace the reference backend.

## 5. Why the agent runtime matters

Running several agents on one phone is not equivalent to launching several independent model processes. A single resident model can serve a sequence of role-based tasks:

- Planner decomposes a goal.
- Researcher gathers permitted information.
- Executor requests a tool action.
- Verifier checks the output and evidence.
- Monitor tracks service and resource state.

These are logical roles and task stages; they do not imply that separate models are already running concurrently.

A workflow is represented as a directed acyclic graph \(G=(V,E)\). Each task has a bounded context, timeout, priority, estimated memory cost, explicit tool permissions and cancellation token.

Task admission requires:

\[
M_{\mathrm{current}}+\hat M_j+M_{\mathrm{reserve}}
\le M_{\mathrm{available}}.
\]

On low-memory phones, sequential role execution is the initial safe default. Parallelism is enabled only after sustained benchmarks demonstrate adequate memory and thermal headroom.

## 6. Device target and practical constraints

The initial reference target includes Android ARM64 devices, ordinary PCs and handheld Android devices. The repository documents an Anbernic RG406V reference profile using a Unisoc T820, Android 13 and 8 GB nominal RAM.

These are hardware targets, not claims of completed deployment. Actual available RAM changes with Android services and workload. No root, bootloader unlock, firmware modification or unsupported CPU overclocking is required by the design.

For \(N\) parameters at \(b\) bits, raw packed weight payload is approximately:

\[
S_{\mathrm{raw}}\approx\frac{Nb}{8}.
\]

For example, a 7B-parameter model at 4 bits is approximately 3.5 GB of raw weight payload before metadata. That does not mean it will fit in 3.5 GB of RAM: KV cache, activations, runtime allocations and an operating-system reserve must also be considered.

For a decoder with \(L\) layers, context length \(T\), \(H_{KV}\) key/value heads, head dimension \(d_h\), batch \(B\), and \(s\) bytes per cache element:

\[
M_{KV}=2LTH_{KV}d_hBs.
\]

This is why context length and KV-cache precision are first-class device controls.

## 7. Current repository evidence

The following components are present in the public repository:

| Component | Evidence | Current maturity |
|---|---|---|
| Mathematical design | docs/MATHEMATICAL_DESIGN.md | Research specification |
| Advanced transforms | docs/ADVANCED_TRANSFORMS.md | Research specification |
| Compression pipeline | docs/COMPRESSION_PIPELINE.md | Engineering specification |
| GGUF quantization wrapper | tools/gguf_quantize.py | Implemented wrapper around llama.cpp tools; not yet validated on a real model in this project |
| Memory and bit planner | tools/compression_planner.py | Implemented reference utility |
| Tensor coverage audit | tools/coverage_audit.py | Implemented manifest-level audit |
| Rust gateway | gateway/ | Prototype with health, readiness, model-list and non-streaming chat forwarding |
| Agent orchestration | docs/AGENT_ORCHESTRATION.md | Architecture specification |
| LCQE execution path | docs/LCQE_EXECUTION_ENGINE.md | Proposed; custom kernels not implemented |
| RG406V profile | docs/RG406V_PROFILE.md | Reference target; no end-to-end device validation yet |
| Unit tests | tests/ | Local test suite |

The current local verification record is nine Python unit tests passing, the example tensor-coverage audit passing at 100% for its illustrative manifests, Python syntax checks passing, and Rust gateway cargo check passing on Windows. These are software-level checks only. The illustrative manifests are not extracted from a real model. A real GGUF conversion, model-load test, held-out quality evaluation and RG406V benchmark remain outstanding.

## 8. Evaluation plan

Every model/device result will record:

**Model provenance**
- exact model ID, revision, architecture and licence;
- source and output SHA-256;
- tokenizer and runtime versions;
- quantization type, group size and calibration-data hash.

**Structural correctness**
- source tensor count;
- represented tensor count;
- logical element coverage;
- expert IDs and router mapping;
- block offsets and checksums.

**Numerical and task quality**
- per-layer reconstruction error;
- activation-weighted output error;
- held-out perplexity and relative change;
- KL divergence between reference and compressed logits;
- task scores for instruction following, coding, mathematics and multilingual use.

**Device operation**
- cold load time and time to first token;
- sustained tokens/s at documented context lengths;
- peak resident memory and KV-cache growth;
- flash read bandwidth and page-in stalls;
- temperature and throttling over a sustained run;
- battery drain and service survival with screen off;
- restart and recovery behavior.

A model receives a device-validated label only for the exact model, quantization, context and hardware combination that passed the protocol.

## 9. Development milestones

### Milestone 1 — Reproducible model compression
- validate the GGUF wrapper against a real supported model;
- create real source and encoded manifests;
- verify tensor and expert coverage;
- compare multiple quantization levels using held-out quality metrics.

### Milestone 2 — Local inference service
- complete integration tests against llama.cpp;
- add streaming, request cancellation and backpressure;
- add robust service readiness and recovery.

### Milestone 3 — Android runtime
- build and test an ARM64 deployment;
- implement a foreground service and persistent status;
- add memory, battery and thermal-aware admission;
- measure sustained behavior on the RG406V and at least one ordinary Android phone.

### Milestone 4 — Agent orchestration
- implement a bounded task queue and typed event bus;
- implement planner/executor/verifier stages using one resident model;
- add a deny-by-default tool registry and audit trail.

### Milestone 5 — Experimental LCQE backend
- implement block manifest, storage reader, dequantization and cache;
- validate each supported layer against llama.cpp;
- add expert paging only after dense-layer parity is demonstrated;
- compare memory, speed, quality and energy against the reference backend.

## 10. What we would value from xAI / Grok for Builders

We would value:
- technical feedback on the model-compression and agent-runtime architecture;
- early access to Grok coding and agent capabilities where the program provides it;
- guidance on reliable agent evaluation, tool orchestration and long-running task supervision;
- opportunities to share reproducible edge-device benchmarks and implementation findings with the builder community.

PocketVPS is designed to run open models locally. It does not assume that proprietary Grok weights can be downloaded, quantized or redistributed. Grok can assist the development workflow or be used as an explicitly configured remote service, but local model deployment remains independent and provider-agnostic.

## 11. Safety, privacy and cost principles

- Local-first operation and free/open tooling are preferred.
- No mandatory paid server or API is part of the core architecture.
- Model, tokenizer and dataset licences must be respected.
- No model weights, credentials, private prompts or device identifiers are committed to Git.
- Local APIs bind to loopback by default.
- LAN or remote access requires authentication and network controls.
- Agent tools are deny-by-default and bounded by explicit capabilities.
- No automatic trading execution, arbitrary shell access, firmware modification or bootloader operations are part of the default runtime.

## 12. Short application statement

PocketVPS AI is an open-source project exploring how to turn phones and ordinary PCs into local-first AI agent servers. We are combining teacher-to-student knowledge distillation, sensitivity-aware model quantization, mixed-precision allocation, complete tensor/expert indexing, low-memory block execution, a Rust inference gateway and resource-aware multi-agent scheduling. Our goal is not merely to make model files smaller, but to preserve useful task quality while respecting RAM, storage bandwidth, battery and thermal limits. The repository already includes mathematical specifications, a GGUF quantization wrapper, an experimental TRL GKD training wrapper, reference KL/JSD losses, memory and bit-allocation utilities, a tensor-coverage audit, a Rust gateway prototype and a reproducible validation plan. We are now working toward a real teacher/student distillation run, held-out reasoning and coding evaluations, real-model conversion tests, Android deployment and sustained benchmarks on constrained ARM64 hardware. We would value Grok for Builders' technical feedback and agent-development capabilities as we turn this research prototype into a reproducible open-source edge-AI platform.

---

## 13. Links for reviewers

- Repository: https://github.com/hanlinh227-ship-it/pocketvps-ai
- Mathematical design: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/docs/MATHEMATICAL_DESIGN.md
- Knowledge distillation research: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/docs/KNOWLEDGE_DISTILLATION.md
- Teacher data generator: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/research/distillation/generate_teacher_data.py
- Sequence-level KD trainer: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/research/distillation/train_sequence_kd.py
- TRL GKD training wrapper: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/research/distillation/train_gkd.py
- Compression pipeline: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/docs/COMPRESSION_PIPELINE.md
- LCQE execution design: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/docs/LCQE_EXECUTION_ENGINE.md
- Agent orchestration: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/docs/AGENT_ORCHESTRATION.md
- Benchmark protocol: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/docs/BENCHMARK_PROTOCOL.md
- RG406V profile: https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/main/docs/RG406V_PROFILE.md


---

## Appendix A — Working research implementations and integration evidence

This project is grounded in public, runnable implementations rather than relying only on conceptual proposals. The full evidence matrix, limitations and validation plan are maintained in [REAL_WORLD_RESEARCH.md](REAL_WORLD_RESEARCH.md).

### Existing systems PocketVPS intends to integrate and evaluate

| System | What its maintainers document | Planned role in PocketVPS |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF quantization, importance-matrix calibration, target bits-per-weight, KV-cache types, CPU/GPU placement and MoE cache controls | Reference inference runtime and baseline quantization pipeline |
| [Microsoft BitNet](https://github.com/microsoft/BitNet) | BitNet b1.58 ternary model inference with supported x86/ARM CPU kernels, including ARM NEON | Separate low-bit model family to benchmark on ARM; not a generic quantizer for arbitrary models |
| [ExecuTorch](https://github.com/pytorch/executorch) | LLM export to .pte, Android Java/Kotlin runner, quantization and KV-cache options | Candidate Android-native runtime |
| [MLC LLM](https://github.com/mlc-ai/mlc-llm) | Model compilation and Android OpenCL paths for supported Adreno/Mali GPUs | Candidate Android GPU backend after target compatibility checks |
| [MIT AWQ / TinyChat](https://github.com/mit-han-lab/llm-awq) | Activation-aware INT3/INT4 quantization and W4A16 edge-GPU inference, including Jetson Orin benchmarks | Research reference for low-bit GPU kernels; not a claim of identical phone performance |

### Important engineering distinction

BitNet b1.58 is a model family trained for ternary weights. Its approximately 1.585-bit representation is not a lossless post-training conversion that can be applied to any existing frontier model. Similarly, AWQ/TinyChat's Jetson GPU speedups cannot be assumed on an ARM handheld. Each runtime and model must pass a device-specific compatibility and quality test.

### Concrete implementation path

1. Establish a llama.cpp ARM64 CPU baseline on the target Android device.
2. Compare Q8/Q6/Q5/Q4 GGUF candidates with and without an importance matrix.
3. Compare FP16, Q8 and Q4 KV-cache settings at multiple context lengths.
4. Test a supported BitNet b1.58 model and ARM kernel separately.
5. Test ExecuTorch's Android runner for a documented model family.
6. Test MLC only when the target GPU and OpenCL driver match its supported path.
7. Benchmark quality, memory, latency, energy and sustained thermal behavior using the same held-out evaluation.
8. Integrate the best validated runtime behind PocketVPS's local gateway and bounded agent supervisor.

### Current evidence boundary

PocketVPS already contains the reference planner, manifest-level tensor coverage audit, GGUF wrapper and Rust gateway prototype. The external projects above provide working components and published results; they are not PocketVPS implementations. A real-model conversion, end-to-end Android deployment and RG406V benchmark remain future validation milestones.



---

## Appendix B — Knowledge distillation and compact reasoning models

PocketVPS is extending compression research beyond reducing bits per parameter. Knowledge distillation trains a smaller student to reproduce selected behavior of a larger teacher, then quantization can be applied to the resulting student.

### External evidence

- Hugging Face TRL provides an experimental GKDTrainer with supervised/off-policy and student-generated on-policy training modes. Its GKDConfig exposes lmbda, beta, seq_kd, temperature and generation-length controls.
- DeepSeek-R1 documents reasoning-data distillation into dense Qwen and Llama students and releases public distilled checkpoints at multiple sizes.
- Earlier work including DistilBERT, TinyBERT, MiniLM and MiniLLM provides foundations for response, representation and distribution-level transfer.

### PocketVPS implementation

The repository now contains:
- research/distillation/generate_teacher_data.py — local-first teacher response generation with provenance, resume support and explicit remote-endpoint opt-in;
- research/distillation/train_sequence_kd.py — sequence-level SFT for teacher-generated text, including different tokenizer families;
- research/distillation/train_gkd.py — an experimental wrapper around the upstream TRL GKD trainer;
- research/distillation/losses.py — masked forward-KL, reverse-KL and generalized-JSD reference objectives;
- tokenizer compatibility validation for direct logit-level distillation;
- synthetic ChatML JSONL examples and unit tests;
- docs/KNOWLEDGE_DISTILLATION.md — methods, equations, experimental design and release gates.

### What remains unproven

No PocketVPS-trained student checkpoint has been produced yet. A real training run, teacher-output curation, held-out reasoning/coding evaluation, post-distillation quantization and RG406V deployment are still milestones. Distillation training is expected to run on a capable training host; the RG406V is initially a student inference target, not the default training machine.

