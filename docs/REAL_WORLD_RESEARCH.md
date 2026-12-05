# Real-World Research and Working Implementations

**Research snapshot:** 2026-12-05  
**Purpose:** identify real, publicly available implementations that PocketVPS can integrate, benchmark and extend. This is an engineering survey, not a claim that PocketVPS has reimplemented these systems.

## Executive conclusion

The most credible path is a **hybrid integration**, not a single new compression algorithm:

1. Use llama.cpp as the reference runtime and baseline GGUF quantization pipeline.
2. Use llama.cpp importance matrices and mixed tensor types to allocate precision based on measured activations and quality.
3. Benchmark Microsoft BitNet b1.58 as a separate model family for ARM CPU inference; it is not a generic post-training quantizer for arbitrary GPT/Llama weights.
4. Evaluate ExecuTorch as a native Android deployment path with Java/Kotlin APIs, model export, quantization and KV-cache support.
5. Evaluate MLC LLM as an Android GPU path only when the target GPU and OpenCL backend are actually supported.
6. Use AWQ/TinyChat as a proven edge-GPU quantization reference, not as evidence that the same speedup will occur on a phone.
7. Keep PocketVPS's differentiating work in the integration layer: resource-aware service management, repeatable device benchmarks, secure local API, bounded agent workflows and full model provenance.

## 1. Evidence matrix

| Project | Working capability documented by its maintainers | Relevance to PocketVPS | Important limitation |
|---|---|---|---|
| llama.cpp | GGUF conversion/quantization, imatrix calibration, target BPW/size selection, CPU/GPU inference, KV-cache types, model loading controls and MoE placement/cache options | Primary reference backend and quantization baseline | A quantized file is not automatically a phone-ready runtime; model conversion and inference have their own memory requirements |
| Microsoft BitNet / bitnet.cpp | Dedicated inference kernels for BitNet b1.58/I2_S, with x86 and ARM CPU kernel support; official 2.4B BitNet model | Test a genuinely low-bit model on ARM CPU hardware | Requires a BitNet-trained model; it does not turn an arbitrary dense model into an equivalent 1.58-bit model |
| PyTorch ExecuTorch | LLM export to .pte, Android C++ and Java/Kotlin runner APIs, quantization, KV-cache options and ARM low-bit operators | Strong candidate for an Android-native service and model packaging | Model architecture/backend combinations must be checked; Java LLM APIs are documented as experimental |
| MLC LLM | ML compiler and deployment engine; Android OpenCL paths documented for Adreno and Mali GPUs; model libraries compiled for deployment | Candidate GPU-accelerated Android backend | Requires supported GPU/runtime combinations and model compilation; Android demo APK is documented for a Snapdragon 8 Gen 2 phone, not every Android device |
| MIT AWQ / TinyChat | Activation-aware INT3/INT4 quantization and W4A16 GPU inference; published benchmarks include NVIDIA Jetson Orin | Reference for edge-GPU weight quantization and fused kernels | CUDA/GPU-focused results do not transfer directly to an ARM CPU-only handheld |

## 2. llama.cpp: operational baseline

Official implementation:
- https://github.com/ggml-org/llama.cpp
- Quantization: https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize
- Importance matrix: https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix
- Server options: https://github.com/ggml-org/llama.cpp/tree/master/tools/server

### 2.1 Importance-matrix-guided quantization

The llama-imatrix tool runs the model over a calibration text corpus and writes an importance matrix. The llama-quantize tool can consume that matrix during quantization. The maintainers document commands equivalent to:

~~~
llama-imatrix -m model-f16.gguf -f calibration.txt -o imatrix.gguf
llama-quantize --imatrix imatrix.gguf model-f16.gguf model-q4.gguf Q4_K_M
~~~

This is a real, reproducible workflow. It provides a better basis for precision allocation than choosing a bit-width from file size alone.

A useful local objective is activation-weighted output error:

\[
D_X=\frac{1}{n}\|X(W-\hat W)\|_F^2
=\operatorname{tr}((W-\hat W)^TC_X(W-\hat W)),
\quad C_X=\frac{X^TX}{n}.
\]

The project should collect calibration statistics from representative, licence-compatible text, then measure the final candidate on a separate held-out set.

### 2.2 Mixed tensor types and target bits-per-weight

The llama.cpp quantizer documents:
- per-tensor overrides with --tensor-type;
- separate output and token-embedding precision controls;
- importance-matrix inclusion/exclusion;
- --target-bpw and --target-size to search for a target average size;
- resumable state files for target-BPW/target-size computations;
- --max-buffer-size to limit the rows buffered while quantizing a tensor.

This is a strong real-world basis for the PocketVPS mixed-precision planner. The project's Python planner should be treated as a research/decision-support layer; the llama.cpp quantizer remains the actual GGUF encoder until PocketVPS has its own validated encoder.

### 2.3 KV-cache quantization

The current llama.cpp server documents separate K and V cache data types, including q8_0, q5_0, q5_1, q4_0, q4_1 and other supported formats depending on backend.

For a decoder with \(L\) layers, context \(T\), \(H_{KV}\) key/value heads, head dimension \(d_h\), batch \(B\), and \(s\) bytes per cache element:

\[
M_{KV}=2LTH_{KV}d_hBs.
\]

The first PocketVPS experiment should compare FP16, Q8 and Q4 cache types using identical prompts, context sizes and quality tests. Do not assume the lowest-bit cache is fastest or supported by every attention kernel.

### 2.4 Memory mapping, lazy loading and MoE controls

The llama.cpp server documents:
- --load-mode mmap for memory-mapped model loading;
- --lazy-mode for on-demand reading of certain supported tensors (the documentation gives per-layer embeddings as an example);
- --cpu-moe and --n-cpu-moe to keep MoE expert weights on CPU;
- --moe-cache-mib and --moe-cache-cpu-share for a GPU cache and CPU handling of cache misses for CPU-resident experts.

These are useful existing primitives. Their scope must not be overstated:
- lazy mode is not a universal arbitrary tensor pager;
- the documented MoE cache is a GPU cache for CPU-resident experts, not proof that every expert can be streamed from phone flash with acceptable latency;
- each option must be tested on the exact build and backend.

## 3. Microsoft BitNet: genuine ternary model inference

Official implementation:
- https://github.com/microsoft/BitNet
- CPU kernel notes: https://github.com/microsoft/BitNet/tree/main/src
- Technical report: https://arxiv.org/abs/2410.16144
- System paper: https://arxiv.org/abs/2502.11880
- Official model: https://huggingface.co/microsoft/BitNet-b1.58-2B-4T

BitNet b1.58 uses ternary weights:

\[
w_i\in\{-1,0,+1\},
\qquad
\log_2(3)\approx1.585\text{ bits/value}.
\]

Its appeal is not simply a conventional model compressed to 1.58 bits. The architecture and training recipe are designed for this weight representation. The official repository provides a 2.4B-parameter BitNet-b1.58-2B-4T model and documents CPU kernels for x86 and ARM, including ARM NEON support for the supported model/kernel combinations.

The BitNet maintainers report speed and energy improvements on their benchmark configurations. Those figures are source-reported results, not PocketVPS measurements and not predictions for the RG406V. The exact model, kernel, CPU features, compiler, thread count and workload must match before comparing results.

### PocketVPS experiment

1. Build the official BitNet runtime for ARM64.
2. Verify the selected model is listed as supported for the selected ARM kernel.
3. Run a short smoke test on a reference ARM machine.
4. Attempt the same build and test on the RG406V only after checking CPU feature support.
5. Record cold load, first-token latency, sustained tokens/s, peak memory, temperature and battery drain.
6. Compare task quality against a similarly sized conventional model on the same evaluation set.

Do not feed an arbitrary Q4 GGUF model to a BitNet kernel and call it BitNet. It must be a compatible BitNet model and representation.

## 4. ExecuTorch: Android-native inference path

Official implementation and documentation:
- https://github.com/pytorch/executorch
- LLM export: https://github.com/pytorch/executorch/blob/main/docs/source/llm/export-llm.md
- Android runner: https://github.com/pytorch/executorch/blob/main/docs/source/llm/run-on-android.md
- LLM deployment guide: https://docs.pytorch.org/executorch/stable/llm/getting-started.html

The documented workflow exports supported LLMs into .pte artifacts and runs them using C++ APIs or Android Java/Kotlin bindings. The Android LLM runner exposes model loading, token generation callbacks, stop and context-reset operations. The Android documentation describes the LLM-specific Java APIs as experimental.

The export documentation lists supported model families including Llama 2/3 variants, Qwen 2.5/3, Phi 3.5/4-mini and SmolLM2, with the maintained config file as the authoritative list.

The documentation also describes:
- TorchAO and PT2E quantization paths;
- 8da4w (int8 dynamic activations + int4 weights);
- ARM low-bit operators for int8 dynamic activations and int1–8 weights;
- optional KV-cache quantization to int8;
- local/global attention and attention-sink options for context/cache management.

### PocketVPS experiment

Use ExecuTorch as the candidate Android app/runtime layer, not as a claim that every model can be exported. Select one documented model family, export it to .pte, run it with the Android Java/Kotlin API, and measure the actual target device. Compare it against llama.cpp using the same prompt, context and output settings.

## 5. MLC LLM: Android GPU compilation path

Official implementation:
- https://github.com/mlc-ai/mlc-llm
- Android deployment guide: https://github.com/mlc-ai/mlc-llm/blob/main/docs/deploy/android.rst

MLC LLM is a compiler and deployment engine. Its README documents Android OpenCL support for Adreno and Mali GPUs, and its Android guide describes building model libraries and runtime components for the Android app. The documented demo APK is built for a Samsung S23 with Snapdragon 8 Gen 2.

### PocketVPS experiment

- Identify the exact GPU and driver on the target device.
- Check whether the device falls within the documented backend support.
- Build one model library for that target.
- Compare GPU execution against the CPU reference.
- Measure thermal throttling over a sustained session.

Do not assume an Android device is compatible merely because it uses ARM64. The SoC, GPU vendor, OpenCL implementation, driver and compiled model library all matter.

## 6. MIT AWQ and TinyChat: edge-GPU quantization evidence

Official implementation:
- https://github.com/mit-han-lab/llm-awq
- TinyChat: https://github.com/mit-han-lab/llm-awq/tree/main/tinychat
- AWQ paper: https://arxiv.org/abs/2306.00978

AWQ provides activation-aware low-bit weight quantization, including INT3/INT4 paths, and TinyChat provides W4A16 GPU inference. The maintainers publish Jetson Orin and RTX benchmark results. In their Llama-3-8B Jetson Orin comparison, the documented INT4 decoding latency is 32.53 ms versus 96.00 ms for the FP16 baseline (about 2.95x in that test configuration).

This is evidence that carefully engineered quantization plus fused GPU kernels can improve edge-GPU inference. It is not evidence of a 2.95x speedup on the RG406V; Jetson Orin has a different GPU and memory system.

## 7. Recommended PocketVPS integration stack

| Layer | First implementation choice | Alternative / experiment | Acceptance evidence |
|---|---|---|---|
| Host-side conversion | llama.cpp convert + imatrix + quantize | AWQ for compatible model families; BitNet model acquisition for ternary path | File hashes, size, conversion log, calibration provenance |
| Quantization selection | Q8/Q6/Q5/Q4 candidates with measured distortion | Mixed tensor precision and target-BPW search | Held-out perplexity, KL divergence and task scores |
| Runtime baseline | llama.cpp ARM64 CPU | ExecuTorch Android | Same-model/same-prompt benchmark |
| Android GPU | Only if the target backend is supported | MLC LLM | GPU build succeeds and sustained speed exceeds CPU without thermal instability |
| Ternary path | Official BitNet b1.58 model and runtime | None until compatible model/kernel exists | Model compatibility, ARM kernel smoke test and device benchmark |
| KV cache | FP16 baseline, then Q8, then Q4 experiment | ExecuTorch int8 KV cache | Memory reduction and held-out quality |
| MoE placement | Existing llama.cpp CPU/GPU placement and cache controls | Future PocketVPS block/expert pager | Expert IDs preserved, page/cache latency measured |
| Agent runtime | One resident model with sequential Planner/Researcher/Executor/Verifier roles | Limited concurrency when memory allows | Task success, RAM peak, cancellation and recovery tests |
| Service layer | Rust gateway and Android foreground-service prototype | ExecuTorch/MLC app integration | Health/readiness, secure API and screen-off stability |

## 8. Compression math that maps to working tools

### 8.1 Raw weight storage

For \(N\) values and \(b\) bits/value:

\[
S_{\mathrm{raw}}\approx\frac{Nb}{8}.
\]

For a conventional 16-bit weight file, moving to 4-bit has a theoretical raw-payload ratio of \(16/4=4\). Real file ratios are lower because of scales, block metadata, alignment, unquantized tensors and other model assets.

For a BitNet ternary model, the theoretical information content is approximately \(\log_2(3)=1.585\) bits/value, but this applies to a model trained and encoded for that representation, not an arbitrary post-training conversion.

### 8.2 Group-wise affine quantization

\[
q_i=\operatorname{clip}\left(
\operatorname{round}(w_i/s_g)+z_g,q_{\min},q_{\max}
\right),
\qquad
\hat w_i=s_g(q_i-z_g).
\]

Group size trades scale metadata against local quantization error. It should be measured for the target model and backend.

### 8.3 Activation-weighted distortion

\[
D_X=\frac{1}{n}\|X(W-\hat W)\|_F^2.
\]

This motivates the importance-matrix calibration step. It is a calibration proxy; held-out task evaluation remains the final quality check.

### 8.4 Mixed precision

For layer \(l\), let \(D_l(b)\) be measured distortion at precision \(b\). A practical selection objective is:

\[
\min_{\{b_l\}}\sum_l\lambda_lN_lD_l(b_l)
\quad\text{subject to}\quad
\sum_l S_l(b_l)\le B_W.
\]

The planner in tools/compression_planner.py is a reference allocation tool that requires measured distortion curves. It is not a replacement for llama.cpp's encoder.

### 8.5 KV cache

\[
M_{KV}=2LTH_{KV}d_hBs.
\]

The llama.cpp and ExecuTorch documentation expose real cache-precision controls. PocketVPS should measure FP16, Q8 and Q4 cache candidates separately from weight quantization.

### 8.6 End-to-end memory budget

\[
M_{\mathrm{total}}=
M_{\mathrm{weights}}+M_{KV}+M_{\mathrm{activations}}+
M_{\mathrm{runtime}}+M_{\mathrm{reserve}}.
\]

A model is admitted only if the measured available memory leaves enough reserve for Android, UI, network, allocator overhead and transient allocations.

## 9. What PocketVPS can honestly claim today

### Implemented in this repository
- Rust gateway prototype with loopback-first binding and optional bearer-token check.
- GGUF quantization wrapper that invokes llama.cpp tools and records hashes/size provenance.
- Weight/KV-cache memory estimator.
- Mixed-bit allocation reference planner using measured distortion inputs.
- Manifest-level logical tensor and expert mapping audit.
- Unit tests for the reference utilities.

### Based on external working implementations
- llama.cpp quantization, imatrix, KV-cache and model-placement controls.
- BitNet b1.58 CPU inference for its supported model/kernel combinations.
- ExecuTorch Android export and Java/Kotlin LLM runner APIs.
- MLC Android GPU compilation paths for supported Adreno/Mali configurations.
- AWQ/TinyChat edge-GPU quantization and inference.

### Not yet implemented or validated by PocketVPS
- A custom LCQE inference kernel.
- Universal on-demand paging of arbitrary model tensors or every MoE expert from phone flash.
- A production Android foreground service.
- A real-model quality-preserving compression result.
- An end-to-end RG406V inference benchmark.
- A claim that arbitrary frontier models can be losslessly compressed to 1.58 bits.

## 10. Validation plan for the RG406V and ordinary Android phones

1. Probe actual CPU architecture/features, GPU vendor/driver, Android version, available RAM, free storage and thermal status.
2. Build a llama.cpp ARM64 CPU baseline and run a small supported model.
3. Run the same model at Q8, Q6, Q5 and Q4 where supported; record file size, load time, first token, sustained tokens/s and peak RAM.
4. Generate an importance matrix from an approved calibration corpus and repeat the quantization comparison.
5. Test KV cache FP16, Q8 and Q4 at several context lengths.
6. Test a BitNet b1.58 model only if its ARM kernel is supported by the actual CPU build.
7. Separately test ExecuTorch Android and MLC GPU paths where their exact runtime requirements are met.
8. Run a sustained workload long enough to expose thermal throttling and battery drain.
9. Run held-out perplexity, KL-divergence and task evaluations against the uncompressed/reference model.
10. Publish results with device, OS, model, runtime, commit, command line and raw measurement data.

No model/device combination is labelled DEVICE-VALIDATED until this process passes.

## 11. Questions for xAI / Grok for Builders

We would value technical feedback on:
- how to combine model-specific low-bit architectures such as BitNet with general post-training quantization pipelines;
- robust calibration and evaluation for reasoning/coding quality under aggressive quantization;
- resource-aware orchestration for multi-agent workflows sharing one resident model;
- agent supervision, cancellation, tool permissioning and recovery on long-running local services;
- best practices for benchmarking and reporting edge-device inference honestly.

PocketVPS does not assume proprietary Grok weights can be downloaded, modified or redistributed. Grok can help develop, review and test the project, while the deployed local runtime remains based on models and runtimes whose licences permit local use.

## References

1. llama.cpp quantization: https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize
2. llama.cpp importance matrix: https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix
3. llama.cpp server runtime options: https://github.com/ggml-org/llama.cpp/tree/master/tools/server
4. Microsoft BitNet: https://github.com/microsoft/BitNet
5. BitNet technical report: https://arxiv.org/abs/2410.16144
6. BitNet system paper: https://arxiv.org/abs/2502.11880
7. ExecuTorch LLM export: https://github.com/pytorch/executorch/blob/main/docs/source/llm/export-llm.md
8. ExecuTorch Android runner: https://github.com/pytorch/executorch/blob/main/docs/source/llm/run-on-android.md
9. MLC LLM: https://github.com/mlc-ai/mlc-llm
10. MLC Android deployment: https://github.com/mlc-ai/mlc-llm/blob/main/docs/deploy/android.rst
11. MIT AWQ: https://github.com/mit-han-lab/llm-awq
12. TinyChat: https://github.com/mit-han-lab/llm-awq/tree/main/tinychat
13. AWQ paper: https://arxiv.org/abs/2306.00978


---

## 12. Knowledge distillation: working implementations

### Hugging Face TRL Generalized Knowledge Distillation

TRL provides an executable GKDTrainer and GKDConfig under trl.experimental.gkd. The trainer accepts a student model, a teacher model and a chat-message dataset. Its documented controls include:
- lmbda: proportion of student-generated on-policy sequences;
- beta: generalized JSD interpolation, with 0 representing forward KL and 1 inverse/reverse KL;
- seq_kd: sequence-level teacher-generated targets;
- temperature and maximum generation length.

This is a real upstream implementation, not a PocketVPS reimplementation. The PocketVPS repository adds a wrapper that validates chat JSONL and rejects mismatched tokenizers before direct token-level GKD.

- Guide: https://github.com/huggingface/trl/blob/main/docs/source/gkd_trainer.md
- Source: https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_trainer.py
- Config: https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_config.py
- Paper: https://arxiv.org/abs/2306.13649

### DeepSeek-R1 reasoning distillation

The DeepSeek-R1 maintainers describe fine-tuning dense Qwen and Llama models using reasoning data generated by DeepSeek-R1. The repository publishes distilled 1.5B, 7B, 8B, 14B, 32B and 70B checkpoints. This demonstrates a practical route for transferring selected reasoning behavior from a much larger teacher into smaller dense models.

These are external published checkpoints, not PocketVPS-trained models. PocketVPS should use them as baselines and reproduce its own experiments with model/data provenance and held-out evaluation.

- Official repository: https://github.com/deepseek-ai/DeepSeek-R1
- Paper: https://arxiv.org/abs/2501.12948

### PocketVPS implementation boundary

Implemented in this repository:
- experimental TRL GKD training wrapper;
- local-first teacher-response JSONL generator with provenance and resume support;
- sequence-level SFT path that supports teacher/student tokenizer differences;
- strict student/teacher tokenizer-vocabulary compatibility check;
- masked forward-KL, reverse-KL and generalized-JSD reference loss functions;
- synthetic JSONL schema examples;
- unit tests for the reference loss functions.

Not yet demonstrated:
- a PocketVPS-trained student checkpoint;
- a completed teacher-generation run on a real dataset;
- held-out reasoning/coding quality improvement;
- post-distillation quantization preserving task quality;
- mobile inference benchmark of a PocketVPS-trained student.

Training requires teacher inference, student forward/backward passes and optimizer state. The handheld is an initial deployment target, not the default distillation training host.
