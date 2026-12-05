# PocketVPS AI

**Local AI. Any Device. Your Own VPS.**

PocketVPS AI is an open-source engineering project exploring how to run useful local AI agents on phones and ordinary computers. It combines adaptive model compression, local inference, resource-aware scheduling and a self-hosted API.

> **Project status: early-stage prototype.** The mathematical design, documentation, memory planner, tensor-coverage audit and first Rust gateway are in the repository. The full quantization engine, Android foreground service, custom LCQE kernels and RG406V end-to-end validation are still under development. No production-ready mobile VPS is claimed.

## Core idea

Turn a supported phone or everyday PC into a local-first AI node that can:
- run compact language models on-device where hardware permits;
- compress supported model weights with measured quality loss;
- preserve every logical tensor and MoE expert mapping in the full-coverage profile;
- load model chunks or experts on demand when the complete weight bank cannot fit in RAM;
- expose local inference through an OpenAI-compatible API;
- orchestrate bounded AI-agent tasks with explicit permissions;
- report memory, temperature, latency, tokens/s and service health.

## Architecture

~~~
Phone / PC
  ├── Device probe
  ├── Model store + provenance + SHA-256
  ├── Compression planner + coverage audit
  ├── Inference backend: llama.cpp first
  ├── Experimental Rust LCQE / chunked execution path
  ├── Rust local gateway
  ├── Resource-aware multi-agent supervisor
  ├── Deny-by-default tool sandbox
  └── Metrics + dashboard
       └── Local clients / authenticated LAN
~~~

See the [Grok for Builders project brief](docs/GROK_FOR_BUILDERS_PITCH.md) for the application-ready summary and [Real-World Research](docs/REAL_WORLD_RESEARCH.md) for an evidence-based comparison of runnable external projects, technical limitations and the PocketVPS integration plan.

See:
- [Grok for Builders project brief](docs/GROK_FOR_BUILDERS_PITCH.md)
- [Real-world research and working implementations](docs/REAL_WORLD_RESEARCH.md)
- [Knowledge distillation research](docs/KNOWLEDGE_DISTILLATION.md)
- [Distillation experiments and run instructions](research/distillation/README.md)
- [Mathematical design](docs/MATHEMATICAL_DESIGN.md)
- [Advanced tensor transformations](docs/ADVANCED_TRANSFORMS.md)
- [LCQE compressed execution engine](docs/LCQE_EXECUTION_ENGINE.md)
- [Local multi-agent orchestration](docs/AGENT_ORCHESTRATION.md)
- [Resource-aware agent scheduler](docs/RESOURCE_SCHEDULER.md)
- [Reproducible benchmark protocol](docs/BENCHMARK_PROTOCOL.md)
- [Full-coverage compression pipeline](docs/COMPRESSION_PIPELINE.md)
- [Integration and operations](docs/INTEGRATION_AND_OPERATIONS.md)
- [RG406V reference profile](docs/RG406V_PROFILE.md)
- [Research references](docs/REFERENCES.md)
- [Roadmap](docs/ROADMAP.md)

## Adaptive compression: quality is part of the objective

The project does not optimize only for the smallest file. It treats compression as a constrained rate-distortion problem:

\[
\min_{\{b_l\}}\sum_l \lambda_l N_lD_l(b_l)
\quad\text{subject to}\quad
S(\{b_l\})\le B_W.
\]

Here each layer receives a precision based on measured sensitivity and distortion. The design studies group-wise quantization, activation-aware scaling, approximate second-order sensitivity, mixed-bit allocation, low-rank residuals and knowledge distillation. The repository now includes an experimental TRL GKD training wrapper and reference KL/JSD losses; no PocketVPS-trained student checkpoint or quality improvement is claimed yet.

Structural coverage and numerical quality are separate gates. The full-coverage profile requires all logical tensors and expert IDs to remain represented. A coverage report alone does not prove that decoded values or model intelligence are unchanged.

## Repository components

| Path | Purpose | Status |
|---|---|---|
| gateway/ | Rust local API gateway; forwards non-streaming model and chat requests | Prototype |
| tools/gguf_quantize.py | llama.cpp GGUF + imatrix quantization wrapper | Implemented; not device-validated |
| tools/compression_planner.py | Weight/KV memory estimator and mixed-bit planner | Implemented reference tool |
| tools/coverage_audit.py | Logical tensor and expert mapping audit | Implemented reference tool |
| research/distillation/generate_teacher_data.py | Local-first teacher response collection with provenance | Implemented; requires a running compatible teacher endpoint |
| research/distillation/train_sequence_kd.py | Sequence-level SFT on teacher text | Experimental; no trained checkpoint yet |
| research/distillation/train_gkd.py | TRL on-policy/token-level GKD wrapper | Experimental; requires matching tokenizers |
| research/distillation/losses.py | Masked KL, reverse-KL and generalized-JSD losses | Implemented reference functions |
| docs/ | Math, pipeline, integration, device and security specifications | Available |
| tests/ | Unit tests for planner, coverage, quantization and distillation losses | Added; run locally before release |
| examples/ | Example manifests and device profile | Illustrative only |

## Quick start: planner and coverage tools

From the repository root:

~~~
python -m unittest discover -s tests -v
~~~

Estimate a model's memory (example dimensions only):

~~~
python tools/compression_planner.py estimate --params 1700000000 --bits 4 --group-size 128 --layers 28 --context 2048 --kv-heads 8 --head-dim 128 --kv-bytes 2 --runtime-mib 512 --reserve-mib 512 --available-mib 4700
~~~

Quantize a supported high-precision GGUF with a local calibration corpus (build the matching llama.cpp tools first):

~~~
python tools/gguf_quantize.py --input ./models/model-f16.gguf --output ./models/model-Q4_K_M.gguf --calibration ./private-calibration/calibration.txt --quant-type Q4_K_M --llama-imatrix ./build/bin/llama-imatrix --llama-quantize ./build/bin/llama-quantize --max-buffer-size-mib 256
~~~

The wrapper records hashes and size reduction, but the result must still pass coverage and held-out quality tests.

Audit that an encoded manifest represents every source tensor:

~~~
python tools/coverage_audit.py examples/source_manifest.example.json examples/coverage_manifest.example.json
~~~

The mixed-bit planner requires measured per-layer distortion curves. The values in examples/quantization_profile.example.json are placeholders for demonstrating the schema and must not be used as research results.

## Run the local gateway

The gateway expects a local inference backend that implements llama.cpp's OpenAI-compatible endpoints.

PowerShell:

~~~
$env:POCKETVPS_BACKEND_URL = "http://127.0.0.1:8080"
$env:POCKETVPS_BIND = "127.0.0.1:8787"
cargo run --manifest-path gateway/Cargo.toml
~~~

Start a compatible backend separately, for example:

~~~
llama-server -m ./models/model.gguf --host 127.0.0.1 --port 8080 -c 2048
~~~

Check gateway state:
- GET http://127.0.0.1:8787/health — gateway process status.
- GET http://127.0.0.1:8787/readyz — checks the backend health endpoint.
- GET http://127.0.0.1:8787/v1/models — forwards model listing.
- POST http://127.0.0.1:8787/v1/chat/completions — forwards non-streaming chat requests.

Default binding is loopback. A non-loopback bind is refused unless POCKETVPS_API_KEY is set. Streaming is not implemented in this gateway version. See [operations and security](docs/INTEGRATION_AND_OPERATIONS.md).

## Target hardware

The initial reference target includes Android ARM64 handhelds and phones, Linux PCs and Windows PCs. The Anbernic RG406V profile is documented separately. Hardware feasibility must be measured against real available RAM, flash bandwidth, thermal limits and Android process lifecycle.

A sparse MoE model's active-parameter count is not its total storage requirement. A 35B-parameter model at 4-bit needs approximately 17.5 GB of raw weight payload before metadata even if only 3B parameters are active for a token. On constrained devices this requires paging/offload or a smaller model, and paging may limit interactive speed.

## Safety and privacy

- Local-first by default; no paid cloud runtime is required by the architecture.
- No automatic trading or financial execution.
- No root, bootloader unlock, firmware modification or unsupported overclocking requirement.
- No unrestricted shell or filesystem agent tools by default.
- No secrets, personal data, logs, device IDs or model weights in Git.
- Do not expose an unauthenticated inference endpoint to a LAN or the public internet.
- Respect model, tokenizer, dataset and third-party runtime licences.

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). The next engineering milestones are a reproducible GGUF quantization wrapper, a backend parity test, an Android ARM64 service prototype, and sustained RG406V benchmarks.

## Contributing

Issues and pull requests are welcome. Provide exact device/runtime/model versions, sanitized logs, reproducible commands and measured results. Read [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Project code is MIT-licensed. Model weights, datasets and third-party runtimes retain their own licences.
