# PocketVPS AI

**Make an ordinary device a useful local AI node.**

PocketVPS AI is an open-source project exploring how to run useful AI agents on phones and everyday computers. It combines local model inference, weight quantization, resource-aware scheduling, and a small self-hosted API so a device can provide AI services over a trusted local network.

> **Status: early-stage project scaffold.** This repository documents the architecture and initial engineering plan. It does not yet provide a production-ready Android VPS, automatic full-model compression, or verified performance claims.

## Vision

Turn a phone or ordinary PC into a **local-first AI VPS** that can:
- Run compact language models on-device where hardware permits.
- Quantize supported model weights to reduce storage and memory bandwidth requirements.
- Expose local inference through an OpenAI-compatible endpoint.
- Host lightweight agents and tools with explicit resource limits.
- Continue working without a paid cloud runtime, subject to local hardware and model licences.

## Design principles

1. **Local-first:** inference and private data stay on the device by default.
2. **Honest capability reporting:** distinguish model size, RAM use, context length, tokens/s, and measured quality.
3. **No magic compression:** quantization changes numerical precision and may reduce quality; it cannot make arbitrary large models run on any hardware.
4. **Safe execution:** tools are disabled by default; no shell, filesystem, trading, or device-control action without explicit policy.
5. **Reproducible:** pin dependencies, record model provenance, hashes, quantization settings, and benchmark conditions.
6. **Free/open tooling first:** prefer permissively licensed runtimes and tools; verify each model's licence separately.

## Proposed architecture

```text
Phone / PC
  ├── Model store (GGUF + provenance + SHA-256)
  ├── Inference runtime (llama.cpp initially)
  ├── PocketVPS gateway (local OpenAI-compatible API)
  ├── Agent scheduler (CPU/RAM/thermal-aware)
  ├── Tool sandbox (disabled by default)
  └── Metrics (RAM, temperature, latency, tokens/s)
           │
           └── LAN clients / optional authenticated remote access
```

## Planned components

| Component | Responsibility | Initial direction |
|---|---|---|
| Model optimizer | Quantize supported weights and verify output | llama.cpp tooling / GGUF |
| Inference runtime | Load and serve local models | llama.cpp server |
| Gateway | Stable local API and health checks | Rust |
| Agent runtime | Tool routing, task queue, cancellation | Rust |
| Device manager | RAM, CPU, thermal and battery policies | Android + Linux/Windows |
| Benchmarks | Quality, speed, memory and thermal tests | Reproducible test suite |

## Model compression

The first target is **GGUF post-training quantization**, not arbitrary lossless compression. Candidate formats include Q8_0, Q6_K, Q5_K_M and Q4_K_M. The best choice depends on the model architecture, runtime support, RAM, speed and quality requirements.

Every quantized artifact should record:
- Original model name, version, source and licence.
- Original and output SHA-256 hashes.
- Quantization tool/version and exact command.
- File size and peak RAM during conversion.
- Evaluation dataset, quality metric and measured degradation.

Do not publish or redistribute model weights unless their licence permits it.

## Target devices

- Android phones: ARM64, Android service lifecycle, thermal and battery constraints.
- Linux PCs: CPU/GPU inference and service management.
- Windows PCs: local runtime and LAN gateway.
- Handheld devices such as the Anbernic RG406V are experimental targets; feasibility must be measured against actual RAM, chipset, Android version and thermals.

## Quick start

This scaffold is not yet an installable application. The initial development path is:

1. Install a supported llama.cpp build for your device.
2. Obtain a model whose licence permits your intended use.
3. Convert/quantize it to GGUF using the model's documented conversion path.
4. Start the local inference server bound to loopback first.
5. Benchmark memory, latency, tokens/s, temperature and output quality.
6. Only then expose the API to the LAN, with authentication and firewall rules.

See [Architecture](docs/ARCHITECTURE.md), [Roadmap](docs/ROADMAP.md), and [Security](SECURITY.md).

## Roadmap

- [x] Public project scaffold and technical scope
- [ ] Device capability probe (RAM, CPU, thermal, storage)
- [ ] Reproducible GGUF quantization wrapper
- [ ] Local API gateway and health endpoint
- [ ] Android foreground service prototype
- [ ] Resource-aware agent scheduler
- [ ] Benchmark suite across phone and PC hardware
- [ ] Authenticated LAN access and recovery controls

## Contributing

Issues and pull requests are welcome. Please include device details, exact commands, model provenance, logs with secrets removed, and reproducible measurements. Read [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Project code is licensed under the MIT License. Model weights, datasets, and third-party runtimes retain their own licences.
