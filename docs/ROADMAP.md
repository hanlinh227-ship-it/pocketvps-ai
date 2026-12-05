# Roadmap

This roadmap separates code that exists from features that have passed end-to-end validation. A checkbox is marked complete only when the corresponding implementation exists; device-validation labels require benchmark evidence.

## Phase 0 — Project definition
- [x] Define local-first scope and hardware honesty.
- [x] Define model provenance and security boundaries.
- [x] Publish architecture and contribution guidance.
- [x] Publish mathematical design and compression invariants.

## Phase 1 — Reproducible model optimization
- [ ] Device capability probe: CPU architecture, RAM, free storage, OS and thermal support.
- [x] llama.cpp GGUF quantization wrapper with optional importance matrix.
- [x] Weight and KV-cache memory estimator.
- [x] Mixed-bit allocation planner driven by measured per-layer distortion.
- [x] Logical tensor and expert coverage manifest audit.
- [ ] Generate source and encoded manifests directly from real GGUF files.
- [ ] Verify decoded tensor values and numerical parity.
- [ ] Compare output quality against the original model on held-out evaluations.
- [ ] Validate quantization wrapper on multiple model architectures and low-RAM hardware.


## Phase 1.5 — Knowledge distillation
- [x] Document response/sequence KD, token-level KD, GKD, reasoning distillation and quantization-aware KD.
- [x] Add experimental Hugging Face TRL GKD training wrapper.
- [x] Add local-first teacher-response generator with provenance and resume support.
- [x] Add sequence-level SFT path for different teacher/student tokenizers.
- [x] Validate student/teacher tokenizer vocabulary before direct logit-level distillation.
- [x] Add reference forward-KL, reverse-KL and generalized-JSD loss functions.
- [x] Add synthetic ChatML JSONL examples and loss/data validation tests.
- [ ] Generate and curate a licensed teacher-response dataset with answer verification.
- [ ] Run a real teacher/student training experiment and save full provenance.
- [ ] Compare base student, distilled student and public distilled baselines on held-out tasks.
- [ ] Quantize the selected student and re-run quality/performance tests.
- [ ] Deploy a PocketVPS-trained student to ARM64 and validate on RG406V.

## Phase 2 — Local inference gateway
- [x] Rust HTTP gateway with health endpoint.
- [x] OpenAI-compatible model listing and non-streaming chat-completions forwarding.
- [x] Loopback-only default binding.
- [x] Optional bearer-token authentication for LAN mode.
- [ ] Streaming responses, cancellation and request-level backpressure.
- [ ] Automated integration tests against a local llama.cpp server.
- [ ] Graceful shutdown and service supervision.

## Phase 3 — Mobile runtime
- [ ] Android ARM64 capability probe.
- [ ] llama.cpp backend integration on Android.
- [ ] Foreground service prototype with persistent status notification.
- [ ] Thermal/battery-aware admission control.
- [ ] Verify process survival, reconnect and recovery across screen-off and app restart.
- [ ] Sustained benchmark on the RG406V reference profile.

## Phase 4 — Agent orchestration
- [ ] Bounded task queue and concurrency limits.
- [ ] Tool registry with deny-by-default permissions.
- [ ] Sandboxed file and network tools.
- [ ] Structured audit logs with sensitive data redaction.
- [ ] Agent-to-agent messaging and cancellation.

## Phase 5 — VPS-like operation
- [ ] LAN discovery and authenticated access.
- [ ] Service health dashboard.
- [ ] Restart policy and local recovery.
- [ ] Remote access only through secure tunnel / TLS proxy.
- [ ] Reproducible performance profiles for phone and PC classes.

## Release gates

- EXPERIMENTAL: implementation or validation incomplete.
- STRUCTURE-VERIFIED: every logical tensor and expert mapping is represented.
- QUALITY-VALIDATED: held-out quality gates pass.
- DEVICE-VALIDATED: quality and sustained runtime gates pass on a named device.
- STABLE: installation, restart, recovery and security checks pass repeatedly.
