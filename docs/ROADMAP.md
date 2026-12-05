# Roadmap

This roadmap separates demonstrated functionality from planned work. A checkbox is marked complete only after code and tests exist in this repository.

## Phase 0 — Project definition
- [x] Define local-first scope and hardware honesty.
- [x] Define model provenance and security boundaries.
- [x] Publish architecture and contribution guidance.

## Phase 1 — Reproducible model optimization
- [ ] Device capability report: CPU architecture, RAM, free storage, OS and thermal support.
- [ ] GGUF quantization wrapper for supported source models.
- [ ] Verify quantized output exists and has a valid GGUF header.
- [ ] Capture tool version, arguments, hashes, file sizes and conversion duration.
- [ ] Compare output quality against the original model on a small, documented evaluation set.

## Phase 2 — Local inference gateway
- [ ] Rust HTTP gateway with health endpoint.
- [ ] OpenAI-compatible model listing and chat-completions forwarding.
- [ ] Loopback-only default binding.
- [ ] Optional bearer-token authentication for LAN mode.
- [ ] Request limits, timeouts, cancellation and graceful shutdown.

## Phase 3 — Mobile runtime
- [ ] Android ARM64 capability probe.
- [ ] llama.cpp backend integration.
- [ ] Foreground service prototype with persistent status notification.
- [ ] Thermal/battery-aware admission control.
- [ ] Verify process survival, reconnect and recovery across screen-off and app restart.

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

## Acceptance criteria

A device profile is considered validated only when tests record:
- Exact device model, OS build, CPU architecture and available RAM.
- Model file, licence, quantization and SHA-256.
- Model load success and peak memory.
- First-token latency and sustained tokens/s over a defined interval.
- Temperature and throttling behavior.
- Battery drain under a documented workload.
- Output-quality comparison against the unquantized baseline.

No generic claim such as "any phone can run any AI model" is acceptable.
