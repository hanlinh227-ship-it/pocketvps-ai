# Architecture

## Goals

PocketVPS AI aims to provide a device-local inference and agent service with predictable resource use. It is a software orchestration layer, not a way to bypass hardware limits.

## Runtime layers

### 1. Model store
Stores model metadata and local model files. Metadata includes model ID, source URL, licence, architecture, context limit, quantization type, checksum, and expected memory requirements. Model binaries are never committed to Git.

### 2. Inference engine
Initial backend: llama.cpp with GGUF models. The engine is responsible for model loading, token generation, context allocation and low-level CPU/GPU acceleration. The gateway must not claim a model is loaded until the backend reports it.

### 3. Local gateway
A Rust service exposes:
- `GET /health` — gateway status.
- `GET /v1/models` — models reported by the inference backend.
- `POST /v1/chat/completions` — forwards compatible requests to the local backend.

Default binding should be loopback (`127.0.0.1`). LAN binding is an explicit opt-in and must require authentication.

### 4. Agent scheduler
A bounded task queue manages agent work. Initial scheduling signals:
- Available RAM and estimated model load.
- CPU utilization and thermal status.
- Battery level and charging state on mobile.
- Request priority, timeout and cancellation.
- Maximum concurrent generations.

A phone is not a server if the OS suspends its process. Android deployment must use an appropriate foreground-service design and respect Android background-execution rules.

### 5. Tool sandbox
Tools are deny-by-default. Each tool needs an explicit capability, input validation, timeout, audit record and cancellation path. No unrestricted shell or filesystem access is permitted by default.

### 6. Observability
Record metrics locally: model load time, first-token latency, tokens/s, peak RSS, storage use, temperature, throttling events, battery drain and error rate. Avoid collecting prompts or personal data unless the operator explicitly enables it.

## Data flow

1. Client submits a request to the local gateway.
2. Gateway validates request size, authentication and model availability.
3. Scheduler checks resource budget and admission policy.
4. Inference backend generates a response.
5. Gateway returns the response and updates aggregate metrics.

## Reliability and recovery

- Health checks distinguish gateway availability from model readiness.
- Model loading is serialized unless memory headroom supports parallel models.
- Requests have bounded timeouts and cancellation.
- A crash must not corrupt model files or metadata.
- Remote access is not enabled by default.
- GitHub is for source and release artifacts, not a runtime dependency.

## Security boundaries

- Never commit API keys, tokens, personal data, device identifiers, logs or model weights.
- Bind to loopback by default.
- For LAN access, use authentication and firewall restrictions.
- For internet access, require a secure tunnel or reverse proxy with TLS and strong authentication; never expose an unauthenticated inference endpoint.
- Keep trading integrations read-only and outside the initial agent tool permissions.
