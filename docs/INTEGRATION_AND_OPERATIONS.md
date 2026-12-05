# Integration and Operations

## 1. System layout

PocketVPS is designed as a local-first stack:

~~~
Android / Windows / Linux device
  ├─ Device probe
  │   └─ RAM, storage, CPU, OS, battery and thermal signals
  ├─ Model manager
  │   └─ licence, provenance, hashes, manifests and model files
  ├─ Inference backend
  │   ├─ llama.cpp server (initial supported integration)
  │   └─ LCQE experimental backend (future custom Rust path)
  ├─ Rust gateway
  │   └─ local OpenAI-compatible API
  ├─ Agent supervisor
  │   └─ bounded queue, tools, memory and cancellation
  └─ Metrics and dashboard
      └─ model readiness, RAM, latency, tokens/s, temperature
~~~

The default inference backend is llama.cpp because it provides a mature CPU/ARM path and GGUF support. Rust is used for the gateway, device supervisor, resource policy and future custom kernels. A custom LCQE path should be introduced only after it passes parity tests against the reference backend.


## 2. GGUF quantization integration

The repository includes tools/gguf_quantize.py, a wrapper around llama.cpp's supported GGUF utilities. It does not download model weights or claim that a successful conversion preserves quality.

First build or obtain matching llama.cpp tools and verify their versions. Start from a supported high-precision GGUF file; avoid repeated requantization.

Example with a local calibration corpus:

~~~
python tools/gguf_quantize.py --input ./models/model-f16.gguf --output ./models/model-Q4_K_M.gguf --calibration ./examples/calibration/local-calibration.txt --quant-type Q4_K_M --llama-imatrix ./build/bin/llama-imatrix --llama-quantize ./build/bin/llama-quantize --max-buffer-size-mib 256
~~~

Or reuse a previously generated importance matrix:

~~~
python tools/gguf_quantize.py --input ./models/model-f16.gguf --output ./models/model-Q4_K_M.gguf --imatrix ./models/model.imatrix.gguf --quant-type Q4_K_M --llama-quantize ./build/bin/llama-quantize
~~~

The wrapper writes a JSON report with file sizes, SHA-256 hashes, quantization type, compression ratio and elapsed time. It refuses to overwrite an existing output unless --overwrite is supplied. Keep calibration text and model artifacts out of Git unless their licences and privacy status permit publication.

After quantization, run the logical coverage audit, load the model, compare held-out perplexity/task scores, and measure memory, sustained tokens/s and temperature. The wrapper's success status is only a conversion result, not a quality or device-validation result.

## 3. Local backend

Build or obtain a llama.cpp build compatible with the device's OS and CPU architecture. Confirm that the build includes the server executable.

Example host command (flags can vary by llama.cpp version):

~~~
llama-server -m ./models/model.gguf --host 127.0.0.1 --port 8080 -c 2048
~~~

Keep the backend bound to loopback. The gateway connects to it locally.

## 4. Rust gateway

Set the backend URL and run the gateway:

PowerShell:
~~~
$env:POCKETVPS_BACKEND_URL = "http://127.0.0.1:8080"
$env:POCKETVPS_BIND = "127.0.0.1:8787"
cargo run --manifest-path gateway/Cargo.toml
~~~

Linux / Termux:
~~~
export POCKETVPS_BACKEND_URL=http://127.0.0.1:8080
export POCKETVPS_BIND=127.0.0.1:8787
cargo run --manifest-path gateway/Cargo.toml
~~~

Check:
~~~
curl http://127.0.0.1:8787/health
curl http://127.0.0.1:8787/v1/models
~~~

The first gateway milestone forwards non-streaming model-list and chat-completion requests. Streaming, model lifecycle management and backend discovery are later milestones. The health route reports gateway state; it is not proof that a model is loaded or ready.

## 5. Authentication and network exposure

- Default bind is 127.0.0.1.
- A non-loopback bind must require POCKETVPS_API_KEY.
- Do not expose the gateway directly to the public internet.
- For LAN access, use a strong bearer token and firewall restrictions.
- For remote access, use a secure tunnel or TLS reverse proxy with authentication.
- Never forward the gateway's client bearer token to the inference backend.
- Keep logs free of prompts, tokens and personal data by default.

Example LAN setup:

PowerShell:
~~~
$env:POCKETVPS_API_KEY = "replace-with-a-long-random-secret"
$env:POCKETVPS_BIND = "0.0.0.0:8787"
~~~

Use a secret manager or OS credential store in production. Do not commit secrets to .env files.

## 6. Agent execution model

Every task passes through:
1. request validation;
2. identity and permission check;
3. resource admission;
4. bounded queue;
5. model inference;
6. tool authorization, if a tool is explicitly enabled;
7. response and redacted audit event.

Tool permissions are deny-by-default. Each tool must declare allowed inputs, filesystem scope, network scope, timeout, maximum output size and cancellation behavior. No unrestricted shell, trading execution or device modification is enabled by default.

## 7. Resource-aware scheduling

Before admitting a task, estimate:

\[
M_{\mathrm{need}}=M_{\mathrm{weights}}+M_{\mathrm{KV}}+
M_{\mathrm{activations}}+M_{\mathrm{runtime}}+M_{\mathrm{reserve}}.
\]

Admit only if the free-memory headroom exceeds the estimate. Also check CPU load, temperature, battery and charging state. Reduce concurrency or context length before attempting to load another model.

Suggested operating states:
- NORMAL: full supported context and one generation at a time.
- MEMORY_PRESSURE: reject new model loads, reduce concurrency, unload idle models.
- THERMAL_LIMIT: reduce threads and generation concurrency; pause background calibration.
- LOW_BATTERY: suspend nonessential jobs and avoid long conversions.
- RECOVERY: restart the backend, verify model hashes, reload metadata and report readiness only after a successful probe.

Thresholds must be measured per device; do not hard-code one temperature or battery threshold for all phones.

## 8. Android deployment

The first mobile target is a rootless Android ARM64 deployment:
- build native ARM64 components or use a supported Termux environment;
- use a foreground service for persistent operation where Android policy requires it;
- show a persistent notification with model and service state;
- respect Doze, battery optimization and vendor background restrictions;
- implement graceful shutdown, restart and state recovery;
- never assume that a screen-off phone will keep a process alive without a service policy;
- do not require bootloader unlock, root, firmware modification or CPU overclocking.

For the Anbernic RG406V reference profile, see [RG406V device profile](RG406V_PROFILE.md).

## 9. Operations and recovery

Startup order:
1. probe device resources;
2. verify model files and SHA-256;
3. load the model manifest;
4. start inference backend;
5. wait for backend readiness;
6. start gateway;
7. start agent supervisor;
8. publish dashboard status.

Shutdown order:
1. stop accepting new tasks;
2. cancel or finish active requests;
3. flush metadata and audit records;
4. unload model if supported;
5. stop backend and gateway.

Recovery checks:
- compare model file hashes to the manifest;
- distinguish gateway-up from backend-ready;
- never mark stale metrics as live;
- reconcile task state after a crash;
- retain only minimal, redacted logs.

## 10. Observability

Measure:
- model load time;
- first-token latency;
- sustained tokens/s at defined context lengths;
- peak resident memory;
- weight and KV-cache bytes;
- CPU utilization and thread count;
- temperature and throttling;
- battery drain per generated token or per minute;
- error rate and restart count.

Publish benchmark conditions with every result. A peak number without duration, context length and device temperature is not a useful mobile benchmark.
