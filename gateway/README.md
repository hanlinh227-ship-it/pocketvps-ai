# PocketVPS Gateway

Rust prototype gateway for a local OpenAI-compatible inference backend.

## Run

PowerShell:

~~~
$env:POCKETVPS_BACKEND_URL = "http://127.0.0.1:8080"
$env:POCKETVPS_BIND = "127.0.0.1:8787"
cargo run --manifest-path gateway/Cargo.toml
~~~

Start llama.cpp separately:

~~~
llama-server -m ./models/model.gguf --host 127.0.0.1 --port 8080 -c 2048
~~~

## Routes

- GET /health — gateway process status and whether a backend URL is configured.
- GET /readyz — probes the backend /health endpoint.
- GET /v1/models — forwards model listing.
- POST /v1/chat/completions — forwards non-streaming JSON chat requests.

Streaming is explicitly rejected with HTTP 501 in this version; it is not buffered and falsely presented as streaming.

## Security

- Loopback binding is the default.
- Non-loopback binding is refused unless POCKETVPS_API_KEY is set.
- When configured, the gateway checks the caller's bearer token and does not forward that token to the local backend.
- Use firewall restrictions and a secure tunnel/TLS proxy for remote access.
- The gateway health route does not prove that a model is loaded; use /readyz and a real inference test.

## Current limitations

This is an early prototype. Automated integration tests against llama.cpp, streaming, request cancellation, service lifecycle management and Android packaging are not implemented yet.
