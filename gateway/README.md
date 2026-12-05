# PocketVPS Gateway

Early Rust gateway scaffold.

## Run

```powershell
$env:POCKETVPS_BIND = "127.0.0.1:8787"
cargo run --manifest-path gateway/Cargo.toml
```

Health check: `GET http://127.0.0.1:8787/health`.

## Security

- Loopback binding is the default.
- Non-loopback binding is refused unless `POCKETVPS_API_KEY` is set.
- Model listing and chat forwarding currently return explicit `501 Not Implemented` responses. They do not pretend that an inference backend is connected.

The next milestone is a tested HTTP adapter to a local llama.cpp server.
