# NET-06 — Integrated loopback pilot
Run ID: NET06-INTEGRATED-20261215-001. Date: 2026-12-15 ICT. Status: CPU sandbox checks passed; staging on RG406V only; device execution blocked.

## Reproduce offline
From this directory, use Python 3 standard library only:
```sh
python -B block_integrity.py
python -B loopback_probe.py
python -B integration_probe.py
```
Observed in the isolated CPU sandbox: 24/24 integrity tests, 14/14 TCP loopback safety tests, 7/7 combined pipeline tests; 45 passed, 0 failures, 0 errors. No external host, model files, installation, hosted CI or paid API. The copied NET-02 dependency is intentionally pinned for a self-contained review/staging pilot; reconcile imports with canonical NET-02 before merge rather than maintain divergent copies.

| Tested file | SHA-256 |
|---|---|
| block_integrity.py | 20741694b0b51862bb6235cf776398e3561329c7dd9e49df782791c625930c6b |
| loopback_probe.py | f3de1d6c72590e70a51806ebc1a68b900425d24e7c70dd5a347618d2637f9411 |
| integration_probe.py | b82b2c275704c31f08b6fba6ea276541f5fb5889c0eeaa25318f1109ed951802 |

## Evidence
- Actual TCP sockets bound exclusively to 127.0.0.1 on one sandbox machine; ephemeral port, per-test random in-memory HMAC key/session, bounded receiver/frame and timeout. No long-running listener. HMAC provides integrity/authentication for this fixture, NOT transport encryption or production key exchange.
- Synthetic 256-element int16 weight vector; two logical 256-byte blocks, raw or zlib chosen by encoded size. Manifest revision, dtype/shape, block offsets and independent raw/wire hashes verified by NET-02 code. The synthetic test itself generates the expected pin, not proof of a production trust root.
- Real local transport -> wire and raw hash validation -> bounded LRU -> split integer dot product -> local transport of intermediate result -> exact equality with unsplit reference. On a repeat read, no additional application frame is sent. 512-byte decoded cache holds both blocks; 256-byte cache evicts correctly; zero cache also works. No model or FP numerical parity inferred.
- Tests reject an authenticated but incorrect block, a corrupted frame and disconnect without polluting the cache. Separate guard test rejects missing SoC telemetry and release=false. The toy guard is not Atom runtime authorization.
- On RG406V the exact scripts were written to the dedicated workspace atom-net06-20261215. Original loopback script was syntax-validated, not executed. The owner-reviewed terminal preparation attempt failed with "Local diagnostic unavailable; inspect device locally." No local approval bypass. The later headless health observation at 11:09 ICT showed 11/11 services, 175/175 accepted MCP responses, 70% battery charging, 27.0 C battery temperature, 5157576 KiB available RAM, 32545533952 free storage bytes. The last Atom status read still reports HOLD/service, release=false. These facts do not establish CPU/SoC temperature, live inference or model training.

## Production blockers
This is not the distributed Qwen4 runtime. No actual LAN worker, TLS/encryption, independent signed manifest, production trust/key distribution, aggregate cross-session accounting, real resource/thermal enforcement, cancellation, retransmission, authenticated activation metadata or recovery of a real computation. A block-content failure currently rejects cache admission; the production controller must also abort/close the associated job. Per-session app frame accounting is not total wire traffic or a billing guard. The 64 KiB frame cap is intentionally small; real blocks need authenticated bounded chunking. Guarded predictive prefetch (NET-03) is not wired here; demand LRU is the conservative default. The current RG406V scheduler HOLD must not be overridden. NET-05 requires pinned Qwen4 reference and approved resources. Do not merge as a stable release or enable training/deploy until the relevant gates are passed.

Next: run the same pinned scripts through approved local execution on RG406V, preserve exact outputs and resource observations, then a separate authorized two-node encrypted LAN microbenchmark. Diagnose service HOLD from permitted actual guard logs, not supervisor process count. ZERO BILLING; no service mutation, trading changes or new network spend.

## Checkpoint NET06-MTLS-20261215-001 — 11:44 ICT
Added [tls_probe.py](tls_probe.py), verified exact Git blob 091f498dc1581c1a9471b48d06e76b444fb1829f, SHA-256 41867585a4731f2e78b2162bb379fb62617c2a5027599f3e4527b7585a9b1d1d. Python 3.13.5/OpenSSL 3.5.5 sandbox: TLS test 9/9, full suite 54/54 PASS (0.462 s, not a throughput benchmark). TLS 1.3, mutual CA validation, server hostname and peer certificate pins, verified 4096-byte synthetic payload, HMAC frame corruption/replay/cap rejection. Wrong client cert, missing client cert, incorrect hostname and untrusted server rejected. Temporary ephemeral test certificates generated locally and removed, no persistent keys or external listener. The two endpoints are threads on the same host, not separate devices. Requires an existing openssl executable; no install. The test shares fixture secrets in memory; not production key provisioning. Replay test rejects the duplicate and aborts the session after accepting the original; application cap excludes TCP/TLS overhead and handshake. No true multi-node throughput, cancellation or production resource/thermal accounting validated.

Run in the reviewed local workspace, only after owner execution approval:
```sh
python -B -m unittest -v block_integrity.Tests loopback_probe.LoopbackTests loopback_probe.GuardTests integration_probe.IntegrationTests tls_probe.TLSTests
```
RG406V 11:42 ICT: Python diagnostic 3.14.10; 11/11 supervised services; 215/215 accepted MCP requests; RAM available 5295884 KiB, free storage 32565403648 B, battery 75% charging, battery temperature 25.4 C. SoC temperature not measured. Scheduler HOLD/service, release=false remains. A fresh owner-reviewed terminal preparation attempt failed again with Local diagnostic unavailable. TLS source copied into the existing isolated workspace, exact SHA-256 confirmed, syntax valid, executed=false. Do not substitute another channel for the execution approval, expose ports, install certificates, or mutate live services. Next: repair/re-enable the authorized local review mechanism; verify all four hashes, available OpenSSL and actual SoC guard before running the bounded test; then design a separately approved two-device LAN pilot with independent trust roots, explicit peer identity, TLS, authenticated model revision/descriptor, deadline/cancellation and aggregate memory/network limits. No model readiness or release change. ZERO BILLING.
