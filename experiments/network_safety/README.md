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
