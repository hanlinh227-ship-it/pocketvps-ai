# NET-04 — Synthetic partition and activation/state transport
Run: NET04-TOY-20261215-001. Status: reproducible offline prototype; not a deployed distributed model.

## Reproduce
Python 3.13.5, NumPy 2.3.5, one BLAS thread.
```sh
OPENBLAS_NUM_THREADS=1 python experiments/network_partition/partition_probe.py results.json
```
Source SHA-256: f99c3bcc9f01d90ef98d2ad5a9bd80b7b0b23d8f6e2eca54974bbd9dfa6fd71b.
Verified Git blob f77b93a17b1865f826384c1dcb0c3fd53757a988; commit 84fb0703200125978f61c7f397f5f3c7ad98e452.
Results SHA-256 (two identical local runs): b6d43b89a5bc26238df433cfc9deb334bb1683027c11f2c0fdc1cf72aad6e043. Float results may vary with platform/libraries.

## Method
16 fixed seeds, four codecs, 64 scenarios. Synthetic float32 MLP/residual (32x256 input, 256x512 and 512x256 weights); partition boundary is hidden activation. Separately, toy attention uses 32x64 Q/K/V and transports K,V; toy recurrence serializes state at step 16 and resumes to step 32. Neither represents Qwen4 QSA/GDN. In-process encode/decode; no actual socket, worker, network or model weights. Raw/zlib bitwise output equality asserted. Reject truncated blobs and oversized compressed streams; test odd-length and zero inputs. INT8/INT4 symmetric scale per array, real packed payload incl. 4-byte scale; excludes network/session framing, integrity manifests and retransmissions.

| Codec | Mean payload (% of raw) | Mean activation L2 error | Mean MLP output L2 error | Mean attention output L2 error | Max attention L2 error |
|---|---:|---:|---:|---:|---:|
| Raw | 100 | 0% | 0% | 0% | 0% |
| Zlib | 92.2838 | 0% | 0% | 0% | 0% |
| INT8 | 25.0195 | 0.3621% | 0.1914% | 0.8830% | 1.1487% |
| INT4 | 12.5195 | 6.6013% | 3.4990% | 16.0988% | 20.0783% |

Toy recurrence mean final relative L2: raw/zlib 0, INT8 0.00973%, INT4 0.18488%. Later recurrence steps can damp initial error; not evidence of long-context or state accuracy. Payload reduction is measured on toy arrays only, not bandwidth, speed, answer quality or whole model compression.

## Decision
Keep lossless raw/zlib as correctness reference; choose adaptive raw fallback when compression expands. INT8 is a candidate only, subject to real per-layer and task-quality gates. INT4 has significant attention error in this toy and must not be default. Before actual transport: use NET-02 verified inventory and descriptors, authenticated transport, strict shapes/lengths, session isolation, timeout/cancellation, replay protection; decoder here is a research reference not hardened production interface. NET-01/02/03 review and authorized LAN validation remain open. Do not bypass live scheduler HOLD, device guard or existing services. ZERO BILLING.

NET-05 requires pinned Qwen4 baseline and approved compute, verified real QSA/GDN/PLE/MoE/final norm/logits, fixed held-out Vietnamese/English tests and declared margins. NET-06 needs actual resource/thermal guard, connection failure, authenticated worker and capped-budget verification. NET-07 can document pilot and request sponsored compute but cannot claim model readiness. No deployment or release gate changed.
