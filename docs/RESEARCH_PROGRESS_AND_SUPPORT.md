# PocketVPS AI / Atom — research progress and support
**Update: 15 December 2026 (ICT). Independent research, Vietnam.**

PocketVPS studies architecture-preserving compression and local-first execution of a pinned Qwen4-35B-A3B checkpoint on an 8 GB ARM64 handheld, alongside network-aware memory paging and private distributed computation. The goal is affordable Vietnamese/English AI with less dedicated hardware ownership, not hardware-free computation. All storage, physical compute, network and energy still have to be accounted for.

[Project overview](../README.md) · [Interactive synthetic routing demo](https://huggingface.co/spaces/hanlinh/pocketvps-ai) · [Research plan](NETWORK_NATIVE_AI_RESEARCH.md) · [Benchmark protocol](BENCHMARK_PROTOCOL.md) · [Contributing](../CONTRIBUTING.md)

## Evidence register
The following public pull requests are **research branches, not merged production releases**. Links to immutable commits and reports enable independent reproduction. Results are self-reported unless independently replicated. The simulator steps are not generated model tokens.

| Work | Reproducible evidence | Review |
|---|---|---|
| NET-01: compression and paging | 144 modeled scenarios; real synthetic codec payload/error measurements | [PR #2](https://github.com/hanlinh227-ship-it/pocketvps-ai/pull/2) · [report](https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/a2b5c89d3095105202a6cb34401c5cea6862e71a/experiments/network/README.md) |
| NET-02: verified block manifests | 24/24 synthetic integrity and bounded replica checks | [PR #3](https://github.com/hanlinh227-ship-it/pocketvps-ai/pull/3) · [report](https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/45b608419ccb38e45d7795e4ae52e4239c244fc9/experiments/network_integrity/README.md) |
| NET-03: guarded prefetch | 648 deterministic modeled scenarios and 12 tests. Prefetch can waste bandwidth; use LRU by default. | [PR #4](https://github.com/hanlinh227-ship-it/pocketvps-ai/pull/4) · [report](https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/525e73d7dcbfdbe1d1ffdd7d75d3dadacd1a85b4/experiments/network_paging/README.md) |
| NET-04: partition/activation transport | 64 CPU toy scenarios. Lossless output exact; INT8 mean attention L2 error 0.883%; INT4 16.099%. These are not model-quality metrics. | [PR #5](https://github.com/hanlinh227-ship-it/pocketvps-ai/pull/5) · [report](https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/a4ded7263999c395bdae7c0a1ec5cfc12d5f7955/experiments/network_partition/README.md) |
| NET-06: transport safety | 54/54 combined tests (including the same 24 integrity tests and 9 mutual TLS 1.3 tests), one-host loopback only | [PR #6](https://github.com/hanlinh227-ship-it/pocketvps-ai/pull/6) · [report](https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/d1922645abad293b38dde8db1cdba26747673f8a/experiments/network_safety/README.md) |
| EDGE20–21: low-memory execution | 16/16 file-reader tests and 24 synthetic file API configurations; 15/15 new resource-budget tests, two identical example outputs. Upstream Qwen4 converter/architecture and ARM sources reviewed; no upstream framework imported. | [PR #7](https://github.com/hanlinh227-ship-it/pocketvps-ai/pull/7) · [report](https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/32b6eda45001dff65367d6ce44c3212ac6d8ea1d/experiments/edge_readiness/README.md) |

The selected integrated/edge suites have 54 + 16 + 15 = 85 test cases across their documented runs (not a fresh combined run, not 85 independent proofs of model readiness). NET-03's 12 separate tests are not included in that number. In a synthetic hot trace, a 512 KiB decoded cache cut application-level bytes read by 84.765625%, but did not help the sequential trace. The result is not a physical storage bandwidth measurement.

## Device vs model readiness
The latest confirmed device report (15 Dec, 12:11 ICT) showed the management connection and 11/11 supervised services available, approximately 4.98 GiB available RAM and 32.57 GB free storage. The device reported 33 verified shards, 56,823,261,808 logical weight elements in packing, and 40 router-only stages; 35 elements still need reconciliation against the historical count. Router agreement is not end-to-end accuracy. The scheduler reports HOLD, release=false. On-device execution approval and SoC thermal telemetry are not yet verified; no full Qwen4 generation, quality parity, sustained throughput, 1 GB model archive or real two-node network run is established. Code staged on the device is not proof of execution. Prior measurements and exact scope are preserved in the project records.

## Technical priorities
1. Verify the exact model/tokenizer/source revision, all tensor and PLE/expert mappings, codec specification and provenance. Use a reference implementation for numerical comparisons; do not infer compatibility from an architecture name.
2. Restore the existing approved execution/diagnostic path and test on actual ARM64 hardware. Keep resource, thermal and safety gates. Test memory-mapped and explicit reads, supported ARM kernels, KV and recurrent state, mixed precision and end-to-end generation with the same revision. Do not bypass the device's HOLD.
3. Run a private authenticated two-device LAN pilot only after local verification. Compare local paging with placing compute near weights, measure actual network bytes, latency, total RAM, power and reliability. The EDGE21 budget shows why simply streaming large weights per token is a bottleneck.
4. Pre-register matched Vietnamese/English held-out quality tests, fixed decoding, acceptable quality/resource margins and failure reporting. Compare a real pinned reference before claiming preserved quality. NET-05 (real model quality) and NET-07 (release/replication) remain open.

## Support requested — non-binding pilot
- **Reference GPU compute:** up to 200 sponsored A100 80 GB/H100 80 GB-equivalent GPU-hours as an initial planning estimate: 40 baseline, 120 precision/placement sweeps, 40 independent replication. Adjust after an initial resource fit check; 80 GB VRAM alone may not fit the complete uncompressed checkpoint. Staged limits, hard cost caps and no automatic overages.
- **Serverless inference credits:** useful for bilingual task baselines if the exact reference model/revision, output controls and permitted usage are available. Other models can be separate controls, not substitutes for Qwen4 parity. Inference-only credits do not provide access to internal weights or GPU training.
- **Hardware and technical support:** loan/sponsored ARM64 test devices, storage and power measurement access, private LAN test resources, reviews of ARM kernels/PLE mapping, data-center resource disaggregation and evaluation methodology.
- **Open collaboration:** reproduce one PR, report commit/environment/input hash, output, negative findings and resource measurements. No production access or private device data is requested.

Deliverables are versioned code, reproducible synthetic and real reference tests, paired bilingual evaluation, memory/latency/throughput and cost/energy accounting where available, plus failure and limitation reports. No sponsor approval, affiliation or committed funding is implied. No mandatory purchase, paid fallback or credit overage. Project code is MIT-licensed; model/third-party artifacts retain their own terms.

For sponsors: use the links above as the current evidence index. GitHub issues/PRs are the preferred technical feedback path. This is a research proposal and progress record, not a product release or an investment offer.
