# PocketVPS AI — Network-native AI and compressed distributed infrastructure
Date: 2026-12-15 | Status: research proposal; not a deployed system or validated result
Research track: NET-20261215 | Existing Qwen4/RG406V release gates unchanged.

## Research question / Câu hỏi nghiên cứu
Can a local-first controller on a consumer ARM64 device reduce its *resident* memory, dedicated accelerator ownership and data movement by jointly optimizing weight encoding, network-aware paging, activation compression and consensual distributed compute, while preserving the pinned model's measurable behavior? The Internet is a transport and pooling fabric, not a substitute for physical computation. Compute, storage, NICs and energy must be accounted for across ALL participating nodes. No claim of hardware-free AI, zero energy, lossless extreme quantization or 100 tokens/s.

Mục tiêu: người dùng không phải sở hữu GPU/máy chủ lớn; tận dụng tài nguyên được cấp phép qua mạng, vẫn có chế độ local-first. Không chuyển sang model nhỏ hoặc thay lineage, không làm thay đổi runtime hiện tại. Dùng nhánh nghiên cứu tách biệt và không coi kết quả mô phỏng là phép đo Qwen4.

## Starting evidence
- Current public target: Qwen4-35B-A3B on RG406V; see README, model specification, and benchmark protocol. Preserve the complete tensor/PLE/expert inventory and original checkpoint; verify exact revision before model experiments.
- The existing CPU routing experiment used 20,480 synthetic inputs: 4-bit rounding retained the same unordered expert pair in 71.27%, 8-bit in 98.14%. It did not measure packing size, generation correctness, speed or network performance. See [experiment](../experiments/routing/README.md).
- Full end-to-end generation on RG406V remains unverified. Network-native work is complementary, not a shortcut around full-model numerical, structural, generation and quality gates.

## Architecture (proposal)
1. Authenticated local controller: explicit authorized nodes, capability inventory, lease/timeouts, admission limits, job cancellation and accounting. RG406V remains guarded. No public shell or additional global router/executor.
2. Immutable content-addressed block store: signed manifest pinned to model revision, tensor ID, dtype, shape, block offset, quantization profile, hash and checksum. Preserve all logical elements. Cold blocks may live on approved storage; local hot blocks cached under a strict memory cap.
3. Bandwidth-aware scheduler: reuse resident expert/PLE blocks; predictive prefetch with bounded queues; select between local execution, fetching weights and moving only activations to a trusted worker. Distinguish prefill and decode. Test on LAN first; WAN only after safety gates. No automatic paid resources or untrusted volunteer nodes.
4. Compressed transport: lossless reference first; then measured mixed precision and residual/outlier corrections for weights/activations; codec CPU cost, packed bytes including metadata, integrity and retransmission measured. Cache per model/tokenizer/precision/session and tenant; encrypted transport and no cross-user private KV reuse.
5. Computation: every operation runs on a real CPU/GPU. Keep PLE indexing, MoE routing, QSA KV state, GDN recurrence, final norm/logits and sampling correctness explicit. Partial failures abort or resume verified state; no silent substitute model.

## Cost model and falsifiable hypotheses
For aggregate transfer volume D bytes and effective payload bandwidth B bytes/s, network time >= D/B; each unoverlapped serial RPC adds RTT. Throughput <= B / uncached bytes per generated token before compute, codec, loss, and contention. Example: 100 Mbit/s = 12.5 MB/s theoretical; at 100 tokens/s the transfer budget is only 125,000 bytes/token. Streaming 10 MB of uncached weights per token at that link is at most 1.25 tokens/s in the network-only bound. These are arithmetic illustrations, not benchmarks.
- H1: content addressing + expert/PLE locality + prefetch reduces network bytes/token vs naive paging; count cache misses and wasted prefetch.
- H2: compression at partition boundaries reduces transfer bytes/latency at a predefined quality tolerance; compare end-to-end, not codec ratio alone.
- H3: placing compute near large weight blocks and streaming smaller activations beats repeated remote weight loads at some bandwidth/RTT regimes; measure total hardware-hours, energy, latency and cost, not merely client RSS.
- H4: adaptive policy can choose a Pareto point across LAN/WAN and node availability, with no false result from disconnection or corrupt data.
- H5: data-center pooling and dedup may reduce replicated resident storage for a workload; report total physical storage and replicas, not just per-device view. Prove any energy/cost savings against equal workload and quality.

## Work packages — independent, stable IDs
| ID | Scope | Status | Evidence / acceptance |
|---|---|---|---|
| NET-01 | Reproducible network/codec simulator using synthetic blocks, fixed seeds and local-only tests | Proposed | Compare no compression, lossless and bounded lossy transport. Sweep 10/50/100/1000 Mbit/s, RTT 1/10/50/100 ms, cache 0/128/512 MiB; report raw bytes incl. metadata, decode cost, theoretical vs observed latency. |
| NET-02 | Audit immutable manifests and block integrity | Proposed | All tensor/expert mappings accounted for; reject missing/duplicate/corrupt chunks; pin baseline revision; no private data or model weights in Git. |
| NET-03 | Network-aware paging and prefetch | Proposed | Same synthetic trace and then verified model trace; compare naive, LRU, prefetch; report hit rate, bytes/token, p50/p95 latency, peak RSS, overfetch and node disconnect. |
| NET-04 | Partitioned execution and activation/state transport | Proposed | One verified layer/partition versus unpartitioned BF16; separately test QSA KV and GDN recurrent state; then scale only after numerical gates pass. |
| NET-05 | Real-model multilingual quality and resource gates | Blocked on pinned reference + approved compute | 100 paired held-out Vietnamese/English prompts (proposed); paired fixed decoding; exact/code tests and confidence intervals; pre-register allowable non-inferiority margin before inspecting candidates. Publish failures; compare cold/warm TTFT, sustained tok/s, joules/token and total node-hours. |
| NET-06 | Fault tolerance, privacy and zero-billing | Proposed | Private LAN, allowlist nodes, authenticated encrypted transport; invalid/replayed/stale chunks rejected; disconnect/reconnect, cancellation, rollback and caps. Stop if thermal, memory, service health or billing guard fails. |
| NET-07 | Open research release and grant readiness | Proposed | Reproducible scripts, manifest hashes, raw sanitized measurements, licensing review, reference comparison, public limitations and staged budget. No promotion from synthetic results. |

### Experiment matrix / reporting contract
Baseline A: full resident model (reference hardware), B: local flash paging, C: naive network paging, D: content-addressed/cache-aware network paging, E: trusted partitioned compute with compressed activations. Compare identical revision, workload, decode settings, hardware/network conditions and quality gates. Use synthetic workload first without GPU spend. Record run ID, commit SHA, model/tokenizer hash, corpus hash, seed, codec/version, nodes and resource limits (sanitized), bandwidth/RTT/loss, aggregate bytes incl. metadata/retries, cache hit rate, quality, TTFT p50/p95, sustained throughput, peak RAM/VRAM, total node-hours and energy if measured. Mark measured, simulated, derived bound and unknown distinctly. Preserve previous runs and checkpoint; do not report a target as measured.

## Prior art — references only, no imported code
- Petals, NeurIPS 2023: distributed inference over consumer networks and fault-tolerant allocation. https://proceedings.neurips.cc/paper_files/paper/2023/hash/28bf1419b9a1f908c15f6195f58cb865-Abstract.html
- Apple, LLM in a Flash, ACL 2024: DRAM/flash-aware demand loading; not Internet memory. https://aclanthology.org/2024.acl-long.678/
- Mooncake, FAST 2025: disaggregated prefill/decode and KV-cache pooling; results on GPU clusters not handheld/WAN evidence. https://www.usenix.org/conference/fast25/presentation/qin
- CacheGen, SIGCOMM 2024: bandwidth-aware KV encoding and streaming; transfer/quality tradeoff. https://www.microsoft.com/en-us/research/publication/cachegen-fast-context-loading-for-language-model-applications-via-kv-cache-streaming/
- Feather, SIGCOMM 2026: learned activation codec between partitioned clusters, DOI 10.1145/3789240.3828744 (publisher search abstract; full-text retrieval not verified). https://doi.org/10.1145/3789240.3828744
- Existing [reference list](REFERENCES.md), [benchmark](BENCHMARK_PROTOCOL.md) and [roadmap](ROADMAP.md). For any actual dependency, verify source commit, license, dependencies, security, tests and rollback first.

## Grant-ready research framing (not an application)
Working title: Bandwidth-aware compression and resource disaggregation for accessible local-first AI on commodity ARM64. Benefit: lower dedicated hardware ownership, reproducible evaluation including Vietnamese, and portability without provider lock-in. Novelty must be demonstrated against the baselines above, not assumed from combining prior art. Pilot request: up to 200 sponsored A100 80GB GPU-hours (existing public project estimate; 40 baseline, 120 sweeps, 40 replication); stage network simulation on CPU first. Ask for hard-capped compute/transfer/storage and no card/paid overages. No new obligations, funding application, or purchase authorized by this document. Do not double-count grants or call an award approved until confirmed.

## Cross-chat handoff
Start here and read README, docs/ROADMAP.md and docs/BENCHMARK_PROTOCOL.md. Confirm live branch/commit and current device readiness independently. Pick one NET task and check issues/history to avoid duplication. Produce an evidence log with status and next step. Sync private Atom master only after reconciling its release/lineage; the public Qwen4 research does not silently replace historical Core checkpoints. No autonomous runtime deployment or agent activation. ZERO BILLING; protect device health; no secret or private device addresses. 
