# EDGE20 — low-memory readiness and upstream review (2026-12-15 ICT)
Status: original synthetic prototype measured on CPU sandbox; review and device execution pending. Qwen4 checkpoint unchanged. This is complementary research under NET-03, NET-05, NET-06; no runtime changes, model substitution, paid resource, or release promotion.

## Upstream intake (read-only, WARM knowledge)
Observed 2026-12-15 through public documentation and GitHub connector. These are specific reviewed source/document blob hashes, not full dependency/security audits or compatible build declarations. No upstream code, weights or dependency imported. Before any import, freeze exact upstream commit and license, review transitive dependencies/build/security and reproduce the relevant tests.
| Repository and file | Observed Git blob | Atom use and limitation |
|---|---|---|
| [llama.cpp conversion/qwen4exp.py](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen4exp.py) | 409fe405c4c070f4c2f96c093e291ef4230f9aae | Qwen4 conversion architecture and exact int64 PLE hash constants, metadata, MTP; map pinned checkpoint independently; converter class registration is not device parity. |
| [llama.cpp src/models/qwen4exp.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp) | f8b5b05dc7f44c1c08912d8ed07b6e0a5ce77eaa | Reference architecture and required dimensions, GDN/QSA/PLE/HC; compare actual tensors and operation outputs, not model names alone. |
| [llama.cpp Android](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md) | f74e59f6b15f34a79fafabb9885881cb40774290 | Portable ARM64/Termux baseline; detect CPU ISA rather than force ARMv8.7 or SME; benchmark the existing build before installing anything. |
| [KleidiAI](https://github.com/ARM-software/kleidiai/blob/main/README.md) | f4be7e0c6459d981fbc6859ae0889800cbbeb71c | packing/matmul microkernels, ISA-specific variants; benchmark scalar fallback and supported NEON/DotProd only. |
| [MNN transformer docs](https://github.com/alibaba/MNN/blob/master/transformers/README.md) | f1326b2055027d718938127e0983e8ea986217b3 | memory mapping, per-layer quantization, low-memory settings and KV memory; exact Qwen4 support not established. |
| [AWQ](https://github.com/mit-han-lab/llm-awq/blob/main/README.md) | 2d8fff5ef785f1697dde3744c276d90bae14e5cb | activation-aware calibration and sensitivity-aware mixed precision; CUDA kernels are not drop-in ARM kernels. |
| [MLC LLM Android](https://github.com/mlc-ai/mlc-llm/blob/main/docs/deploy/android.rst) | f7d58ecdbb036e728293d23fd5b730cb0ad34a47 | prefill chunk/context controls, mobile GPU compilation; driver/model/backend compatibility not established. |
| [KTransformers](https://github.com/kvcache-ai/ktransformers/blob/main/README.md) | 07045ee44ca0116842d403a71fbf900e74e9f2a2 | CPU/GPU expert placement; x86 AMX/AVX or accelerator assumptions not portable to this ARM device. |
| [Petals](https://github.com/bigscience-workshop/petals/blob/main/README.md) | 0d99b74b5d3946130715c1b5a48515f397044086 | pipeline remote model layers; private approved workers only; no public swarm or new network services. |
| [PowerInfer-2](https://powerinfer.ai/v2/) | project publication (source fetch not verified) | activation locality and flash-aware selective reads; its modified models and reported devices are not Qwen4/RG406V evidence. |

Recent upstream [PLE cache issue #34315](https://github.com/ggml-org/llama.cpp/issues/34315) is a feature proposal, not a released dedicated cache. [llama-bench PLE discussion #34662](https://github.com/ggml-org/llama.cpp/discussions/34662) suggests separate PLE-file benchmarking may need manual adaptation; verify the exact pinned binary flags. Do not assume either issue is fixed. Preserve all logical experts and PLE rows. Do not use remote public RPC endpoints.

## Measured original prototype
Run ID EDGE20-20261215-001. Run `python -B edge_probe.py --bench` in this directory, Python stdlib only. Source SHA256 8964e0338faf33c03cb8e575f2360865c091a720b7b03c3951266f6e622c297c; exact Git blob 5b95efd5c4e5d9aa7c507a4c2dff681402b45f41; commit 92bf1a5c8d7dbb24678457bd714b3bdb2cf3e6a3.
16/16 tests pass; two executions reproduce the non-timing columns of all 24 configurations. 4 MiB immutable synthetic file, 64 blocks × 64 KiB; three 256-read traces, two file API modes, four cache budgets. SHA-256 checks each miss, bounded payload LRU, exact 64-bit constants, typed diagnostic guard rejects missing conditions and release=false; guard is diagnostic only, never grants runtime authorization.
| Trace | Cache | Hits/256 | Application read volume |
|---|---:|---:|---:|
| Hot | 0 | 0 | 16 MiB |
| Hot | 128 KiB | 89 | 10.4375 MiB |
| Hot | 512 KiB | 217 | 2.4375 MiB |
| Hot | 2 MiB | 223 | 2.0625 MiB |
| Sequential cyclic | 512 KiB | 0 | 16 MiB |
| Uniform | 512 KiB | 21 | 14.6875 MiB |
| Uniform | 2 MiB | 124 | 8.25 MiB |
Hot + 512 KiB reduces application bytes read by 84.765625% vs no cache; sequential does not improve. Exact same output hash across all policies within each trace. Wall-clock timings vary and OS page cache is warm/uncontrolled; this is not measured NAND bytes, total RSS, network bandwidth, inference or tokens/s. mmap maps the whole 4 MiB fixture, not a large-model resident-memory guarantee. Production needs immutable versioned storage, safe pinned lifetimes, concurrent eviction and total working set admission including transient and OS costs. Neither file mode is declared fastest without device tests. Synthetic PLE constant regression shows float32 rounding can alter exact large integers; not actual Qwen4 address correctness evidence.

## Deployment test ladder (pre-register before real runs)
| Gate | Required evidence | Stop condition |
|---|---|---|
| E01 | Authorized execution path; exact staged source hashes; run sandbox 16 tests on actual device | local review unavailable, wrong hash or any failure |
| E02 | Current SoC/thermal state, available RAM, disk, power, service health and exclusive writer; read actual scheduler guard with approved access | unknown thermal, stale service, live HOLD, resource failure; no bypass |
| E03 | Real ARM64 capability, baseline binary/version, supported scalar/NEON kernel and exact source license | unsupported ISA, SIGILL, incompatible model format |
| E04 | Immutable pinned source tensor inventory; reconcile 35-element count discrepancy; audit all logical blocks, PLE int64 constants and expert IDs | any missing, overlap, duplicate mapping or wrong hash; do not claim coverage from byte count |
| E05 | Read 64 KiB/256 KiB/1 MiB blocks under small cap; cold/warm, pread/mmap, hot/sequential/uniform; total RSS, page faults, physical I/O where exposed | measured memory reserve, latency, thermal or disk cap breached |
| E06 | Compare scalar reference vs supported ARM kernel for representative real tensors and held-out activations; test packing, odd dimensions, alignment, outliers | numerical or bounds failure |
| E07 | PLE exact hash/lookup at boundaries; QSA KV and GDN recurrence across split/resume; MoE route/top-k/weights, HC and MTP where required | mismatch, stale state, wrong tokenizer/model revision |
| E08 | One real verified layer, then full forward and final logits against pinned reference; 100 paired held-out Vietnamese/English prompts; fixed decode and predefined margins | missing reference, failed parity/quality, no promotion |
| E09 | Cold/warm TTFT, sustained decode, resident memory incl. KV and buffers, total node energy, screen-off and recovery | sustained pressure, throttling or failed recovery |
| E10 | NET-06 approved two-node private LAN; mTLS, actual node identity, activation/state metadata, bounded chunking, cancellation, replay, disconnect, aggregate wire+resource caps | missing consent, invalid node or resource cap; no public listener |
No gate above implies permission to change live release state. Keep device execution, scheduler readiness, Qwen4 quality, and network integration distinct. Choose lossless reference, then compare INT8 activation candidate; INT4 is not default. No model download or paid compute needed for the synthetic stage. Stage device code only; owner-reviewed execution remains unavailable as of this checkpoint. Keep original model/checkpoints, trading processes and live scheduler unchanged. ZERO BILLING.

## EDGE21 — Explicit resource budgeting, 15 December 2026
Added [resource_budget.py](resource_budget.py) to turn memory and link assumptions into auditable configuration limits, not runtime permission. Python standard library only. Two local CPU runs: 15/15 tests each, byte-identical example JSON. Source SHA-256 `2c20ca137f655389b0484b1d9aa1af6f05c2f88193573fea4226eb5eb448c40d`; verified Git blob `8dc44c80fdc2a7b141480e60f80055cfb821061a`; source commit `61b9ef31a2ccbdc38581424381befab5f1feb58f`. Example JSON SHA-256 `5951c7c98eba4b3977f8b679c784f01dedf47f00b6b1586d9619429f89232933`.

Run `python -B resource_budget.py`. All inputs are explicitly supplied integer bytes, including a reserve, fixed working set (runtime + KV + PLE etc.), worst simultaneous temporary buffers, in-flight data and aligned cache block size. The result always reports runtime_authorized=false. Unknown/invalid/boolean inputs are rejected. No device access, model or network.

Hypothetical example: reserve 2 GiB, fixed 1 GiB, transient 256 MiB, in-flight 128 MiB, 64 MiB allocation block. With 3 GiB available this does not fit even with zero cache; with 4 GiB it permits 640 MiB aligned cache, and with 5 GiB it permits 1,664 MiB. These are arithmetic examples, not RG406V settings or measured model memory. A separate real RSS/transient/thermal validation remains required. Include measured allocator and OS overhead, avoid double-counting shared buffers, and use an explicit additional safety margin.

At 100 Mbps and a target of 100 steps/s, the aggregate ideal transfer budget is 125,000 bytes/step. A hypothetical 2 MiB weight miss plus 1,024 B framing/retry allowance and 32,768 B activations requires 2,130,944 B/step: network-only upper bound 5.866 steps/s at 100 Mbps or 58.659 at 1 Gbps, ignoring RTT/compute/codec/contention. Real payload bandwidth, protocol overhead, separate directions and memory must be measured; steps are not generated tokens. Optimize to avoid weight misses and keep computation next to the weights before chasing throughput. No automatic config or checkpoint change. ZERO BILLING.
