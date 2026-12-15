# WEIGHT25 — mixed precision and exact residuals
Run WEIGHT25-20261215-001, 15 December 2026 ICT. Original research-only Python standard-library prototype. **No actual model weight, checkpoint, tokenizer, or training state was modified.** Separate from Core v1 release and NET-05 real Qwen4 quality gate.

## Reproduction
Run `python -B weight_probe.py --bench` using Python 3.13.5. Source SHA-256 7839f7287193d014a8f093c01c1ee988cd6c0082b41b3fb54e46aa5766d0a333; exact Git blob 4a31830f8719c16413f4d02bc53f3db805f6139d; commit ee14a55917eda6fb837bbe790b5f7706d9ba750c. Two host runs: 13/13 tests passed each, all 80 numerical records equal (canonical sorted-key compact JSON rows SHA-256 19f4cf606fc7c706fb55522502dbf19cfec2ba3e63f1396bf08d86de2f27d2d5). Wall times deliberately excluded from equality.

## Method
Each synthetic input has 4096 BF16 words, 8192 raw bytes, as a 64-by-64 matrix. Four seeds 25–28, four fixtures (normal, one outlier per group, deliberately quantization-aligned grid, wide dynamic range), five policies. Signed 4/6/8-bit packed codes, FP32 group scales, groups of 64, BF16 rounded reconstruction. Optional activation-weighted scale refinement uses 16 independent calibration vectors; mixed policy greedily allocates upgrades 4->6->8 under the same base byte cap as Q6. Sixteen independent held-out vectors include eight shifted-distribution vectors; this is a toy diagonal-weighting objective, not full Hessian or model distillation.

For exact recovery, XOR the original BF16 bytes with the decoded base and retain the full correction. Select raw, zlib, or byte-shuffled zlib by exact stored length; SHA-256 checks and bounded decoding. Exact-total bytes include base headers, scales, correction header/hash and an independent 32-byte source digest; exclude external tensor manifest, alignment, runtime/cache and duplicated checkpoints. All 80 exact recoveries matched the original bytes. Exact restored projection also matched in the unit test. Approximate projection error is relative L2, not answer accuracy. Direct exact codec is an alternative, not additional savings to add together.

## Results (mean over four seeds)
| Fixture | Direct exact bytes | Mixed base bytes | Mixed + exact residual bytes | Mixed held-out L2 | Uniform Q6 L2 | Mixed shifted L2 |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 6369.00 | 3400 | 7424.75 | 2.4526% | 2.4714% | 2.4852% |
| Outlier | 6416.75 | 3400 | 8693.75 | 5.6532% | 7.7393% | 10.9022% |
| Quant-aligned grid | 2943.25 | 2376 | 2476.00 | 0% | 1.4492% | 0% |
| Wide range | 7211.25 | 3400 | 10294.25 | 3.7830% | 3.2520% | 4.0758% |

Mixed precision is not universally better. On the outlier fixture it improves the chosen held-out projection error at the same base bytes but the shifted error is still high. On wide range it is worse than uniform Q6. Exact residual storage exceeds raw bytes for the outlier and wide fixtures. The intentionally quant-aligned grid is not representative of the model. Direct lossless is smaller than base+correction on three fixtures. Choose lossless block encoding or raw fallback by inclusive cost; keep any approximate hot-cache representation separate and quality-gated. Do not discard the exact source based on compression ratio alone.

Toy host timing (two runs, median of nine calls per path) ranges: raw projection 0.909–1.194 ms; direct exact decode+projection 1.043–1.887 ms; mixed decode+projection 3.954–6.746 ms; exact residual restore+projection 3.267–6.845 ms. Unoptimized Python, warm in-memory fixtures, timing varies; no equal-speed result, native ARM kernel or tokens/s claim.

## Device staging and blockers
RG406V at 13:16 ICT: 33 verified shards, 56,823,261,808 reported weight elements, router-only 40 stages, HOLD/service and release=false. 5,110,156 KiB available RAM, 32,563,339,264 B free storage, 27.1 C battery, 11/11 supervised services, 239/239 MCP responses. CPU load and SoC thermal clearance not available. Do not interpret the router record as full model inference. The previous device pack audit and source tensor counts require reconciliation; no proof of full byte-exact Qwen4 archive or 1 GB/100 tok/s. Pinned probe staged on RG406V with exact SHA-256; syntax valid, executed=false. A separate private bounded read-only metadata/guard audit is staged and awaits local owner confirmation. No model fitting or service change, DCR not used. Device locked at checkpoint. ZERO BILLING.

Next: inspect actual guard and pinned manifest under approved local execution; keep HOLD until every mandatory gate passes. Reconcile source inventory and codec specification. Then compare real representative pinned weight blocks, inclusive size and exact byte restoration, native ARM kernel and independent layer/logit/held-out prompt quality. For speed, benchmark same workload, cold/warm TTFT, sustained decode, peak RSS and thermal/IO; prefer native fused block kernels and a bounded cache only after numerical parity. Keep original weights and all logical tensor/expert/PLE addresses. An exact recovery path preserves original weight bits on restoration; approximate execution cannot promise unchanged knowledge or speed. External conversation memory and datasets are separate artifacts and are not replaced by this codec.

## WEIGHT26 — exact block/byte-plane codec, 15 December 2026 ICT
Run WEIGHT26-EXACT-BLOCK-001. Added [exact_block.py](exact_block.py), SHA-256 5222a98c181ab62b496f692cc75fe1d7ef8cf9d6f801f19d5c3f273922793277, source commit 509eccf6cd2418a6b958a4fcf6b9d550d77c726f. Execute `python -B exact_block.py --bench` beside the pinned WEIGHT25 fixture generator. Two CPU-host runs, 14/14 unit tests passed each. All 65,536 possible BF16 bit patterns across two 64 KiB test blocks restored exactly, including nonfinite patterns. 64 benchmark records reproduced apart from wall-clock timings (sorted-key compact JSON non-timing rows SHA-256 9680c33d1a5f6576480f59984f627da4d44c9b5c681c6d9f2bc2a31aa4348810). New independent fixture seeds 29–32 are the held-out subset, not real model samples.

For a 2–65,536 byte even-length source block: versioned 42-byte header, independent source SHA-256 pin, raw/zlib/byte shuffle/independent high-low byte planes (additional 5 bytes for plane descriptors). Each plane can remain raw when compression expands it. Compare level 1 only and level 1/6 candidates; choose minimum inclusive encoded bytes. A raw fallback is at most 42 bytes larger than raw, not zero-overhead. Reject wrong pin/version, length, invalid plane flags, trailing compressed data, corruption and oversized decompression. WEIGHT25 direct exact comparator uses its original 37-byte overhead and the same raw/zlib6/shuffle6 selection. No external manifest/index, allocation, disk, network or native-kernel costs included.

Held-out four-seed means, original 8,192 bytes/block:
| Fixture | Legacy exact bytes | Level1 candidate bytes | Compact candidate bytes | Level1 decode median ratio range across two host runs |
|---|---:|---:|---:|---:|
| Normal | 6386 | 5956.75 | 5901.25 | 0.595–0.614 |
| Outlier | 6435.75 | 5998.25 | 5946.25 | 0.614–0.630 |
| Quant-aligned grid | 2943.75 | 3135.75 | 2948.75 | 1.516–1.559 |
| Wide range | 7208 | 6576.5 | 6576.5 | 0.677–0.678 |

Three distributions benefit; the grid fixture does not. The compact policy can take more encoding time; it is NOT a general speed improvement. Preserve legacy/raw alternatives and compare total cost per immutable block before promotion. These are warm host Python decode measurements with SHA-256, not ARM/NAND or inference throughput. Lossless restoration preserves bits; full model quality and tokens/s remain unverified. Exact source staged on RG406V, SHA-256 matched and syntax valid, not executed. At 13:30 ICT the scheduler still reported HOLD/service, release=false. The previous read-only WEIGHT25 audit request was opened in Termux through MCP alone, awaiting owner confirmation as of 13:31. Do not bypass review or promote a model. ZERO BILLING.
