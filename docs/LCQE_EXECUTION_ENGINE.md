# LCQE: Low-Memory Compressed Execution Design

**Status:** proposed experimental backend design. The public repository currently ships a llama.cpp gateway integration and quantization tools; it does not yet ship a complete LCQE inference kernel. This document defines how the custom Rust execution path should be built and validated.

## 1. Why a second execution path?

llama.cpp is the reference backend for supported GGUF models. A custom Rust LCQE path is justified only when it provides a measurable advantage for constrained ARM64 devices, such as direct compressed-block reads, lower peak memory, or a better cache policy.

The custom path must not bypass model-format correctness or replace a known-good backend before numerical parity is demonstrated.

## 2. Data structures

Each model has a versioned manifest containing:
- stable tensor ID and original tensor name;
- layer index and tensor role;
- logical shape and logical element count;
- storage shard, byte offset and encoded byte length;
- quantization type, block/group size, scale and zero-point locations;
- expert ID and router mapping where applicable;
- checksum for each storage block;
- tokenizer/configuration/model revision and licence metadata.

The index is separate from the tensor payload so the runtime can locate a block without scanning the entire file.

## 3. Blocked storage and on-demand reads

Partition each tensor into independently addressable blocks. The block reader uses bounded file reads or memory mapping; it does not require the full model to be resident in RAM.

For a tensor partitioned along its input dimension:

\[
Y=XW\approx\sum_{k=1}^{K}X_{[:,I_k]}\hat W_{[I_k,:]}.
\]

For a group-wise encoded weight:

\[
\hat W_{ij}=s_{g(i,j)}(q_{ij}-z_{g(i,j)}).
\]

The kernel should fuse block decode/dequantization with the matrix-vector or matrix-matrix operation where possible:

\[
Y_{mn}\approx
\sum_k\sum_{i\in I_k}
X_{mi}\,s_{g(i,n)}(q_{in}-z_{g(i,n)}).
\]

Accumulate partial sums in a numerically safe accumulator (typically FP32 for the reference implementation), then apply the layer's remaining operations in the model-defined order.

## 4. Forward-pass stages

1. Load model metadata, tokenizer and tensor index.
2. Validate file and block hashes.
3. Prepare input embeddings and attention/KV state.
4. Resolve the current layer's required tensor blocks.
5. Read blocks into the bounded hot cache.
6. Decode scales and quantized values on demand.
7. Execute prefill GEMM or decode GEMV kernels.
8. Accumulate partial outputs and apply bias, normalization, activation and residual operations in the correct order.
9. For MoE layers, evaluate the router, select top-k expert IDs, and page only those expert blocks.
10. Write output activations and continue to the next layer.
11. Release unreferenced blocks and update cache/latency metrics.

The exact tensor order, rotary embedding, normalization, attention layout, gated activation, expert combination and residual semantics are architecture-specific. Unknown operators must fail closed rather than be skipped.

## 5. Prefill versus decode

- **Prefill:** processes multiple prompt tokens. Larger GEMM tiles and batched reads can improve arithmetic intensity.
- **Decode:** usually processes one new token at a time. Weight movement and cache misses can dominate; reduce unnecessary reads and reuse hot blocks.
- **Long context:** KV-cache memory may dominate even after weight quantization. KV precision and context length are separate controls.

## 6. Hot-block cache

Use a bounded cache with:
- configurable byte budget (an initial 64 MiB experiment is a starting point, not a universal optimum);
- reference counts to prevent eviction while a kernel uses a block;
- checksum validation on first load;
- LRU or frequency-aware eviction;
- read-ahead only when resource headroom and observed access patterns justify it;
- counters for hit rate, miss rate, bytes read, decode time and page-in latency.

The cache invariant is

\[
M_{\mathrm{hot}}\le M_{\mathrm{cache-budget}}.
\]

For an MoE model, expert IDs remain in the manifest even when their blocks are not resident. A cache miss loads the expert from local storage; it never deletes or renumbers the expert.

## 7. Memory and I/O budget

Peak memory should be estimated as

\[
M_{\mathrm{peak}}=
M_{\mathrm{hot}}+M_{\mathrm{activations}}+
M_{\mathrm{KV}}+M_{\mathrm{accumulators}}+
M_{\mathrm{runtime}}+M_{\mathrm{reserve}}.
\]

A page-in time estimate is

\[
t_{\mathrm{page}}\approx
\frac{S_{\mathrm{block}}}{BW_{\mathrm{storage}}}
+t_{\mathrm{decode}}+t_{\mathrm{kernel}}.
\]

The system must benchmark flash bandwidth and page-in stalls. Memory mapping reduces copies in some environments but does not make storage reads free.

## 8. Correctness and coverage gates

- Every source tensor has a stable logical ID.
- Every source element is represented by an encoded block or documented factorization.
- Every MoE expert and router mapping is preserved.
- Every block has a validated byte range and checksum.
- Every unsupported tensor type is reported as unsupported.
- Every forward operator has a reference comparison against llama.cpp or the source framework.

Layer parity error:

\[
e_l=
\frac{\|Y_l^{\mathrm{ref}}-Y_l^{\mathrm{LCQE}}\|_2}
{\|Y_l^{\mathrm{ref}}\|_2+\epsilon}.
\]

Record maximum, mean and percentile errors across calibration and held-out inputs. Then compare end-to-end logits, perplexity and task scores. Structural coverage alone does not establish numerical equivalence.

## 9. Rust module boundaries

Suggested crate modules:
- manifest: parse and validate model metadata;
- storage: safe block reads, mmap and shard access;
- integrity: checksums and byte-range validation;
- quant: supported quant formats and scale decoding;
- kernels: ARM64 GEMV/GEMM and fused dequantization;
- cache: bounded hot-block and expert cache;
- scheduler: prefetch and resource admission;
- parity: golden tests against the reference backend;
- metrics: memory, latency, throughput and thermal telemetry.

## 10. Rollout policy

1. Start with one architecture and a tiny test model.
2. Validate manifest coverage and block decoding.
3. Compare each layer against the reference backend.
4. Add prefill and decode kernels separately.
5. Add MoE routing and expert paging only after dense layers pass.
6. Run sustained tests on Android ARM64.
7. Keep llama.cpp as fallback until the custom path passes all release gates.

Do not claim a model is fully supported because some layers execute. Report exact tensor, layer, operator and expert coverage.
