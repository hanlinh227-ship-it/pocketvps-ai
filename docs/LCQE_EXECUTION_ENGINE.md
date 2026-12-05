# LCQE — Qwen4-35B-A3B Compressed Forward Engine

## 1. Purpose

LCQE is the project's Rust execution path for reading Qwen4-35B-A3B weights from compressed storage and executing the model on RG406V without expanding the complete model into RAM. The active RG406V implementation is not yet published in this repository as a reproducible source tree; this document describes the recovered execution design and test boundary.

Rust is used for deterministic address handling, block reads, integrity checks, cache management and kernels. Rust itself does not make a model smaller; the compression codec and tensor precision determine storage reduction.

## 2. Qwen4 execution topology

The model has 40 layers arranged as ten repeats of:

\[
(GDN+MoE)\times3 + (QSA+MoE)\times1.
\]

Each token traverses:
1. tokenizer and embedding;
2. PLE n-gram lookup at the relevant layer;
3. four-branch gated residual operations;
4. GDN recurrent or QSA sparse-attention operation;
5. MoE router;
6. top-8 routed expert blocks plus the shared expert;
7. residual update and next layer.

All 256 expert IDs and the complete PLE table remain represented even when only a subset is resident.

## 3. Addressed compressed storage

The recovered source inventory contains 1,466 tensors and 56,823,261,843 logical elements.

Every storage entry must include:
- stable source tensor ID;
- logical shape and element count;
- layer and tensor role;
- expert ID when applicable;
- compressed shard and byte offset;
- block length and logical element range;
- codec profile/version;
- scales/zero-points or other decoder metadata;
- integrity hash.

LCQPK12 and LCQEX18 are the internal profile names. Their exact byte-level specification must be extracted from the active encoder/decoder source; this document does not invent their packing format.

## 4. Direct compressed matrix operations

For a matrix split into K input blocks:

\[
Y = XW \approx \sum_{k=1}^{K}X_{[:,I_k]}\hat W_{[I_k,:]}.
\]

The execution path should:
1. resolve the logical block address;
2. read only the required compressed bytes;
3. validate the block checksum;
4. decode into a bounded tile or fuse dequantization into the kernel;
5. multiply and accumulate in the chosen reference accumulator precision;
6. release the block when no kernel holds a reference;
7. record read, decode and compute latency.

Do not materialize the full tensor or full model in RAM.

## 5. MoE expert paging

For each token:
- evaluate the router using the reference-compatible computation;
- select top-8 routed expert IDs;
- include the shared expert;
- resolve the corresponding expert weight regions;
- page only the required blocks into the hot cache;
- execute expert projections;
- preserve router order and expert identity.

The cache may evict an unreferenced expert block, but the model index must retain all 256 experts.

## 6. GDN recurrent state

The GDN path carries a recurrent state across tokens. The state update order, precision and reset semantics must match the reference model. Short tests reported zero observed difference between the sequence and custom recurrent-cache paths; full 40-layer propagation remains unverified.

## 7. QSA grouped sparse attention

QSA uses four-token micro-blocks and an indexer that selects up to 512 blocks (about 2,048 tokens), plus the current partial block.

The custom path must match:
- block construction and boundary handling;
- indexer scores and selected block IDs;
- query/key/value projection order;
- selected-token ordering;
- attention masking and softmax;
- QSA KV-cache update and eviction.

Short eight-token tests reported zero observed difference from the reference full-attention path. This does not establish long-context or full-model parity.

## 8. PLE n-gram addressing

The 36-token project test resolved 576 PLE addresses and matched the reference lookup. The production path still needs:
- full PLE address coverage;
- collision and hash-boundary tests;
- on-demand storage reads;
- cache consistency across layer 2 and subsequent tokens;
- long-sequence and multi-turn tests.

## 9. Forward completion requirements

The latest recovered state is 18/40 layers. The remaining path must complete:
- all remaining GDN/QSA and MoE layers;
- final normalization;
- LM head;
- full logits;
- sampling;
- stop/EOS handling;
- streaming;
- complete generation with no artificial output-token cap (n_predict=-1, reasoning_budget=-1).

MTP speculative decoding is optional and must come after correct base generation.

## 10. Current verification boundary

Verified in limited scopes:
- all 1,466 tensor names and logical addresses mapped;
- direct compressed reads, matrix multiplication, integrity checks and on-demand loading exercised;
- V20 partial forward test: 4/40 layers, 96/96 expert selections matched, max tested layer error 0.883%;
- QSA and GDN short tests reported zero observed difference;
- PLE lookup matched for the tested 36-token prompt.

Latest reported progress:
- 26.59% coverage;
- 18/40 forward layers;
- 5.39 GB available RAM.

Not verified:
- 100% compressed coverage;
- full 40-layer forward;
- final norm/LM head/logits;
- end-to-end text generation;
- whole-model reasoning parity;
- sustained RG406V device validation.

## 11. Kernel acceptance tests

For every supported tensor class and layer:
- compare source and decoded blocks;
- compare reference and LCQE matrix outputs;
- report max/mean/RMS error;
- compare layer output and logits;
- test batch boundaries and non-multiple tails;
- test block eviction while references are held;
- test corrupted and truncated blocks;
- test interrupted reads and checkpoint recovery.

A successful block read is not a successful layer. A successful layer is not a successful model generation.
