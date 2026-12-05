# Qwen4-35B-A3B / RG406V System Architecture

## Scope

This architecture describes one system: the full Qwen4-35B-A3B model running as a local AI VPS on the Anbernic RG406V. It is not a generic multi-model runtime.

## Data path

1. **Model source and manifest**
   - Qwen4-35B-A3B source revision, tokenizer, model configuration and licence.
   - 1,466 source tensors and 56,823,261,843 logical elements in the recovered project inventory.
   - Stable tensor IDs, expert IDs, logical shapes and offsets.

2. **LCQPK12 / LCQEX18 compressed storage**
   - Project-specific packed tensor and expert regions.
   - Checkpointed block processing and integrity verification.
   - Exact byte-level codec specification remains to be published from the encoder/decoder source.

3. **Rust / LCQE execution**
   - Reads compressed blocks by address.
   - Decodes or operates on bounded tiles only.
   - Accumulates matrix operations without expanding the whole model into RAM.
   - Maintains tensor and expert IDs across paging.

4. **Qwen4 layer pipeline**
   - Token embedding and PLE lookup.
   - Four-branch gated residual.
   - Three GDN layers plus one QSA layer per repeated block.
   - MoE routing: top-8 routed experts plus one shared expert.
   - Repeat for all 40 layers.
   - Final norm, LM head, logits and generation.

5. **Memory and device manager**
   - PLE and expert block paging.
   - Bounded hot-block/LRU cache.
   - QSA KV cache and GDN recurrent state.
   - RAM reserve, storage I/O, thermal and battery admission.

6. **Local VPS service**
   - Local authenticated API.
   - Runit/watchdog process supervision.
   - Health and model-readiness endpoints.
   - Task queue and request cancellation.

## Qwen4-specific execution schedule

The official model repeats ten four-layer blocks:

\[
10\times[(GDN+MoE)\times3+(QSA+MoE)].
\]

For each token:
1. resolve token IDs using the verified Qwen4 tokenizer;
2. resolve required PLE n-gram addresses;
3. execute the layer's attention/recurrent operation;
4. compute router scores;
5. page selected expert blocks plus the shared expert;
6. run the expert projections using compressed blocks;
7. apply the gated residual update;
8. continue to the next layer.

All 256 expert identities and the complete PLE source table remain represented even though only selected regions are resident at a given time.

## Current implementation boundary

The latest recovered project state is 26.59% compressed coverage and 18/40 forward layers. Layer-0 prefill succeeded in a 36-token test. The final norm, LM head, full logits path and end-to-end generation are not yet complete.

See:
- PROJECT_STATE_2026-12-05.md
- LCQE_EXECUTION_ENGINE.md
- LCQPK12_LCQEX18_STATUS.md
- RG406V_PROFILE.md
