# LCQPK12 / LCQEX18 — Current Project Codec Status

**Target model:** Qwen4-35B-A3B  
**Target device:** RG406V  
**Status:** names and partial use are confirmed in the project history; the complete byte-level public format specification has not yet been recovered into this repository.

## 1. What is established

- LCQPK12 and LCQEX18 are the names used by the current Qwen4 compression work.
- The project uses a Rust path to read compressed weight regions directly and perform blockwise operations without expanding the entire model into RAM.
- The model address map covers 1,466 source tensors and 56,823,261,843 logical elements.
- The working sessions report automated download/compress/verify/address-map processing, checkpoint/resume, SHA/integrity checks and on-demand region loading.
- Expert weight tests were performed at 4-bit and 6-bit in an earlier LCQE experiment.
- Partial Qwen4 forward execution and expert-routing comparisons have been exercised.

## 2. What this file does not invent

The recovered project conversations do **not** contain enough exact implementation detail to responsibly publish:
- the precise LCQPK12 bitstream header and field layout;
- the precise LCQEX18 expert-block header and field layout;
- whether the suffixes 12 and 18 denote version, packing width, block size or another internal identifier;
- the exact scale/zero-point encoding, rounding rule, group size and alignment for each codec;
- the exact decoder pseudocode and versioned compatibility guarantees.

These details must be extracted from the actual encoder/decoder source before xAI or external contributors can reproduce the codec. This repository will not guess what the names mean.

## 3. Required public codec specification

The implementation owner should publish the following for each codec:

1. Magic bytes and format version.
2. Tensor ID, expert ID and logical tensor shape.
3. Block size and logical element range.
4. Quantization type and signed code range.
5. Scale, zero-point and metadata representation.
6. Packing order, endianness, padding and alignment.
7. Offset index and random-access procedure.
8. Decoder equation and exact rounding/clipping behavior.
9. Checksum/hash algorithm and corruption handling.
10. Backward compatibility and migration policy.
11. Test vectors containing source values, encoded bytes and decoded values.
12. Rust encoder/decoder implementation commit and test command.

## 4. Required numerical evidence

For each supported tensor class, report:
- source precision and compressed precision;
- input/output block size;
- storage reduction including metadata;
- maximum, mean and RMS reconstruction error;
- matrix multiplication output error;
- activation-weighted output error;
- logits KL divergence and top-1 agreement after the layer;
- latency and peak memory on the RG406V.

A format is not “lossless” because its address map is complete. Coverage and numerical fidelity are separate properties.

## 5. Next step

Extract the exact LCQPK12/LCQEX18 encoder and decoder implementation from the active Rust project, add deterministic test vectors, then link the code and commit hash here. Only after that can the format be called independently reproducible.
