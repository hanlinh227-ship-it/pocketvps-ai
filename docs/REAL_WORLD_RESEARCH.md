# Real-World Qwen4 Research and RG406V Integration Evidence

**Research snapshot:** 2026-12-05  
**Scope:** Qwen4-35B-A3B compression and execution on Anbernic RG406V only.

## 1. Official Qwen4 architecture

The Qwen Team announced Qwen4-35B-A3B availability on 2026-12-04. The official model card describes:
- 35B main parameters with about 3.8B active parameters per token in the Hugging Face release blog (the model card rounds this to about 3B);
- about 20.5B per-layer n-gram embedding parameters;
- about 2B MTP parameters;
- 40 layers, 10 repeats of three GDN layers and one QSA layer;
- 256 routed experts, top-8 plus one shared expert;
- four gated residual branches and rank-256 gates;
- 248,320 padded vocabulary entries;
- native 1,048,576-token context.

Official sources:
- https://github.com/QwenLM/Qwen4
- https://huggingface.co/Qwen/Qwen4-35B-A3B
- https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b

## 2. Official/community GGUF quantization baseline

The ggml-org Qwen4-35B-A3B GGUF model card publishes the following sizes:

| Format | File size | Documented resident memory |
|---|---:|---:|
| BF16 | 111.1 GB | 70.1 GB |
| Q8_0 | 59.4 GB | 37.6 GB |
| Q6_K | 51.0 GB | 29.2 GB |
| Q4_K_M | 36.0 GB | 21.9 GB |

The standard Q4_K_M reference is still much larger than RG406V RAM. The model card describes llama.cpp lazy-mode on-demand reads for the PLE tensor: about 14.1 GB in Q4_K_M and about 21.8 GB in Q6_K/Q8_0. Even with that host-memory optimization, the documented Q4_K_M resident requirement remains about 21.9 GB, well beyond RG406V. This is the reason PocketVPS is researching block-addressed direct compressed execution rather than conventional whole-model loading.

The model card reports:
- Q4_K_M uses an importance matrix;
- the per-layer token embedding tensor is kept at Q5_0;
- hc_*, ssm_beta, ssm_alpha and ple_conv1d are retained at BF16;
- retaining those sensitive tensors at BF16 reduces KL divergence by about 25–29% for less than 1% storage overhead;
- reported KL divergence against BF16: Q8_0 0.0359, Q6_K 0.0479, Q4_K_M 0.1252;
- reported top-token agreement: Q8_0 94.0%, Q6_K 92.9%, Q4_K_M 87.9%.

These are published reference results, not PocketVPS results. KL and top-token agreement are not a complete measure of reasoning quality. The same repository also publishes a BF16 vision mmproj sidecar of about 903 MB and optional MTP sidecars (about 1.29 GB Q4_K_M, 2.02 GB Q8_0 and 3.76 GB BF16); these additional files must be counted if RG406V is expected to preserve vision and speculative decoding.

Source: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF

## 3. Qwen4 architecture implications for compression

### PLE is a storage problem, not just a cache setting

The PLE table contains about 20.5B parameters. The reference GGUF documentation describes lazy/on-demand loading for the per-layer token embedding tensor. PocketVPS extends this idea through its own tensor-address map, indexed PLE regions and bounded cache. The 36-token project test resolved 576 PLE addresses and matched the reference lookup; full-table coverage is still incomplete.

### MoE active count is not total storage

Only eight routed experts plus one shared expert are selected per token, but all 256 routed expert identities remain part of the model. The correct edge strategy is expert paging, not deleting inactive expert weights.

### GDN and QSA have different state costs

The hybrid architecture uses GDN recurrent state in three layers per four-layer block and QSA sparse attention in the fourth. Only QSA layers require the conventional attention KV cache in the documented architecture. PocketVPS tests must preserve GDN recurrent updates and QSA block selection independently.

### Gated residual tensors are sensitive

The public Q4 recipe keeps hc_* at BF16. PocketVPS should use this as a conservative reference policy before attempting lower precision on these tensors.

## 4. llama.cpp as the reference baseline

The Qwen Team lists llama.cpp as a supported local inference path for Qwen4. llama.cpp provides:
- GGUF conversion and quantization;
- importance-matrix calibration;
- per-tensor quantization overrides;
- target bits-per-weight and target-size search;
- bounded quantization buffers;
- Android ARM64 builds and a rootless Termux path.

References:
- https://github.com/ggml-org/llama.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md
- https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize
- https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix

PocketVPS uses llama.cpp/GGUF as a reference baseline. The project's distinguishing work is the Qwen4-specific tensor/expert map, LCQPK12/LCQEX18 compressed storage, Rust direct-block execution and RG406V service integration.

## 5. PocketVPS evidence recovered from 2026-12-05 sessions

- 1,466 source tensors and 56,823,261,843 logical elements mapped.
- Latest recovered coverage: 26.59%.
- Latest recovered forward execution: 18/40 layers.
- V20 partial forward: 96/96 expert selections matched, maximum tested layer error 0.883%, 48.06% weight reduction in that tested scope.
- A 36-token prompt test: layer-0 prefill succeeded; 102 unique experts and 114 expert regions were reported; 576 PLE addresses were resolved.
- QSA and GDN short tests reported zero observed difference against their reference paths.
- Full 40-layer forward and end-to-end generation remain incomplete.

The full progress timeline and limitations are in PROJECT_STATE_2026-12-05.md.

## 6. What this research does not claim

- The public Q4_K_M model is not small enough to load conventionally into RG406V RAM.
- The public Q4 metrics do not prove zero reasoning loss.
- Qwen4's 3B active-parameter count does not mean only 3B parameters need to be stored.
- A 100% address map does not prove that every tensor is correctly decoded.
- Short QSA/GDN/PLE tests do not prove long-context or full-model parity.
- PocketVPS has not yet demonstrated complete Qwen4 text generation on RG406V.

## 7. Integration priority

1. Finish the LCQPK12/LCQEX18 byte-level codec specification from the actual source.
2. Reach 100% compressed tensor and logical-element coverage.
3. Complete the 40-layer direct compressed forward path.
4. Complete final norm, LM head, logits, sampling, EOS and streaming.
5. Compare against BF16 Qwen4 on fixed Vietnamese/English reasoning and coding tests.
6. Only then lower bit widths further and publish the minimum precision that passes the quality gates.
7. Validate sustained RG406V memory, I/O, thermal, battery and restart behavior.
