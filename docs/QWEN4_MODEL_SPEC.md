# Qwen4-35B-A3B: Target Model Specification

**Target:** Qwen/Qwen4-35B-A3B  
**Project device:** Anbernic RG406V (Unisoc T820, Android 13, 8 GB nominal RAM)  
**Official release notice:** 2026-12-04  
**Project scope:** this model only. No smaller substitute model, fallback model family or cloud model is part of the target runtime.

## 1. Why this exact model

Qwen4-35B-A3B is the open-weight Qwen4 model selected for the PocketVPS RG406V research. It has approximately 35B main-model parameters, about 20.5B PLE n-gram embedding parameters and an approximately 2B MTP head. Public descriptions differ on the active-parameter figure: the model card rounds it to about 3B, while the Hugging Face release blog reports about 3.8B. Use 3.8B as the conservative planning figure until the exact released config is independently parsed.

The active parameter count is a compute figure, not the full storage requirement. The complete model inventory must remain available if the goal is to preserve the full model.

## 2. Official architecture summary

| Property | Official model specification |
|---|---:|
| Model type | Causal language model with vision encoder |
| Main language-model parameters | 35B |
| Activated main parameters per token | about 3B |
| Per-layer n-gram embedding (PLE) | about 20.5B |
| MTP head | about 2B |
| Hidden dimension | 2,048 |
| Padded token vocabulary / embedding | 248,320 |
| Transformer layers | 40 |
| Native context length | 1,048,576 tokens |
| MoE experts | 256 routed experts |
| Routed experts activated per token | 8 |
| Shared expert | 1 |
| Expert intermediate dimension | 512 |
| Gated residual branches | 4 |
| Gated residual bottleneck rank | 256 |
| MTP | 1 layer |

The internal tensor inventory used in the RG406V work contains **56,823,261,843 logical elements across 1,466 tensors**. This is the project’s observed source-manifest count; it is not a replacement for the official parameter-count terminology above.

## 3. Repeating 4-layer block

The 40-layer stack repeats ten times:

\[
10\times\left[
3\times(\mathrm{GDN}\rightarrow\mathrm{MoE})
+
1\times(\mathrm{QSA}\rightarrow\mathrm{MoE})
\right].
\]

### Gated DeltaNet (GDN)

- Three linear-attention layers in each four-layer block.
- Recurrent state summarizes prior context instead of storing a conventional full KV cache for every token.
- Official specification: 32 value heads, 16 query/key heads, head dimension 128.
- PocketVPS must preserve recurrent-state update order and state precision during direct compressed execution.

### Qwen Sparse Attention (QSA)

- One sparse-attention layer in each four-layer block.
- 16 query heads and 2 KV heads, head dimension 256.
- Rotary dimension 64.
- Indexer: 4 query heads and 1 shared key head, indexer head dimension 128.
- Tokens are grouped in four-token micro-blocks.
- The indexer selects up to 512 blocks (about 2,048 tokens), plus the current partial block.
- Only QSA layers require the attention KV cache in the hybrid architecture described by the maintainers.

PocketVPS has a small-sequence test where full attention and the grouped QSA path matched with zero observed error. This is a unit-test result, not proof of full 1M-context equivalence. vLLM reports that Qwen4 is trained for an NVFP4 KV cache, about 3.6× smaller than BF16 on supported NVIDIA backends; that GPU-specific format is not assumed to run on the RG406V T820 and must not be copied as a mobile capability.

### Mixture of Experts (MoE)

- 256 routed experts.
- Top-8 routed experts plus one shared expert are selected per token.
- Every layer has an MoE sublayer in the repeating layout.
- The router selection determines which expert regions need to be paged into the hot cache.
- **All experts remain part of the model inventory.** Active-expert execution must never be described as removal of inactive expert weights.

### Gated residual / hyper-connections

- Four residual branches.
- Rank-256 bottleneck gates.
- The official GGUF quantization recipe retains hc_* tensors at BF16 because they are quality-sensitive.
- PocketVPS should preserve these tensors at BF16/high precision until its own held-out tests justify a change.

### Per-layer n-gram embedding (PLE)

- A large table of hashed bigram/trigram embeddings, used at layer 2.
- Approximately 10,000,000 table entries and approximately 20.5B parameters.
- The table is a major storage burden and must be addressed through block indexing, memory mapping and on-demand reads rather than assuming the full table fits in RAM.
- The 36-token project test resolved 576 PLE addresses and matched the reference lookup for that test.

### Multi-Token Prediction (MTP)

- One additional MTP layer.
- The official GGUF release publishes MTP sidecar variants for speculative decoding.
- MTP is not required to establish base-model correctness. First complete the standard forward path, final norm, LM head and token generation; integrate MTP only after that baseline is stable.

## 4. Implications for RG406V

The official community GGUF Q4_K_M build is approximately 36.0 GB on disk and approximately 21.9 GB resident in its documented environment. This exceeds the RG406V’s nominal 8 GB RAM, before Android and service overhead.

Therefore a conventional “load the entire quantized model into RAM” approach is not the project design.

The RG406V path requires:
1. Complete tensor and expert address mapping.
2. Weight storage in compressed blocks.
3. Direct reads and matrix operations on compressed blocks, without expanding the whole model.
4. A bounded hot-block/expert cache.
5. PLE offload and indexed on-demand access.
6. Strict RAM reserve for Android and the persistent service.
7. Quality checks against the original Qwen4 reference.

The fact that only about 3–3.8B main parameters are active per token does not make the full 35B + PLE + MTP storage disappear.

## 5. Multimodal scope

Qwen4-35B-A3B is documented as accepting native text, image and video inputs through its vision-enabled model stack. The ViT encodes images as 16×16 patches, merges 2×2 spatial patches into visual tokens, and processes video at a documented 2 frames per second with consecutive sampled frames paired. The public BF16 mmproj reference is about 903 MB. The current RG406V project evidence is for the text forward path, tokenizer, PLE, GDN, QSA and MoE execution. The vision encoder, multimodal projector and image/video preprocessing path have not yet been integrated or validated on RG406V. They must remain part of the source model inventory if full multimodal preservation is a project goal; they are not to be silently dropped.

## 6. Project tokenizer and generation requirements

- The project has verified the Qwen4 BPE vocabulary size of 248,320.
- Generation must not impose an artificial response-token cap: n_predict=-1 and reasoning_budget=-1 are the selected operating requirements.
- The native model context is 1,048,576 tokens, but the RG406V cannot be assumed to hold that context in memory. The runtime must admit context based on measured KV/recurrent state, PLE access and RAM budget; it must not silently claim 1M context on this device.

Qwen4 is published under Apache-2.0 according to the Hugging Face release blog. The current project uses the open-weight model only; model card, configuration and tokenizer revision must still be pinned for every benchmark.

## 7. Official references

- Model: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Official project: https://github.com/QwenLM/Qwen4
- vLLM architecture explanation: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- Official GGUF quantized reference: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
