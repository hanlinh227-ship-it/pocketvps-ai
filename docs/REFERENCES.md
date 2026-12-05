# References — Qwen4-35B-A3B on RG406V

This repository is focused on one target: Qwen4-35B-A3B running on Anbernic RG406V.

## Official model and architecture

1. **Qwen4 official repository**
   - https://github.com/QwenLM/Qwen4

2. **Qwen4-35B-A3B model card**
   - https://huggingface.co/Qwen/Qwen4-35B-A3B

3. **Qwen4 architecture and vLLM day-0 support**
   - https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b

## Qwen4 quantization baseline

4. **ggml-org Qwen4-35B-A3B GGUF**
   - https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
   - Provides BF16, Q8_0, Q6_K and Q4_K_M sizes, resident-memory estimates, imatrix use, sensitive-tensor precision choices, KL and top-token agreement results.

## Reference runtime and tools

5. **llama.cpp**
   - https://github.com/ggml-org/llama.cpp

6. **llama.cpp Android deployment**
   - https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md

7. **llama.cpp quantizer**
   - https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize

8. **llama.cpp importance matrix**
   - https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix

## How these sources are used

- QwenLM is the source of truth for the target model architecture and official weights.
- The ggml-org GGUF card is a public quantization and memory baseline, not a PocketVPS result.
- llama.cpp is the reference local runtime and Android deployment baseline.
- LCQPK12, LCQEX18 and LCQE are PocketVPS internal work. Their exact codec layout and full-model quality claims must be established from PocketVPS source and tests, not inferred from external papers.


## Ultra-low-bit methods being evaluated for Qwen4

These are external algorithm families to test on Qwen4 tensors. None is claimed to be implemented inside LCQPK12/LCQEX18.

9. **SpQR — Sparse-Quantized Representation for Near-Lossless LLM Weight Compression.** Stores quantized weights plus sparse high-precision outlier corrections; published on LLaMA/Falcon at 3–4 bits.
   - Paper: https://arxiv.org/abs/2306.03078
   - Implementation: https://github.com/Vahe1994/SpQR

10. **QuIP# — Hadamard incoherence and lattice codebooks.** Uses randomized Hadamard transforms and E8 lattice vector codebooks for extreme low-bit weight-only quantization.
    - Paper: https://arxiv.org/abs/2402.04396
    - Implementation: https://github.com/Cornell-RelaxML/quip-sharp

11. **AQLM — Additive Quantization of Language Models.** Represents groups of weights as sums of vector codebook entries; published 2-bit and 1-bit research configurations exist, but Qwen4 and ARM compatibility must be verified.
    - Paper: https://arxiv.org/abs/2401.06118
    - Implementation: https://github.com/Vahe1994/AQLM
    - Transformers docs: https://huggingface.co/docs/transformers/main/quantization/aqlm

12. **HQQ — Half-Quadratic Quantization.** The Transformers documentation lists 1/2/3/4/8-bit options; documented hardware support is CUDA/XPU, so this is not assumed to run on the RG406V.
    - Documentation: https://huggingface.co/docs/transformers/main/quantization/hqq

13. **KIVI — Asymmetric 2-bit KV-cache quantization.** Quantizes keys per-channel and values per-token; candidate only for Qwen4 QSA KV cache, not the GDN recurrent state.
    - Paper: https://arxiv.org/abs/2402.02750
    - Implementation: https://github.com/jy-yuan/KIVI

## Compatibility policy

Published results on LLaMA, Falcon, Mistral or GPU-only hardware are not Qwen4/RG406V results. Every method must be adapted to Qwen4 tensor layouts, router/expert structure, PLE, GDN/QSA state and ARM64 execution, then compared against the Qwen4 BF16 reference.
