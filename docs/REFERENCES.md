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
