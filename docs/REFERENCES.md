# Research and Implementation References

The project distinguishes established published methods from its own proposed integration and engineering work.

## Published methods

1. **AWQ — Activation-aware Weight Quantization for LLM Compression and Acceleration.** MLSys 2024. Activation statistics are used to identify salient channels and select equivalent scaling transformations for low-bit weight quantization.
   - Paper: https://arxiv.org/abs/2306.00978
   - MLSys: https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html
   - Project: https://hanlab.mit.edu/projects/awq

2. **GPTQ — Accurate Post-Training Quantization for Generative Pre-trained Transformers.** Approximate second-order information is used to guide one-shot weight quantization.
   - Paper: https://arxiv.org/abs/2210.17323
   - Implementation: https://github.com/IST-DASLab/gptq

3. **SmoothQuant — Accurate and Efficient Post-Training Quantization for Large Language Models.** Uses mathematically equivalent channel scaling to migrate quantization difficulty between activations and weights; W8A8 is the primary focus.
   - Paper: https://arxiv.org/abs/2211.10438
   - PMLR: https://proceedings.mlr.press/v202/xiao23c.html
   - Project: https://github.com/mit-han-lab/smoothquant

## Runtime and calibration

4. **llama.cpp** — local inference runtime and GGUF ecosystem.
   - Repository: https://github.com/ggml-org/llama.cpp

5. **llama.cpp importance matrix (imatrix)** — collects model importance statistics using a calibration text file and can be used during quantization.
   - Documentation: https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md

## How these references are used

- AWQ, GPTQ and SmoothQuant are research baselines, not claims that PocketVPS has reimplemented those algorithms.
- llama.cpp is the initial inference and GGUF integration target.
- The PocketVPS mixed-precision planner, tensor-coverage audit, expert paging policy and resource scheduler are project engineering proposals. They must be benchmarked independently.
- Follow the licence of each implementation, model, tokenizer and dataset. A permissive project-code licence does not grant rights to redistribute model weights.
