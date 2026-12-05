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


## Knowledge distillation

6. **Hinton et al. — Distilling the Knowledge in a Neural Network.** Foundational teacher/student soft-target distillation.
   - Paper: https://arxiv.org/abs/1503.02531

7. **DistilBERT — A distilled version of BERT.** Encoder-model distillation using language-modeling and representation objectives.
   - Paper: https://arxiv.org/abs/1910.01108

8. **TinyBERT — Distilling BERT for Natural Language Understanding.** Uses embedding, hidden-state, attention and prediction-level transfer for encoder models.
   - Paper: https://arxiv.org/abs/1909.10351

9. **MiniLM — Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.**
   - Paper: https://arxiv.org/abs/2002.10957

10. **MiniLLM — Knowledge Distillation of Large Language Models.** Studies reverse-KL-oriented distillation for autoregressive language models.
    - Paper: https://arxiv.org/abs/2306.08543

11. **GKD — On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes.**
    - Paper: https://arxiv.org/abs/2306.13649
    - TRL guide: https://github.com/huggingface/trl/blob/main/docs/source/gkd_trainer.md
    - TRL implementation: https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_trainer.py

12. **TRL SFTTrainer.** Supervised sequence-level training on standard or conversational prompt/completion datasets.
    - Guide: https://github.com/huggingface/trl/blob/main/docs/source/sft_trainer.md
    - Source: https://github.com/huggingface/trl/blob/main/trl/trainer/sft_trainer.py

13. **DeepSeek-R1.** The maintainers describe reasoning-data distillation into smaller dense Qwen and Llama models.
    - Paper: https://arxiv.org/abs/2501.12948
    - Repository: https://github.com/deepseek-ai/DeepSeek-R1

## How distillation references are used

- The TRL GKD implementation is used through an experimental wrapper; PocketVPS does not claim to have independently reimplemented GKD.
- DeepSeek-R1 distilled checkpoints are external baselines, not PocketVPS-trained models.
- DistilBERT, TinyBERT and MiniLM are encoder-focused foundations. Their layer/attention losses require architecture-aware adaptation before use on decoder-only LLMs.
- A trained checkpoint is not assumed to preserve teacher quality. Every student must pass held-out task, language, safety and device benchmarks.
