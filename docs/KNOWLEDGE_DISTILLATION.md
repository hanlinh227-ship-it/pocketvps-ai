# Knowledge Distillation for PocketVPS AI

**Research snapshot:** 2026-12-05  
**Status:** research specification plus an experimental training wrapper using Hugging Face TRL GKD. A PocketVPS-trained student checkpoint has not yet been produced or benchmarked.

## 1. Objective

Knowledge distillation (KD) transfers useful behavior from a larger teacher model into a smaller student model. The goal is not to copy the teacher's weights. The student is trained to approximate selected teacher behavior while using a smaller architecture and fewer inference resources.

For PocketVPS, KD complements quantization:

- **Distillation** changes what the student has learned and can reduce the architecture/parameter budget.
- **Quantization** changes the numerical representation of the selected model's weights and caches.
- **Runtime optimization** changes how the model is loaded and executed on the device.

These methods can be combined, but their quality and performance effects must be measured separately.

## 2. Distillation families

### 2.1 Response / sequence-level KD

The teacher generates a response for each training prompt. The student is then fine-tuned on the teacher-generated response as a target sequence.

Advantages:
- works with different teacher and student tokenizers;
- easy to store and replay as a local JSONL dataset;
- can transfer instruction-following style, reasoning examples, coding patterns and domain knowledge.

Limitations:
- the student learns only from the teacher's sampled outputs, not the teacher's full token probability distribution;
- poor teacher responses become training targets unless filtered;
- teacher-generated text is not a proof of correctness.

This is a strong first path for using a reasoning teacher such as DeepSeek-R1 to create an approved dataset for a smaller student.

### 2.2 Token-level logit KD

When teacher and student share the exact tokenizer and token-ID mapping, compare their next-token distributions.

For teacher logits \(z_T\), student logits \(z_S\), and temperature \(\tau\):

\[
p_T^{(\tau)}=\operatorname{softmax}(z_T/\tau),
\qquad
p_S^{(\tau)}=\operatorname{softmax}(z_S/\tau).
\]

The forward-KL objective is:

\[
\mathcal{L}_{KD}
=\tau^2\sum_{t\in\mathcal{M}}
D_{KL}\left(p_T^{(\tau)}(\cdot\mid x_{<t})
\parallel p_S^{(\tau)}(\cdot\mid x_{<t})\right),
\]

where \(\mathcal{M}\) is the valid response-token mask. The \(\tau^2\) factor compensates for the scale change introduced by temperature.

A common combined objective is:

\[
\mathcal{L}
=\alpha\mathcal{L}_{KD}
+(1-\alpha)\mathcal{L}_{CE},
\]

where \(\mathcal{L}_{CE}\) is the supervised next-token cross-entropy on approved target text.

**Hard requirement:** direct token-level KL is only meaningful when token IDs have the same meaning for both models. Matching vocabulary sizes alone is insufficient; verify the tokenizer vocabulary and ID mapping. When tokenizers differ, use sequence-level text targets or a documented alignment method instead.

### 2.3 Generalized Knowledge Distillation (GKD) and on-policy KD

Teacher-forced KD trains the student on sequences that may differ from what the student generates at inference time. This creates a distribution mismatch.

GKD addresses this by mixing teacher-provided sequences with student-generated sequences. The teacher evaluates the student-generated prefixes and supplies token-level feedback. This makes the training distribution closer to the student's own inference distribution.

The current Hugging Face TRL implementation exposes:
- lambda (lmbda): fraction/probability of student-generated on-policy data. At 0, training is supervised/off-policy; at 1, training is on-policy.
- seq_kd: sequence-level KD using teacher-generated outputs.
- beta: generalized Jensen-Shannon interpolation. In the documented TRL convention, beta=0 is forward KL and beta=1 is inverse/reverse KL.
- temperature: sampling temperature.
- max_new_tokens: completion length.

A generalized JSD form consistent with those endpoints is:

\[
m_\beta=\beta p_T+(1-\beta)p_S,
\]

\[
D_{\mathrm{GJS},\beta}
=(1-\beta)D_{KL}(p_T\parallel m_\beta)
+\beta D_{KL}(p_S\parallel m_\beta).
\]

At beta=0, this becomes \(D_{KL}(p_T\parallel p_S)\); at beta=1, this becomes \(D_{KL}(p_S\parallel p_T)\).

GKD can be more expensive than offline sequence KD because the teacher must score student-generated sequences during training. Use it after the data-only baseline has been measured.

### 2.4 Hidden-state and attention distillation

Intermediate representations can transfer more than final output text.

For selected teacher layer j(i) aligned with student layer i, a hidden-state loss can be:

\[
\mathcal{L}_{hidden}
=\sum_i\frac{1}{|\mathcal{M}|}
\sum_{t\in\mathcal{M}}
\left\|P_i h^S_{i,t}-h^T_{j(i),t}\right\|_2^2.
\]

\(P_i\) is a learned projection when hidden dimensions differ. Layer alignment may use uniform depth mapping or architecture-specific correspondence.

Attention-map transfer can be defined as:

\[
\mathcal{L}_{attn}
=\sum_i D_{KL}(A^T_{j(i)}\parallel A^S_i).
\]

These losses require compatible model internals and can consume substantial memory. They are optional research tracks, not prerequisites for a useful first student.

### 2.5 Reasoning distillation

Reasoning distillation transfers worked examples, decompositions, verification patterns and final answers from a capable teacher to a smaller student.

The DeepSeek-R1 release provides a concrete public example: its maintainers describe using reasoning data generated by DeepSeek-R1 to fine-tune dense Qwen and Llama models, and publish distilled checkpoints at 1.5B, 7B, 8B, 14B, 32B and 70B sizes.

PocketVPS should treat these checkpoints as **existing distilled baselines**. They are not models trained by PocketVPS. A new PocketVPS experiment should compare a base student against an existing distilled student and a student distilled from an approved teacher-generated dataset.

For public data, store the prompt, teacher output, final answer, verification result, source, model revision and licence/provenance. Do not assume every teacher-generated reasoning trace is correct. Use task-specific verifiers, answer checks, code execution in a sandbox, or human review where appropriate. Avoid publishing private chain-of-thought or user conversations.

### 2.6 Quantization-aware distillation

After selecting a student architecture, the student can be trained with quantization effects included.

One conceptual objective is:

\[
\mathcal{L}_{QKD}
=\alpha D_{KL}(p_T\parallel p_{S,Q})
+(1-\alpha)\mathcal{L}_{CE},
\]

where \(p_{S,Q}\) is the student distribution under a quantized or fake-quantized forward pass.

A practical comparison should include:
1. train student in BF16/FP16, then quantize;
2. quantization-aware or fake-quantized student training;
3. KD on the quantized student, if the training stack supports the chosen quantizers.

Do not assume QAT is automatically better. It adds training complexity and should be retained only if held-out quality improves enough to justify the cost.

## 3. Evidence from working research

### 3.1 Hugging Face TRL GKD

The TRL documentation and implementation provide an executable GKDTrainer and GKDConfig under trl.experimental.gkd. The documented API accepts a student, teacher, chat-message dataset and GKD parameters.

The repository includes an experimental PocketVPS wrapper at research/distillation/train_gkd.py. It uses the upstream trainer rather than claiming to have reimplemented GKD. For different-tokenizer teachers, the repository also includes a local teacher-response generator and a sequence-level SFT path.

- Guide: https://github.com/huggingface/trl/blob/main/docs/source/gkd_trainer.md
- Trainer: https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_trainer.py
- Config: https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_config.py
- Paper: https://arxiv.org/abs/2306.13649

The TRL API is marked experimental; pin and record the exact TRL/Transformers versions used for every run.

### 3.2 DeepSeek-R1 distilled models

The DeepSeek-R1 maintainers describe fine-tuning dense models using reasoning data generated by DeepSeek-R1. Public distilled model sizes include Qwen-based 1.5B, 7B, 14B and 32B variants and Llama-based 8B and 70B variants.

- Official repository: https://github.com/deepseek-ai/DeepSeek-R1
- Paper: https://arxiv.org/abs/2501.12948
- Distilled model collection: https://huggingface.co/deepseek-ai

Use these as a benchmark family, subject to the actual model card, licence, tokenizer and hardware requirements.

### 3.3 Earlier distillation foundations

- Hinton et al., *Distilling the Knowledge in a Neural Network*: https://arxiv.org/abs/1503.02531
- DistilBERT: https://arxiv.org/abs/1910.01108
- TinyBERT: https://arxiv.org/abs/1909.10351
- MiniLM: https://arxiv.org/abs/2002.10957
- MiniLLM: https://arxiv.org/abs/2306.08543
- GKD: https://arxiv.org/abs/2306.13649

DistilBERT, TinyBERT and MiniLM demonstrate representation/attention transfer in encoder-style models. Their exact recipes should not be copied blindly into decoder-only causal LLMs; use architecture-appropriate objectives.

## 4. PocketVPS experimental design

### Experiment A — Existing distilled baseline

Compare:
- base Qwen2.5-1.5B-Instruct;
- DeepSeek-R1-Distill-Qwen-1.5B;
- a same-family Qwen student trained with TRL GKD from a larger Qwen teacher, if hardware permits.

The first two are public model checkpoints, not PocketVPS training results.

### Experiment B — Offline sequence KD

Use research/distillation/generate_teacher_data.py to call a local OpenAI-compatible teacher endpoint. The generator defaults to loopback, records prompt hashes and model provenance, supports resume, and requires explicit opt-in plus HTTPS for remote endpoints. Then use research/distillation/train_sequence_kd.py, which applies TRL SFTTrainer to teacher-generated prompt/completion pairs using the student's tokenizer.

1. Select an approved teacher and a task-balanced prompt set.
2. Generate teacher answers offline.
3. Validate answers and remove duplicates, malformed outputs and low-quality examples.
4. Store ChatML JSONL with provenance and licence metadata.
5. Fine-tune the student using supervised fine-tuning.
6. Compare the student against the base model on a held-out set.

This is the lowest-complexity way to test whether teacher outputs transfer useful behavior.

### Experiment C — Token-level KD

Use a teacher/student pair from the same model family with the exact same tokenizer. Start with forward KL, then test temperature and alpha. Do not use logits from models with incompatible token IDs.

### Experiment D — On-policy GKD

Use TRL GKDTrainer. Start with a small on-policy fraction and compare against the offline baseline. Sweep:
- lmbda: 0.0, 0.25, 0.5, 0.75, 1.0;
- beta: 0.0, 0.5, 1.0;
- temperature: 0.7, 0.9, 1.0;
- sequence length and max-new-token limits.

This is a research matrix, not a claim that every combination is optimal. Select based on held-out results and compute budget.

### Experiment E — Distillation plus quantization

For the best student:
- save a BF16/FP16 reference checkpoint;
- quantize to Q8, Q6, Q5 and Q4 where supported;
- compare file size, memory, latency, perplexity and task scores;
- optionally investigate quantization-aware KD if post-quantization quality loss is material.

### Experiment F — Mobile deployment

Only after a candidate passes quality tests:
- convert/export it to a supported runtime format;
- run on an ARM64 PC/phone first;
- deploy to RG406V only if the exact architecture/backend is supported;
- measure load time, first token, sustained tokens/s, peak RAM, temperature, battery drain and process survival.

## 5. Teacher and student selection

A teacher should be stronger on the tasks the student must perform, not merely larger. The student should use a compatible tokenizer for token-level GKD, or sequence-level text supervision if tokenizers differ.

Suggested roles:
- reasoning teacher: a permitted reasoning model with verified outputs;
- coding teacher: a code-capable model with tests or executable verification;
- instruction teacher: a reliable instruction model;
- student: a compact dense model whose tokenizer and architecture are supported by the selected trainer/runtime.

Do not combine incompatible model licences or redistribute teacher/student weights without permission.

## 6. Training versus mobile inference

Knowledge distillation is a training process. It requires a teacher forward pass, a student forward pass and student backpropagation. This is generally much more demanding than inference.

**The RG406V should initially be a deployment and inference target, not the primary training workstation.** Run distillation on a capable PC or another authorized training environment, then export the student to a mobile-friendly format. A phone may perform small adapter experiments only if memory, thermals and training runtime are demonstrated to support them.

No paid cloud service is required by the design; however, large teacher/student training may require substantial compute. Free access to compute is not guaranteed.

## 7. Quality gates

A distilled student is accepted only if it is compared against:
1. the original student before distillation;
2. the teacher, as a reference ceiling;
3. the same student after quantization;
4. optionally an existing public distilled checkpoint.

Measure:
- held-out perplexity;
- task accuracy/pass@1 for math and coding;
- instruction-following and format adherence;
- multilingual quality;
- hallucination/error rate on verifiable questions;
- output length and repetition;
- latency, peak RAM, energy and thermal stability.

Use separate calibration, training, validation and held-out test sets. Report confidence intervals or repeated-run variation where sampling is involved. A lower perplexity alone does not prove better reasoning.

## 8. Release manifest

Each distilled checkpoint must include:
- teacher model ID, revision and licence;
- student base model ID, revision and licence;
- tokenizer ID and exact vocabulary compatibility result;
- training method and trainer version;
- dataset sources, hashes, licences and filtering policy;
- hyperparameters, seed, hardware and training duration;
- adapter/full-checkpoint status;
- evaluation metrics before and after distillation;
- quantization method and post-quantization metrics;
- model file hashes.

Never commit private prompts, API keys, personal data or model weights to this source repository.

## 9. Release status vocabulary

- **RESEARCHED:** literature and working external implementation reviewed.
- **IMPLEMENTED:** a PocketVPS script or tool exists.
- **TRAINED:** a checkpoint was actually produced, with provenance.
- **QUALITY-VALIDATED:** held-out quality gates passed.
- **QUANTIZED:** a supported quantized artifact was produced.
- **DEVICE-VALIDATED:** the exact artifact passed sustained tests on a named device.

A script existing is not the same as a model being trained. A trained model is not automatically quality-validated or mobile-ready.


## 10. PocketVPS implementation status

| Path | Function | Status |
|---|---|---|
| research/distillation/generate_teacher_data.py | Generate teacher responses from a local OpenAI-compatible endpoint; record hashes/provenance; resume safely | Implemented utility; not run against a real teacher in this project |
| research/distillation/train_sequence_kd.py | Train the student with TRL SFTTrainer on teacher-generated prompt/completion text | Experimental wrapper; no checkpoint produced |
| research/distillation/train_gkd.py | Train with upstream TRL GKDTrainer and same-tokenizer validation | Experimental wrapper; no checkpoint produced |
| research/distillation/losses.py | Masked forward-KL, reverse-KL and generalized-JSD reference losses | Implemented reference functions; PyTorch tests require the optional dependency |
| tests/test_distillation_data.py | Validate JSONL parsing, tokenizer guards and local/remote endpoint policy | Added |
| tests/test_distillation_losses.py | Numerical tests for the PyTorch loss functions | Added; skipped automatically if PyTorch is unavailable |

The current verification environment did not have PyTorch installed. Python syntax checks and non-PyTorch data/CLI tests pass, but the tensor-loss tests were skipped. No teacher model was loaded, no student training was run, and no checkpoint or quality improvement is claimed.

