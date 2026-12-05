# PocketVPS Distillation Experiments

This directory contains experimental training utilities. It does not contain model weights or datasets.

PocketVPS provides two distinct training paths:

1. **Sequence-level KD:** generate teacher responses, then train the student with supervised fine-tuning. Teacher and student tokenizers may differ because the student tokenizes the teacher's text using its own tokenizer.
2. **Token-level/on-policy GKD:** use Hugging Face TRL GKDTrainer to compare teacher and student distributions. The student and teacher must use the exact same token-to-ID mapping.

## A. Generate teacher responses locally

Start a local OpenAI-compatible teacher endpoint, for example a llama.cpp server. The default generator endpoint is loopback-only:

~~~
python research/distillation/generate_teacher_data.py \
  --input-jsonl examples/distillation/prompts.example.jsonl \
  --output-jsonl ./private-data/teacher-responses.jsonl \
  --base-url http://127.0.0.1:8080/v1 \
  --model local-teacher-model \
  --temperature 0.2 \
  --max-tokens 1024 \
  --resume
~~~

Input records may contain a prompt string or a messages array. The generator stores the teacher response and provenance metadata, but never stores the API key. Remote HTTPS endpoints require the explicit --allow-remote flag. Do not send private conversations or sensitive data to a remote teacher unless you explicitly intend to disclose them to that provider.

## B. Sequence-level KD (supports different tokenizers)

This path uses teacher-generated text as the completion target. It is the preferred path when the teacher and student use different tokenizers, such as a DeepSeek reasoning teacher and a Qwen student.

~~~
python research/distillation/train_sequence_kd.py \
  --student-model Qwen/Qwen2.5-1.5B-Instruct \
  --train-jsonl ./private-data/teacher-responses.jsonl \
  --eval-jsonl examples/distillation/validation.example.jsonl \
  --output-dir ./runs/pocketvps-qwen15b-seqkd \
  --max-length 2048 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --epochs 1 \
  --bf16
~~~

The script splits the final assistant message into the supervised completion. TRL SFTTrainer tokenizes the prompt and completion with the student's tokenizer. This is supervised fine-tuning on teacher text; it does not use teacher logits.

## C. Token-level / on-policy TRL GKD

Install in a dedicated training environment:

~~~
python -m pip install torch transformers datasets accelerate trl peft
~~~

Check that the installed TRL exposes:

~~~
python -c "from trl.experimental.gkd import GKDConfig, GKDTrainer; print('GKD available')"
~~~

Example command using two models from the same Qwen2.5 family:

~~~
python research/distillation/train_gkd.py \
  --student-model Qwen/Qwen2.5-1.5B-Instruct \
  --teacher-model Qwen/Qwen2.5-7B-Instruct \
  --train-jsonl examples/distillation/train.example.jsonl \
  --eval-jsonl examples/distillation/validation.example.jsonl \
  --output-dir ./runs/pocketvps-qwen15b-gkd \
  --lmbda 0.25 \
  --beta 0.0 \
  --temperature 0.9 \
  --max-length 2048 \
  --max-new-tokens 256 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --epochs 1 \
  --bf16
~~~

The command is a starting recipe, not a validated optimal configuration. Check hardware memory before loading the teacher and student. Remove --bf16 if the training hardware does not support BF16; use --fp16 only when the selected backend supports it reliably.

## D. JSONL format

Each line is one conversation:

~~~
{"messages":[{"role":"user","content":"Explain why a lower weight bit-width can increase quantization error."},{"role":"assistant","content":"A lower bit-width provides fewer representable levels, so rounding and clipping errors generally increase unless the quantizer and model are adapted."}]}
~~~

Use only approved, licensed training examples. Keep training and validation sets disjoint. Never use private user conversations as public training data.

## E. Tokenizer compatibility

Token-level GKD compares teacher and student token distributions directly. The GKD script rejects different tokenizer vocabularies and special token IDs. If teacher and student tokenizers differ, use teacher-generated text as sequence-level supervised data with the SFT script instead of pretending the token IDs align.

## F. Training is not mobile inference

Distillation needs teacher inference, student forward/backward passes and optimizer state. Train on a capable PC or authorized training environment. Deploy the resulting student to a phone only after quality and device benchmarks pass.

See [Knowledge Distillation research](../../docs/KNOWLEDGE_DISTILLATION.md).
