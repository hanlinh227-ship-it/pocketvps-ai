# PocketVPS Distillation Experiments

This directory contains experimental training utilities. It does not contain model weights or datasets.

## First supported path: TRL GKD

The script train_gkd.py wraps Hugging Face TRL's experimental GKDTrainer. It expects a student and teacher that share the exact tokenizer vocabulary and token-ID mapping.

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

## JSONL format

Each line is one conversation:

~~~
{"messages":[{"role":"user","content":"Explain why a lower weight bit-width can increase quantization error."},{"role":"assistant","content":"A lower bit-width provides fewer representable levels, so rounding and clipping errors generally increase unless the quantizer and model are adapted."}]}
~~~

Use only approved, licensed training examples. Keep training and validation sets disjoint. Never use private user conversations as public training data.

## Tokenizer compatibility

Token-level GKD compares teacher and student token distributions directly. The script rejects different tokenizer vocabularies. If teacher and student tokenizers differ, use teacher-generated text as sequence-level supervised data with a suitable SFT trainer instead of pretending the token IDs align.

## Training is not mobile inference

Distillation needs backpropagation and two model forwards. Train on a capable PC or authorized training environment. Deploy the resulting student to a phone only after quality and device benchmarks pass.

See [Knowledge Distillation research](../../docs/KNOWLEDGE_DISTILLATION.md).
