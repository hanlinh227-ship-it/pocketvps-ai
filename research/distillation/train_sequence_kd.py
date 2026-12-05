#!/usr/bin/env python3
"""Train a student on teacher-generated text using TRL sequence-level SFT.

Unlike token-level GKD, this route supports different teacher/student tokenizers
because the student tokenizes the generated teacher text with its own tokenizer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load_prompt_completion(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            messages = item.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_number}: messages must contain prompt and completion")
            last = messages[-1]
            if not isinstance(last, dict) or last.get("role") != "assistant":
                raise ValueError(f"{path}:{line_number}: final message must be an assistant teacher response")
            prompt = messages[:-1]
            if not any(isinstance(m, dict) and m.get("role") == "user" for m in prompt):
                raise ValueError(f"{path}:{line_number}: prompt must contain a user message")
            for index, message in enumerate(messages):
                if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}:
                    raise ValueError(f"{path}:{line_number}: invalid message object at index {index}")
                if not isinstance(message.get("content"), str) or not message["content"].strip():
                    raise ValueError(f"{path}:{line_number}: empty message content at index {index}")
            rows.append({"prompt": prompt, "completion": [last]})
    if not rows:
        raise ValueError(f"{path}: no usable teacher responses found")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a compact student on teacher-generated response data"
    )
    parser.add_argument("--student-model", required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    args = parser.parse_args()
    if args.max_length <= 1 or args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        parser.error("max-length must exceed 1 and batch/gradient-accumulation values must be positive")
    if args.bf16 and args.fp16:
        parser.error("choose at most one of --bf16 and --fp16")
    return args


def main() -> int:
    args = parse_args()
    try:
        train_rows = load_prompt_completion(args.train_jsonl)
        eval_rows = load_prompt_completion(args.eval_jsonl) if args.eval_jsonl else None
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        print(
            "Missing optional SFT dependency. Install research/distillation/requirements.txt "
            f"in a dedicated training environment. Details: {exc}",
            file=sys.stderr,
        )
        return 2
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    tokenizer = AutoTokenizer.from_pretrained(
        args.student_model, trust_remote_code=args.trust_remote_code
    )
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            "Student tokenizer has no chat template. Use a chat/instruct model or configure a compatible template."
        )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Student tokenizer has no pad or EOS token.")
        tokenizer.pad_token = tokenizer.eos_token

    load_dtype: Any = "auto"
    if args.bf16:
        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            raise ValueError("The selected CUDA device does not report BF16 support.")
        load_dtype = torch.bfloat16
    elif args.fp16:
        load_dtype = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        torch_dtype=load_dtype,
        trust_remote_code=args.trust_remote_code,
    )
    if args.gradient_checkpointing:
        model.config.use_cache = False

    peft_config = None
    if args.lora:
        try:
            from peft import LoraConfig, TaskType
        except ImportError as exc:
            raise ImportError("Install peft to use --lora.") from exc
        targets = [name.strip() for name in args.lora_target_modules.split(",") if name.strip()]
        if not targets:
            raise ValueError("--lora-target-modules must contain at least one module name.")
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            bias="none",
        )

    train_dataset = Dataset.from_list(train_rows)
    eval_dataset = Dataset.from_list(eval_rows) if eval_rows else None
    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_length=args.max_length,
        completion_only_loss=True,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps if eval_dataset is not None else None,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to="none",
        push_to_hub=False,
        seed=args.seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )

    print(
        json.dumps(
            {
                "student_model": args.student_model,
                "train_examples": len(train_rows),
                "eval_examples": len(eval_rows) if eval_rows else 0,
                "method": "sequence-level KD via teacher-generated prompt/completion data",
                "output_dir": str(args.output_dir),
                "note": "This is supervised fine-tuning on teacher text; it does not use teacher logits.",
            },
            indent=2,
        )
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Student checkpoint saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
