#!/usr/bin/env python3
"""Experimental PocketVPS wrapper for Hugging Face TRL Generalized KD.

This script trains a student model. It does not download model weights into this
repository, publish datasets, or deploy the resulting model to a phone.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ALLOWED_ROLES = {"system", "user", "assistant"}


def load_chat_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc

            messages = item.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{path}:{line_number}: 'messages' must be a non-empty list")

            has_user = False
            has_assistant = False
            clean_messages = []
            for index, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise ValueError(f"{path}:{line_number}: message {index} must be an object")
                role = message.get("role")
                text = message.get("content")
                if role not in ALLOWED_ROLES:
                    raise ValueError(
                        f"{path}:{line_number}: unsupported role {role!r}; "
                        f"allowed roles are {sorted(ALLOWED_ROLES)}"
                    )
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{path}:{line_number}: message {index} has empty/non-text content")
                has_user = has_user or role == "user"
                has_assistant = has_assistant or role == "assistant"
                clean_messages.append({"role": role, "content": text})

            if not has_user or not has_assistant:
                raise ValueError(
                    f"{path}:{line_number}: each conversation needs at least one user and one assistant message"
                )
            rows.append({"messages": clean_messages})

    if not rows:
        raise ValueError(f"{path}: no usable conversations found")
    return rows


def verify_tokenizer_compatibility(student_tokenizer: Any, teacher_tokenizer: Any) -> None:
    """Require identical token-to-ID mappings for direct token-level GKD."""
    student_vocab = student_tokenizer.get_vocab()
    teacher_vocab = teacher_tokenizer.get_vocab()
    if student_vocab != teacher_vocab:
        student_only = sorted(set(student_vocab) - set(teacher_vocab))[:8]
        teacher_only = sorted(set(teacher_vocab) - set(student_vocab))[:8]
        raise ValueError(
            "Student and teacher tokenizers are not identical. Direct logit-level GKD "
            "would compare different token IDs. Use a same-tokenizer model pair or "
            "distill teacher-generated text with a sequence-level SFT pipeline. "
            f"Student-only tokens (sample): {student_only}; "
            f"teacher-only tokens (sample): {teacher_only}"
        )

    if getattr(student_tokenizer, "all_special_ids", None) != getattr(teacher_tokenizer, "all_special_ids", None):
        raise ValueError("Student and teacher tokenizers have different special token ID lists.")

    for attribute in ("bos_token_id", "eos_token_id", "unk_token_id"):
        if getattr(student_tokenizer, attribute, None) != getattr(teacher_tokenizer, attribute, None):
            raise ValueError(f"Tokenizer special-token mismatch: {attribute}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a compact PocketVPS student using Hugging Face TRL GKD"
    )
    parser.add_argument("--student-model", required=True, help="Student model ID or local path")
    parser.add_argument("--teacher-model", required=True, help="Teacher model ID or local path")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="ChatML JSONL training data")
    parser.add_argument("--eval-jsonl", type=Path, default=None, help="Optional held-out validation JSONL")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lmbda", type=float, default=0.25, help="On-policy student-data fraction, 0..1")
    parser.add_argument("--beta", type=float, default=0.0, help="GJS interpolation: 0 forward KL, 1 reverse KL")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-kd", action="store_true", help="Enable sequence-level teacher KD")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--lora", action="store_true", help="Use a LoRA adapter for student training")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names; verify these exist in the chosen student architecture",
    )
    args = parser.parse_args()

    if not 0.0 <= args.lmbda <= 1.0:
        parser.error("--lmbda must be between 0 and 1")
    if not 0.0 <= args.beta <= 1.0:
        parser.error("--beta must be between 0 and 1")
    if args.temperature <= 0:
        parser.error("--temperature must be positive")
    if args.max_new_tokens <= 0 or args.max_length <= 1:
        parser.error("token limits must be positive and max-length must exceed 1")
    if args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        parser.error("batch and gradient accumulation values must be positive")
    if args.bf16 and args.fp16:
        parser.error("choose at most one of --bf16 and --fp16")
    if args.lora and args.lora_r <= 0:
        parser.error("--lora-r must be positive")
    return args


def main() -> int:
    args = parse_args()

    try:
        train_rows = load_chat_jsonl(args.train_jsonl)
        eval_rows = load_chat_jsonl(args.eval_jsonl) if args.eval_jsonl else None

        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl.experimental.gkd import GKDConfig, GKDTrainer
    except ImportError as exc:
        print(
            "Missing optional distillation dependency. Install research/distillation/requirements.txt "
            f"in a dedicated training environment. Details: {exc}",
            file=sys.stderr,
        )
        return 2
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if not hasattr(torch, "cuda"):
        print("PyTorch CUDA capability probe is unavailable; install a supported PyTorch build.", file=sys.stderr)
        return 2

    student_tokenizer = AutoTokenizer.from_pretrained(
        args.student_model, trust_remote_code=args.trust_remote_code
    )
    if not getattr(student_tokenizer, "chat_template", None):
        raise ValueError(
            "Student tokenizer has no chat template. Use a chat/instruct model or configure a compatible template."
        )
    teacher_tokenizer = AutoTokenizer.from_pretrained(
        args.teacher_model, trust_remote_code=args.trust_remote_code
    )
    verify_tokenizer_compatibility(student_tokenizer, teacher_tokenizer)

    if student_tokenizer.pad_token_id is None:
        if student_tokenizer.eos_token is None:
            raise ValueError("Student tokenizer has no pad or EOS token; configure padding explicitly.")
        student_tokenizer.pad_token = student_tokenizer.eos_token

    load_dtype: Any = "auto"
    if args.bf16:
        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            raise ValueError("The selected CUDA device does not report BF16 support.")
        load_dtype = torch.bfloat16
    elif args.fp16:
        load_dtype = torch.float16

    student_model = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        torch_dtype=load_dtype,
        trust_remote_code=args.trust_remote_code,
    )
    teacher_model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=load_dtype,
        trust_remote_code=args.trust_remote_code,
    )

    if student_model.config.vocab_size != teacher_model.config.vocab_size:
        raise ValueError("Student and teacher model vocab sizes differ despite tokenizer validation.")

    teacher_model.eval()
    teacher_model.requires_grad_(False)
    if args.gradient_checkpointing:
        student_model.config.use_cache = False

    peft_config = None
    if args.lora:
        try:
            from peft import LoraConfig, TaskType
        except ImportError as exc:
            raise ImportError("Install peft to use --lora.") from exc
        target_modules = [name.strip() for name in args.lora_target_modules.split(",") if name.strip()]
        if not target_modules:
            raise ValueError("--lora-target-modules must contain at least one module name.")
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
        )

    train_dataset = Dataset.from_list(train_rows)
    eval_dataset = Dataset.from_list(eval_rows) if eval_rows else None

    training_args = GKDConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps if eval_dataset is not None else None,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        lmbda=args.lmbda,
        beta=args.beta,
        seq_kd=args.seq_kd,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to="none",
        push_to_hub=False,
        seed=args.seed,
    )

    trainer = GKDTrainer(
        model=student_model,
        teacher_model=teacher_model,
        args=training_args,
        processing_class=student_tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )

    print(
        json.dumps(
            {
                "student_model": args.student_model,
                "teacher_model": args.teacher_model,
                "train_examples": len(train_rows),
                "eval_examples": len(eval_rows) if eval_rows else 0,
                "lmbda": args.lmbda,
                "beta": args.beta,
                "temperature": args.temperature,
                "seq_kd": args.seq_kd,
                "output_dir": str(args.output_dir),
                "note": "Training has not yet produced a checkpoint until trainer.train() completes.",
            },
            indent=2,
        )
    )

    trainer.train()
    trainer.save_model(str(args.output_dir))
    student_tokenizer.save_pretrained(str(args.output_dir))
    print(f"Training finished. Student checkpoint saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
