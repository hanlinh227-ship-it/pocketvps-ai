"""Reference losses for token-level knowledge distillation.

These helpers are for experiments and tests. The production GKD training wrapper
uses Hugging Face TRL's GKDTrainer implementation.
"""
from __future__ import annotations

import math
from typing import Any


def generalized_jsd_loss(
    teacher_logits: Any,
    student_logits: Any,
    token_mask: Any,
    temperature: float = 1.0,
    beta: float = 0.0,
) -> Any:
    """Compute masked generalized JSD with TRL-compatible endpoint semantics.

    beta=0 -> forward KL D_KL(teacher || student)
    beta=1 -> reverse KL D_KL(student || teacher)

    The logits must have identical [batch, sequence, vocabulary] shapes and
    token IDs must have identical meanings for both models.
    """
    import torch
    import torch.nn.functional as F

    if teacher_logits.shape != student_logits.shape:
        raise ValueError("teacher_logits and student_logits must have identical shapes")
    if teacher_logits.ndim < 2:
        raise ValueError("logits must include a vocabulary dimension")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be between 0 and 1")
    if tuple(token_mask.shape) != tuple(teacher_logits.shape[:-1]):
        raise ValueError("token_mask shape must match logits without the vocabulary dimension")

    teacher_logp = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    student_logp = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher_p = teacher_logp.exp()
    student_p = student_logp.exp()

    if beta == 0.0:
        per_token = (teacher_p * (teacher_logp - student_logp)).sum(dim=-1)
    elif beta == 1.0:
        per_token = (student_p * (student_logp - teacher_logp)).sum(dim=-1)
    else:
        log_mix = torch.logaddexp(
            teacher_logp + math.log(beta),
            student_logp + math.log1p(-beta),
        )
        teacher_to_mix = (teacher_p * (teacher_logp - log_mix)).sum(dim=-1)
        student_to_mix = (student_p * (student_logp - log_mix)).sum(dim=-1)
        per_token = (1.0 - beta) * teacher_to_mix + beta * student_to_mix

    mask = token_mask.to(device=per_token.device, dtype=per_token.dtype)
    denominator = mask.sum()
    if denominator.item() <= 0:
        raise ValueError("token_mask must select at least one token")

    return (per_token * mask).sum() / denominator * (temperature ** 2)


def causal_token_kd_loss(
    teacher_logits: Any,
    student_logits: Any,
    token_mask: Any,
    labels: Any | None = None,
    temperature: float = 1.0,
    beta: float = 0.0,
) -> Any:
    """Apply token-level KD to next-token positions using causal shifting.

    token_mask should be the attention mask or, preferably, a response-only
    mask. If labels are supplied, positions whose next-token label is -100
    are excluded as well.
    """
    if teacher_logits.ndim != 3 or student_logits.ndim != 3:
        raise ValueError("causal language-model logits must have [batch, sequence, vocab] shape")
    if teacher_logits.shape[:2] != token_mask.shape:
        raise ValueError("token_mask must match the batch and sequence dimensions")

    shifted_mask = token_mask[:, 1:].bool()
    if labels is not None:
        if labels.shape != token_mask.shape:
            raise ValueError("labels must match token_mask shape")
        shifted_mask = shifted_mask & (labels[:, 1:] != -100)

    return generalized_jsd_loss(
        teacher_logits[:, :-1, :],
        student_logits[:, :-1, :],
        shifted_mask,
        temperature=temperature,
        beta=beta,
    )


def combined_causal_distillation_loss(
    teacher_logits: Any,
    student_logits: Any,
    labels: Any,
    token_mask: Any,
    alpha: float = 0.7,
    temperature: float = 1.0,
    beta: float = 0.0,
) -> tuple[Any, Any, Any]:
    """Return total loss, KD loss and supervised causal cross-entropy.

    labels should use -100 for ignored positions. alpha weights the KD term.
    """
    import torch
    import torch.nn.functional as F

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if labels.shape != token_mask.shape:
        raise ValueError("labels and token_mask must have identical shapes")

    kd = causal_token_kd_loss(
        teacher_logits,
        student_logits,
        token_mask,
        labels=labels,
        temperature=temperature,
        beta=beta,
    )
    shifted_logits = student_logits[:, :-1, :].contiguous().float()
    shifted_labels = labels[:, 1:].contiguous().to(shifted_logits.device)
    if not torch.any(shifted_labels != -100):
        raise ValueError("labels must contain at least one non-masked next-token target")
    ce = F.cross_entropy(
        shifted_logits.view(-1, shifted_logits.shape[-1]),
        shifted_labels.view(-1),
        ignore_index=-100,
    )
    total = alpha * kd + (1.0 - alpha) * ce
    return total, kd, ce
