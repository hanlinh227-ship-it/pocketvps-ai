#!/usr/bin/env python3
"""PocketVPS reference planner for quantized weight and KV-cache memory.

The planner estimates storage and solves a coarse multiple-choice bit-allocation
problem from measured per-layer distortion curves. It does not quantize weights.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


MIB = 1024 * 1024
DEFAULT_QUANTUM_BYTES = MIB // 4


def _positive_int(name: str, value: int) -> int:
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def quantized_weight_bytes(
    params: int,
    bits: int,
    group_size: int = 128,
    scale_bytes: int = 2,
    zero_point_bytes: int = 0,
) -> int:
    """Estimate packed payload plus one scale/zero-point record per group."""
    _positive_int("params", params)
    _positive_int("bits", bits)
    _positive_int("group_size", group_size)
    if scale_bytes < 0 or zero_point_bytes < 0:
        raise ValueError("metadata byte sizes cannot be negative")
    payload = (params * bits + 7) // 8
    groups = (params + group_size - 1) // group_size
    return payload + groups * (scale_bytes + zero_point_bytes)


def kv_cache_bytes(
    layers: int,
    context: int,
    kv_heads: int,
    head_dim: int,
    bytes_per_value: int = 2,
    batch: int = 1,
) -> int:
    """K/V cache estimate: 2 * L * T * H_kv * D_head * batch * bytes."""
    values = {
        "layers": layers,
        "context": context,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "bytes_per_value": bytes_per_value,
        "batch": batch,
    }
    for name, value in values.items():
        _positive_int(name, value)
    return 2 * layers * context * kv_heads * head_dim * batch * bytes_per_value


def estimate_memory(
    weight_bytes: int,
    kv_bytes: int,
    activation_bytes: int = 0,
    runtime_bytes: int = 0,
    reserve_bytes: int = 0,
) -> dict[str, int]:
    parts = {
        "weights": weight_bytes,
        "kv_cache": kv_bytes,
        "activations": activation_bytes,
        "runtime": runtime_bytes,
        "reserve": reserve_bytes,
    }
    if any(value < 0 for value in parts.values()):
        raise ValueError("memory components cannot be negative")
    return {**parts, "total": sum(parts.values())}


def _normalise_distortion(layer: dict[str, Any], bits: int) -> float:
    table = layer.get("distortion_by_bits", {})
    value = table.get(str(bits), table.get(bits))
    if value is None:
        raise ValueError(
            f"{layer.get('name', '<unnamed>')}: missing measured distortion for {bits}-bit"
        )
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("distortion values must be finite and non-negative")
    return value


def allocate_bits(
    layers: list[dict[str, Any]],
    budget_bytes: int,
    group_size: int = 128,
    allowed_bits: tuple[int, ...] = (2, 3, 4, 5, 6, 8),
    scale_bytes: int = 2,
    zero_point_bytes: int = 0,
    quantum_bytes: int = DEFAULT_QUANTUM_BYTES,
) -> dict[str, Any]:
    """Choose a precision per layer using multiple-choice DP.

    Distortion curves must be measured on calibration/held-out data. Memory is
    rounded up per layer to quantum_bytes, making the budget conservative.
    """
    _positive_int("budget_bytes", budget_bytes)
    _positive_int("group_size", group_size)
    _positive_int("quantum_bytes", quantum_bytes)
    bits_set = tuple(sorted(set(allowed_bits)))
    if not bits_set or any(not isinstance(b, int) or b <= 0 for b in bits_set):
        raise ValueError("allowed_bits must contain positive integers")
    if not layers:
        raise ValueError("at least one layer is required")

    budget_units = budget_bytes // quantum_bytes
    # dp[used_units] = (weighted_distortion, decisions)
    dp: list[tuple[float, list[dict[str, Any]]] | None] = [None] * (budget_units + 1)
    dp[0] = (0.0, [])

    for layer in layers:
        name = str(layer.get("name", "unnamed"))
        params = _positive_int(f"{name}.params", int(layer["params"]))
        importance = float(layer.get("importance", 1.0))
        if not math.isfinite(importance) or importance < 0:
            raise ValueError(f"{name}.importance must be finite and non-negative")

        options = []
        for bits in bits_set:
            distortion = _normalise_distortion(layer, bits)
            size = quantized_weight_bytes(
                params, bits, group_size, scale_bytes, zero_point_bytes
            )
            units = (size + quantum_bytes - 1) // quantum_bytes
            options.append({
                "bits": bits,
                "bytes": size,
                "units": units,
                "loss": params * importance * distortion,
                "distortion": distortion,
            })

        next_dp: list[tuple[float, list[dict[str, Any]]] | None] = [None] * (budget_units + 1)
        for used, state in enumerate(dp):
            if state is None:
                continue
            prior_loss, prior_choices = state
            for option in options:
                new_used = used + option["units"]
                if new_used > budget_units:
                    continue
                candidate_loss = prior_loss + option["loss"]
                current = next_dp[new_used]
                if current is None or candidate_loss < current[0]:
                    decision = {
                        "name": name,
                        "params": params,
                        "bits": option["bits"],
                        "estimated_bytes": option["bytes"],
                        "measured_distortion": option["distortion"],
                        "importance": importance,
                    }
                    next_dp[new_used] = (candidate_loss, prior_choices + [decision])
        dp = next_dp

    feasible = [(units, state) for units, state in enumerate(dp) if state is not None]
    if not feasible:
        raise ValueError("budget is too small for the minimum allowed precision")
    used_units, best = min(feasible, key=lambda item: item[1][0])
    choices = best[1]
    exact_bytes = sum(item["estimated_bytes"] for item in choices)
    return {
        "budget_bytes": budget_bytes,
        "conservative_budget_units": used_units,
        "quantum_bytes": quantum_bytes,
        "estimated_weight_bytes": exact_bytes,
        "weighted_distortion_objective": best[0],
        "layers": choices,
        "note": "Approximate multiple-choice allocation. Distortion curves must be measured; memory excludes runtime, KV cache and activations.",
    }


def _mib(value: int) -> float:
    return round(value / MIB, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="PocketVPS model memory and bit-allocation planner")
    sub = parser.add_subparsers(dest="command", required=True)

    estimate = sub.add_parser("estimate", help="estimate weights, KV cache and runtime memory")
    estimate.add_argument("--params", type=int, required=True)
    estimate.add_argument("--bits", type=int, required=True)
    estimate.add_argument("--group-size", type=int, default=128)
    estimate.add_argument("--scale-bytes", type=int, default=2)
    estimate.add_argument("--zero-point-bytes", type=int, default=0)
    estimate.add_argument("--layers", type=int, default=0, help="transformer layer count for KV cache")
    estimate.add_argument("--context", type=int, default=0)
    estimate.add_argument("--kv-heads", type=int, default=0)
    estimate.add_argument("--head-dim", type=int, default=0)
    estimate.add_argument("--kv-bytes", type=int, default=2)
    estimate.add_argument("--batch", type=int, default=1)
    estimate.add_argument("--activations-mib", type=float, default=0)
    estimate.add_argument("--runtime-mib", type=float, default=0)
    estimate.add_argument("--reserve-mib", type=float, default=0)
    estimate.add_argument("--available-mib", type=float, default=None)

    plan = sub.add_parser("plan", help="allocate mixed precision from measured distortion curves")
    plan.add_argument("input", type=Path, help="JSON with layers and measured distortion_by_bits")
    plan.add_argument("--budget-mib", type=float, required=True)
    plan.add_argument("--group-size", type=int, default=128)
    plan.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8])

    args = parser.parse_args()
    if args.command == "estimate":
        weight = quantized_weight_bytes(
            args.params, args.bits, args.group_size,
            args.scale_bytes, args.zero_point_bytes
        )
        kv = 0
        if any((args.layers, args.context, args.kv_heads, args.head_dim)):
            kv = kv_cache_bytes(
                args.layers, args.context, args.kv_heads, args.head_dim,
                args.kv_bytes, args.batch
            )
        parts = estimate_memory(
            weight,
            kv,
            int(args.activations_mib * MIB),
            int(args.runtime_mib * MIB),
            int(args.reserve_mib * MIB),
        )
        result = {
            **{f"{key}_mib": _mib(value) for key, value in parts.items()},
            "fits_available_memory": (
                parts["total"] <= int(args.available_mib * MIB)
                if args.available_mib is not None else None
            ),
            "available_mib": args.available_mib,
            "note": "Estimate only; actual runtime memory depends on backend, tensor layout, allocator, context and device.",
        }
    else:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        result = allocate_bits(
            data["layers"],
            int(args.budget_mib * MIB),
            group_size=args.group_size,
            allowed_bits=tuple(args.bits),
        )
        result["estimated_weight_mib"] = _mib(result["estimated_weight_bytes"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
