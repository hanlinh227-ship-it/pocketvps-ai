#!/usr/bin/env python3
"""Audit structural coverage between a source tensor manifest and an encoded manifest.

This validates names, logical shapes, element counts and optional MoE expert IDs.
It cannot prove numerical fidelity or that the encoded bytes decode correctly.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def element_count(shape: list[int]) -> int:
    if not isinstance(shape, list) or not shape:
        raise ValueError("tensor shape must be a non-empty list")
    count = 1
    for dimension in shape:
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("tensor dimensions must be positive integers")
        count *= dimension
    return count


def audit(source: dict[str, Any], encoded: dict[str, Any]) -> dict[str, Any]:
    source_items = source.get("tensors")
    encoded_items = encoded.get("tensors")
    if not isinstance(source_items, list) or not isinstance(encoded_items, list):
        raise ValueError("both manifests must contain a 'tensors' array")

    source_by_name: dict[str, dict[str, Any]] = {}
    for item in source_items:
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("every source tensor requires a non-empty name")
        if name in source_by_name:
            raise ValueError(f"duplicate source tensor: {name}")
        source_by_name[name] = item

    encoded_by_name: dict[str, dict[str, Any]] = {}
    duplicate_encoded: list[str] = []
    for item in encoded_items:
        name = item.get("source_name")
        if not isinstance(name, str) or not name:
            raise ValueError("every encoded entry requires source_name")
        if name in encoded_by_name:
            duplicate_encoded.append(name)
        else:
            encoded_by_name[name] = item

    missing = sorted(set(source_by_name) - set(encoded_by_name))
    extra = sorted(set(encoded_by_name) - set(source_by_name))
    shape_mismatches: list[str] = []
    element_mismatches: list[str] = []
    expert_mismatches: list[str] = []
    missing_storage: list[str] = []
    represented_elements = 0
    source_elements = 0

    for name, source_item in source_by_name.items():
        source_shape = source_item.get("shape")
        count = element_count(source_shape)
        source_elements += count
        item = encoded_by_name.get(name)
        if item is None:
            continue
        logical_shape = item.get("logical_shape")
        if logical_shape != source_shape:
            shape_mismatches.append(name)
        declared = item.get("represented_elements")
        if declared != count:
            element_mismatches.append(name)
        else:
            represented_elements += declared
        if item.get("expert_id") != source_item.get("expert_id"):
            expert_mismatches.append(name)
        storage = item.get("storage_tensors")
        if not isinstance(storage, list) or not storage or any(
            not isinstance(value, str) or not value for value in storage
        ):
            missing_storage.append(name)

    represented_tensor_count = len(set(encoded_by_name) & set(source_by_name))
    tensor_coverage = represented_tensor_count / len(source_by_name) if source_by_name else 1.0
    element_coverage = represented_elements / source_elements if source_elements else 1.0
    passed = not any((
        missing, extra, duplicate_encoded, shape_mismatches,
        element_mismatches, expert_mismatches, missing_storage
    )) and math.isclose(tensor_coverage, 1.0) and math.isclose(element_coverage, 1.0)

    return {
        "passed": passed,
        "source_tensor_count": len(source_by_name),
        "represented_tensor_count": represented_tensor_count,
        "source_logical_elements": source_elements,
        "represented_logical_elements": represented_elements,
        "tensor_coverage": tensor_coverage,
        "element_coverage": element_coverage,
        "missing_source_tensors": missing,
        "unexpected_source_names": extra,
        "duplicate_encoded_mappings": sorted(set(duplicate_encoded)),
        "logical_shape_mismatches": shape_mismatches,
        "element_count_mismatches": element_mismatches,
        "expert_id_mismatches": expert_mismatches,
        "missing_storage_references": missing_storage,
        "limitation": "Structural manifest audit only. It does not verify tensor values, decoder correctness, numerical error or task quality.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit complete logical tensor coverage")
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("encoded_manifest", type=Path)
    args = parser.parse_args()
    try:
        source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
        encoded = json.loads(args.encoded_manifest.read_text(encoding="utf-8"))
        result = audit(source, encoded)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
