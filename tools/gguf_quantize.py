#!/usr/bin/env python3
"""Safe subprocess wrapper for llama.cpp GGUF importance-matrix quantization.

This wrapper does not download models, does not requantize by default, and does
not claim full tensor coverage or quality preservation. Audit and benchmark the
result separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def resolve_executable(value: str) -> str:
    candidate = Path(value)
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(value)
    if found:
        return found
    raise FileNotFoundError(f"Executable not found: {value}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_command(command: list[str]) -> None:
    print("+", subprocess.list2cmdline(command) if sys.platform == "win32" else " ".join(command))
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Quantize a supported high-precision GGUF with llama.cpp"
    )
    parser.add_argument("--input", type=Path, required=True, help="high-precision input GGUF")
    parser.add_argument("--output", type=Path, required=True, help="new quantized GGUF output")
    parser.add_argument("--quant-type", default="Q4_K_M", help="llama.cpp quant type, e.g. Q4_K_M")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", type=Path, help="local calibration text file for llama-imatrix")
    source.add_argument("--imatrix", type=Path, help="existing llama.cpp importance matrix")
    parser.add_argument("--llama-imatrix", default="llama-imatrix")
    parser.add_argument("--llama-quantize", default="llama-quantize")
    parser.add_argument("--imatrix-output", type=Path, default=None)
    parser.add_argument("--max-buffer-size-mib", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"input GGUF does not exist: {input_path}")
    with input_path.open("rb") as input_stream:
        if input_stream.read(4) != b"GGUF":
            parser.error("input file does not have the GGUF magic header")
    if input_path == output_path:
        parser.error("input and output paths must be different")
    if args.max_buffer_size_mib <= 0:
        parser.error("--max-buffer-size-mib must be positive")
    if output_path.exists() and not args.overwrite:
        parser.error(f"output already exists (use --overwrite to replace): {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(output_path.stem + ".partial" + output_path.suffix)
    if temporary_output.exists():
        parser.error(f"temporary output already exists; inspect or remove it first: {temporary_output}")
    quantize_exe = resolve_executable(args.llama_quantize)
    imatrix_path = None
    imatrix_exe = None
    calibration_path = None

    if args.calibration:
        calibration_path = args.calibration.expanduser().resolve()
        if not calibration_path.is_file():
            parser.error(f"calibration file does not exist: {calibration_path}")
        imatrix_exe = resolve_executable(args.llama_imatrix)
        imatrix_path = (
            args.imatrix_output.expanduser().resolve()
            if args.imatrix_output
            else output_path.with_suffix(".imatrix.gguf")
        )
        imatrix_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        imatrix_path = args.imatrix.expanduser().resolve()
        if not imatrix_path.is_file():
            parser.error(f"importance matrix does not exist: {imatrix_path}")

    input_size = input_path.stat().st_size
    input_hash = sha256_file(input_path)
    started = time.perf_counter()
    commands: list[list[str]] = []

    if args.calibration:
        imatrix_command = [
            imatrix_exe,
            "-m", str(input_path),
            "-f", str(calibration_path),
            "-o", str(imatrix_path),
        ]
        commands.append(imatrix_command)
        run_command(imatrix_command)
        if not imatrix_path.is_file() or imatrix_path.stat().st_size == 0:
            raise RuntimeError("llama-imatrix did not produce a non-empty importance matrix")

    quantize_command = [
        quantize_exe,
        "--imatrix", str(imatrix_path),
        "--max-buffer-size", str(args.max_buffer_size_mib),
    ]
    quantize_command.extend([
        str(input_path),
        str(temporary_output),
        args.quant_type,
    ])
    commands.append(quantize_command)
    run_command(quantize_command)

    if not temporary_output.is_file() or temporary_output.stat().st_size == 0:
        raise RuntimeError("llama-quantize did not produce a non-empty output GGUF")
    with temporary_output.open("rb") as output_stream:
        if output_stream.read(4) != b"GGUF":
            raise RuntimeError("quantizer output does not have the GGUF magic header")
    os.replace(temporary_output, output_path)

    output_size = output_path.stat().st_size
    elapsed = time.perf_counter() - started
    report = {
        "status": "quantized",
        "input_file": input_path.name,
        "input_bytes": input_size,
        "input_sha256": input_hash,
        "output_file": output_path.name,
        "output_bytes": output_size,
        "output_sha256": sha256_file(output_path),
        "quant_type": args.quant_type,
        "max_buffer_size_mib": args.max_buffer_size_mib,
        "llama_quantize_executable": Path(quantize_exe).name,
        "llama_imatrix_executable": Path(imatrix_exe).name if imatrix_exe else None,
        "calibration_file": calibration_path.name if calibration_path else None,
        "calibration_sha256": sha256_file(calibration_path) if calibration_path else None,
        "importance_matrix_file": imatrix_path.name if imatrix_path else None,
        "importance_matrix_sha256": sha256_file(imatrix_path) if imatrix_path else None,
        "compression_ratio_input_over_output": input_size / output_size,
        "size_reduction_fraction": 1.0 - output_size / input_size,
        "elapsed_seconds": round(elapsed, 3),
        "commands": [
            {
                "executable": Path(cmd[0]).name,
                "arguments": [
                    "<input>" if part == str(input_path) else
                    "<output>" if part == str(temporary_output) else
                    "<imatrix>" if imatrix_path and part == str(imatrix_path) else
                    "<calibration>" if args.calibration and part == str(args.calibration.expanduser().resolve()) else
                    part
                    for part in cmd[1:]
                ],
            }
            for cmd in commands
        ],
        "validation_required": [
            "logical tensor and expert coverage audit",
            "model load and decoder parity check",
            "held-out perplexity and task evaluation",
            "peak RAM, sustained tokens/s, temperature and battery benchmark",
        ],
        "warning": "A successful quantize command does not prove full tensor coverage, unchanged intelligence, or device compatibility.",
    }
    report_path = args.report.expanduser().resolve() if args.report else output_path.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
