#!/usr/bin/env python3
"""Generate teacher-response datasets from an OpenAI-compatible local endpoint.

The default endpoint is loopback-only. Remote endpoints require an explicit
--allow-remote opt-in and HTTPS. API keys are read from an environment variable
and are never written to output records.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def validate_messages(value: Any, line_number: int) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"line {line_number}: messages must be a non-empty list")
    result = []
    has_user = False
    for index, message in enumerate(value):
        if not isinstance(message, dict):
            raise ValueError(f"line {line_number}: message {index} must be an object")
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"line {line_number}: unsupported role {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"line {line_number}: message {index} has empty content")
        has_user = has_user or role == "user"
        result.append({"role": role, "content": content})
    if not has_user:
        raise ValueError(f"line {line_number}: at least one user message is required")
    return result


def prompt_fingerprint(messages: list[dict[str, str]]) -> str:
    encoded = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def request_fingerprint(
    messages: list[dict[str, str]], model: str, temperature: float, max_tokens: int
) -> str:
    request = {
        "messages": messages,
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    encoded = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def validate_endpoint(base_url: str, allow_remote: bool) -> str:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("base URL must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password:
        raise ValueError("do not embed credentials in the endpoint URL; use the API-key environment variable")
    local = is_loopback_host(parsed.hostname)
    if not local and not allow_remote:
        raise ValueError("non-loopback endpoint refused; use a local endpoint or explicitly pass --allow-remote")
    if not local and parsed.scheme != "https":
        raise ValueError("remote teacher endpoints must use HTTPS")
    return base_url.rstrip("/") + "/chat/completions"


def read_prompts(path: Path) -> list[list[dict[str, str]]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise ValueError(f"line {line_number}: each prompt record must be a JSON object")
            if "messages" in item:
                messages = validate_messages(item["messages"], line_number)
            elif isinstance(item.get("prompt"), str) and item["prompt"].strip():
                messages = [{"role": "user", "content": item["prompt"]}]
            else:
                raise ValueError(f"line {line_number}: expected 'messages' or non-empty 'prompt'")
            rows.append(messages)
    if not rows:
        raise ValueError("input prompt file contains no usable records")
    return rows


def load_existing_fingerprints(path: Path) -> set[str]:
    fingerprints: set[str] = set()
    if not path.exists():
        return fingerprints
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
                value = item.get("provenance", {}).get("request_sha256")
                if isinstance(value, str):
                    fingerprints.add(value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"existing output line {line_number} is invalid JSON: {exc}") from exc
    return fingerprints


def request_teacher(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str | None,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> tuple[str, str | None]:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("teacher endpoint response contains no choices")
    message = choices[0].get("message", {})
    answer = message.get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("teacher endpoint returned empty/non-text content")
    return answer.strip(), body.get("model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a teacher-response JSONL dataset")
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", required=True, help="Model identifier accepted by the local endpoint")
    parser.add_argument("--api-key-env", default="POCKETVPS_TEACHER_API_KEY")
    parser.add_argument("--allow-remote", action="store_true", help="Allow an explicit remote HTTPS teacher endpoint")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--resume", action="store_true", help="Skip prompts already present in output JSONL")
    args = parser.parse_args()
    if not 0.0 <= args.temperature <= 2.0:
        parser.error("--temperature must be between 0 and 2")
    if args.max_tokens <= 0 or args.timeout <= 0 or args.retries < 0 or args.retry_delay < 0:
        parser.error("max-tokens and timeout must be positive; retries and retry-delay cannot be negative")
    return args


def main() -> int:
    args = parse_args()
    try:
        endpoint = validate_endpoint(args.base_url, args.allow_remote)
        if args.input_jsonl.resolve() == args.output_jsonl.resolve():
            raise ValueError("input and output JSONL paths must be different")
        if args.output_jsonl.exists() and not args.resume:
            raise ValueError("output JSONL already exists; choose a new path or pass --resume")
        prompts = read_prompts(args.input_jsonl)
        existing = load_existing_fingerprints(args.output_jsonl) if args.resume else set()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(str(exc))
        return 2

    api_key = os.environ.get(args.api_key_env)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    generated = 0
    skipped = 0

    with args.output_jsonl.open("a", encoding="utf-8") as output:
        for index, messages in enumerate(prompts, start=1):
            fingerprint = prompt_fingerprint(messages)
            request_hash = request_fingerprint(messages, args.model, args.temperature, args.max_tokens)
            if request_hash in existing:
                skipped += 1
                continue

            answer = None
            returned_model = None
            last_error: Exception | None = None
            for attempt in range(args.retries + 1):
                try:
                    answer, returned_model = request_teacher(
                        endpoint=endpoint,
                        model=args.model,
                        messages=messages,
                        api_key=api_key,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        timeout=args.timeout,
                    )
                    break
                except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
                    last_error = exc
                    if attempt < args.retries:
                        time.sleep(args.retry_delay * (2 ** attempt))

            if answer is None:
                print(f"Prompt {index} failed after retries: {last_error}")
                continue

            record = {
                "messages": messages + [{"role": "assistant", "content": answer}],
                "provenance": {
                    "teacher_model_requested": args.model,
                    "teacher_model_returned": returned_model,
                    "prompt_sha256": fingerprint,
                    "request_sha256": request_hash,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "endpoint_host": urllib.parse.urlparse(args.base_url).hostname,
                },
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            existing.add(request_hash)
            generated += 1
            print(f"Generated {generated} teacher response(s); processed prompt {index}/{len(prompts)}")

    print(json.dumps({"generated": generated, "skipped_existing": skipped, "output": str(args.output_jsonl)}, indent=2))
    return 0 if generated > 0 or skipped > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
