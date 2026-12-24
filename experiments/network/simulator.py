"""NET-01: synthetic codec measurements and serial network paging model."""
import argparse
import csv
import hashlib
import json
import math
import random
import struct
import sys
import time
import zlib
from collections import OrderedDict
from pathlib import Path

SEED = 42
N = 32768
BLOCK = 8 * 1024**2
TOKENS = 256
HEADER = 64
CODECS = ("raw", "zlib", "int4")


def encode(values, codec):
    raw = struct.pack(f"<{len(values)}h", *values)
    if codec == "raw":
        return raw
    if codec == "zlib":
        return zlib.compress(raw, 6)
    scale = max(1, max(map(abs, values))) / 7
    q = [max(-7, min(7, round(v / scale))) + 8 for v in values]
    return struct.pack("<d", scale) + bytes(a | (b << 4) for a, b in zip(q[::2], q[1::2]))


def decode(blob, codec, count):
    if codec in ("raw", "zlib"):
        return struct.unpack(f"<{count}h", zlib.decompress(blob) if codec == "zlib" else blob)
    scale, = struct.unpack_from("<d", blob)
    return tuple(round((q - 8) * scale) for b in blob[8:] for q in (b & 15, b >> 4))


def codec_measurements():
    rng = random.Random(SEED)
    profiles = {
        "repeated": [((i % 64) - 32) * 100 for i in range(N)],
        "normal": [max(-32768, min(32767, round(rng.gauss(0, 4096)))) for _ in range(N)],
        "uniform": [rng.randrange(-32768, 32768) for _ in range(N)],
    }
    rows = []
    for name, values in profiles.items():
        raw = encode(values, "raw")
        for codec in CODECS:
            blob = encode(values, codec)
            start = time.perf_counter()
            for _ in range(5):
                restored = decode(blob, codec, N)
            decode_ms = (time.perf_counter() - start) * 200
            errors = [a - b for a, b in zip(values, restored)]
            assert len(restored) == N
            if codec != "int4":
                assert not any(errors)
            else:
                scale, = struct.unpack_from("<d", blob)
                assert max(map(abs, errors)) <= scale / 2 + 0.5
            rows.append(dict(profile=name, codec=codec, raw_bytes=len(raw), encoded_bytes=len(blob),
                             ratio=len(blob) / len(raw), max_abs_error=max(map(abs, errors)),
                             relative_l2=math.sqrt(sum(e * e for e in errors) / sum(v * v for v in values)),
                             decode_ms=decode_ms, input_sha256=hashlib.sha256(raw).hexdigest()))
    return rows


def trace():
    rng = random.Random(SEED + 1)
    result = []
    for _ in range(TOKENS):
        chosen = []
        while len(chosen) < 4:
            block = rng.randrange(12 if rng.random() < 0.7 else 96)
            if block not in chosen:
                chosen.append(block)
        result.extend(chosen)
    return result


def simulate(requests, encoded, cache_mib, mbps, rtt_ms):
    cache = OrderedDict()
    capacity = cache_mib * 1024**2 // BLOCK
    misses = hits = wire = 0
    for block in requests:
        if block in cache:
            hits += 1
            cache.move_to_end(block)
            continue
        misses += 1
        wire += encoded[block % len(encoded)] + HEADER
        if capacity:
            cache[block] = None
            if len(cache) > capacity:
                cache.popitem(last=False)
    seconds = wire * 8 / (mbps * 1e6) + misses * rtt_ms / 1000
    return dict(cache_mib=cache_mib, mbps=mbps, rtt_ms=rtt_ms, requests=len(requests), hits=hits,
                misses=misses, wire_bytes=wire, bytes_per_token=wire / TOKENS,
                serial_network_seconds=seconds, network_only_tokens_per_second=TOKENS / seconds)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    measurements = codec_measurements()
    requests = trace()
    # Virtual 8 MiB block = 128 independently encoded 64 KiB subblocks of the same profile.
    # Only one representative subblock per profile is actually encoded; extrapolation is synthetic.
    profiles = ("repeated", "normal", "uniform")
    encoded = {c: [next(r["encoded_bytes"] * (BLOCK // r["raw_bytes"]) for r in measurements
                       if r["codec"] == c and r["profile"] == p) for p in profiles] for c in CODECS}
    rows = [dict(codec=c, **simulate(requests, encoded[c], cache, bw, rtt)) for c in CODECS
            for cache in (0, 128, 512) for bw in (10, 50, 100, 1000) for rtt in (1, 10, 50, 100)]
    assert len(rows) == 144 and all(r["hits"] + r["misses"] == len(requests) for r in rows)
    assert simulate(requests, encoded["raw"], 0, 100, 10)["misses"] == len(requests)
    for c in CODECS:
        a, b, d = [simulate(requests, encoded[c], m, 100, 10) for m in (0, 128, 512)]
        assert a["wire_bytes"] >= b["wire_bytes"] >= d["wire_bytes"]
    write_csv(args.output / "codec_measurements.csv", measurements)
    write_csv(args.output / "network_simulation.csv", rows)
    manifest = dict(run_id="NET01-SYNTH-SEED42-V1", seed=SEED, trace_sha256=hashlib.sha256(bytes(requests)).hexdigest(),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    python=sys.version.split()[0], zlib=zlib.ZLIB_RUNTIME_VERSION, sample_values=N,
                    virtual_block_bytes=BLOCK, tokens=TOKENS, request_header_bytes=HEADER,
                    limitations="synthetic int16, extrapolated blocks, serial RTT, no actual network/model/compute, decode times measured separately")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    for r in rows:
        if r["mbps"] == 100 and r["rtt_ms"] == 10:
            print(r["codec"], r["cache_mib"], r["hits"], round(r["bytes_per_token"] / 1e6, 3), round(r["network_only_tokens_per_second"], 3))


if __name__ == "__main__":
    main()
