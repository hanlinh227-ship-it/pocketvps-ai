"""Offline synthetic checks for the public V34 codec. Run from the repository root."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "spiral_v34"))
import convective_codec_v34 as codec


def fixtures():
    # Fixed bytes and explicit byte order keep inputs portable.
    yield "zeros", bytes(8192)
    yield "ramp", np.arange(4096, dtype="<u2").tobytes()
    yield "noise", hashlib.shake_256(b"PocketVPS-v1").digest(8192)


def measure(raw):
    blob, costs = codec.encode_tile(raw)
    if codec.decode_tile(blob) != raw:
        raise ValueError("round trip failed")
    stored = len(blob) + codec.INDEX_BYTES
    if stored != min(costs.values()):
        raise ValueError("unexpected storage accounting")
    return dict(raw_bytes=len(raw), stored_bytes=stored,
                bits_per_word=8 * stored / (len(raw) // 2),
                mode=codec.MODES[codec.HEADER.unpack_from(blob)[2]],
                sha256=hashlib.sha256(raw).hexdigest())


class CodecChecks(unittest.TestCase):
    def test_round_trip_and_cost(self):
        for name, raw in fixtures():
            with self.subTest(name=name):
                result = measure(raw)
                self.assertAlmostEqual(result["bits_per_word"],
                    codec.storage_bits(result["stored_bytes"] - codec.INDEX_BYTES, len(raw)//2, 1))

    def test_corrupt_or_truncated(self):
        for name, raw in fixtures():
            blob, _ = codec.encode_tile(raw)
            for bad in (blob[:-1], blob + b"x", blob[:-1] + bytes([blob[-1] ^ 1])):
                with self.subTest(name=name), self.assertRaises((ValueError, codec.zlib.error)):
                    codec.decode_tile(bad)

    def test_random_access(self):
        for width in (2, 8):
            raw = bytes(range(256))
            blob, _ = codec.encode_tile(raw, width=width, cols=8)
            for pos in (0, 3, len(raw)//width - 1):
                self.assertEqual(codec.read_word(blob, pos),
                                 int.from_bytes(raw[pos*width:(pos+1)*width], "little"))
            for pos in (-1, len(raw)//width):
                with self.assertRaises(IndexError):
                    codec.read_word(blob, pos)

    def test_projection(self):
        # [[1, -2], [0.5, 4]] as original BF16 words.
        raw = bytes.fromhex("803f 00c0 003f 8040")
        blob, _ = codec.encode_tile(raw, cols=2)
        np.testing.assert_array_equal(codec.project_bf16(blob, [2, 3]), [-4, 13])
        with self.assertRaises(ValueError):
            codec.project_bf16(blob, [np.nan, 1])

    def test_bounds(self):
        for raw in (b"", b"x", bytes(codec.MAX_RAW + 256)):
            with self.assertRaises(ValueError):
                codec.encode_tile(raw)
        raw = bytes(codec.MAX_RAW)
        self.assertEqual(codec.decode_tile(codec.encode_tile(raw)[0]), raw)


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        print(json.dumps({name: measure(raw) for name, raw in fixtures()}, indent=2))
    else:
        unittest.main()
