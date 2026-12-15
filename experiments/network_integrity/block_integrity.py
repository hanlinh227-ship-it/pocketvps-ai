"""NET-02 offline reference: pinned manifests and verified lossless blocks."""
import hashlib
import json
import math
import unittest
import zlib
from copy import deepcopy
from dataclasses import dataclass

MAX_BLOCK = 1024 * 1024
MAX_MANIFEST = 4 * 1024 * 1024
WIDTH = {"i16": 2, "bf16": 2, "f32": 4}


class IntegrityError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise IntegrityError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fields(obj, expected):
    require(type(obj) is dict and set(obj) == set(expected.split()), "schema")


def digest(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def posint(value, limit):
    return type(value) is int and 0 < value <= limit


@dataclass(frozen=True)
class Block:
    offset: int
    size: int
    raw_sha: str
    codec: str
    wire_size: int
    wire_sha: str


def verify_manifest(blob, trusted_sha, revision, inventory):
    """inventory and trusted_sha must arrive through independent trusted channels."""
    require(type(blob) is bytes and len(blob) <= MAX_MANIFEST, "manifest bounds")
    require(digest(trusted_sha) and sha(blob) == trusted_sha, "untrusted manifest")
    try:
        manifest = json.loads(blob)
        require(canonical(manifest) == blob, "noncanonical or duplicate JSON fields")
    except (ValueError, TypeError, RecursionError) as exc:
        raise IntegrityError("invalid manifest") from exc
    fields(manifest, "version revision tensors")
    require(type(manifest["version"]) is int and manifest["version"] == 1, "version")
    require(digest(revision) and manifest["revision"] == revision, "revision mismatch")
    require(type(manifest["tensors"]) is list, "tensor list")
    result = {}
    for tensor in manifest["tensors"]:
        fields(tensor, "name dtype shape expert blocks")
        name = tensor["name"]
        require(type(name) is str and name in inventory and name not in result, "unexpected or duplicate tensor")
        dtype, shape, expert = inventory[name]
        require(type(tensor["shape"]) is list and all(posint(d, 2**31-1) for d in tensor["shape"]), "shape")
        require(dtype in WIDTH and tensor["dtype"] == dtype and tuple(tensor["shape"]) == shape, "dtype/shape mismatch")
        require(type(tensor["expert"]) is type(expert) and tensor["expert"] == expert, "expert mismatch")
        total = math.prod(shape) * WIDTH[dtype]
        require(type(tensor["blocks"]) is list and tensor["blocks"], "missing blocks")
        offset, entries = 0, []
        for b in tensor["blocks"]:
            fields(b, "offset size raw_sha codec wire_size wire_sha")
            require(type(b["offset"]) is int and b["offset"] == offset, "gap, overlap or duplicate mapping")
            require(posint(b["size"], MAX_BLOCK) and b["size"] % WIDTH[dtype] == 0, "block size/alignment")
            require(b["codec"] in ("raw", "zlib") and posint(b["wire_size"], MAX_BLOCK + 4096), "codec/wire size")
            require(digest(b["raw_sha"]) and digest(b["wire_sha"]), "block digest")
            require(b["codec"] != "raw" or (b["wire_size"] == b["size"] and b["raw_sha"] == b["wire_sha"]), "raw mapping")
            offset += b["size"]
            require(offset <= total, "tensor overflow")
            entries.append(Block(**b))
        require(offset == total, "incomplete tensor")
        result[name] = tuple(entries)
    require(set(result) == set(inventory), "missing tensor/expert")
    return result


def verify_block(block, wire):
    require(type(wire) is bytes and len(wire) == block.wire_size and sha(wire) == block.wire_sha, "wire integrity")
    if block.codec == "raw":
        raw = wire
    else:
        try:
            decoder = zlib.decompressobj()
            raw = decoder.decompress(wire, block.size + 1)
            require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail, "invalid or oversized zlib stream")
        except zlib.error as exc:
            raise IntegrityError("zlib decode error") from exc
    require(len(raw) == block.size and sha(raw) == block.raw_sha, "decoded integrity")
    return raw


def recover(block, replicas, fetch):
    """One bounded attempt per explicitly approved replica; no actual network here."""
    require(type(replicas) is tuple and 1 <= len(replicas) <= 4 and len(set(replicas)) == len(replicas), "replica policy")
    for replica in replicas:
        try:
            return verify_block(block, fetch(replica, block.wire_sha))
        except (IntegrityError, KeyError, OSError):
            continue
    raise IntegrityError("all approved replicas failed; abort")


class Tests(unittest.TestCase):
    def setUp(self):
        self.rev = sha(b"synthetic-revision")
        self.inv = {"expert.0": ("i16", (8,), 0), "expert.1": ("i16", (8,), 1), "shared": ("i16", (8,), None)}
        self.data = {}
        self.manifest = {"version": 1, "revision": self.rev, "tensors": []}
        for name, (dtype, shape, expert) in self.inv.items():
            blocks = []
            for offset, raw, codec in [(0, b"A" * 8, "zlib"), (8, b"B" * 8, "raw")]:
                wire = zlib.compress(raw) if codec == "zlib" else raw
                self.data[sha(wire)] = wire
                blocks.append(dict(offset=offset, size=len(raw), raw_sha=sha(raw), codec=codec, wire_size=len(wire), wire_sha=sha(wire)))
            self.manifest["tensors"].append(dict(name=name, dtype=dtype, shape=list(shape), expert=expert, blocks=blocks))

    def check(self, manifest=None):
        blob = canonical(self.manifest if manifest is None else manifest)
        return verify_manifest(blob, sha(blob), self.rev, self.inv)

    def bad(self, change):
        m = deepcopy(self.manifest)
        change(m)
        with self.assertRaises(IntegrityError):
            self.check(m)

    def test_roundtrip_and_content_dedup(self):
        plan = self.check()
        self.assertEqual(len(self.data), 2)
        self.assertEqual(sum(map(len, plan.values())), 6)
        for blocks in plan.values():
            self.assertEqual(b"".join(verify_block(b, self.data[b.wire_sha]) for b in blocks), b"A" * 8 + b"B" * 8)

    def test_untrusted_manifest(self):
        with self.assertRaises(IntegrityError):
            verify_manifest(canonical(self.manifest), sha(b"other"), self.rev, self.inv)

    def test_noncanonical_json(self):
        blob = b" " + canonical(self.manifest)
        with self.assertRaises(IntegrityError):
            verify_manifest(blob, sha(blob), self.rev, self.inv)

    def test_wrong_revision(self): self.bad(lambda m: m.update(revision=sha(b"wrong")))
    def test_wrong_version(self): self.bad(lambda m: m.update(version=True))
    def test_missing_tensor(self): self.bad(lambda m: m["tensors"].pop())
    def test_duplicate_tensor(self): self.bad(lambda m: m["tensors"].append(m["tensors"][0]))
    def test_wrong_expert(self): self.bad(lambda m: m["tensors"][0].update(expert=1))
    def test_wrong_shape(self): self.bad(lambda m: m["tensors"][0].update(shape=[9]))
    def test_wrong_dtype(self): self.bad(lambda m: m["tensors"][0].update(dtype="f32"))
    def test_gap(self): self.bad(lambda m: m["tensors"][0]["blocks"][1].update(offset=10))
    def test_overlap(self): self.bad(lambda m: m["tensors"][0]["blocks"][1].update(offset=0))
    def test_missing_block(self): self.bad(lambda m: m["tensors"][0]["blocks"].pop())
    def test_oversize_block(self): self.bad(lambda m: m["tensors"][0]["blocks"][0].update(size=MAX_BLOCK+2))
    def test_bad_hash(self): self.bad(lambda m: m["tensors"][0]["blocks"][0].update(raw_sha="invalid"))
    def test_unknown_codec(self): self.bad(lambda m: m["tensors"][0]["blocks"][0].update(codec="unknown"))

    def test_wire_corruption(self):
        b = self.check()["expert.0"][0]
        wire = self.data[b.wire_sha]
        with self.assertRaises(IntegrityError): verify_block(b, bytes([wire[0] ^ 1]) + wire[1:])

    def test_truncated_wire(self):
        b = self.check()["expert.0"][0]
        with self.assertRaises(IntegrityError): verify_block(b, self.data[b.wire_sha][:-1])

    def test_decoded_mismatch(self):
        wire = zlib.compress(b"C" * 8)
        b = Block(0, 8, sha(b"A" * 8), "zlib", len(wire), sha(wire))
        with self.assertRaises(IntegrityError): verify_block(b, wire)

    def test_decompression_bound(self):
        wire = zlib.compress(b"A" * 10000)
        b = Block(0, 8, sha(b"A" * 8), "zlib", len(wire), sha(wire))
        with self.assertRaises(IntegrityError): verify_block(b, wire)

    def test_trailing_stream(self):
        wire = zlib.compress(b"A" * 8) + b"garbage"
        b = Block(0, 8, sha(b"A" * 8), "zlib", len(wire), sha(wire))
        with self.assertRaises(IntegrityError): verify_block(b, wire)

    def test_replica_recovery(self):
        b = self.check()["expert.0"][0]
        calls = []
        def fetch(node, key):
            calls.append(node)
            if node == "missing": raise KeyError(key)
            if node == "bad": return b"corrupt"
            return self.data[key]
        self.assertEqual(recover(b, ("missing", "bad", "good"), fetch), b"A" * 8)
        self.assertEqual(calls, ["missing", "bad", "good"])

    def test_fail_closed(self):
        b = self.check()["expert.0"][0]
        with self.assertRaises(IntegrityError): recover(b, ("bad",), lambda *_: b"corrupt")

    def test_duplicate_replica_policy(self):
        b = self.check()["expert.0"][0]
        with self.assertRaises(IntegrityError): recover(b, ("bad", "bad"), lambda *_: b"corrupt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
