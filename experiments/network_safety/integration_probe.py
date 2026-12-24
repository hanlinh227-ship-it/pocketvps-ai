"""NET-06 integration research: verified blocks, bounded LRU and TCP loopback.
Synthetic i16 weights and integer matmul only. No model, remote host or service.
"""
import json
import secrets
import socket
import struct
import unittest
import zlib
from collections import OrderedDict

from block_integrity import Block, IntegrityError, canonical, sha, verify_block, verify_manifest
from loopback_probe import HEADER, TAG, Receiver, Rejected, frame, admit


class VerifiedCache:
    def __init__(self, capacity):
        if type(capacity) is not int or not 0 <= capacity <= 65536:
            raise ValueError('cache cap')
        self.capacity = capacity
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = 0

    def get(self, desc, fetch):
        key = (desc.raw_sha, desc.size)
        if key in self.entries:
            self.entries.move_to_end(key)
            self.hits += 1
            return self.entries[key]
        self.misses += 1
        raw = verify_block(desc, fetch(desc))
        if len(raw) <= self.capacity:
            while self.bytes + len(raw) > self.capacity:
                _, old = self.entries.popitem(last=False)
                self.bytes -= len(old)
            self.entries[key] = raw
            self.bytes += len(raw)
        return raw


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.key, self.session = secrets.token_bytes(32), secrets.token_bytes(16)
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(self.listener.close)
        self.listener.settimeout(1)
        self.listener.bind(('127.0.0.1', 0))
        self.listener.listen(1)
        self.tx = socket.create_connection(self.listener.getsockname(), 1)
        self.addCleanup(self.tx.close)
        self.rx, addr = self.listener.accept()
        self.addCleanup(self.rx.close)
        self.listener.close()
        self.assertEqual(addr[0], '127.0.0.1')
        self.receiver = Receiver(self.key, self.session)
        self.sent = 0
        self.revision = sha(b'NET06-INTEGRATED-TOY-V1')
        self.raws = [struct.pack('<128h', *([2,-1,3,4]*32)), struct.pack('<128h', *range(128))]
        self.payloads = {}
        blocks = []
        for i, raw in enumerate(self.raws):
            compressed = zlib.compress(raw)
            wire, codec = (compressed, 'zlib') if len(compressed) < len(raw) else (raw, 'raw')
            self.payloads[sha(wire)] = wire
            blocks.append(dict(offset=i*256, size=256, raw_sha=sha(raw), codec=codec, wire_size=len(wire), wire_sha=sha(wire)))
        self.manifest = canonical(dict(version=1, revision=self.revision, tensors=[dict(name='toy', dtype='i16', shape=[256], expert=None, blocks=blocks)]))
        self.plan = verify_manifest(self.manifest, sha(self.manifest), self.revision, {'toy': ('i16', (256,), None)})['toy']

    def transfer(self, payload):
        data = frame(self.key, self.session, self.receiver.seq, payload)
        self.tx.sendall(data)
        self.sent += len(data)
        return self.receiver.receive(self.rx)

    def fetch(self, desc):
        return self.transfer(self.payloads[desc.wire_sha])

    def test_pipeline_exact(self):
        cache = VerifiedCache(512)
        blocks = [cache.get(d, self.fetch) for d in self.plan]
        self.assertEqual(blocks, self.raws)
        # Split a toy dot product, transmit a lossless intermediate activation.
        x = tuple(i%7-3 for i in range(256))
        w = struct.unpack('<256h', b''.join(blocks))
        a = sum(x[i]*w[i] for i in range(128))
        state = struct.pack('<q', a)
        b = struct.unpack('<q', self.transfer(state))[0]
        out = b + sum(x[i]*w[i] for i in range(128,256))
        self.assertEqual(out, sum(u*v for u,v in zip(x,w)))
        before = self.sent
        self.assertEqual(cache.get(self.plan[0], self.fetch), self.raws[0])
        self.assertEqual(self.sent, before)
        self.assertEqual((cache.hits, cache.misses, cache.bytes), (1,2,512))
        self.assertEqual(self.receiver.charged, self.sent)

    def test_eviction(self):
        cache = VerifiedCache(256)
        for d in (*self.plan, self.plan[0]): cache.get(d, self.fetch)
        self.assertEqual((cache.hits, cache.misses, cache.bytes), (0,3,256))

    def test_zero_cache(self):
        cache = VerifiedCache(0)
        for _ in range(2): cache.get(self.plan[0], self.fetch)
        self.assertEqual((cache.hits, cache.misses, cache.bytes), (0,2,0))

    def test_authenticated_wrong_block(self):
        cache = VerifiedCache(512)
        with self.assertRaises(IntegrityError):
            cache.get(self.plan[0], lambda d: self.transfer(b'wrong but authenticated'))
        self.assertEqual(cache.bytes, 0)

    def test_corrupt_frame(self):
        cache = VerifiedCache(512)
        d = self.plan[0]
        packet = bytearray(frame(self.key,self.session,0,self.payloads[d.wire_sha]))
        packet[HEADER.size] ^= 1
        self.tx.sendall(packet)
        with self.assertRaises(Rejected): cache.get(d, lambda _: self.receiver.receive(self.rx))
        self.assertTrue(self.receiver.closed)
        self.assertEqual(cache.bytes, 0)

    def test_disconnect_no_cache_pollution(self):
        self.tx.shutdown(socket.SHUT_WR)
        cache = VerifiedCache(512)
        with self.assertRaises(Rejected): cache.get(self.plan[0], lambda _: self.receiver.receive(self.rx))
        self.assertEqual(cache.bytes, 0)

    def test_production_guard_hold(self):
        self.assertFalse(admit(ram_mib=4900,disk_mib=32000,soc_c=None,services_ok=True,paid=False,release_ok=False))


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(IntegrationTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps(dict(scope='synthetic i16, local TCP, not Qwen or device benchmark',tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful())))
    raise SystemExit(0 if result.wasSuccessful() else 1)
