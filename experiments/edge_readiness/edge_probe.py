"""Atom edge research: bounded verified reads, exact integers and admission diagnostics.
Synthetic data only, no network, model loading, device mutation or external packages.
"""
import argparse
import hashlib
import json
import mmap
import os
import random
import struct
import tempfile
import time
import unittest
from collections import OrderedDict
from pathlib import Path

BLOCK = 65536
BLOCKS = 64
MAX_CACHE = 2 * 1024**2
SEED = 20261215


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Rejected(ValueError):
    pass


def int64_table(values):
    if any(type(x) is not int or not -(2**63) <= x < 2**63 for x in values):
        raise Rejected('int64 constants required')
    return struct.pack('<' + 'q'*len(values), *values)


def diagnostic_gate(sample):
    """Diagnostic candidate only. Never changes or grants a runtime release."""
    reasons = []
    for field in ('fresh', 'atom_services_ok', 'integrity_ok', 'exclusive_lock_ok',
                  'power_ok', 'release_ok', 'thermal_ok', 'budget_ok'):
        if sample.get(field) is not True:
            reasons.append(field)
    for field, minimum in (('ram_mib', 2048), ('disk_mib', 1024)):
        value = sample.get(field)
        if type(value) is not int or value < minimum:
            reasons.append(field)
    return {'diagnostic_ready': not reasons, 'blockers': reasons,
            'runtime_authorized': False}


class Reader:
    """Single-threaded immutable synthetic store; bounded decoded-payload LRU."""
    def __init__(self, path, pins, mode, capacity):
        if mode not in ('pread', 'mmap') or type(capacity) is not int or not 0 <= capacity <= MAX_CACHE:
            raise Rejected('configuration')
        self.pins = tuple(pins)
        if len(self.pins) != BLOCKS:
            raise Rejected('inventory')
        self.mode, self.capacity = mode, capacity
        self.cache = OrderedDict()
        self.resident = self.peak = self.hits = self.misses = self.read_bytes = 0
        self.fd = os.open(path, os.O_RDONLY)
        self.mm = None
        try:
            if os.fstat(self.fd).st_size != BLOCK*BLOCKS:
                raise Rejected('file size')
            if mode == 'mmap':
                self.mm = mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.cache.clear()
        self.resident = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def get(self, index):
        if self.fd is None or type(index) is not int or not 0 <= index < BLOCKS:
            raise Rejected('index/closed')
        if index in self.cache:
            self.cache.move_to_end(index)
            self.hits += 1
            return self.cache[index]
        self.misses += 1
        offset = index*BLOCK
        # mmap requires an immutable backing file; no concurrent truncation supported.
        if os.fstat(self.fd).st_size != BLOCK*BLOCKS:
            raise Rejected('file size changed')
        raw = os.pread(self.fd, BLOCK, offset) if self.mm is None else self.mm[offset:offset+BLOCK]
        self.read_bytes += len(raw)
        if len(raw) != BLOCK or sha(raw) != self.pins[index]:
            raise Rejected('block integrity')
        if BLOCK <= self.capacity:
            while self.resident+BLOCK > self.capacity:
                _, old = self.cache.popitem(last=False)
                self.resident -= len(old)
            self.cache[index] = raw
            self.resident += BLOCK
            self.peak = max(self.peak, self.resident)
        return raw


def fixture(path):
    rng = random.Random(SEED)
    pins = []
    with path.open('xb') as f:
        for _ in range(BLOCKS):
            data = rng.randbytes(BLOCK)
            pins.append(sha(data))
            f.write(data)
    return pins


def trace(kind):
    rng = random.Random(SEED+1)
    if kind == 'sequential':
        return [i % BLOCKS for i in range(256)]
    if kind == 'hot':
        return [rng.randrange(4 if rng.random() < .85 else BLOCKS) for _ in range(256)]
    if kind == 'uniform':
        return [rng.randrange(BLOCKS) for _ in range(256)]
    raise Rejected('trace')


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix='atom-edge-tests-')
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.path = cls.root/'fixture.bin'
        cls.pins = fixture(cls.path)

    def test_read_modes_equal(self):
        with Reader(self.path,self.pins,'pread',BLOCK) as a, Reader(self.path,self.pins,'mmap',BLOCK) as b:
            for index in (0, 63, 31, 0):
                self.assertEqual(a.get(index), b.get(index))

    def test_cache_hit(self):
        with Reader(self.path,self.pins,'pread',BLOCK) as r:
            r.get(0); r.get(0)
            self.assertEqual((r.hits,r.misses,r.read_bytes),(1,1,BLOCK))

    def test_lru_eviction(self):
        with Reader(self.path,self.pins,'mmap',2*BLOCK) as r:
            for i in (0,1,0,2,1): r.get(i)
            self.assertEqual((r.hits,r.misses,r.peak),(1,4,2*BLOCK))

    def test_zero_cache(self):
        with Reader(self.path,self.pins,'pread',0) as r:
            r.get(1); r.get(1)
            self.assertEqual((r.hits,r.resident,r.read_bytes),(0,0,2*BLOCK))

    def test_subblock_budget(self):
        with Reader(self.path,self.pins,'pread',BLOCK-1) as r:
            r.get(1)
            self.assertEqual(r.peak,0)

    def test_wrong_pin(self):
        pins=list(self.pins); pins[0]=sha(b'wrong')
        with Reader(self.path,pins,'pread',BLOCK) as r:
            with self.assertRaises(Rejected): r.get(0)
            self.assertEqual(r.resident,0)

    def test_missing_inventory(self):
        with self.assertRaises(Rejected): Reader(self.path,self.pins[:-1],'pread',0)

    def test_bad_index(self):
        with Reader(self.path,self.pins,'mmap',BLOCK) as r:
            for x in (-1,64,True,0.5):
                with self.assertRaises(Rejected): r.get(x)

    def test_oversize_cache(self):
        with self.assertRaises(Rejected): Reader(self.path,self.pins,'pread',MAX_CACHE+1)

    def test_closed(self):
        with Reader(self.path,self.pins,'pread',BLOCK) as r: r.get(0)
        with self.assertRaises(Rejected): r.get(0)

    def test_short_file(self):
        p=self.root/'short.bin'; p.write_bytes(b'123')
        with self.assertRaises(Rejected): Reader(p,self.pins,'pread',0)

    def test_exact_ple_constants(self):
        # Synthetic integers resembling large hash multipliers, not model constants.
        values=[2**45+1,2**44+3,-(2**42+7)]
        self.assertEqual(list(struct.unpack('<3q',int64_table(values))),values)
        self.assertTrue(any(int(struct.unpack('<f',struct.pack('<f',x))[0])!=x for x in values))

    def test_ple_reject_float(self):
        for value in (1.0,True,2**63):
            with self.assertRaises(Rejected): int64_table([value])

    def test_unknown_gate(self):
        r=diagnostic_gate({'ram_mib':4900,'disk_mib':30000})
        self.assertFalse(r['diagnostic_ready']); self.assertFalse(r['runtime_authorized'])
        self.assertIn('thermal_ok',r['blockers'])

    def test_hold_gate(self):
        x={k:True for k in ('fresh','atom_services_ok','integrity_ok','exclusive_lock_ok','power_ok','release_ok','thermal_ok','budget_ok')}
        x.update(ram_mib=4900,disk_mib=30000,release_ok=False)
        self.assertEqual(diagnostic_gate(x)['blockers'],['release_ok'])
        x['release_ok']=True
        self.assertTrue(diagnostic_gate(x)['diagnostic_ready'])
        self.assertFalse(diagnostic_gate(x)['runtime_authorized'])

    def test_ram_gate(self):
        self.assertIn('ram_mib',diagnostic_gate({'ram_mib':1024})['blockers'])


def benchmark():
    rows=[]
    with tempfile.TemporaryDirectory(prefix='atom-edge-bench-') as tmp:
        path=Path(tmp)/'fixture.bin'; pins=fixture(path)
        for kind in ('sequential','hot','uniform'):
            requests=trace(kind)
            checksums=set()
            for mode in ('pread','mmap'):
                for capacity in (0,2*BLOCK,8*BLOCK,MAX_CACHE):
                    with Reader(path,pins,mode,capacity) as r:
                        digest=hashlib.sha256(); times=[]
                        start=time.perf_counter_ns()
                        for i in requests:
                            t=time.perf_counter_ns(); data=r.get(i); times.append(time.perf_counter_ns()-t)
                            digest.update(data)
                        elapsed=time.perf_counter_ns()-start
                        checksums.add(digest.hexdigest())
                        assert r.hits+r.misses==len(requests) and r.peak<=capacity
                        assert r.read_bytes==r.misses*BLOCK
                        rows.append(dict(trace=kind,mode=mode,cache_bytes=capacity,hits=r.hits,misses=r.misses,
                                         app_read_bytes=r.read_bytes,peak_cache_bytes=r.peak,elapsed_ms=elapsed/1e6,
                                         p95_read_us=sorted(times)[(95*len(times)+99)//100-1]/1000,
                                         output_sha256=digest.hexdigest()))
            assert len(checksums)==1
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--bench',action='store_true'); args=ap.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(run_id='EDGE20-20261215-001',tests=result.testsRun,passed=result.wasSuccessful(),
                source_sha256=sha(Path(__file__).read_bytes()),scope='synthetic 4 MiB fixture, host file API, not physical storage I/O, Qwen4 or RG406V benchmark')
    if args.bench and result.wasSuccessful(): report['benchmarks']=benchmark()
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
