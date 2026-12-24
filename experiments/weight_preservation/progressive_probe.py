"""WEIGHT28: progressive multi-layer synthetic parity, no model or service access."""
import argparse
from collections import Counter, OrderedDict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
import unittest

import exact_block as ex
import weight_probe as wp

LAYERS = 4
SIZE = 8192
DIM = 64
PINS = {'exact_block.py': '5222a98c181ab62b496f692cc75fe1d7ef8cf9d6f801f19d5c3f273922793277',
        'weight_probe.py': '7839f7287193d014a8f093c01c1ee988cd6c0082b41b3fb54e46aa5766d0a333'}


def verify_sources():
    for name, expected in PINS.items():
        actual = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('dependency hash: ' + name)


def select(raw):
    if len(raw) != SIZE:
        raise ValueError('matrix size')
    # One outer codec tag and one independently trusted 32-byte pin per matrix.
    opts = [(b'R'+raw, 'raw'), (b'L'+ex.legacy_encode(raw), 'legacy')]
    for p in ('level1','compact'):
        name, blob = ex.choose(raw,p)
        opts.append((b'A'+blob, name))
    return min(opts,key=lambda x:len(x[0]))


def restore(blob,pin):
    if not isinstance(blob,bytes) or not 1 < len(blob) <= SIZE+1:
        raise ValueError('archive size')
    kind,body = blob[:1],blob[1:]
    if kind == b'R': raw=body
    elif kind == b'L': raw=ex.legacy_decode(body,pin,SIZE)
    elif kind == b'A': raw=ex.decode(body,pin)
    else: raise ValueError('archive tag')
    if len(raw)!=SIZE or ex.sha(raw)!=pin:
        raise ValueError('matrix integrity')
    return raw


class Store:
    def __init__(self, blobs,pins,cache_bytes):
        if len(blobs)!=LAYERS or len(pins)!=LAYERS or type(cache_bytes) is not int or not 0<=cache_bytes<=LAYERS*SIZE:
            raise ValueError('store config')
        self.blobs,self.pins=tuple(blobs),tuple(pins)
        self.cap=cache_bytes
        self.cache=OrderedDict()
        self.hits=self.misses=self.read_bytes=self.peak=0
    def get(self,i):
        if type(i) is not int or not 0<=i<LAYERS:raise ValueError('layer index')
        if i in self.cache:
            self.hits+=1;self.cache.move_to_end(i);return self.cache[i]
        self.misses+=1;self.read_bytes+=len(self.blobs[i])+32
        raw=restore(self.blobs[i],self.pins[i])
        if self.cap>=SIZE:
            while (len(self.cache)+1)*SIZE>self.cap:self.cache.popitem(last=False)
            self.cache[i]=raw;self.peak=max(self.peak,len(self.cache)*SIZE)
        return raw


def layer(raw,x):
    w=[wp.bfval(v) for v in wp.words(raw)]
    return [math.tanh(x[i]+sum(a*b for a,b in zip(w[i*DIM:(i+1)*DIM],x))) for i in range(DIM)]


def forward(get,x):
    states=[]
    for i in range(LAYERS):
        x=layer(get(i),x);states.append(x)
    return states


def top(x): return max(range(len(x)),key=lambda i:x[i])


def fixture(seed,kind):
    raw,h=[],[]
    for i in range(LAYERS):
        b,cal,_=wp.fixture(seed*10+i,kind);raw.append(b);h.append(cal)
    rng=random.Random(seed+913)
    x=[[rng.gauss(0,1 if j<16 else .15) for j in range(DIM)] for _ in range(4)]
    x += [[rng.gauss(0,.15 if j<16 else 1) for j in range(DIM)] for _ in range(4)]
    return raw,h,x


def bench():
    rows=[]
    # Fixed new seeds, no choice is fitted to the test inputs.
    for kind in ('normal','outlier','grid','wide'):
        for seed in (201,202,203,204):
            raw,h,x=fixture(seed,kind);pins=[ex.sha(b) for b in raw]
            pairs=[select(b) for b in raw];blobs=[p[0] for p in pairs]
            ref=[forward(raw.__getitem__,v) for v in x]
            for cap in (0,SIZE,LAYERS*SIZE):
                s=Store(blobs,pins,cap);start=time.perf_counter_ns()
                got=[forward(s.get,v) for v in x]
                elapsed=(time.perf_counter_ns()-start)/1e6
                assert got==ref and s.peak<=cap
                rows.append(dict(kind=kind,seed=seed,mode='exact',cache_bytes=cap,
                    archive_bytes=sum(len(b)+32 for b in blobs),raw_bytes=sum(len(b)+33 for b in raw),
                    codecs=dict(Counter(p[1] for p in pairs)),layer_exact=LAYERS*len(x),
                    top_agree=len(x),examples=len(x),hits=s.hits,misses=s.misses,
                    app_read_bytes=s.read_bytes,peak_cache=s.peak,elapsed_ms=elapsed,
                    output_sha256=hashlib.sha256(json.dumps(got,separators=(',',':')).encode()).hexdigest()))
            for mode in ('q6','mixed'):
                base=[wp.encode(b,c,mode)[0] for b,c in zip(raw,h)]
                decoded=[wp.decode(b) for b in base]
                got=[forward(decoded.__getitem__,v) for v in x]
                # Approximate base-only representation: independent original hashes,
                # exact archive/correction and production metadata are not included.
                rows.append(dict(kind=kind,seed=seed,mode=mode,base_only_bytes=sum(map(len,base)),
                    layer_l2=[wp.rel([z[i][j] for z in ref for j in range(DIM)],
                                     [z[i][j] for z in got for j in range(DIM)]) for i in range(LAYERS)],
                    top_agree=sum(top(a[-1])==top(b[-1]) for a,b in zip(ref,got)),examples=len(x),
                    shifted_final_l2=wp.rel([v[-1][j] for v in ref[4:] for j in range(DIM)],
                                          [v[-1][j] for v in got[4:] for j in range(DIM)])))
    return rows


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,cls.h,cls.x=fixture(101,'normal')
        cls.pins=[ex.sha(b) for b in cls.raw]
        cls.blobs=[select(b)[0] for b in cls.raw]
    def test_dependency_pins(self):verify_sources()
    def test_no_expansion_vs_raw(self):
        for b in self.blobs:self.assertLessEqual(len(b)+32,SIZE+33)
    def test_all_layers_exact(self):
        s=Store(self.blobs,self.pins,SIZE)
        for x in self.x:self.assertEqual(forward(s.get,x),forward(self.raw.__getitem__,x))
    def test_cache_full(self):
        s=Store(self.blobs,self.pins,LAYERS*SIZE)
        for i in list(range(LAYERS))*2:s.get(i)
        self.assertEqual((s.hits,s.misses,s.peak),(4,4,LAYERS*SIZE))
    def test_cache_bound(self):
        s=Store(self.blobs,self.pins,SIZE+1)
        for i in (0,1,1,0):s.get(i)
        self.assertEqual((s.hits,s.misses,s.peak),(1,3,SIZE))
    def test_no_cache(self):
        s=Store(self.blobs,self.pins,0);s.get(0);s.get(0)
        self.assertEqual((s.hits,s.misses,s.peak),(0,2,0))
    def test_wrong_pin(self):
        s=Store(self.blobs,[b'0'*32]+self.pins[1:],SIZE)
        with self.assertRaises(ValueError):s.get(0)
        self.assertEqual(len(s.cache),0)
    def test_bad_tag(self):
        with self.assertRaises(ValueError):restore(b'X'+self.raw[0],self.pins[0])
    def test_corrupt_raw(self):
        b=bytearray(b'R'+self.raw[0]);b[-1]^=1
        with self.assertRaises(ValueError):restore(bytes(b),self.pins[0])
    def test_bad_index(self):
        s=Store(self.blobs,self.pins,SIZE)
        for i in (-1,4,True):
            with self.assertRaises(ValueError):s.get(i)
    def test_invalid_capacity(self):
        for cap in (-1,True,LAYERS*SIZE+1):
            with self.assertRaises(ValueError):Store(self.blobs,self.pins,cap)
    def test_legacy_candidate(self):
        b=self.raw[0];self.assertEqual(restore(b'L'+ex.legacy_encode(b),ex.sha(b)),b)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--bench',action='store_true');a=ap.parse_args()
    verify_sources()
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(run_id='WEIGHT28-PROGRESSIVE-001',scope='four-layer synthetic residual network; not Qwen4',tests=r.testsRun,passed=r.wasSuccessful(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if a.bench and r.wasSuccessful():report['rows']=bench()
    print(json.dumps(report,sort_keys=True))
    raise SystemExit(0 if r.wasSuccessful() else 1)
