"""Bounded synthetic BF16 mixed-bit + exact residual research. No model or network."""
import argparse
import hashlib
import json
import math
import random
import statistics
import struct
import time
import unittest
import zlib
from pathlib import Path

N = 4096
GROUP = 64
BITS = (4, 6, 8)
HEAD = struct.Struct('<4sHH')
GHEAD = struct.Struct('<Bf')
RHEAD = struct.Struct('<BI')


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def bfword(x):
    n = struct.unpack('<I', struct.pack('<f', x))[0]
    return ((n + 0x7fff + ((n >> 16) & 1)) >> 16) & 0xffff


def bfval(n):
    return struct.unpack('<f', struct.pack('<I', n << 16))[0]


def words(raw):
    if len(raw) != 2*N:
        raise ValueError('source length')
    return struct.unpack('<%dH' % N, raw)


def rawwords(v):
    return struct.pack('<%dH' % len(v), *v)


def pack(q, b):
    acc = used = 0
    out = bytearray()
    for i in q:
        if not -(1 << (b-1)) <= i < (1 << (b-1)):
            raise ValueError('code range')
        acc |= (i & ((1 << b)-1)) << used
        used += b
        while used >= 8:
            out.append(acc & 255)
            acc >>= 8
            used -= 8
    if used:
        out.append(acc)
    return bytes(out)


def unpack(data, b):
    if b not in BITS or len(data) != GROUP*b//8:
        raise ValueError('packed length')
    acc = used = pos = 0
    out = []
    for _ in range(GROUP):
        while used < b:
            acc |= data[pos] << used
            pos += 1
            used += 8
        v = acc & ((1 << b)-1)
        out.append(v - (1 << b) if v >= (1 << (b-1)) else v)
        acc >>= b
        used -= b
    return out


def fit(w, h, b, weighted):
    if not all(math.isfinite(x) for x in w):
        raise ValueError('nonfinite fixture')
    limit = (1 << (b-1))-1
    scale = f32(max(abs(x) for x in w)/limit or 1.0)
    def codes(s):
        return [max(-limit, min(limit, round(x/s))) for x in w]
    def objective(q, s):
        return sum(a*(x-bfval(bfword(s*y)))**2 for x,y,a in zip(w,q,h))
    q = codes(scale)
    best = (objective(q,scale),scale,q)
    if weighted:
        for _ in range(4):
            denom = sum(a*y*y for a,y in zip(h,q))
            if not denom:
                break
            s = f32(sum(a*x*y for a,x,y in zip(h,w,q))/denom)
            if not math.isfinite(s) or s <= 0:
                break
            q = codes(s)
            candidate = (objective(q,s),s,q)
            if candidate[0] < best[0]:
                best = candidate
            scale = s
    loss, scale, q = best
    return loss, GHEAD.pack(b,scale)+pack(q,b)


def encode(raw, h, policy):
    w = [bfval(n) for n in words(raw)]
    if len(h) != GROUP or any(not math.isfinite(x) or x < 0 for x in h):
        raise ValueError('calibration')
    rows = [w[i:i+GROUP] for i in range(0,N,GROUP)]
    if policy == 'mixed':
        fits = [{b:fit(row,h,b,True) for b in BITS} for row in rows]
        selected = [4]*len(rows)
        # 4->6 or 6->8 costs 16 bytes per group. Same base budget as uniform Q6.
        for _ in range(len(rows)):
            candidates = [(fits[i][b][0]-fits[i][b+2][0],-i)
                          for i,b in enumerate(selected) if b < 8]
            if not candidates or max(candidates)[0] <= 0:
                break
            _, neg_i = max(candidates)
            selected[-neg_i] += 2
        blocks = [fits[i][b][1] for i,b in enumerate(selected)]
    else:
        b = int(policy[1]); weighted = policy.endswith('w')
        selected = [b]*len(rows)
        blocks = [fit(row,h,b,weighted)[1] for row in rows]
    return HEAD.pack(b'AW25',N,GROUP)+b''.join(blocks), selected


def decode(base):
    if len(base) < HEAD.size or len(base) > HEAD.size+(GHEAD.size+GROUP)*N//GROUP:
        raise ValueError('base cap')
    magic,n,g = HEAD.unpack_from(base)
    if (magic,n,g) != (b'AW25',N,GROUP):
        raise ValueError('base header')
    offset = HEAD.size
    out = []
    for _ in range(N//GROUP):
        if offset+GHEAD.size > len(base):
            raise ValueError('group header')
        b,s = GHEAD.unpack_from(base,offset)
        offset += GHEAD.size
        if b not in BITS or not math.isfinite(s) or s <= 0:
            raise ValueError('group config')
        size = GROUP*b//8
        q = unpack(base[offset:offset+size],b)
        offset += size
        out.extend(bfword(s*x) for x in q)
    if offset != len(base):
        raise ValueError('trailing base')
    return rawwords(out)


def shuffle(raw):
    return raw[::2]+raw[1::2]


def unshuffle(data):
    a = bytearray(len(data)); half = len(data)//2
    a[::2] = data[:half]; a[1::2] = data[half:]
    return bytes(a)


def compress_exact(raw):
    if len(raw) != 2*N:
        raise ValueError('exact length')
    variants = [(0,raw),(1,zlib.compress(raw,6)),(2,zlib.compress(shuffle(raw),6))]
    mode,payload = min(variants,key=lambda x:(len(x[1]),x[0]))
    return RHEAD.pack(mode,len(payload))+hashlib.sha256(raw).digest()+payload


def decompress_exact(blob):
    if not RHEAD.size+32 <= len(blob) <= 2*N+RHEAD.size+32:
        raise ValueError('exact cap')
    mode,n = RHEAD.unpack_from(blob)
    digest,payload = blob[RHEAD.size:RHEAD.size+32],blob[RHEAD.size+32:]
    if n != len(payload) or mode not in (0,1,2):
        raise ValueError('exact header')
    if mode:
        dec = zlib.decompressobj()
        raw = dec.decompress(payload,2*N+1)
        if not dec.eof or dec.unused_data or dec.unconsumed_tail:
            raise ValueError('invalid compressed stream')
        if mode == 2:
            if len(raw) != 2*N:
                raise ValueError('exact length')
            raw = unshuffle(raw)
    else:
        raw = payload
    if len(raw) != 2*N or hashlib.sha256(raw).digest() != digest:
        raise ValueError('exact integrity')
    return raw


def residual(raw, base):
    pred = decode(base)
    return compress_exact(bytes(a^b for a,b in zip(raw,pred)))


def restore(base, correction, expected):
    pred = decode(base)
    res = decompress_exact(correction)
    raw = bytes(a^b for a,b in zip(pred,res))
    if hashlib.sha256(raw).digest() != expected:
        raise ValueError('source integrity')
    return raw


def fixture(seed, kind):
    rng = random.Random(seed)
    if kind == 'normal':
        vals = [rng.gauss(0,.04) for _ in range(N)]
    elif kind == 'outlier':
        vals = [rng.gauss(0,.04)*(16 if i%GROUP==0 else 1) for i in range(N)]
    elif kind == 'grid':
        vals = [rng.randint(-7,7)/256 for _ in range(N)]
    elif kind == 'wide':
        vals = [rng.gauss(0,2**rng.randint(-15,0)) for _ in range(N)]
    else:
        raise ValueError('fixture')
    # Separate calibration and holdout RNGs; heldout includes a shifted profile.
    train = random.Random(seed+10000)
    test = random.Random(seed+20000)
    calibration = [[train.gauss(0,1 if j<16 else .15) for j in range(GROUP)] for _ in range(16)]
    h = [sum(x[j]*x[j] for x in calibration)/len(calibration) for j in range(GROUP)]
    held = [[test.gauss(0,(1 if j<16 else .15) if k<8 else (.15 if j<16 else 1))
             for j in range(GROUP)] for k in range(16)]
    return rawwords([bfword(x) for x in vals]),h,held


def project(raw, xs):
    w = [bfval(n) for n in words(raw)]
    return [sum(a*b for a,b in zip(w[i:i+GROUP],x)) for x in xs for i in range(0,N,GROUP)]


def rel(a,b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/max(1e-30,sum(x*x for x in a)))


def bench():
    rows=[]
    for kind in ('normal','outlier','grid','wide'):
        for seed in (25,26,27,28):
            raw,h,xs=fixture(seed,kind)
            expected=hashlib.sha256(raw).digest()
            ref=project(raw,xs)
            direct=compress_exact(raw)
            assert decompress_exact(direct)==raw
            for policy in ('q4','q6','q8','q6w','mixed'):
                base,bits=encode(raw,h,policy)
                correction=residual(raw,base)
                assert restore(base,correction,expected)==raw
                approx=decode(base)
                out=project(approx,xs)
                # Include stored independent source digest (32 bytes) for two-layer archive.
                rows.append(dict(kind=kind,seed=seed,policy=policy,raw_bytes=len(raw),
                    direct_exact_bytes=len(direct),base_bytes=len(base),residual_bytes=len(correction),
                    exact_total_bytes=len(base)+len(correction)+32,
                    heldout_rel_l2=rel(ref,out),shifted_rel_l2=rel(ref[len(ref)//2:],out[len(out)//2:]),
                    q4_groups=bits.count(4),q6_groups=bits.count(6),q8_groups=bits.count(8),
                    source_sha256=expected.hex(),base_sha256=hashlib.sha256(base).hexdigest()))
    return rows


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,cls.h,cls.xs=fixture(25,'normal')
        cls.base,_=encode(cls.raw,cls.h,'mixed')
        cls.correction=residual(cls.raw,cls.base)
        cls.digest=hashlib.sha256(cls.raw).digest()
    def test_signed_packing(self):
        for b in BITS:
            q=[i%(1<<b)-(1<<(b-1)) for i in range(GROUP)]
            self.assertEqual(unpack(pack(q,b),b),q)
    def test_exact_roundtrip(self):
        for kind in ('normal','outlier','grid','wide'):
            raw,_,_=fixture(25,kind)
            self.assertEqual(decompress_exact(compress_exact(raw)),raw)
    def test_exact_residual(self):
        self.assertEqual(restore(self.base,self.correction,self.digest),self.raw)
    def test_exact_projection(self):
        self.assertEqual(project(restore(self.base,self.correction,self.digest),self.xs),project(self.raw,self.xs))
    def test_same_budget(self):
        self.assertLessEqual(len(self.base),len(encode(self.raw,self.h,'q6')[0]))
    def test_deterministic(self):
        self.assertEqual(encode(self.raw,self.h,'mixed')[0],self.base)
    def test_truncated_base(self):
        with self.assertRaises(ValueError):decode(self.base[:-1])
    def test_trailing_base(self):
        with self.assertRaises(ValueError):decode(self.base+b'x')
    def test_wrong_source_digest(self):
        with self.assertRaises(ValueError):restore(self.base,self.correction,b'0'*32)
    def test_corrupt_residual(self):
        damaged=bytearray(self.correction); damaged[-1]^=1
        with self.assertRaises((ValueError,zlib.error)):decompress_exact(damaged)
    def test_bounded_decompression(self):
        blob=zlib.compress(b'0'*(2*N+1))
        with self.assertRaises(ValueError):decompress_exact(RHEAD.pack(1,len(blob))+b'0'*32+blob)
    def test_invalid_bitwidth(self):
        damaged=bytearray(self.base); damaged[HEAD.size]=3
        with self.assertRaises(ValueError):decode(damaged)
    def test_nonfinite_source(self):
        damaged=bytearray(self.raw); damaged[:2]=b'\x80\x7f'
        with self.assertRaises(ValueError):encode(damaged,self.h,'q6')


def timing():
    raw,h,xs=fixture(25,'normal')
    base,_=encode(raw,h,'mixed'); correction=residual(raw,base)
    exact=compress_exact(raw); digest=hashlib.sha256(raw).digest()
    fns={'raw_projection':lambda:project(raw,xs[:1]),
         'lossless_decode_projection':lambda:project(decompress_exact(exact),xs[:1]),
         'mixed_decode_projection':lambda:project(decode(base),xs[:1]),
         'exact_residual_projection':lambda:project(restore(base,correction,digest),xs[:1])}
    out={}
    for name,fn in fns.items():
        fn(); samples=[]
        for _ in range(9):
            t=time.perf_counter_ns();fn();samples.append(time.perf_counter_ns()-t)
        out[name]=statistics.median(samples)/1e6
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--bench',action='store_true');args=ap.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report={'run_id':'WEIGHT25-20261215-001','scope':'synthetic BF16, Python, not Qwen4 or native kernel',
            'tests':result.testsRun,'passed':result.wasSuccessful(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.bench and result.wasSuccessful():
        report['rows']=bench();report['timing_ms_median']=timing()
    print(json.dumps(report,sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
