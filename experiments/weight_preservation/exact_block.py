"""WEIGHT26: bounded exact BF16 archive experiment, stdlib only.
No model files, network, packages or live service access.
"""
import argparse
import hashlib
import json
import statistics
import struct
import time
import unittest
import zlib
from pathlib import Path

# A full block has a length and exact source digest. Split blocks have an
# additional byte for per-plane codec flags and 4 bytes for the first length.
HEAD = struct.Struct('<4sBBI32s')
SPLIT = struct.Struct('<BI')
MAX_RAW = 65536
RAW, ZLIB, SHUFFLE, PLANES = range(4)


def sha(raw):
    return hashlib.sha256(raw).digest()


def check_raw(raw):
    if not isinstance(raw, bytes) or not 2 <= len(raw) <= MAX_RAW or len(raw) % 2:
        raise ValueError('invalid raw block')


def inflate(payload, n):
    if not 0 < n <= MAX_RAW:
        raise ValueError('decode size')
    d = zlib.decompressobj()
    result = d.decompress(payload, n + 1)
    if len(result) != n or not d.eof or d.unused_data or d.unconsumed_tail:
        raise ValueError('invalid compressed stream')
    return result


def merge(low, high):
    if len(low) != len(high):
        raise ValueError('plane size')
    raw = bytearray(2 * len(low))
    raw[::2], raw[1::2] = low, high
    return bytes(raw)


def frame(raw, mode, payload):
    return HEAD.pack(b'AW26', 1, mode, len(raw), sha(raw)) + payload


def candidates(raw, levels=(1, 6)):
    check_raw(raw)
    out = {'raw': frame(raw, RAW, raw)}
    low, high = raw[::2], raw[1::2]
    shuffled = low + high
    for level in levels:
        if level not in (1, 6):
            raise ValueError('unsupported level')
        out['zlib%d' % level] = frame(raw, ZLIB, zlib.compress(raw, level))
        out['shuffle%d' % level] = frame(raw, SHUFFLE, zlib.compress(shuffled, level))
        lo, hi = zlib.compress(low, level), zlib.compress(high, level)
        flags = 0
        if len(lo) < len(low): flags |= 1
        else: lo = low
        if len(hi) < len(high): flags |= 2
        else: hi = high
        out['planes%d' % level] = frame(raw, PLANES, SPLIT.pack(flags,len(lo)) + lo + hi)
    return out


def choose(raw, policy):
    # Fast means encoder level 1 only, not a guarantee of faster decode.
    if policy not in ('level1', 'compact'):
        raise ValueError('unknown policy')
    c = candidates(raw, (1,) if policy == 'level1' else (1,6))
    # Deterministic byte-count selection; favor raw on equal size.
    name = min(c, key=lambda k:(len(c[k]), k != 'raw', k))
    return name,c[name]


def decode(blob, pin):
    if not isinstance(pin, bytes) or len(pin) != 32:
        raise ValueError('independent source pin required')
    if not HEAD.size <= len(blob) <= HEAD.size + MAX_RAW:
        raise ValueError('encoded size cap')
    magic, ver, mode, n, digest = HEAD.unpack_from(blob)
    if magic != b'AW26' or ver != 1 or mode not in (RAW,ZLIB,SHUFFLE,PLANES):
        raise ValueError('invalid header')
    if n < 2 or n > MAX_RAW or n % 2 or digest != pin:
        raise ValueError('source size or pin')
    payload = blob[HEAD.size:]
    if len(payload) > n:
        raise ValueError('stored expansion')
    if mode == RAW:
        raw = payload
    elif mode == ZLIB:
        raw = inflate(payload,n)
    elif mode == SHUFFLE:
        s = inflate(payload,n)
        raw = merge(s[:n//2],s[n//2:])
    else:
        if len(payload) < SPLIT.size:
            raise ValueError('plane header')
        flags, lo_len = SPLIT.unpack_from(payload)
        if flags > 3 or not 0 < lo_len < len(payload)-SPLIT.size:
            raise ValueError('plane lengths')
        lo = payload[SPLIT.size:SPLIT.size+lo_len]
        hi = payload[SPLIT.size+lo_len:]
        lo = inflate(lo,n//2) if flags & 1 else lo
        hi = inflate(hi,n//2) if flags & 2 else hi
        if len(lo) != n//2 or len(hi) != n//2:
            raise ValueError('plane lengths')
        raw = merge(lo,hi)
    if len(raw) != n or sha(raw) != pin:
        raise ValueError('source integrity')
    return raw


def legacy_encode(raw):
    # Same exact raw/zlib6/shuffle6 policy and 37-byte metadata as WEIGHT25.
    pairs = [(0,raw),(1,zlib.compress(raw,6)),(2,zlib.compress(raw[::2]+raw[1::2],6))]
    mode,payload = min(pairs,key=lambda p:(len(p[1]),p[0]))
    return struct.pack('<BI',mode,len(payload))+sha(raw)+payload


def legacy_decode(blob,pin,n):
    if len(blob)<37 or len(blob)>37+n:raise ValueError('legacy cap')
    mode,size=struct.unpack_from('<BI',blob)
    p=blob[37:]
    if size!=len(p) or blob[5:37]!=pin or mode not in (0,1,2):raise ValueError('legacy header')
    raw=inflate(p,n) if mode else p
    if mode==2:raw=merge(raw[:n//2],raw[n//2:])
    if len(raw)!=n or sha(raw)!=pin:raise ValueError('legacy integrity')
    return raw


class Tests(unittest.TestCase):
    def test_all_bit_patterns(self):
        # BF16 bit patterns, including nonfinite values and signed zeros.
        raw=struct.pack('<32768H',*range(32768))
        for p in ('level1','compact'):
            _,b=choose(raw,p);self.assertEqual(decode(b,sha(raw)),raw)
        raw=struct.pack('<32768H',*range(32768,65536))
        for p in ('level1','compact'):
            _,b=choose(raw,p);self.assertEqual(decode(b,sha(raw)),raw)
    def test_modes(self):
        raw=bytes([5,63])*4096
        for k,b in candidates(raw).items():
            if len(b)<=HEAD.size+len(raw):self.assertEqual(decode(b,sha(raw)),raw,k)
    def test_raw_fallback(self):
        import random
        raw=random.Random(42).randbytes(8192)
        name,b=choose(raw,'compact');self.assertEqual(name,'raw');self.assertEqual(len(b),len(raw)+HEAD.size)
    def test_two_byte(self):
        raw=b'\xff\xff';self.assertEqual(decode(choose(raw,'compact')[1],sha(raw)),raw)
    def test_bound(self):
        for raw in (b'',b'x',b'a'*(MAX_RAW+2)):
            with self.assertRaises(ValueError):choose(raw,'compact')
    def test_bad_pin(self):
        raw=b'xy'*10
        with self.assertRaises(ValueError):decode(choose(raw,'compact')[1],b'0'*32)
    def test_truncated(self):
        raw=b'xy'*4096
        with self.assertRaises((ValueError,zlib.error)):decode(choose(raw,'compact')[1][:-1],sha(raw))
    def test_trailing(self):
        raw=b'xy'*4096
        with self.assertRaises(ValueError):decode(frame(raw,ZLIB,zlib.compress(raw)+b'x'),sha(raw))
    def test_bomb(self):
        raw=b'a'*4096
        with self.assertRaises(ValueError):decode(frame(raw,ZLIB,zlib.compress(raw*32)),sha(raw))
    def test_invalid_plane(self):
        raw=b'xy'*4096
        for flags,n in ((4,1),(1,0),(0,100)):
            with self.assertRaises(ValueError):decode(frame(raw,PLANES,SPLIT.pack(flags,n)+b'ab'),sha(raw))
    def test_wrong_version(self):
        raw=b'xy'*100;blob=bytearray(choose(raw,'compact')[1]);blob[4]=2
        with self.assertRaises(ValueError):decode(blob,sha(raw))
    def test_corruption(self):
        raw=b'xy'*100;blob=bytearray(frame(raw,RAW,raw));blob[-1]^=1
        with self.assertRaises(ValueError):decode(blob,sha(raw))
    def test_compact_size(self):
        raw=b'xy'*100
        self.assertLessEqual(len(choose(raw,'compact')[1]),len(choose(raw,'level1')[1]))
    def test_legacy(self):
        raw=b'xy'*100
        self.assertEqual(legacy_decode(legacy_encode(raw),sha(raw),len(raw)),raw)


def median_us(fn,repeat=21):
    fn();samples=[]
    for _ in range(repeat):
        start=time.perf_counter_ns();fn();samples.append(time.perf_counter_ns()-start)
    return statistics.median(samples)/1000


def bench():
    # Pinned WEIGHT25 fixture generator, independent heldout seeds 29..32.
    from weight_probe import fixture
    rows=[]
    for kind in ('normal','outlier','grid','wide'):
        for seed in range(25,33):
            raw,_,_=fixture(seed,kind)
            pin=sha(raw)
            old=legacy_encode(raw)
            assert legacy_decode(old,pin,len(raw))==raw
            for p in ('level1','compact'):
                name,b=choose(raw,p)
                assert decode(b,pin)==raw
                row=dict(kind=kind,seed=seed,split='heldout' if seed>=29 else 'development',policy=p,selected=name,
                         raw_bytes=len(raw),legacy_bytes=len(old),stored_bytes=len(b),raw_sha256=pin.hex(),stored_sha256=sha(b).hex(),
                         legacy_encode_us=median_us(lambda:legacy_encode(raw),9),
                         encode_us=median_us(lambda:choose(raw,p),9),
                         legacy_decode_us=median_us(lambda:legacy_decode(old,pin,len(raw))),
                         decode_us=median_us(lambda:decode(b,pin)))
                rows.append(row)
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--bench',action='store_true');args=ap.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(run_id='WEIGHT26-EXACT-BLOCK-001',scope='synthetic BF16 exact blocks; host Python, no model',
                passed=result.wasSuccessful(),tests=result.testsRun,source_sha256=sha(Path(__file__).read_bytes()).hex())
    if args.bench and result.wasSuccessful():report['rows']=bench()
    print(json.dumps(report,sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
