"""NET-04: synthetic partition/activation-state transport, CPU only."""
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path
import numpy as np

CODECS = ('raw', 'zlib', 'int8', 'int4')
SEEDS = range(16)


def encode(a, codec):
    a = np.ascontiguousarray(a, dtype='<f4')
    if not np.isfinite(a).all() or a.size == 0:
        raise ValueError('nonfinite/empty input')
    raw = a.tobytes()
    if codec == 'raw':
        return raw
    if codec == 'zlib':
        return zlib.compress(raw, 6)
    limit = 127 if codec == 'int8' else 7
    if codec not in ('int8', 'int4'):
        raise ValueError('codec')
    scale = np.float32(max(float(np.max(np.abs(a))) / limit, 1e-30))
    q = np.clip(np.rint(a.ravel()/scale), -limit, limit).astype(np.int8)
    if codec == 'int8':
        return struct.pack('<f', scale) + q.tobytes()
    u = (q.astype(np.int16) + 7).astype(np.uint8)
    if u.size % 2:
        u = np.append(u, np.uint8(7))
    return struct.pack('<f', scale) + (u[::2] | (u[1::2] << 4)).tobytes()


def decode(blob, codec, shape):
    n = int(np.prod(shape))
    if n <= 0 or n > 1048576:
        raise ValueError('shape cap')
    if codec in ('raw', 'zlib'):
        if codec == 'zlib':
            obj = zlib.decompressobj()
            raw = obj.decompress(blob, 4*n+1)
            if not obj.eof or obj.unused_data or obj.unconsumed_tail:
                raise ValueError('invalid stream')
        else:
            raw = blob
        if len(raw) != 4*n:
            raise ValueError('length')
        out = np.frombuffer(raw, dtype='<f4').reshape(shape).copy()
    else:
        if codec not in ('int8', 'int4') or len(blob) != 4 + (n if codec=='int8' else (n+1)//2):
            raise ValueError('codec/length')
        scale, = struct.unpack_from('<f', blob)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('scale')
        if codec == 'int8':
            q = np.frombuffer(blob[4:], dtype=np.int8).astype(np.float32)
            if np.any(q == -128):
                raise ValueError('invalid code')
        else:
            u = np.frombuffer(blob[4:], dtype=np.uint8)
            q = np.empty(2*u.size, dtype=np.float32)
            q[::2], q[1::2] = u & 15, u >> 4
            if np.any(q == 15) or (n % 2 and q[-1] != 7):
                raise ValueError('invalid code/padding')
            q = q[:n] - 7
        out = (q * np.float32(scale)).reshape(shape)
    if not np.isfinite(out).all():
        raise ValueError('nonfinite output')
    return out


def transport(a, codec):
    blob = encode(a, codec)
    return decode(blob, codec, a.shape), len(blob)


def rel(a, b):
    return float(np.linalg.norm((a-b).astype(np.float64)) / max(np.linalg.norm(b.astype(np.float64)), 1e-30))


def fixture(seed):
    rng = np.random.default_rng(seed)
    def rand(shape): return rng.standard_normal(shape, dtype=np.float32)
    x = rand((32, 256))
    w1 = rand((256, 512))/np.float32(16)
    w2 = rand((512, 256))/np.float32(np.sqrt(512))
    h = np.tanh(x @ w1)
    ref = x + h @ w2
    # Toy recurrent state and toy KV cache; NOT Qwen4 GDN/QSA.
    q, k, v = [rand((32, 64))/np.float32(8) for _ in range(3)]
    def attend(kk, vv):
        s = q @ kk.T
        s = np.exp(s - s.max(axis=1, keepdims=True))
        return (s/s.sum(axis=1, keepdims=True)) @ vv
    ref_att = attend(k, v)
    def recurrent(state, inp): return np.tanh(np.float32(.8)*state + inp)
    s = np.zeros(64, dtype=np.float32)
    for t in range(16): s = recurrent(s, v[t])
    ref_s = s.copy()
    for t in range(16, 32): ref_s = recurrent(ref_s, v[t])
    rows=[]
    for codec in CODECS:
        h2, hb = transport(h, codec)
        k2, kb = transport(k, codec); v2, vb = transport(v, codec)
        s2, sb = transport(s, codec)
        for t in range(16, 32): s2 = recurrent(s2, v[t])
        y = x+h2 @ w2; att = attend(k2,v2)
        if codec in ('raw','zlib'):
            assert np.array_equal(y,ref) and np.array_equal(att,ref_att) and np.array_equal(s2,ref_s)
        rows.append(dict(seed=seed,codec=codec,bytes=hb+kb+vb+sb,raw_bytes=h.nbytes+k.nbytes+v.nbytes+s.nbytes,activation_rel_l2=rel(h2,h),output_rel_l2=rel(y,ref),kv_output_rel_l2=rel(att,ref_att),recurrent_final_rel_l2=rel(s2,ref_s)))
    return rows


def checks():
    for c in CODECS:
        for a in (np.zeros((3,),dtype=np.float32),np.array([-1,0,1,2,3],dtype=np.float32)):
            b,n=transport(a,c); assert b.shape==a.shape and n>0
            if c in ('raw','zlib'): assert np.array_equal(a,b)
        try: decode(encode(np.ones(3,dtype=np.float32),c)[:-1],c,(3,))
        except (ValueError,zlib.error): pass
        else: raise AssertionError('truncated transport accepted')
    try: decode(zlib.compress(b'0'*4096),'zlib',(1,))
    except ValueError: pass
    else: raise AssertionError('oversize accepted')


def main():
    checks()
    rows=[r for seed in SEEDS for r in fixture(seed)]
    summary={}
    for c in CODECS:
        rs=[r for r in rows if r['codec']==c]
        summary[c]={'mean_payload_ratio':float(np.mean([r['bytes']/r['raw_bytes'] for r in rs]))}
        for k in ('activation_rel_l2','output_rel_l2','kv_output_rel_l2','recurrent_final_rel_l2'):
            summary[c]['mean_'+k]=float(np.mean([r[k] for r in rs]));summary[c]['max_'+k]=max(r[k] for r in rs)
    report=dict(run_id='NET04-TOY-20261215-001',python=sys.version.split()[0],numpy=np.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seeds=list(SEEDS),scenarios=len(rows),summary=summary,rows=rows,scope='Synthetic float32; in-process serialization; no real Qwen4, socket transfer, physical node, speed or quality benchmark.')
    path=Path(sys.argv[1] if len(sys.argv)>1 else 'results.json')
    path.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))

if __name__=='__main__': main()
