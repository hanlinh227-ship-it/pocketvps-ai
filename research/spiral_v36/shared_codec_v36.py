"""V36: shared binary-plane predictor and peer-conditioned entropy coding.

Exact, bounded two-tile groups, no model-specific hidden decoder state.
Compare complete serialized byte cost against two independent V35 tiles.
Classical binary arithmetic; no quantum or intelligence-parity claim.
"""
import hashlib,struct,sys,pathlib
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/"spiral_v35"))
import matrix_codec_v35 as v35

MAGIC=b"SBM36\0\0\0"
HEADER=struct.Struct("<8sBHIII32s32s")
MAX_RAW=v35.MAX_RAW
INDEX_BYTES=32  # two planned 16-byte address records, not a model-wide index
MODES=("independent","peer_xor","peer_context","shared_binary_prototype")

def _shape(raw,cols):
    if not 1<=cols<=65535 or not 0<len(raw)<=MAX_RAW or len(raw)%(cols*2):
        raise ValueError("tile bounds")
    return np.frombuffer(raw,"<u2").reshape(-1,cols)

def fields(u):
    a=u.ravel()
    return ((a>>7)&255).astype(np.uint8),((a&127)|((a>>8)&128)).astype(np.uint8)

def words(e,p):
    a=np.asarray(e,np.uint16);b=np.asarray(p,np.uint16)
    return ((a<<7)|(b&127)|((b&128)<<8)).astype("<u2",copy=False)

def prototype(a,b):
    # Shared per-column binary basis: one majority bit per coordinate column,
    # derived from both tiles. The complete predictor is serialized once.
    p=np.zeros(a.shape[1],dtype="<u2")
    for bit in range(16):
        n=np.count_nonzero((a>>bit)&1,axis=0)+np.count_nonzero((b>>bit)&1,axis=0)
        p|=(n>len(a)).astype(np.uint16)<<bit
    return p

def context(ref):
    # Four deterministic empirical quantile buckets computed from decoded
    # reference bytes only. Repeated thresholds are valid; empty bins omitted.
    hist=np.bincount(ref,minlength=256);cum=np.cumsum(hist)
    q=np.searchsorted(cum,[(len(ref)+3)//4,(len(ref)+1)//2,(3*len(ref)+3)//4])
    return np.searchsorted(q,ref,side="left").astype(np.uint8)

def pack_fields(u):
    e,p=fields(u);return v35._pack(e.tobytes())+v35._pack(p.tobytes())

def unpack_fields(data,at,n):
    a,at=v35._unpack(data,at,n);b,at=v35._unpack(data,at,n)
    return words(np.frombuffer(a,np.uint8),np.frombuffer(b,np.uint8)),at

def pack_conditioned(target,ref):
    choices=[(0,v35._pack(target.tobytes())),
             (1,v35._pack((target^ref).tobytes()))]
    ctx=context(ref)
    frames=b"".join(v35._pack(target[ctx==k].tobytes())
                    for k in range(4) if np.any(ctx==k))
    choices.append((2,frames))
    mode,p=min(choices,key=lambda t:(len(t[1]),t[0]))
    return bytes([mode])+p,mode

def unpack_conditioned(data,at,ref):
    if at>=len(data):raise ValueError("missing context mode")
    mode=data[at];at+=1;n=len(ref)
    if mode in (0,1):
        raw,at=v35._unpack(data,at,n)
        a=np.frombuffer(raw,np.uint8)
        return (a^ref if mode==1 else a),at
    if mode!=2:raise ValueError("context mode")
    ctx=context(ref);out=np.empty(n,np.uint8)
    for k in range(4):
        mask=ctx==k;length=int(np.count_nonzero(mask))
        if length:
            raw,at=v35._unpack(data,at,length)
            out[mask]=np.frombuffer(raw,np.uint8)
    return out,at

def wrap(mode,cols,raw0,raw1,left,right):
    return HEADER.pack(MAGIC,mode,cols,len(raw0),len(left),len(right),
                       hashlib.sha256(raw0).digest(),hashlib.sha256(raw1).digest())+left+right

def encode_pair(raw0,raw1,cols,baseline=None):
    raw0=bytes(raw0);raw1=bytes(raw1)
    a=_shape(raw0,cols);b=_shape(raw1,cols)
    if a.shape!=b.shape:raise ValueError("pair shape")
    if baseline is None:
        base0=v35.encode_tile(raw0,2,cols)[0]
        base1=v35.encode_tile(raw1,2,cols)[0]
    else:
        base0,base1=baseline
        if v35.decode_tile(base0)!=raw0 or v35.decode_tile(base1)!=raw1:raise ValueError("bad baseline")
    candidates={0:wrap(0,cols,raw0,raw1,base0,base1)}
    # Reference dependency is one tile, never an unbounded chain.
    candidates[1]=wrap(1,cols,raw0,raw1,base0,pack_fields(a^b))
    ea,pa=fields(a);eb,pb=fields(b)
    f1,m1=pack_conditioned(eb,ea);f2,m2=pack_conditioned(pb,pa)
    candidates[2]=wrap(2,cols,raw0,raw1,base0,f1+f2)
    p=prototype(a,b)
    # prototype itself + both residual matrices; all side data counted.
    left=v35._pack(p.tobytes())+pack_fields(a^p)
    right=pack_fields(b^p)
    candidates[3]=wrap(3,cols,raw0,raw1,left,right)
    return candidates,dict(condition_modes=[m1,m2],
        independent_v35_bytes=len(base0)+len(base1)+INDEX_BYTES,
        candidate_bytes={MODES[k]:len(v)+INDEX_BYTES for k,v in candidates.items()},
        shared_prototype_bytes=2*cols)

def decode_pair(blob):
    if not HEADER.size<len(blob)<=HEADER.size+3*MAX_RAW:raise ValueError("group bounds")
    magic,mode,cols,n,l,r,ha,hb=HEADER.unpack_from(blob)
    if magic!=MAGIC or mode>=len(MODES) or not 1<=cols<=65535 or not 0<n<=MAX_RAW or n%(2*cols) or min(l,r)<=0 or len(blob)!=HEADER.size+l+r:
        raise ValueError("group metadata")
    a=blob[HEADER.size:HEADER.size+l];b=blob[HEADER.size+l:]
    count=n//2
    if mode in (0,1,2):
        raw0=v35.decode_tile(a)
        u=_shape(raw0,cols)
        if len(raw0)!=n:raise ValueError("base tile size")
        if mode==0:
            raw1=v35.decode_tile(b)
        elif mode==1:
            v,at=unpack_fields(b,0,count)
            if at!=len(b):raise ValueError("trailing XOR")
            raw1=(u.ravel()^v).astype("<u2").tobytes()
        else:
            e,p=fields(u)
            ve,at=unpack_conditioned(b,0,e)
            vp,at=unpack_conditioned(b,at,p)
            if at!=len(b):raise ValueError("trailing context")
            raw1=words(ve,vp).tobytes()
    else:
        p,at=v35._unpack(a,0,2*cols)
        proto=np.frombuffer(p,"<u2")
        v,at=unpack_fields(a,at,count)
        if at!=len(a):raise ValueError("trailing prototype")
        w,at=unpack_fields(b,0,count)
        if at!=len(b):raise ValueError("trailing residual")
        raw0=(v.reshape(-1,cols)^proto).astype("<u2").tobytes()
        raw1=(w.reshape(-1,cols)^proto).astype("<u2").tobytes()
    if len(raw0)!=n or len(raw1)!=n or hashlib.sha256(raw0).digest()!=ha or hashlib.sha256(raw1).digest()!=hb:
        raise ValueError("source SHA mismatch")
    return raw0,raw1

def read_word(blob,tile,index):
    if tile not in (0,1):raise IndexError("tile")
    raw=decode_pair(blob)[tile]
    if not 0<=index<len(raw)//2:raise IndexError("word")
    return int.from_bytes(raw[2*index:2*index+2],"little")

