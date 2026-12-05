"""Real-weight Walsh-Hadamard-256 predictor plus exact XOR correction.

The coefficient-only rate is deliberately reported separately from complete
exact archive bytes. This research code never substitutes approximate weights.
"""
import hashlib,struct
import numpy as np
import matrix_codec_v35 as m

G=256
MAGIC=b"SHQ35\0\0\0"
HEADER=struct.Struct("<8sBHI I32s")
RANKS=(1,2,4)
def hadamard256(x):
    q=np.ascontiguousarray(x,np.float32).reshape(-1,G).copy()
    for s in (1,2,4,8,16,32,64,128):
        a=q.reshape(-1,2*s);lo=a[:,:s].copy();hi=a[:,s:].copy()
        a[:,:s]=lo+hi;a[:,s:]=lo-hi
    return q/np.float32(16)
def bf16_float(u):
    return (np.asarray(u,dtype="<u2").astype(np.uint32)<<16).view(np.float32)
def round_bf16(x):
    a=np.ascontiguousarray(x,np.float32)
    if not np.isfinite(a).all():raise ValueError("nonfinite prediction")
    z=a.view(np.uint32)
    return ((z+np.uint32(0x7fff)+((z>>16)&1))>>16).astype("<u2")
def predict(index,coeff,groups,rank):
    idx=np.frombuffer(index,np.uint8).reshape(groups,rank)
    v=np.frombuffer(coeff,"<f2").astype(np.float32).reshape(groups,rank)
    if not np.isfinite(v).all() or np.any(np.diff(idx.astype(np.int16),axis=1)<=0):
        raise ValueError("coefficient metadata")
    z=np.zeros((groups,G),np.float32)
    z[np.arange(groups)[:,None],idx]=v
    return round_bf16(hadamard256(z)).ravel()
def encode(raw,cols,rank):
    raw=bytes(raw)
    if rank not in RANKS or not 1<=cols<=65535 or not 0<len(raw)<=m.MAX_RAW or len(raw)%(2*cols) or len(raw)%(2*G):
        raise ValueError("spectral tile")
    u=np.frombuffer(raw,"<u2");w=bf16_float(u)
    if not np.isfinite(w).all():raise ValueError("nonfinite source")
    a=hadamard256(w)
    order=np.argsort(-np.abs(a),axis=1,kind="stable")[:,:rank]
    idx=np.sort(order,axis=1).astype(np.uint8)
    coeff=np.take_along_axis(a,idx.astype(np.int64),axis=1).astype("<f2")
    ib=idx.tobytes();cb=coeff.tobytes();p=predict(ib,cb,len(a),rank)
    res=u^p
    # Choose two exact byte-plane representations for the correction.
    low=(res&255).astype(np.uint8);high=(res>>8).astype(np.uint8)
    exp=((res>>7)&255).astype(np.uint8);phase=((res&127)|((res>>8)&128)).astype(np.uint8)
    choices=[m._pack(low.tobytes())+m._pack(high.tobytes()),
             m._pack(exp.tobytes())+m._pack(phase.tobytes())]
    mode=min(range(2),key=lambda k:len(choices[k]))
    prefix=m._pack(ib)+m._pack(cb)
    payload=bytes([mode])+prefix+choices[mode]
    archive=HEADER.pack(MAGIC,rank,cols,len(raw),len(payload),hashlib.sha256(raw).digest())+payload
    approx=bf16_float(p)
    metrics=dict(rank=rank,coeff_only_bits_per_weight=8*(len(ib)+len(cb))/len(u),
                 serialized_predictor_bits_per_weight=8*len(prefix)/len(u),
                 correction_bytes=len(choices[mode]),archive_bytes_with_index=len(archive)+m.INDEX_BYTES,
                 exact_bits_per_weight=8*(len(archive)+m.INDEX_BYTES)/len(u),
                 approximate_relative_weight_error=float(np.linalg.norm(w-approx)/max(float(np.linalg.norm(w)),1e-30)),
                 residual_zero_word_fraction=float(np.mean(res==0)))
    return archive,metrics
def decode(blob):
    if not HEADER.size<len(blob)<=HEADER.size+2*m.MAX_RAW:raise ValueError("archive bounds")
    magic,rank,cols,nbytes,plen,digest=HEADER.unpack_from(blob)
    if magic!=MAGIC or rank not in RANKS or not 1<=cols<=65535 or not 0<nbytes<=m.MAX_RAW or nbytes%(2*cols) or nbytes%(2*G) or len(blob)!=HEADER.size+plen:
        raise ValueError("spectral metadata")
    payload=blob[HEADER.size:]
    if not payload or payload[0]>1:raise ValueError("residual mode")
    mode=payload[0];n=nbytes//2;g=n//G
    idx,at=m._unpack(payload,1,g*rank)
    coeff,at=m._unpack(payload,at,g*rank*2)
    a,at=m._unpack(payload,at,n);b,at=m._unpack(payload,at,n)
    if at!=len(payload):raise ValueError("trailing frame")
    a=np.frombuffer(a,np.uint8).astype(np.uint16);b=np.frombuffer(b,np.uint8).astype(np.uint16)
    r=(a|(b<<8)) if mode==0 else ((a<<7)|(b&127)|((b&128)<<8))
    u=predict(idx,coeff,g,rank)^r
    raw=u.astype("<u2",copy=False).tobytes()
    if hashlib.sha256(raw).digest()!=digest:raise ValueError("source SHA mismatch")
    return raw

