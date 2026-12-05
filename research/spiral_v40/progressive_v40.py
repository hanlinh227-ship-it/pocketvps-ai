"""V40 progressive BF16 bit-plane refinement, exact or diagnostic preview.
Bounded classical arithmetic. No approximate preview may enter production.
"""
import hashlib,pathlib,struct,sys
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/"spiral_v35"))
import matrix_codec_v35 as v

MAGIC=b"SPR40\0\0\0"
HEADER=struct.Struct("<8sBHIII32s32s")
MAX_RAW=262144
INDEX=16

def _bits_pack(u,k):
    return b"".join(np.packbits(((u>>j)&1).astype(np.uint8),bitorder="little").tobytes() for j in range(k))

def _bits_unpack(b,n,k):
    size=(n+7)//8
    if len(b)!=size*k:raise ValueError("bit-plane size")
    u=np.zeros(n,np.uint16)
    for j in range(k):
        p=np.unpackbits(np.frombuffer(b[j*size:(j+1)*size],np.uint8),bitorder="little")
        if np.any(p[n:]):raise ValueError("nonzero padding")
        u|=p[:n].astype(np.uint16)<<j
    return u

def preview_words(u,k):
    if not 0<=k<=7:raise ValueError("mantissa bits")
    u=np.asarray(u,dtype="<u2")
    if k==7:return u.copy()
    low=7-k;mask=(1<<low)-1
    p=u&np.uint16(65535^mask)
    e=(u>>7)&255
    # Midpoint for finite normal values. Preserve exact sign and exponent.
    normal=(e>0)&(e<255)
    p|=np.where(normal,1<<(low-1),0).astype(np.uint16)
    return p.astype("<u2",copy=False)

def fp32(u):
    return (np.asarray(u,dtype="<u2").astype(np.uint32)<<16).view(np.float32)

def encode(raw,cols,k):
    raw=bytes(raw)
    if not 0<=k<=7 or not 1<=cols<=65535 or not 0<len(raw)<=MAX_RAW or len(raw)%(2*cols):raise ValueError("tile shape")
    u=np.frombuffer(raw,"<u2");n=len(u);low=7-k
    e=((u>>7)&255).astype(np.uint8)
    h=((u>>15)<<k)|((u&127)>>low)
    base=v._pack(e.tobytes())+v._pack(_bits_pack(h,k+1))
    tail=v._pack(_bits_pack(u&((1<<low)-1),low)) if low else b""
    pred=preview_words(u,k).tobytes()
    blob=HEADER.pack(MAGIC,k,cols,len(raw),len(base),len(tail),hashlib.sha256(pred).digest(),hashlib.sha256(raw).digest())+base+tail
    return blob,dict(base_bytes=HEADER.size+len(base)+INDEX,correction_bytes=len(tail),full_bytes=len(blob)+INDEX,base_bpp=8*(HEADER.size+len(base)+INDEX)/n,correction_bpp=8*len(tail)/n,exact_bpp=8*(len(blob)+INDEX)/n)

def decode(blob,exact=True):
    if not HEADER.size<len(blob)<=HEADER.size+MAX_RAW*2:raise ValueError("archive bounds")
    magic,k,cols,nb,l,r,ph,oh=HEADER.unpack_from(blob)
    if magic!=MAGIC or not 0<=k<=7 or not 1<=cols<=65535 or not 0<nb<=MAX_RAW or nb%(2*cols) or l<=0 or (r==0)!=(k==7) or len(blob)!=HEADER.size+l+r:raise ValueError("metadata")
    n=nb//2;low=7-k
    b=blob[HEADER.size:HEADER.size+l]
    e,at=v._unpack(b,0,n);hi,at=v._unpack(b,at,((n+7)//8)*(k+1))
    if at!=len(b):raise ValueError("base tail")
    h=_bits_unpack(hi,n,k+1)
    u=(np.frombuffer(e,np.uint8).astype(np.uint16)<<7)|((h>>k)<<15)|((h&((1<<k)-1))<<low)
    pred=preview_words(u,k).tobytes()
    if hashlib.sha256(pred).digest()!=ph:raise ValueError("preview hash")
    if not exact:return pred
    if low:
        b=blob[HEADER.size+l:]
        q,at=v._unpack(b,0,((n+7)//8)*low)
        if at!=len(b):raise ValueError("correction tail")
        u|=_bits_unpack(q,n,low)
    raw=u.astype("<u2",copy=False).tobytes()
    if hashlib.sha256(raw).digest()!=oh:raise ValueError("source hash")
    return raw

def relative(ref,out):
    a=np.asarray(ref,np.float64);b=np.asarray(out,np.float64)
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30))

def projection_error(w,q,x):
    w=np.asarray(w,np.float64);q=np.asarray(q,np.float64);x=np.asarray(x,np.float64)
    if w.shape!=q.shape or w.ndim!=2 or x.ndim!=2 or x.shape[1]!=w.shape[1] or not all(np.isfinite(a).all() for a in (w,q,x)):raise ValueError("projection input")
    d=q-w
    y=x@w.T;z=x@q.T
    actual=np.max(np.abs(x@d.T),axis=1)
    upper=np.linalg.norm(x,axis=1)*np.max(np.linalg.norm(d,axis=1))
    if np.any(actual>upper*(1+1e-10)+1e-14):raise ValueError("error bound violation")
    return dict(weight_rel=relative(w,q),projection_rel=relative(y,z),max_abs_error=float(actual.max()),max_row_bound=float(upper.max()),activation_mse=float(np.mean((z-y)**2)),bound_verified=True)

def margin_gate(y,z,k):
    a=np.asarray(y,np.float64);b=np.asarray(z,np.float64)
    if a.shape!=b.shape or a.ndim!=2 or not 1<=k<a.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("logits")
    old=np.argsort(-a,axis=1,kind="stable");new=np.argsort(-b,axis=1,kind="stable")
    margins=a[np.arange(len(a)),old[:,k-1]]-a[np.arange(len(a)),old[:,k]]
    eps=np.max(np.abs(a-b),axis=1)
    same=np.all(np.sort(old[:,:k],axis=1)==np.sort(new[:,:k],axis=1),axis=1)
    certified=2*eps<margins
    if np.any(certified&~same):raise ValueError("margin certificate violated")
    return dict(topk=k,positions=len(a),same_set_count=int(same.sum()),certified_count=int(certified.sum()),min_margin=float(margins.min()),max_logit_error=float(eps.max()),per_position_margin=margins.tolist(),per_position_error=eps.tolist())

