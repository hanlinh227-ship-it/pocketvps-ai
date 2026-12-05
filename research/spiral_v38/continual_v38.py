"""V38 constant-rank continual regression, quantized state, fixed byte ledger.
Reference projection experiment only. Source BF16 base stays immutable.
"""
import hashlib,pathlib,struct,sys
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/"spiral_v37"))
import update_arena_v37 as arena
MAGIC=b"CLR38\0\0\0"
HEADER=struct.Struct("<8sHHBBQ32s")
MAX_DIM=512;MAX_RANK=4;MAX_BATCH=512;MAX_COUNT=1_000_000
MODES=(4,8,16)
RIDGE=1e-6

def q_rows(a,bits):
    a=np.asarray(a,np.float32)
    if a.ndim!=2 or not np.isfinite(a).all() or bits not in (4,8):
        raise ValueError("quantization input")
    bound=(1<<(bits-1))-1
    s=(np.maximum(np.max(np.abs(a),axis=1),1e-12)/bound).astype("<f4")
    q=np.clip(np.rint(a/s[:,None]),-bound,bound).astype(np.int8)
    return q,s

def q4_pack(q):
    x=np.asarray(q,np.int8).ravel()
    if np.any(x<-7) or np.any(x>7):raise ValueError("q4 range")
    u=(x.astype(np.int16)+7).astype(np.uint8)
    if len(u)%2:u=np.append(u,np.uint8(0))
    return (u[::2]|(u[1::2]<<4)).tobytes()

def q4_unpack(p,n):
    if len(p)!=(n+1)//2:raise ValueError("q4 length")
    a=np.frombuffer(p,np.uint8);u=np.empty(len(a)*2,np.uint8)
    u[::2]=a&15;u[1::2]=a>>4
    if np.any(u[:n]>14) or (n%2 and u[-1]!=0):raise ValueError("q4 symbol")
    return (u[:n].astype(np.int16)-7).astype(np.int8)

def basis(q,s):
    return q.astype(np.float32)*s[:,None]

def initial_basis(w,x,y,r):
    if w.ndim!=2 or max(w.shape)>MAX_DIM or not 1<=r<=min(MAX_RANK,*w.shape) or not 1<=len(x)<=MAX_BATCH:
        raise ValueError("basis bounds")
    delta=np.linalg.lstsq(x,y-x@w.T,rcond=1e-5)[0].T
    _,_,vt=np.linalg.svd(delta,full_matrices=False)
    return q_rows(vt[:r],8)

def empty(m,r):
    return 0,np.zeros((r,r),np.float64),np.zeros((r,m),np.float64)

def accumulate(state,w,b,x,y):
    count,c,d=state
    if x.ndim!=2 or w.ndim!=2 or y.shape!=(len(x),w.shape[0]) or x.shape[1]!=w.shape[1] or not 1<=len(x)<=MAX_BATCH or count+len(x)>MAX_COUNT:
        raise ValueError("training bounds/count limit")
    h=(x@b.T).astype(np.float64)
    residual=(y-x@w.T).astype(np.float64)
    if not np.isfinite(h).all() or not np.isfinite(residual).all():raise ValueError("nonfinite training")
    n=count+len(x)
    # Normalize by sample count, so moments do not grow in magnitude with time.
    cc=c*(count/n)+(h.T@h)/n
    dd=d*(count/n)+(h.T@residual)/n
    return n,cc,dd

def solve(state):
    count,c,d=state
    if not count:raise ValueError("no training")
    return np.linalg.solve(c+RIDGE*np.eye(len(c)),d).T.astype(np.float32)

def bytes_for(m,n,r,bits):
    if bits not in MODES or not 1<=m<=MAX_DIM or not 1<=n<=MAX_DIM or not 1<=r<=min(MAX_RANK,m,n):
        raise ValueError("shape")
    # B int8 + scales, C and D FP64, A quantized or FP16.
    return HEADER.size+r*n+4*r+8*(r*r+r*m)+(2*m*r if bits==16 else 4*r+((m*r+1)//2 if bits==4 else m*r))

def pack(qb,sb,state,a,base_sha,bits):
    count,c,d=state
    r,n=qb.shape;m=a.shape[0]
    expected=bytes_for(m,n,r,bits)
    if len(base_sha)!=32 or not 1<=count<=MAX_COUNT or sb.shape!=(r,) or c.shape!=(r,r) or d.shape!=(r,m) or a.shape!=(m,r):
        raise ValueError("state shape")
    if np.any(qb==-128) or not np.isfinite(sb).all() or np.any(sb<=0) or not np.isfinite(c).all() or not np.isfinite(d).all() or not np.isfinite(a).all():
        raise ValueError("state finite")
    payload=(HEADER.pack(MAGIC,m,n,r,bits,count,base_sha)+
             qb.astype(np.int8).tobytes()+sb.astype("<f4").tobytes()+
             c.astype("<f8").tobytes()+d.astype("<f8").tobytes())
    if bits==16:
        z=a.astype("<f2")
        if not np.isfinite(z).all():raise ValueError("fp16 overflow")
        payload+=z.tobytes()
    else:
        qa,sa=q_rows(a.T,bits)
        payload+=sa.tobytes()+(q4_pack(qa) if bits==4 else qa.tobytes())
    if len(payload)!=expected:raise ValueError("state size")
    return payload

def unpack(p,base_sha):
    if len(p)<HEADER.size:raise ValueError("state header")
    magic,m,n,r,bits,count,digest=HEADER.unpack_from(p)
    if magic!=MAGIC or digest!=base_sha or not 1<=count<=MAX_COUNT or len(p)!=bytes_for(m,n,r,bits):
        raise ValueError("state identity")
    at=HEADER.size
    def take(dtype,size,shape):
        nonlocal at
        z=np.frombuffer(p,dtype=dtype,count=size,offset=at).copy().reshape(shape)
        at+=size*np.dtype(dtype).itemsize;return z
    qb=take(np.int8,r*n,(r,n));sb=take("<f4",r,(r,))
    c=take("<f8",r*r,(r,r));d=take("<f8",r*m,(r,m))
    if np.any(qb==-128) or not np.isfinite(sb).all() or np.any(sb<=0) or not np.isfinite(c).all() or not np.isfinite(d).all() or not np.allclose(c,c.T,rtol=1e-10,atol=1e-12):
        raise ValueError("invalid moments/basis")
    if np.min(np.linalg.eigvalsh(c)) < -1e-8:raise ValueError("non-PSD moment")
    if bits==16:a=take("<f2",m*r,(m,r)).astype(np.float32)
    else:
        s=take("<f4",r,(r,))
        if not np.isfinite(s).all() or np.any(s<=0):raise ValueError("scale")
        if bits==4:
            q=q4_unpack(p[at:],m*r).reshape(r,m);at=len(p)
        else:q=take(np.int8,m*r,(r,m))
        if np.any(q<-(2**(bits-1)-1)) or np.any(q>2**(bits-1)-1):raise ValueError("quantized range")
        a=(q.astype(np.float32)*s[:,None]).T.copy()
    if at!=len(p) or not np.isfinite(a).all():raise ValueError("state payload")
    return qb,sb,(count,c,d),a,bits

def forward(w,b,a,x):
    return x@w.T+(x@b.T)@a.T

def error_ratio(w,b,a,x,y):
    reference=x@w.T
    den=float(np.mean((y-reference)**2,dtype=np.float64))
    num=float(np.mean((y-forward(w,b,a,x))**2,dtype=np.float64))
    return num/max(den,1e-30)

def choose(qb,sb,state,w,base_sha,validation,previous=None,max_ratio=.01,max_regression=.005):
    if not 1<=len(validation)<=8:raise ValueError("bounded validation set")
    a=solve(state);b=basis(qb,sb);results=[]
    for bits in MODES:
        payload=pack(qb,sb,state,a,base_sha,bits)
        q,s,st,decoded,mode=unpack(payload,base_sha)
        ratios=[error_ratio(w,b,decoded,x,y) for x,y in validation]
        ok=all(z<=max_ratio for z in ratios)
        if previous is not None:
            ok=ok and all(ratios[i]<=old+max_regression for i,old in enumerate(previous))
        results.append(dict(bits=bits,bytes=len(payload),ratios=ratios,accepted=bool(ok)))
        if ok:return payload,results
    return None,results

