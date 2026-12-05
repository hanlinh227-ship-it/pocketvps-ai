"""Bounded rank-2 projection adaptation demonstration; not full-model training."""
import numpy as np,struct,hashlib
MAGIC=b"LRU37\0\0\0";HEADER=struct.Struct("<8sHHB32s")
MAX_DIM=512;MAX_RANK=4
def pack(a,b,base_sha):
    a=np.asarray(a,dtype="<f2");b=np.asarray(b,dtype="<f2")
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0] or not 1<=a.shape[0]<=MAX_DIM or not 1<=b.shape[1]<=MAX_DIM or not 1<=a.shape[1]<=MAX_RANK or len(base_sha)!=32 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("adapter bounds")
    return HEADER.pack(MAGIC,a.shape[0],b.shape[1],a.shape[1],base_sha)+a.tobytes()+b.tobytes()
def unpack(p,base_sha):
    if len(p)<HEADER.size:raise ValueError("adapter header")
    magic,m,n,r,digest=HEADER.unpack_from(p)
    if magic!=MAGIC or digest!=base_sha or not 1<=m<=MAX_DIM or not 1<=n<=MAX_DIM or not 1<=r<=MAX_RANK or len(p)!=HEADER.size+2*r*(m+n):
        raise ValueError("adapter identity/length")
    a=np.frombuffer(p,"<f2",count=m*r,offset=HEADER.size).astype(np.float32).reshape(m,r)
    b=np.frombuffer(p,"<f2",offset=HEADER.size+2*m*r).astype(np.float32).reshape(r,n)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("nonfinite adapter")
    return a,b
def forward(w,x,a,b):
    return x@w.T+(x@b.T)@a.T
def fit(w,x,y,rank=2,steps=240):
    """Learn a low-rank correction by bounded alternating least squares.
    No full-model gradient/optimizer state. One small projection only."""
    if w.ndim!=2 or max(w.shape)>MAX_DIM or not 1<=rank<=MAX_RANK or len(x)>512 or not 1<=steps<=240:
        raise ValueError("training bounds")
    m,n=w.shape
    if x.shape[1]!=n or y.shape!=(len(x),m):raise ValueError("training shape")
    d=y-x@w.T
    rng=np.random.default_rng(3702)
    b=rng.normal(0,.01,(rank,n)).astype(np.float32)
    # Small regularized least squares of A and B, with fixed memory.
    for _ in range(min(steps,12)):
        z=x@b.T
        a=np.linalg.lstsq(z,d,rcond=1e-5)[0].T.astype(np.float32)
        t=np.linalg.lstsq(a,d.T,rcond=1e-5)[0].T
        b=np.linalg.lstsq(x,t,rcond=1e-5)[0].T.astype(np.float32)
        # Rebalance scales to prevent FP16 overflow/underflow.
        s=np.maximum(np.linalg.norm(b,axis=1),1e-8);b/=s[:,None];a*=s[None,:]
    return a,b

