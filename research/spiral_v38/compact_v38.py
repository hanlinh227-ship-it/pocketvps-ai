"""V38 compact FP32 sufficient-statistics archive and bounded preallocation.

Original base bits unchanged. Training-state rounding is deliberate and must
pass the same decoded-adapter validation; no exact training-state claim.
"""
import os,struct,pathlib
import numpy as np
import continual_v38 as c
MAGIC=b"CLF38\0\0\0"
def pack(qb,sb,state,a,digest,bits):
    p=c.pack(qb,sb,state,a,digest,bits)
    _,m,n,r,bits,count,h=c.HEADER.unpack_from(p)
    start=c.HEADER.size+r*n+4*r
    k=r*r+r*m;end=start+8*k
    stats=np.frombuffer(p,"<f8",count=k,offset=start).astype("<f4")
    if not np.isfinite(stats).all():raise ValueError("FP32 moment overflow")
    return c.HEADER.pack(MAGIC,m,n,r,bits,count,h)+p[c.HEADER.size:start]+stats.tobytes()+p[end:]
def unpack(p,digest):
    if len(p)<c.HEADER.size:raise ValueError("compact header")
    magic,m,n,r,bits,count,h=c.HEADER.unpack_from(p)
    k=r*r+r*m
    size=c.bytes_for(m,n,r,bits)-4*k
    if magic!=MAGIC or h!=digest or len(p)!=size:raise ValueError("compact identity/length")
    start=c.HEADER.size+r*n+4*r;end=start+4*k
    stats=np.frombuffer(p,"<f4",count=k,offset=start).astype("<f8")
    if not np.isfinite(stats).all():raise ValueError("compact moments")
    expanded=c.HEADER.pack(c.MAGIC,m,n,r,bits,count,h)+p[c.HEADER.size:start]+stats.tobytes()+p[end:]
    # FP32 rounding may make a PSD matrix very slightly indefinite. Reject
    # such states rather than silently changing the objective.
    return c.unpack(expanded,digest)
def choose(qb,sb,state,w,digest,validation,previous=None,max_ratio=.01,max_regression=.005):
    if not 1<=len(validation)<=8:raise ValueError("validation bounds")
    a=c.solve(state);b=c.basis(qb,sb);results=[]
    for bits in c.MODES:
        p=pack(qb,sb,state,a,digest,bits)
        try:q,s,st,ac,mode=unpack(p,digest)
        except ValueError:
            results.append(dict(bits=bits,bytes=len(p),accepted=False,reason="rounded_moments_rejected"));continue
        ratios=[c.error_ratio(w,b,ac,x,y) for x,y in validation]
        ok=all(z<=max_ratio for z in ratios)
        if previous is not None:ok=ok and all(ratios[i]<=old+max_regression for i,old in enumerate(previous))
        results.append(dict(bits=bits,bytes=len(p),ratios=ratios,accepted=bool(ok)))
        if ok:return p,results
    return None,results

def reserve(path,slot,base_bytes,other_bytes,limit=c.arena.TOTAL_CAP):
    """Preallocate the whole arena; fail closed on unsupported filesystems."""
    c.arena.init(path,slot,base_bytes,other_bytes,limit)
    try:
        fd=os.open(path,os.O_RDWR|os.O_NOFOLLOW)
        try:
            if not hasattr(os,"posix_fallocate"):raise OSError("posix_fallocate unavailable")
            os.posix_fallocate(fd,0,c.arena.size_for(slot));os.fsync(fd)
            st=os.fstat(fd)
            if st.st_blocks*512<st.st_size:raise OSError("full physical preallocation not observed")
            return st.st_size,st.st_blocks*512
        finally:os.close(fd)
    except BaseException:
        pathlib.Path(path).unlink()
        raise

