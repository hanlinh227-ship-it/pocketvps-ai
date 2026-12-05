"""V39 kilobyte update pages, immutable BF16 base, bounded rank-one additions.
Reference research only; no production loader, remote model or base rewrite.
"""
import hashlib,struct,os,stat,fcntl
import numpy as np

PAGE=4096
MAX_PAGES=256  # research bank, not a user-imposed permanent global cap
MAGIC=b"KUP39\0\0\0"
HEADER=struct.Struct("<8sIHHBI32s32s32s")
MODES=(4,8,16)
MAX_M=2048
MAX_N=2048

def quant(v,bits):
    x=np.asarray(v,np.float32).ravel()
    if not np.isfinite(x).all():raise ValueError("nonfinite factor")
    if bits==16:
        z=x.astype("<f2")
        if not np.isfinite(z).all():raise ValueError("FP16 overflow")
        return z.tobytes()
    if bits not in (4,8):raise ValueError("mode")
    bound=(1<<(bits-1))-1
    scale=np.float32(max(float(np.max(np.abs(x))),1e-12)/bound)
    q=np.clip(np.rint(x/scale),-bound,bound).astype(np.int8)
    if bits==8:return struct.pack("<f",scale)+q.tobytes()
    u=(q.astype(np.int16)+7).astype(np.uint8)
    if len(u)%2:u=np.append(u,np.uint8(0))
    return struct.pack("<f",scale)+(u[::2]|(u[1::2]<<4)).tobytes()

def factor_bytes(n,bits):
    if bits==4:return 4+(n+1)//2
    if bits==8:return 4+n
    if bits==16:return 2*n
    raise ValueError("mode")

def unquant(p,n,bits):
    if len(p)!=factor_bytes(n,bits):raise ValueError("factor size")
    if bits==16:v=np.frombuffer(p,"<f2").astype(np.float32)
    else:
        scale=struct.unpack_from("<f",p)[0]
        if not np.isfinite(scale) or scale<=0:raise ValueError("scale")
        if bits==8:
            a=np.frombuffer(p,np.int8,offset=4)
            if np.any(a==-128):raise ValueError("int8")
        else:
            q=np.frombuffer(p,np.uint8,offset=4);a=np.empty(2*len(q),np.uint8)
            a[::2]=q&15;a[1::2]=q>>4
            if np.any(a[:n]>14) or (n%2 and a[-1]!=0):raise ValueError("int4")
            a=a[:n].astype(np.int16)-7
        v=a.astype(np.float32)*np.float32(scale)
    if not np.isfinite(v).all():raise ValueError("factor finite")
    return v

def make_page(a,b,mode,generation,base_sha,prev_sha):
    a=np.asarray(a,np.float32).ravel();b=np.asarray(b,np.float32).ravel()
    m,n=len(a),len(b)
    if not 1<=m<=MAX_M or not 1<=n<=MAX_N or not 1<=generation<=MAX_PAGES or len(base_sha)!=32 or len(prev_sha)!=32:raise ValueError("page identity")
    payload=quant(a,mode)+quant(b,mode)
    if HEADER.size+len(payload)>PAGE:raise ValueError("update exceeds 4 KiB")
    h=hashlib.sha256(payload).digest()
    return HEADER.pack(MAGIC,generation,m,n,mode,len(payload),base_sha,prev_sha,h)+payload+bytes(PAGE-HEADER.size-len(payload))

def decode_page(p,base_sha,prev_sha,generation,shape):
    if len(p)!=PAGE:raise ValueError("page length")
    magic,g,m,n,mode,size,base,prev,digest=HEADER.unpack_from(p)
    if magic!=MAGIC or g!=generation or not 1<=g<=MAX_PAGES or (m,n)!=tuple(shape) or not 1<=m<=MAX_M or not 1<=n<=MAX_N or mode not in MODES or base!=base_sha or prev!=prev_sha or size!=factor_bytes(m,mode)+factor_bytes(n,mode) or HEADER.size+size>PAGE:raise ValueError("page metadata")
    data=p[HEADER.size:HEADER.size+size]
    if hashlib.sha256(data).digest()!=digest or any(p[HEADER.size+size:]):raise ValueError("page payload")
    k=factor_bytes(m,mode)
    return unquant(data[:k],m,mode),unquant(data[k:],n,mode),mode,size

def _open(path):
    return os.open(path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)

def _scan(fd,base_sha,shape):
    st=os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size%PAGE or st.st_size>MAX_PAGES*PAGE:
        raise ValueError("partial or over-budget bank")
    prev=bytes(32);factors=[]
    for i in range(st.st_size//PAGE):
        p=os.pread(fd,PAGE,i*PAGE)
        a,b,mode,size=decode_page(p,base_sha,prev,i+1,shape)
        factors.append((a,b));prev=hashlib.sha256(p).digest()
    return factors,prev,st.st_size

def read(path,base_sha,shape):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_SH);return _scan(fd,base_sha,shape)
    finally:os.close(fd)

def append(path,page,base_sha,shape,expected_count):
    fd=_open(path)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX);factors,prev,old=_scan(fd,base_sha,shape)
        if len(factors)!=expected_count or expected_count>=MAX_PAGES:raise ValueError("stale or full update bank")
        decode_page(page,base_sha,prev,expected_count+1,shape)
        # Append a complete validated fixed-size page. On ordinary write error,
        # restore the old file length. A process/device crash can leave a bad
        # tail; read rejects it, and repair is a separate audited operation.
        try:
            off=old;data=memoryview(page)
            while data:
                n=os.pwrite(fd,data,off)
                if n<=0:raise OSError("short write")
                off+=n;data=data[n:]
            os.fsync(fd)
            assert os.pread(fd,PAGE,old)==page
            st=os.fstat(fd)
            if st.st_size!=old+PAGE:raise ValueError("bank grew unexpectedly")
        except BaseException:
            os.ftruncate(fd,old);os.fsync(fd);raise
        return st.st_size,st.st_blocks*512
    finally:os.close(fd)

def predict(base,x,factors):
    y=x@base.T
    for a,b in factors:y+=(x@b)[:,None]*a[None,:]
    return y

def fit_rank1(x,residual):
    """Small-data rank-one regression from an observed projection residual."""
    if x.ndim!=2 or residual.ndim!=2 or len(x)!=len(residual) or not 1<=len(x)<=128 or x.shape[1]>MAX_N or residual.shape[1]>MAX_M or not np.isfinite(x).all() or not np.isfinite(residual).all():
        raise ValueError("training bounds")
    # Leading left singular vector via small Gram matrix.
    eigen,vec=np.linalg.eigh(residual@residual.T)
    if eigen[-1]<=0:raise ValueError("empty update")
    h=vec[:,-1].astype(np.float32)
    a=(h@residual).astype(np.float32)
    b=np.linalg.lstsq(x,h,rcond=1e-4)[0].astype(np.float32)
    scale=max(float(np.linalg.norm(b)),1e-12);b/=scale;a*=scale
    z=x@b
    if float(z@z)<=1e-20:raise ValueError("unlearnable direction")
    a=((z@residual)/(z@z)).astype(np.float32)
    return a,b

def ratio(base,x,y,factors):
    den=float(np.mean((y-x@base.T)**2,dtype=np.float64))
    num=float(np.mean((y-predict(base,x,factors))**2,dtype=np.float64))
    return num/max(den,1e-30)

def choose(base,x,y,old,validation,previous,base_sha,prev_sha):
    if not 1<=len(validation)<=8 or len(old)>=MAX_PAGES or len(previous)>len(validation):
        raise ValueError("validation bounds")
    a,b=fit_rank1(x,y-predict(base,x,old));results=[]
    for mode in MODES:
        try:page=make_page(a,b,mode,len(old)+1,base_sha,prev_sha)
        except ValueError:
            results.append(dict(mode=mode,accepted=False,reason="over_page_budget_or_invalid"));continue
        qa,qb,_,size=decode_page(page,base_sha,prev_sha,len(old)+1,base.shape)
        rs=[ratio(base,v,t,old+[(qa,qb)]) for v,t in validation]
        ok=all(z<=.01 for z in rs) and all(rs[i]<=z+.005 for i,z in enumerate(previous))
        results.append(dict(mode=mode,serialized_bytes=HEADER.size+size,ratios=rs,accepted=bool(ok)))
        if ok:return page,results
    return None,results

