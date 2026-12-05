"""SpiralDrive V35 Quantum-inspired Matrix Flow (QMF), reference only.

The Walsh-Hadamard matrix is classical integer arithmetic. CNOT-style binary
lifting and exact XOR residuals preserve *all* original BF16 bits. No quantum
device, hidden weights, or production registry modification.
"""
import hashlib,struct,zlib
import numpy as np

MAGIC=b"SQM35\0\0\0"
HEADER=struct.Struct("<8sBBHII32s")
FRAME=struct.Struct("<BI")
MAX_RAW=262144
INDEX_BYTES=16
SCALE_BITS=12
SCALE=1<<SCALE_BITS
RANS_L=1<<23
MODES=("raw","split","cnot8","haar8","hadamard_dc","hadamard_top2","cnot8_both")

def _bounded_inflate(payload,n):
    d=zlib.decompressobj()
    out=d.decompress(payload,n+1)
    if len(out)!=n or not d.eof or d.unused_data or d.unconsumed_tail:
        raise ValueError("zlib bounds")
    return out

def _freq(data):
    c=np.bincount(np.frombuffer(data,np.uint8),minlength=256)
    total=len(data)
    # Integer normalization with a positive count for every occurring symbol.
    f=np.where(c>0,np.maximum(1,c*SCALE//total),0)
    while f.sum()>SCALE:
        j=int(np.argmax(np.where(f>1,f*total-c*SCALE,-2**62)))
        if f[j]<=1:raise ValueError("frequency normalization")
        f[j]-=1
    while f.sum()<SCALE:
        j=int(np.argmax(np.where(c>0,c*SCALE-f*total,-2**62)))
        f[j]+=1
    return f

def rans_encode(data):
    if not data:raise ValueError("empty rANS")
    f=_freq(data)
    cum=np.cumsum(f)-f
    ft=f.tolist();ct=cum.tolist()
    out=bytearray();x=RANS_L
    for sym in reversed(data):
        a=ft[sym]
        limit=((RANS_L>>SCALE_BITS)<<8)*a
        while x>=limit:
            out.append(x&255);x>>=8
        x=((x//a)<<SCALE_BITS)+(x%a)+ct[sym]
    used=np.flatnonzero(f)
    return (struct.pack("<H",len(used))+
            b"".join(struct.pack("<BH",int(i),int(f[i])) for i in used)+
            struct.pack("<I",x)+bytes(reversed(out)))

def rans_decode(payload,n):
    if not 1<=n<=MAX_RAW or len(payload)<9:raise ValueError("rANS bounds")
    k=struct.unpack_from("<H",payload)[0]
    if not 1<=k<=256 or len(payload)<2+3*k+4:raise ValueError("rANS table")
    f=[0]*256;last=-1;at=2
    for _ in range(k):
        i,v=struct.unpack_from("<BH",payload,at);at+=3
        if i<=last or not 1<=v<=SCALE:raise ValueError("rANS frequency")
        f[i]=v;last=i
    if sum(f)!=SCALE:raise ValueError("rANS sum")
    c=[0]*256;table=bytearray(SCALE);pos=0
    for i,v in enumerate(f):
        c[i]=pos
        if v:table[pos:pos+v]=bytes([i])*v
        pos+=v
    x=struct.unpack_from("<I",payload,at)[0];at+=4
    if not RANS_L<=x<RANS_L*256:raise ValueError("rANS initial state")
    out=bytearray(n)
    for j in range(n):
        slot=x&(SCALE-1);i=table[slot];out[j]=i
        x=f[i]*(x>>SCALE_BITS)+slot-c[i]
        while x<RANS_L:
            if at>=len(payload):raise ValueError("rANS truncated")
            x=(x<<8)|payload[at];at+=1
    if x!=RANS_L or at!=len(payload):raise ValueError("rANS trailing or final state")
    return bytes(out)

def _pack(data):
    if not 1<=len(data)<=MAX_RAW:raise ValueError("frame length")
    z=zlib.compress(data,3)
    choices=[(0,data),(1,z)]
    # rANS table bytes always count; skip when even ideal iid coding cannot
    # beat the shortest current candidate, avoiding unnecessary CPU work.
    h=np.bincount(np.frombuffer(data,np.uint8),minlength=256)
    nz=h[h>0];ideal=float(-np.sum(nz*np.log2(nz/len(data))))/8
    if ideal+2+3*len(nz)+4 < min(len(v) for _,v in choices)+4:
        choices.append((2,rans_encode(data)))
    mode,p=min(choices,key=lambda item:(len(item[1]),item[0]))
    return FRAME.pack(mode,len(p))+p

def _unpack(data,at,n):
    if at+FRAME.size>len(data) or not 1<=n<=MAX_RAW:raise ValueError("frame bounds")
    mode,size=FRAME.unpack_from(data,at);at+=FRAME.size
    if mode>2 or not 1<=size<=n or at+size>len(data):raise ValueError("frame metadata")
    p=data[at:at+size]
    if mode==0:
        if size!=n:raise ValueError("raw frame")
        out=p
    elif mode==1:out=_bounded_inflate(p,n)
    else:out=rans_decode(p,n)
    return out,at+size

def cnot8(x,inverse=False):
    """Reversible GF(2) butterfly on bytes, a CNOT-inspired basis change."""
    a=np.asarray(x,np.uint8).copy().reshape(-1,8)
    for step in ((4,2,1) if inverse else (1,2,4)):
        q=a.reshape(-1,2*step)
        q[:,step:]^=q[:,:step]
    return a.reshape(-1)

def haar8(x,inverse=False):
    """Integer Haar lifting on Z/256Z, no width growth."""
    a=np.asarray(x,np.uint8).copy().reshape(-1,8)
    for s in ((4,2,1) if inverse else (1,2,4)):
        q=a.reshape(-1,2*s)
        if inverse:
            detail=q[:,s:].astype(np.int16)
            signed=np.where(detail>=128,detail-256,detail)
            even=(q[:,:s].astype(np.int16)-signed//2)&255
            odd=(even+detail)&255
            q[:,:s]=even.astype(np.uint8);q[:,s:]=odd.astype(np.uint8)
        else:
            even=q[:,:s].astype(np.int16);odd=q[:,s:].astype(np.int16)
            detail=(odd-even)&255
            signed=np.where(detail>=128,detail-256,detail)
            q[:,:s]=((even+signed//2)&255).astype(np.uint8)
            q[:,s:]=detail.astype(np.uint8)
    return a.reshape(-1)

def hadamard16(x):
    """Unnormalized H2 tensor-product 4, exact integer butterflies."""
    a=np.asarray(x,np.int32).copy().reshape(-1,16)
    for step in (1,2,4,8):
        q=a.reshape(-1,2*step)
        left=q[:,:step].copy();right=q[:,step:].copy()
        q[:,:step]=left+right;q[:,step:]=left-right
    return a

def spectral_predict(exp,mode):
    h=hadamard16(exp)
    g=len(h);v=np.zeros((g,16),np.int32);v[:,0]=h[:,0]
    dc=h[:,0].astype("<i2")
    if mode==4:
        aux=dc.tobytes()
    elif mode==5:
        i=np.argmax(np.abs(h[:,1:]),axis=1)+1
        val=h[np.arange(g),i]
        v[np.arange(g),i]=val
        aux=dc.tobytes()+i.astype(np.uint8).tobytes()+val.astype("<i2").tobytes()
    else:raise ValueError("spectral mode")
    p=np.clip((hadamard16(v)+8)//16,0,255).astype(np.uint8).ravel()
    return exp^p,aux

def spectral_restore(res,aux,mode):
    g=len(res)//16
    need=g*(2 if mode==4 else 5)
    if len(aux)!=need:raise ValueError("spectral side info")
    dc=np.frombuffer(aux,"<i2",count=g)
    if np.any(dc<0) or np.any(dc>4080):raise ValueError("DC range")
    v=np.zeros((g,16),np.int32);v[:,0]=dc
    if mode==5:
        idx=np.frombuffer(aux,np.uint8,count=g,offset=2*g)
        ac=np.frombuffer(aux,"<i2",count=g,offset=3*g)
        if np.any(idx<1) or np.any(idx>=16) or np.any(abs(ac.astype(np.int32))>4080):
            raise ValueError("AC range")
        v[np.arange(g),idx]=ac
    p=np.clip((hadamard16(v)+8)//16,0,255).astype(np.uint8).ravel()
    return res^p

def encode_tile(raw,width=2,cols=128):
    raw=bytes(raw)
    if width not in (2,8) or not 1<=cols<=65535 or not 0<len(raw)<=MAX_RAW or len(raw)%(width*cols):
        raise ValueError("tile shape")
    candidates=[(0,raw)]
    if width==2:
        u=np.frombuffer(raw,"<u2")
        exp=((u>>7)&255).astype(np.uint8)
        phase=((u&127)|((u>>8)&128)).astype(np.uint8)
        pframe=_pack(phase.tobytes())
        candidates.append((1,_pack(exp.tobytes())+pframe))
        if len(u)%8==0:
            ce=cnot8(exp)
            candidates.append((2,_pack(ce.tobytes())+pframe))
            candidates.append((3,_pack(haar8(exp).tobytes())+pframe))
            candidates.append((6,_pack(ce.tobytes())+_pack(cnot8(phase).tobytes())))
        if len(u)%16==0:
            for mode in (4,5):
                res,aux=spectral_predict(exp,mode)
                candidates.append((mode,_pack(res.tobytes())+pframe+_pack(aux)))
    m,p=min(candidates,key=lambda a:(len(a[1]),a[0]))
    blob=HEADER.pack(MAGIC,width,m,cols,len(raw),len(p),hashlib.sha256(raw).digest())+p
    return blob,{MODES[k]:HEADER.size+len(v)+INDEX_BYTES for k,v in candidates}

def decode_tile(blob):
    if not HEADER.size<len(blob)<=HEADER.size+MAX_RAW:raise ValueError("tile bounds")
    magic,width,m,cols,nb,size,digest=HEADER.unpack_from(blob)
    if magic!=MAGIC or width not in (2,8) or m>=len(MODES) or not 1<=cols<=65535 or not 0<nb<=MAX_RAW or nb%(width*cols) or size>nb or len(blob)!=HEADER.size+size:
        raise ValueError("tile metadata")
    p=blob[HEADER.size:]
    if m==0:raw=p
    else:
        if width!=2:raise ValueError("matrix mode on non-BF16")
        n=nb//2
        e,at=_unpack(p,0,n);s,at=_unpack(p,at,n)
        e=np.frombuffer(e,np.uint8);s=np.frombuffer(s,np.uint8)
        if m in (2,3,6):
            if n%8:raise ValueError("butterfly alignment")
            e=haar8(e,True) if m==3 else cnot8(e,True)
            if m==6:s=cnot8(s,True)
        if m in (4,5):
            if n%16:raise ValueError("Hadamard alignment")
            aux,at=_unpack(p,at,(n//16)*(2 if m==4 else 5))
            e=spectral_restore(e,aux,m)
        if at!=len(p):raise ValueError("trailing frame")
        u=(e.astype(np.uint16)<<7)|(s.astype(np.uint16)&127)|((s.astype(np.uint16)&128)<<8)
        raw=u.astype("<u2",copy=False).tobytes()
    if len(raw)!=nb or hashlib.sha256(raw).digest()!=digest:raise ValueError("source word mismatch")
    return raw

def project_bf16(blob,x):
    raw=decode_tile(blob)
    _,width,_,cols,_,_,_=HEADER.unpack_from(blob)
    x=np.asarray(x,np.float32)
    if width!=2 or x.shape!=(cols,) or not np.isfinite(x).all():raise ValueError("projection shape")
    w=(np.frombuffer(raw,"<u2").astype(np.uint32)<<16).view(np.float32)
    return w.reshape(-1,cols)@x

def read_word(blob,index):
    raw=decode_tile(blob);width=HEADER.unpack_from(blob)[1]
    if not 0<=index<len(raw)//width:raise IndexError("word")
    return int.from_bytes(raw[width*index:width*(index+1)],"little")

