"""V37 centered-exponent and conditional phase coding, bounded exact tiles."""
import hashlib,io,struct,sys,pathlib
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/"spiral_v36"))
import shared_tables_v36 as base
v=base.v
MAGIC=b"SCE37\0\0\0"
HEAD=struct.Struct("<8sBHH")
ENTRY=struct.Struct("<BHIII32s")
MAX_TILES=8
INDEX=16
def fields(raw,cols):
    u=base.c._shape(raw,cols)
    e,p=base.c.fields(u)
    center=int(np.argmax(np.bincount(e,minlength=256)))
    z=((e.astype(np.int16)-center)&255).astype(np.uint8)
    return center,z,p
def buckets(z):
    x=z.astype(np.int16);x=np.where(x>=128,x-256,x)
    return np.searchsorted([-1,0,1,2],x,side="right").astype(np.uint8)
def freq(arrays):
    items=[a.tobytes() for a in arrays if a.size]
    if not items:
        f=[0]*256;f[0]=v.SCALE;return f
    return v._freq(b"".join(items)).tolist()
def encode(tiles,conditional=False):
    if not 1<=len(tiles)<=MAX_TILES:raise ValueError("tile count")
    fields_list=[fields(raw,cols) for raw,cols in tiles]
    fz=freq([z for _,z,p in fields_list])
    contexts=[buckets(z) if conditional else np.zeros(len(z),np.uint8) for _,z,p in fields_list]
    nctx=5 if conditional else 1
    fp=[freq([p[c==i] for (_,z,p),c in zip(fields_list,contexts)]) for i in range(nctx)]
    tables=b"".join(base.table_bytes(f) for f in [fz,*fp])
    directory=[];payloads=[];off=0
    for (raw,cols),(center,z,p),ctx in zip(tiles,fields_list,contexts):
        a,_=base.pack(z.tobytes(),fz);parts=[a]
        for i in range(nctx):
            mask=ctx==i
            if np.any(mask):parts.append(base.pack(p[mask].tobytes(),fp[i])[0])
        payload=b"".join(parts)
        directory.append(ENTRY.pack(center,cols,len(raw),off,len(payload),hashlib.sha256(raw).digest()))
        payloads.append(payload);off+=len(payload)
    b=HEAD.pack(MAGIC,int(conditional),len(tiles),len(tables))+tables+b"".join(directory)+b"".join(payloads)
    return b,dict(archive_bytes_with_index=len(b)+INDEX*len(tiles),table_bytes=len(tables),directory_bytes=ENTRY.size*len(tiles),centers=[c for c,_,_ in fields_list])
def decode_from_file(f,tile):
    read=base._read_exact
    f.seek(0);magic,mode,count,tbytes=HEAD.unpack(read(f,HEAD.size))
    if magic!=MAGIC or mode not in (0,1) or not 1<=count<=MAX_TILES or not 1<=tbytes<=(6 if mode else 2)*base.MAX_TABLE:raise ValueError("header")
    if not 0<=tile<count:raise IndexError("tile")
    table=read(f,tbytes);fz,at=base.read_table(table,0);fp=[]
    for _ in range(5 if mode else 1):
        g,at=base.read_table(table,at);fp.append(g)
    if at!=len(table):raise ValueError("table tail")
    directory=read(f,count*ENTRY.size);origin=f.tell();end=0;entry=None
    for i in range(count):
        center,cols,n,off,size,digest=ENTRY.unpack_from(directory,i*ENTRY.size)
        if not 1<=cols<=65535 or not 0<n<=v.MAX_RAW or n%(2*cols) or off!=end or not 1<=size<=n+6*base.FRAME.size:raise ValueError("directory")
        if i==tile:entry=(center,cols,n,off,size,digest)
        end+=size
    f.seek(0,2)
    if f.tell()!=origin+end:raise ValueError("archive length")
    center,cols,n,off,size,digest=entry;f.seek(origin+off);b=read(f,size)
    z,at=base.unpack(b,0,n//2,fz);z=np.frombuffer(z,np.uint8)
    ctx=buckets(z) if mode else np.zeros(len(z),np.uint8)
    p=np.empty(len(z),np.uint8)
    for i,table in enumerate(fp):
        mask=ctx==i;k=int(np.count_nonzero(mask))
        if k:
            a,at=base.unpack(b,at,k,table);p[mask]=np.frombuffer(a,np.uint8)
    if at!=len(b):raise ValueError("stream tail")
    e=((z.astype(np.int16)+center)&255).astype(np.uint8)
    raw=base.c.words(e,p).tobytes()
    if hashlib.sha256(raw).digest()!=digest:raise ValueError("source digest")
    return raw
def decode(b,i):return decode_from_file(io.BytesIO(b),i)

