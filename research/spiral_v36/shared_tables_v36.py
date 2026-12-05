"""V36 shared probability tables, independent random-access tile streams.

All table/directory bytes and proposed logical-index records are counted.
No peer tile needs to be decoded. Bounded group of up to 8 BF16 tiles.
"""
import hashlib,io,struct,zlib
import numpy as np
import shared_codec_v36 as c
v=c.v35
MAGIC=b"SPT36\0\0\0"
HEAD=struct.Struct("<8sHH")
ENTRY=struct.Struct("<HIII32s") # columns, raw bytes, relative offset, payload size, source SHA
FRAME=struct.Struct("<BI")
MAX_TILES=8
MAX_TABLE=2+3*256

def table_bytes(f):
    used=np.flatnonzero(f)
    return struct.pack("<H",len(used))+b"".join(struct.pack("<BH",int(i),int(f[i])) for i in used)

def read_table(data,at):
    if at+2>len(data):raise ValueError("table length")
    k=struct.unpack_from("<H",data,at)[0];at+=2
    if not 1<=k<=256 or at+3*k>len(data):raise ValueError("table count")
    f=[0]*256;last=-1
    for _ in range(k):
        i,n=struct.unpack_from("<BH",data,at);at+=3
        if i<=last or not 1<=n<=v.SCALE:raise ValueError("frequency")
        f[i]=n;last=i
    if sum(f)!=v.SCALE:raise ValueError("frequency sum")
    return f,at

def encode_rans(data,f):
    cum=np.cumsum(f)-f;ct=cum.tolist();out=bytearray();x=v.RANS_L
    for i in reversed(data):
        a=f[i]
        if not a:raise ValueError("unknown symbol")
        limit=((v.RANS_L>>v.SCALE_BITS)<<8)*a
        while x>=limit:out.append(x&255);x>>=8
        x=((x//a)<<v.SCALE_BITS)+x%a+ct[i]
    return struct.pack("<I",x)+bytes(reversed(out))

def decode_rans(payload,n,f):
    if not 1<=n<=v.MAX_RAW or len(payload)<4:raise ValueError("stream length")
    c=[0]*256;table=bytearray(v.SCALE);pos=0
    for i,a in enumerate(f):
        c[i]=pos
        if a:table[pos:pos+a]=bytes([i])*a
        pos+=a
    x=struct.unpack_from("<I",payload)[0];at=4;out=bytearray(n)
    if not v.RANS_L<=x<v.RANS_L*256:raise ValueError("initial state")
    for j in range(n):
        slot=x&(v.SCALE-1);i=table[slot];out[j]=i
        x=f[i]*(x>>v.SCALE_BITS)+slot-c[i]
        while x<v.RANS_L:
            if at>=len(payload):raise ValueError("truncated")
            x=(x<<8)|payload[at];at+=1
    if x!=v.RANS_L or at!=len(payload):raise ValueError("final state")
    return bytes(out)

def pack(data,f):
    candidates=[(0,data),(1,zlib.compress(data,3)),(2,encode_rans(data,f))]
    m,p=min(candidates,key=lambda a:(len(a[1]),a[0]))
    return FRAME.pack(m,len(p))+p,m

def unpack(blob,at,n,f):
    if at+FRAME.size>len(blob):raise ValueError("missing frame")
    mode,size=FRAME.unpack_from(blob,at);at+=FRAME.size
    if mode>2 or not 1<=size<=n or at+size>len(blob):raise ValueError("frame bounds")
    p=blob[at:at+size]
    if mode==0:
        if size!=n:raise ValueError("raw size")
        d=p
    elif mode==1:d=v._bounded_inflate(p,n)
    else:d=decode_rans(p,n,f)
    return d,at+size

def encode(tiles):
    if not 1<=len(tiles)<=MAX_TILES:raise ValueError("tile count")
    fs=[c.fields(c._shape(raw,cols)) for raw,cols in tiles]
    fe=v._freq(b"".join(e.tobytes() for e,_ in fs)).tolist()
    fp=v._freq(b"".join(p.tobytes() for _,p in fs)).tolist()
    tables=table_bytes(fe)+table_bytes(fp)
    entries=[];payloads=[];modes=[];offset=0
    for (raw,cols),(e,p) in zip(tiles,fs):
        a,m0=pack(e.tobytes(),fe);b,m1=pack(p.tobytes(),fp)
        payload=a+b;entries.append(ENTRY.pack(cols,len(raw),offset,len(payload),hashlib.sha256(raw).digest()))
        payloads.append(payload);modes.append([m0,m1]);offset+=len(payload)
    blob=HEAD.pack(MAGIC,len(tiles),len(tables))+tables+b"".join(entries)+b"".join(payloads)
    return blob,dict(table_bytes=len(tables),directory_bytes=ENTRY.size*len(tiles),header_bytes=HEAD.size,stream_modes=modes,planned_logical_index_bytes=16*len(tiles),archive_bytes_with_index=len(blob)+16*len(tiles))

def _read_exact(f,n):
    data=f.read(n)
    if len(data)!=n:raise ValueError("truncated file")
    return data

def decode_from_file(f,tile):
    """Only read shared tables/directory and the requested tile payload."""
    f.seek(0);magic,count,tbytes=HEAD.unpack(_read_exact(f,HEAD.size))
    if magic!=MAGIC or not 1<=count<=MAX_TILES or not 1<=tbytes<=2*MAX_TABLE:raise ValueError("group header")
    if not 0<=tile<count:raise IndexError("tile")
    tables=_read_exact(f,tbytes);fe,at=read_table(tables,0);fp,at=read_table(tables,at)
    if at!=len(tables):raise ValueError("table trailing")
    directory=_read_exact(f,ENTRY.size*count);origin=f.tell();end=0;chosen=None
    for i in range(count):
        cols,n,off,size,digest=ENTRY.unpack_from(directory,ENTRY.size*i)
        if not 1<=cols<=65535 or not 0<n<=v.MAX_RAW or n%(2*cols) or off!=end or not 1<=size<=n+2*FRAME.size:
            raise ValueError("directory entry")
        if i==tile:chosen=(cols,n,off,size,digest)
        end+=size
    f.seek(0,2)
    if f.tell()!=origin+end:raise ValueError("archive length")
    cols,n,off,size,digest=chosen
    f.seek(origin+off);blob=_read_exact(f,size)
    e,at=unpack(blob,0,n//2,fe);p,at=unpack(blob,at,n//2,fp)
    if at!=size:raise ValueError("payload trailing")
    raw=c.words(np.frombuffer(e,np.uint8),np.frombuffer(p,np.uint8)).tobytes()
    if hashlib.sha256(raw).digest()!=digest:raise ValueError("source SHA mismatch")
    return raw

def decode_tile(blob,tile):
    return decode_from_file(io.BytesIO(blob),tile)

