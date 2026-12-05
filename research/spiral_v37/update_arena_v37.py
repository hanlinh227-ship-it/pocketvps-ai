"""V37 fixed-capacity update arena. Research prototype, not a model loader.

The two slots, header, and reserved bytes all count against a caller-supplied
complete archive ledger. In-place alternating commits, no growing journal.
Base weights remain immutable. Revisions after training are NOT bitwise
identical to the original model. POSIX advisory lock serializes readers/writers.
"""
import os,stat,struct,hashlib,fcntl
from contextlib import contextmanager
MAGIC=b"UPD37\0\0\0";HEAD=struct.Struct("<8sIQQQ")
SLOT=struct.Struct("<8sQI32s");VALID=b"COM37\0\0\0"
TOTAL_CAP=1_000_000_000
MAX_SLOT=8*1024*1024
def size_for(slot):return HEAD.size+2*(SLOT.size+slot)
def check_budget(slot,base_bytes,other_bytes,limit):
    if not 1<=slot<=MAX_SLOT or not 1<=limit<=TOTAL_CAP or min(base_bytes,other_bytes)<0:
        raise ValueError("budget configuration")
    if base_bytes+other_bytes+size_for(slot)>limit:raise ValueError("inclusive archive budget exceeded")
def init(path,slot,base_bytes,other_bytes,limit=TOTAL_CAP):
    check_budget(slot,base_bytes,other_bytes,limit)
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        os.ftruncate(fd,size_for(slot))
        os.pwrite(fd,HEAD.pack(MAGIC,slot,base_bytes,other_bytes,limit),0)
        os.fsync(fd)
    except BaseException:
        os.close(fd);os.unlink(path);raise
    os.close(fd)
def _at(slot,i):return HEAD.size+i*(SLOT.size+slot)
def _digest(gen,p):return hashlib.sha256(struct.pack("<QI",gen,len(p))+p).digest()
def _write(fd,data,off):
    data=memoryview(data)
    while data:
        n=os.pwrite(fd,data,off)
        if n<=0:raise OSError("short write")
        data=data[n:];off+=n
@contextmanager
def _open(path,write=False):
    fd=os.open(path,(os.O_RDWR if write else os.O_RDONLY)|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):raise ValueError("not a regular file")
        raw=os.pread(fd,HEAD.size,0)
        if len(raw)!=HEAD.size:raise ValueError("header")
        magic,slot,b,o,limit=HEAD.unpack(raw)
        if magic!=MAGIC:raise ValueError("magic")
        check_budget(slot,b,o,limit)
        if st.st_size!=size_for(slot):raise ValueError("arena length changed")
        yield fd,slot
    finally:os.close(fd)
def _latest(fd,slot):
    versions=[]
    for i in range(2):
        off=_at(slot,i);raw=os.pread(fd,SLOT.size,off)
        if len(raw)!=SLOT.size:continue
        magic,gen,n,digest=SLOT.unpack(raw)
        if magic!=VALID or not 1<=gen<2**64 or not 1<=n<=slot:continue
        p=os.pread(fd,n,off+SLOT.size)
        if len(p)==n and _digest(gen,p)==digest:versions.append((gen,i,p))
    if not versions:return 0,-1,b""
    return max(versions,key=lambda x:x[0])
def read(path):
    with _open(path) as (fd,slot):
        gen,i,p=_latest(fd,slot);return gen,p
def commit(path,payload,expected_generation):
    p=bytes(payload)
    with _open(path,True) as (fd,slot):
        gen,i,_=_latest(fd,slot)
        if expected_generation!=gen:raise ValueError("stale generation")
        if not 1<=len(p)<=slot:raise ValueError("update exceeds fixed slot")
        if gen>=2**64-1:raise ValueError("generation exhausted")
        dst=0 if i==-1 else 1-i;off=_at(slot,dst)
        _write(fd,bytes(SLOT.size),off);os.fsync(fd)
        _write(fd,p,off+SLOT.size);os.fsync(fd)
        _write(fd,SLOT.pack(VALID,gen+1,len(p),_digest(gen+1,p)),off);os.fsync(fd)
        if os.fstat(fd).st_size!=size_for(slot):raise ValueError("unexpected size")
        g,k,q=_latest(fd,slot)
        if g!=gen+1 or q!=p:raise ValueError("commit verification")
        return g

