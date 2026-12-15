"""Adaptive Q6 source-tile codec, with Q4/Q5 plus sparse residuals.
Source Q6 is immutable. Numerical prototype, not a native inference kernel.
"""
import hashlib, math, random, struct, json, statistics, unittest

G = 32
HDR = struct.Struct('<4sII32s32s')
BUDGETS = (0.025, 0.05, 0.10)

def pack(q, bits):
    if len(q) != G or any(not 0 <= v < 1 << bits for v in q):
        raise ValueError('code')
    return sum(v << (bits*i) for i,v in enumerate(q)).to_bytes(4*bits, 'little')

def unpack(b, bits):
    if len(b) != 4*bits:
        raise ValueError('length')
    v = int.from_bytes(b, 'little')
    return [(v >> (bits*i)) & ((1 << bits)-1) for i in range(G)]

def groups(raw):
    if not raw or len(raw)%28 or len(raw)>4*1024*1024:
        raise ValueError('tile size')
    for i in range(0,len(raw),28):
        s = raw[i:i+4]
        v = struct.unpack('<f',s)[0]
        q = [x-32 for x in unpack(raw[i+4:i+28],6)]
        if not math.isfinite(v) or v<=0 or min(q)<-31:
            raise ValueError('invalid Q6')
        yield s,q

def choose(s,q,a,epsilon):
    # Weighted diagonal proxy, not a bound on the model's logits.
    limit = epsilon**2 * math.fsum(w*x*x for w,x in zip(a,q))
    best = b'\0'+s+pack([x+32 for x in q],6)
    for bits,step,cap in ((4,4,7),(5,2,3)):
        lo,hi = -(1<<(bits-1)),(1<<(bits-1))-1
        z = [min(hi,max(lo+1,round(x/step))) for x in q]
        residual = [x-step*y for x,y in zip(q,z)]
        err = [w*r*r for w,r in zip(a,residual)]
        order = sorted((i for i,r in enumerate(residual) if r),key=lambda i:(-err[i],i))
        keep=[]
        for i in order:
            if math.fsum(err)<=limit:break
            if len(keep)==cap:break
            keep.append(i);err[i]=0.
        if math.fsum(err)>limit:continue
        # 1-byte tag, original 4-byte scale, packed low bits and 1 byte per residual.
        # Sparse correction stores index (5 bits) and signed residual+4 (3 bits).
        tag=(0x10 if bits==4 else 0x20)+len(keep)
        candidate=bytes([tag])+s+pack([v-lo for v in z],bits)+bytes((i<<3)|(residual[i]+4) for i in sorted(keep))
        if len(candidate)<len(best):best=candidate
    return best

def encode(raw,width,a,epsilon):
    if not 32<=width<=8192 or width%32 or len(raw)%(width//32*28) or len(a)!=width or any(not math.isfinite(v) or v<0 for v in a) or epsilon not in BUDGETS:
        raise ValueError('parameters')
    pieces=[]
    for i,(s,q) in enumerate(groups(raw)):
        j=i%(width//32)*32
        pieces.append(choose(s,q,a[j:j+32],epsilon))
    body=b''.join(pieces); mode=1
    if len(body)>=len(raw):body=raw;mode=0
    blob=HDR.pack(b'AR41',len(raw),width,hashlib.sha256(raw).digest(),hashlib.sha256(body).digest())+bytes([mode])+body
    return blob

def decode(blob):
    if len(blob)<HDR.size+1:raise ValueError('header')
    magic,n,width,source,pin=HDR.unpack_from(blob)
    mode=blob[HDR.size];body=blob[HDR.size+1:]
    if magic!=b'AR41' or not 0<n<=4*1024*1024 or n%28 or not 32<=width<=8192 or width%32 or n%(width//32*28) or len(body)>n or hashlib.sha256(body).digest()!=pin:
        raise ValueError('frame')
    if mode==0:
        if len(body)!=n or hashlib.sha256(body).digest()!=source:raise ValueError('raw identity')
        list(groups(body));return body,{'q6':n//28,'q4':0,'q5':0,'residuals':0}
    if mode!=1:raise ValueError('mode')
    out=bytearray();i=0;counts={'q6':0,'q4':0,'q5':0,'residuals':0}
    for _ in range(n//28):
        if i>=len(body):raise ValueError('truncated group')
        tag=body[i];i+=1
        bits,k=(6,0) if tag==0 else (4,tag-0x10) if 0x10<=tag<=0x17 else (5,tag-0x20) if 0x20<=tag<=0x23 else (0,0)
        if not bits or i+4+4*bits+k>len(body):raise ValueError('tag/length')
        s=body[i:i+4];i+=4
        z=unpack(body[i:i+4*bits],bits);i+=4*bits
        q=[(x-(1<<(bits-1)))*(1<<(6-bits)) for x in z]
        seen=set()
        for b in body[i:i+k]:
            j,r=b>>3,(b&7)-4
            if j in seen or r==0 or abs(r)>((1<<(6-bits))-1):raise ValueError('residual')
            seen.add(j);q[j]+=r
        i+=k
        # The -32 endpoint is never a legal stored Q6 code; require exact correction.
        if min(q)<-31 or max(q)>31:raise ValueError('range')
        out+=s+pack([x+32 for x in q],6)
        counts['q'+str(bits)]+=1;counts['residuals']+=k
    if i!=len(body):raise ValueError('trailing bytes')
    list(groups(out));return bytes(out),counts

def matvec(raw,width,x):
    vals=[];v=[]
    for s,q in groups(raw):
        scale=struct.unpack('<f',s)[0]
        v.extend(scale*a for a in q)
        if len(v)==width:vals.append(math.fsum(a*b for a,b in zip(v,x)));v=[]
    return vals

def certificate(raw,approx,width):
    # Row residual L2 certificate computed offline from immutable Q6.
    # Doubles, rounded outward, eight bytes/row; reference math uses float64.
    vals=[];parts=[]
    for (s,q),(t,r) in zip(groups(raw),groups(approx)):
        assert s==t
        scale=struct.unpack('<f',s)[0]
        parts.extend((scale*(a-b))**2 for a,b in zip(q,r))
        if len(parts)==width:
            v=math.sqrt(math.fsum(parts))
            vals.append(math.nextafter(v,math.inf) if v else 0.);parts=[]
    assert not parts
    return vals

def admit(y,x,cert,tolerance=.01):
    # Cauchy-Schwarz bounds; reference-real-arithmetic certificate, not a
    # proof about ARM FP32 rounding or accumulated transformer error.
    nx=math.sqrt(math.fsum(v*v for v in x));b=[v*nx for v in cert]
    e=math.sqrt(math.fsum(v*v for v in b));ny=math.sqrt(math.fsum(v*v for v in y))
    if e==0:return True,0.
    denom=ny-e
    rel=e/denom if denom>0 else math.inf
    top=max(range(len(y)),key=y.__getitem__)
    margin=all(y[top]-b[top]>v+b[j] for j,v in enumerate(y) if j!=top)
    return rel<=tolerance and margin,rel

def activations(seed,width):
    rng=random.Random(seed)
    return [[rng.gauss(0,1)*(1 if typ==0 else (.2 if i%64<32 else 3) if typ==1 else (24 if i%79==0 else 1)) for i in range(width)] for typ in (0,1,2) for _ in range(2)]

def evaluate(raw,width,seed):
    cal=activations(seed,width);hold=activations(seed+100000,width)
    a=[statistics.mean(x[i]**2 for x in cal) for i in range(width)]
    ref=[matvec(raw,width,x) for x in hold];out=[]
    for epsilon in BUDGETS:
        blob=encode(raw,width,a,epsilon);got,counts=decode(blob)
        assert len(got)==len(raw)
        # Exact diagonal proxy gate on each group, separately from held-out output error.
        for j,((s,q),(t,r)) in enumerate(zip(groups(raw),groups(got))):
            assert s==t
            w=a[(j%(width//32))*32:(j%(width//32)+1)*32]
            assert math.fsum(v*(x-y)**2 for v,x,y in zip(w,q,r))<=epsilon**2*math.fsum(v*x*x for v,x in zip(w,q))+1e-10
        cert=certificate(raw,got,width)
        es=[];matches=0;admitted=0;accepted_errors=[];cert_bytes=len(cert)*8
        for x,y in zip(hold,ref):
            z=matvec(got,width,x);es.append(math.sqrt(math.fsum((u-v)**2 for u,v in zip(y,z))/max(math.fsum(u*u for u in y),1e-60)))
            same=max(range(len(y)),key=y.__getitem__)==max(range(len(z)),key=z.__getitem__)
            matches+=same
            use,bound=admit(z,x,cert)
            if use:
                admitted+=1;accepted_errors.append(es[-1]);assert es[-1]<=.01+1e-12 and same
            # The reference row error is checked independently of admission.
            nx=math.sqrt(math.fsum(v*v for v in x))
            assert all(abs(u-v)<=c*nx+1e-10 for u,v,c in zip(y,z,cert))
        out.append(dict(budget=epsilon,raw_bytes=len(raw),stored_bytes=len(blob),mean_l2=statistics.mean(es),max_l2=max(es),top1=matches,cases=len(es),counts=counts,certificate_bytes=cert_bytes,certified_admitted=admitted,certified_max_l2=max(accepted_errors,default=0.)))
    return out

def fixture(seed,width=256,rows=32,kind=0):
    r=random.Random(seed);b=bytearray()
    for _ in range(rows*width//32):
        s=struct.pack('<f',2**r.uniform(-8,-2))
        q=[max(-31,min(31,round(r.gauss(0,5 if kind==0 else 14)))) for i in range(32)] if kind<2 else [4*r.randint(-7,7) for i in range(32)]
        b+=s+pack([v+32 for v in q],6)
    return bytes(b)

class Tests(unittest.TestCase):
    def test_codes(self):
        for b in (4,5,6):
            q=[i% (1<<b) for i in range(32)];self.assertEqual(unpack(pack(q,b),b),q)
    def test_zero(self):
        raw=struct.pack('<f',1.)+pack([32]*32,6)
        blob=encode(raw*32,32,[1.]*32,.025);self.assertEqual(decode(blob)[0],raw*32)
    def test_aligned(self):
        raw=fixture(2,kind=2);blob=encode(raw,256,[1.]*256,.025)
        self.assertEqual(decode(blob)[0],raw);self.assertLess(len(blob),len(raw))
    def test_corrupt(self):
        raw=fixture(5);blob=encode(raw,256,[1.]*256,.05)
        with self.assertRaises(ValueError):decode(blob[:-1])
        with self.assertRaises(ValueError):decode(blob[:-1]+bytes([blob[-1]^1]))
    def test_invalid(self):
        with self.assertRaises(ValueError):encode(fixture(1),256,[-1.]*256,.05)
        with self.assertRaises(ValueError):list(groups(struct.pack('<f',1.)+bytes(24)))
    def test_endpoint(self):
        raw=struct.pack('<f',1.)+pack([1,63]*16,6)
        for e in BUDGETS:
            got,_=decode(encode(raw*32,32,[1.]*32,e))
            self.assertEqual(len(got),len(raw)*32)
            self.assertTrue(all(-31<=x<=31 for _,q in groups(got) for x in q))
    def test_certificate(self):
        self.assertEqual(admit([2.,1.],[1.],[0.,0.]),(True,0.))
        self.assertFalse(admit([2.,1.9],[1.],[.1,.1])[0])
        self.assertFalse(admit([0.,0.],[1.],[.1,.1])[0])
    def test_proxy(self):
        self.assertEqual(len(evaluate(fixture(99),256,80)),3)

def experiment():
    rows=[dict(kind=k,seed=s,results=evaluate(fixture(s,kind=k),256,s+9000)) for k in range(3) for s in (4101,4102,4103)]
    summary=[]
    for b in BUDGETS:
        a=[v for r in rows for v in r['results'] if v['budget']==b];raw=sum(v['raw_bytes'] for v in a);stored=sum(v['stored_bytes'] for v in a)
        summary.append(dict(budget=b,raw_bytes=raw,stored_bytes=stored,saving=1-stored/raw,mean_l2=statistics.mean(v['mean_l2'] for v in a),max_l2=max(v['max_l2'] for v in a),top1=sum(v['top1'] for v in a),cases=sum(v['cases'] for v in a),stored_plus_cert=sum(v['stored_bytes']+v['certificate_bytes'] for v in a),certified_admitted=sum(v['certified_admitted'] for v in a),certified_max_l2=max(v['certified_max_l2'] for v in a)))
    return {'scope':'synthetic Q6 tiles, separate synthetic calibration/holdout; not real model quality or speed','rows':rows,'summary':summary,'release':False}

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--experiment']:print(json.dumps(experiment(),sort_keys=True,allow_nan=False))
    else:unittest.main()
