import tempfile,pathlib,hashlib,unittest
import numpy as np
import continual_v38 as c
class Tests(unittest.TestCase):
 def test_quantization(self):
    q=np.arange(-7,8,dtype=np.int8);self.assertTrue(np.array_equal(c.q4_unpack(c.q4_pack(q),len(q)),q))
    with self.assertRaises(ValueError):c.q4_unpack(b"\xff",1)
 def test_moments_and_state(self):
    rng=np.random.default_rng(38);w=rng.normal(0,.1,(16,32)).astype(np.float32);x=rng.normal(size=(128,32)).astype(np.float32)
    qb,sb=c.q_rows(rng.normal(size=(4,32)).astype(np.float32),8);b=c.basis(qb,sb)
    a=rng.normal(0,.03,(16,4)).astype(np.float32);y=c.forward(w,b,a,x)
    one=c.accumulate(c.empty(16,4),w,b,x,y)
    two=c.accumulate(c.accumulate(c.empty(16,4),w,b,x[:64],y[:64]),w,b,x[64:],y[64:])
    for z,t in zip(one[1:],two[1:]):self.assertTrue(np.allclose(z,t,rtol=1e-12,atol=1e-12))
    digest=hashlib.sha256(w.tobytes()).digest()
    for bits in c.MODES:
      p=c.pack(qb,sb,two,c.solve(two),digest,bits)
      self.assertEqual(len(p),c.bytes_for(16,32,4,bits))
      q,s,st,ac,mode=c.unpack(p,digest)
      self.assertEqual(st[0],128);self.assertEqual(mode,bits)
      self.assertLess(c.error_ratio(w,b,ac,x,y),.03)
      with self.assertRaises(ValueError):c.unpack(p,bytes(32))
 def test_fixed_arena_and_overflow(self):
    with tempfile.TemporaryDirectory() as d:
      p=pathlib.Path(d)/"arena";c.arena.init(p,4096,900_000_000,99_000_000);size=p.stat().st_size
      for i in range(20):c.arena.commit(p,bytes([i])*200,i)
      self.assertEqual(c.arena.read(p),(20,bytes([19])*200));self.assertEqual(p.stat().st_size,size)
      with self.assertRaises(ValueError):c.arena.commit(p,b"x"*4097,20)
 def test_conflict_reject(self):
    rng=np.random.default_rng(381);w=np.zeros((8,16),np.float32);qb,sb=c.q_rows(np.eye(4,16,dtype=np.float32),8);b=c.basis(qb,sb)
    x=rng.normal(size=(128,16)).astype(np.float32);y=(x@b.T)@rng.normal(size=(4,8)).astype(np.float32)
    s=c.accumulate(c.empty(8,4),w,b,x,y)
    s=c.accumulate(s,w,b,x,-y)
    p,r=c.choose(qb,sb,s,w,bytes(32),[(x,y),(x,-y)])
    self.assertIsNone(p);self.assertTrue(all(not z["accepted"] for z in r))
 def test_count_guard(self):
    with self.assertRaises(ValueError):c.accumulate((c.MAX_COUNT,np.zeros((1,1)),np.zeros((1,1))),np.zeros((1,1)),np.ones((1,1)),np.ones((1,1)),np.ones((1,1)))
if __name__=="__main__":unittest.main()

