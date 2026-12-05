import hashlib,pathlib,tempfile,unittest
import numpy as np
import continual_v38 as c
import compact_v38 as q
class Tests(unittest.TestCase):
 def test_compact_state(self):
    rng=np.random.default_rng(382);w=rng.normal(size=(16,32)).astype(np.float32)
    qb,sb=c.q_rows(rng.normal(size=(4,32)).astype(np.float32),8);b=c.basis(qb,sb)
    x=rng.normal(size=(128,32)).astype(np.float32);a=rng.normal(0,.03,(16,4)).astype(np.float32)
    y=c.forward(w,b,a,x);s=c.accumulate(c.empty(16,4),w,b,x,y);digest=hashlib.sha256(w.tobytes()).digest()
    for bits in c.MODES:
      p=q.pack(qb,sb,s,c.solve(s),digest,bits)
      self.assertEqual(len(p),c.bytes_for(16,32,4,bits)-4*(16+64))
      u,v,st,ac,mode=q.unpack(p,digest)
      self.assertTrue(np.allclose(st[1],s[1],rtol=1e-6,atol=1e-9))
      self.assertLess(c.error_ratio(w,b,ac,x,y),.03)
      with self.assertRaises(ValueError):q.unpack(p+b"x",digest)
 def test_preallocated_arena(self):
    with tempfile.TemporaryDirectory() as d:
      p=pathlib.Path(d)/"arena";size,blocks=q.reserve(p,4096,900_000_000,99_000_000)
      for i in range(10):c.arena.commit(p,bytes([i])*4096,i)
      self.assertEqual(p.stat().st_size,size)
      self.assertLessEqual(p.stat().st_blocks*512,blocks)
if __name__=="__main__":unittest.main()

