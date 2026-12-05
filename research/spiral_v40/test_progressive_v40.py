import unittest
import numpy as np
import progressive_v40 as p
class Tests(unittest.TestCase):
 def test_all_patterns(self):
    raw=np.arange(65536,dtype="<u2").tobytes()
    for k in range(8):
      b,s=p.encode(raw,128,k)
      self.assertEqual(p.decode(b),raw)
      self.assertEqual(p.decode(b,False),p.preview_words(np.frombuffer(raw,"<u2"),k).tobytes())
      self.assertEqual(s["full_bytes"],len(b)+16)
      self.assertEqual(s["base_bytes"]+s["correction_bytes"],s["full_bytes"])
 def test_bounds(self):
    u=np.arange(65536,dtype="<u2");e=(u>>7)&255;u=u[(e>0)&(e<255)]
    w=p.fp32(u).astype(np.float64)
    for k in range(7):
      z=p.fp32(p.preview_words(u,k)).astype(np.float64)
      self.assertTrue(np.all(np.abs(z-w)<=np.abs(w)*2**(-k-1)))
 def test_nonmultiple(self):
    raw=np.arange(21,dtype="<u2").tobytes();b,_=p.encode(raw,3,3)
    self.assertEqual(p.decode(b),raw)
    bad=bytearray(b);bad[-1]^=1
    with self.assertRaises((ValueError,p.v.zlib.error)):p.decode(bytes(bad))
    with self.assertRaises(ValueError):p.decode(b+b"x")
 def test_math(self):
    w=np.array([[1.,2.],[3.,4.]]);q=w+.01;x=np.array([[1.,2.],[-2.,1.]])
    self.assertTrue(p.projection_error(w,q,x)["bound_verified"])
    a=np.array([[4.,3.,1.,0.],[1.,2.,3.,4.]])
    self.assertEqual(p.margin_gate(a,a+.1,2)["certified_count"],2)
    self.assertEqual(p.margin_gate(a,a[:,::-1],2)["same_set_count"],0)
if __name__=="__main__":unittest.main()

