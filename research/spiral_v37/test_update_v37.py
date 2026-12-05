import os,tempfile,pathlib,unittest,hashlib
import numpy as np
import update_arena_v37 as a
import adapter_v37 as l
class Tests(unittest.TestCase):
 def test_fixed_and_torn(self):
    with tempfile.TemporaryDirectory() as d:
      p=pathlib.Path(d)/"arena"
      a.init(p,256,1000,500,3000);size=p.stat().st_size
      self.assertEqual(a.read(p),(0,b""));self.assertEqual(a.commit(p,b"first",0),1)
      self.assertEqual(a.commit(p,b"second",1),2);self.assertEqual(p.stat().st_size,size)
      with self.assertRaises(ValueError):a.commit(p,b"x"*257,2)
      with self.assertRaises(ValueError):a.commit(p,b"stale",1)
      self.assertEqual(a.read(p),(2,b"second"))
      with p.open("r+b") as f:f.seek(a._at(256,1)+a.SLOT.size);f.write(b"broken")
      self.assertEqual(a.read(p),(1,b"first"));self.assertEqual(p.stat().st_size,size)
 def test_budget(self):
    with tempfile.TemporaryDirectory() as d:
      p=pathlib.Path(d)/"arena"
      with self.assertRaises(ValueError):a.init(p,1024,999999999,0)
      self.assertFalse(p.exists())
 def test_adapter(self):
    rng=np.random.default_rng(37);w=rng.normal(0,.1,(12,16)).astype(np.float32)
    x=rng.normal(size=(64,16)).astype(np.float32);y=x@w.T+(x@rng.normal(size=(16,2)))@rng.normal(size=(2,12))
    z,b=l.fit(w,x,y.astype(np.float32),2);h=hashlib.sha256(w.tobytes()).digest();p=l.pack(z,b,h);z,b=l.unpack(p,h)
    self.assertLess(np.mean((l.forward(w,x,z,b)-y)**2),.001*np.mean((x@w.T-y)**2))
    with self.assertRaises(ValueError):l.unpack(p,bytes(32))
if __name__=="__main__":unittest.main()

