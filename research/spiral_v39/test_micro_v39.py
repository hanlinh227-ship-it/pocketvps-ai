import hashlib,pathlib,tempfile,unittest
import numpy as np
import micro_v39 as c
class Tests(unittest.TestCase):
 def test_modes(self):
    rng=np.random.default_rng(39);a=rng.normal(size=32).astype(np.float32);b=rng.normal(size=64).astype(np.float32);h=bytes(32)
    for mode in c.MODES:
      p=c.make_page(a,b,mode,1,h,h);x,y,md,n=c.decode_page(p,h,h,1,(32,64))
      self.assertEqual(len(p),4096);self.assertEqual(md,mode)
      self.assertLess(np.linalg.norm(a-x)/np.linalg.norm(a),.2)
    with self.assertRaises(ValueError):c.make_page(np.ones(2048),np.ones(2048),16,1,h,h)
 def test_append_chain(self):
    with tempfile.TemporaryDirectory() as d:
      p=pathlib.Path(d)/"bank";h=bytes(32);prev=h
      for i in range(3):
        page=c.make_page(np.ones(32),np.ones(64),8,i+1,h,prev)
        size,allocated=c.append(p,page,h,(32,64),i)
        self.assertEqual(size,(i+1)*4096);prev=hashlib.sha256(page).digest()
      f,z,size=c.read(p,h,(32,64));self.assertEqual(len(f),3);self.assertEqual(z,prev)
      with self.assertRaises(ValueError):c.append(p,page,h,(32,64),2)
      with p.open("r+b") as fp:fp.seek(-1,2);fp.write(b"x")
      with self.assertRaises(ValueError):c.read(p,h,(32,64))
 def test_conflict(self):
    w=np.zeros((16,32),np.float32);b=np.eye(32,dtype=np.float32)[0];x=np.arange(1,33,dtype=np.float32)[:,None]*b
    y=x@w.T+(x@b)[:,None]*np.ones((1,16),np.float32);h=bytes(32)
    page,_=c.choose(w,x,y,[],[(x,y)],[],h,h)
    a,v,_,_=c.decode_page(page,h,h,1,w.shape)
    p,r=c.choose(w,x,-y,[(a,v)],[(x,y),(x,-y)],[0.],h,hashlib.sha256(page).digest())
    self.assertIsNone(p)
if __name__=="__main__":unittest.main()

