import unittest
import numpy as np
import centered_codec_v37 as c
class Tests(unittest.TestCase):
 def test_words(self):
    raw=np.arange(65536,dtype="<u2").tobytes()
    for mode in (False,True):
      b,s=c.encode([(raw,128),(bytes(1024),128)],mode)
      self.assertEqual(c.decode(b,0),raw);self.assertEqual(c.decode(b,1),bytes(1024))
      self.assertEqual(s["archive_bytes_with_index"],len(b)+32)
 def test_random(self):
    rng=np.random.default_rng(37)
    a=rng.integers(0,65536,8192,dtype=np.uint16).astype("<u2").tobytes()
    for mode in (False,True):
      b,_=c.encode([(a,128)],mode);self.assertEqual(c.decode(b,0),a)
      q=bytearray(b);q[-1]^=1
      with self.assertRaises((ValueError,c.base.zlib.error)):c.decode(bytes(q),0)
      with self.assertRaises(ValueError):c.decode(b+b"x",0)
      with self.assertRaises(IndexError):c.decode(b,1)
 def test_wrap(self):
    z=np.array([254,255,0,1,2,127,128],np.uint8)
    self.assertEqual(c.buckets(z).tolist(),[0,1,2,3,4,4,0])
if __name__=="__main__":unittest.main()

