import io,unittest
import numpy as np
import shared_tables_v36 as c
class Tests(unittest.TestCase):
    def test_indexed_exact(self):
        rng=np.random.default_rng(3612)
        tiles=[(rng.integers(0,65536,(16,128),dtype=np.uint16).astype("<u2").tobytes(),128) for _ in range(4)]
        b,m=c.encode(tiles)
        for i,(raw,_) in enumerate(tiles):self.assertEqual(c.decode_tile(b,i),raw)
        self.assertEqual(m["archive_bytes_with_index"],len(b)+64)
        class Counter(io.BytesIO):
            reads=0
            def read(self,n=-1):
                x=super().read(n);self.reads+=len(x);return x
        f=Counter(b);self.assertEqual(c.decode_from_file(f,2),tiles[2][0]);self.assertLess(f.reads,len(b))
    def test_uniform_and_all_patterns(self):
        tiles=[(bytes(1024),128),(np.arange(65536,dtype="<u2").tobytes(),128)]
        b,_=c.encode(tiles)
        for i,(raw,_) in enumerate(tiles):self.assertEqual(c.decode_tile(b,i),raw)
    def test_corruption(self):
        b,_=c.encode([(bytes(1024),128)])
        x=bytearray(b);x[-1]^=1
        with self.assertRaises((ValueError,c.zlib.error)):c.decode_tile(bytes(x),0)
        with self.assertRaises(ValueError):c.decode_tile(b+b"x",0)
        with self.assertRaises(IndexError):c.decode_tile(b,1)
        with self.assertRaises(ValueError):c.encode([(bytes(3),1)])
if __name__=="__main__":unittest.main()

