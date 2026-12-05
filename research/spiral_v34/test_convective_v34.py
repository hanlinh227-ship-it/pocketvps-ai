import unittest, zlib, hashlib
import numpy as np
from convective_codec_v34 import *

class Tests(unittest.TestCase):
    def test_all_word_patterns(self):
        raw=np.arange(65536,dtype="<u2").tobytes()
        b, choices=encode_tile(raw,2,128)
        self.assertEqual(decode_tile(b),raw)
        self.assertEqual(read_word(b,65535),65535)
        self.assertEqual(len(b)+INDEX_BYTES,min(choices.values()))

    def test_i64(self):
        raw=np.array([-2**63,-1,0,1,2**63-1],dtype="<i8").tobytes()
        self.assertEqual(decode_tile(encode_tile(raw,8,1)[0]),raw)

    def test_feedback_every_coordinate(self):
        u=np.array([0,0xffff,0x3f80,0x8000,0x7fc1],dtype="<u2")
        p=np.full(u.shape,0x1111,dtype="<u2")
        p=feedback_step(u,p,np.uint16(0xff80))
        self.assertTrue(np.array_equal(p & 0xff80,u & 0xff80))
        p=feedback_step(u,p,np.uint16(0x007f))
        self.assertTrue(np.array_equal(p,u))

    def test_modes_individually(self):
        u=np.tile(np.arange(128,dtype="<u2"),(32,1))
        raw=u.tobytes()
        from convective_codec_v34 import _shuffle
        d=u.copy();d[1:]=u[1:]^u[:-1]
        p=prototype(u)
        planes=b"".join(np.packbits(((u.ravel()>>i)&1).astype(np.uint8),bitorder="little").tobytes() for i in range(16))
        for mode,payload in enumerate([raw,zlib.compress(raw),zlib.compress(_shuffle(raw,2)),zlib.compress(_shuffle(d.tobytes(),2)),p.tobytes()+zlib.compress(_shuffle((u^p).tobytes(),2)),zlib.compress(planes)]):
            blob=HEADER.pack(MAGIC,2,mode,128,len(raw),len(payload),hashlib.sha256(raw).digest())+payload
            self.assertEqual(decode_tile(blob),raw)

    def test_corrupt_and_bounds(self):
        b,_=encode_tile(bytes(1024),2,128)
        bad=bytearray(b);bad[-1]^=1
        with self.assertRaises((ValueError,zlib.error)):decode_tile(bytes(bad))
        with self.assertRaises(ValueError):encode_tile(bytes(MAX_RAW+2),2,1)
        with self.assertRaises(ValueError):decode_tile(b+b"x")

    def test_exact_tile_projection(self):
        u=(np.random.default_rng(34).normal(0,.03,(64,128)).astype(np.float32).view(np.uint32)>>16).astype("<u2")
        x=np.random.default_rng(35).normal(size=128).astype(np.float32)
        raw=u.tobytes()
        w=(u.astype(np.uint32)<<16).view(np.float32)
        b,_=encode_tile(raw,2,128)
        self.assertTrue(np.array_equal(project_bf16(b,x),w@x))

if __name__=="__main__":unittest.main()

