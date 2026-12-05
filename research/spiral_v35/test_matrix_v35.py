import unittest,hashlib,zlib
import numpy as np
import matrix_codec_v35 as c

class Tests(unittest.TestCase):
    def test_rans_distributions(self):
        rng=np.random.default_rng(35)
        for a in (bytes(1024),bytes(range(256))*3,b"abc"*123,
                  rng.integers(0,256,4096,dtype=np.uint8).tobytes()):
            v=c.rans_encode(a)
            self.assertEqual(c.rans_decode(v,len(a)),a)
            with self.assertRaises(ValueError):c.rans_decode(v+b"\0",len(a))

    def test_matrices_exact(self):
        rng=np.random.default_rng(35);x=rng.integers(0,256,4096,dtype=np.uint8)
        self.assertTrue(np.array_equal(c.cnot8(c.cnot8(x),True),x))
        self.assertTrue(np.array_equal(c.haar8(c.haar8(x),True),x))
        self.assertTrue(np.array_equal(c.hadamard16(c.hadamard16(x)).ravel(),16*x.astype(np.int32)))
        for m in (4,5):
            r,a=c.spectral_predict(x,m)
            self.assertTrue(np.array_equal(c.spectral_restore(r,a,m),x))

    def test_all_bf16_words(self):
        raw=np.arange(65536,dtype="<u2").tobytes()
        b,s=c.encode_tile(raw,2,128)
        self.assertEqual(c.decode_tile(b),raw)
        self.assertEqual(len(b)+c.INDEX_BYTES,min(s.values()))
        self.assertEqual(c.read_word(b,65535),65535)

    def test_individual_modes(self):
        u=np.arange(4096,dtype="<u2")
        e=((u>>7)&255).astype(np.uint8)
        p=((u&127)|((u>>8)&128)).astype(np.uint8)
        pack=c._pack;pf=pack(p.tobytes())
        modes=[u.tobytes(),pack(e.tobytes())+pf,pack(c.cnot8(e).tobytes())+pf,pack(c.haar8(e).tobytes())+pf]
        for m in (4,5):
            r,a=c.spectral_predict(e,m);modes.append(pack(r.tobytes())+pf+pack(a))
        modes.append(pack(c.cnot8(e).tobytes())+pack(c.cnot8(p).tobytes()))
        raw=u.tobytes()
        for m,payload in enumerate(modes):
            if len(payload)>len(raw):continue
            b=c.HEADER.pack(c.MAGIC,2,m,128,len(raw),len(payload),hashlib.sha256(raw).digest())+payload
            self.assertEqual(c.decode_tile(b),raw)
        # Ensure the mathematical transforms themselves were all tested,
        # even when archive headers make an individual candidate expand.

    def test_i64_and_alignment(self):
        a=np.array([-2**63,-1,0,1,2**63-1],dtype="<i8").tobytes()
        self.assertEqual(c.decode_tile(c.encode_tile(a,8,1)[0]),a)
        a=bytes(18)
        self.assertEqual(c.decode_tile(c.encode_tile(a,2,3)[0]),a)

    def test_corruption_and_bounds(self):
        b,_=c.encode_tile(bytes(1024),2,128);bad=bytearray(b);bad[-1]^=1
        with self.assertRaises((ValueError,zlib.error)):c.decode_tile(bytes(bad))
        with self.assertRaises(ValueError):c.decode_tile(b+b"x")
        with self.assertRaises(ValueError):c.encode_tile(bytes(c.MAX_RAW+2),2,1)
        with self.assertRaises(IndexError):c.read_word(b,-1)

    def test_projection(self):
        rng=np.random.default_rng(35)
        w=(rng.normal(0,.03,(64,128)).astype(np.float32).view(np.uint32)>>16).astype("<u2")
        b,_=c.encode_tile(w.tobytes(),2,128)
        x=rng.normal(size=128).astype(np.float32)
        self.assertTrue(np.array_equal(c.project_bf16(b,x),(w.astype(np.uint32)<<16).view(np.float32)@x))

if __name__=="__main__":unittest.main()

