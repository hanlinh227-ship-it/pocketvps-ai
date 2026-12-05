import unittest
import numpy as np
import spectral_codec_v35 as s
class Tests(unittest.TestCase):
    def test_orthogonal(self):
        a=np.arange(256,dtype=np.float32).reshape(1,256)
        self.assertTrue(np.array_equal(s.hadamard256(s.hadamard256(a)),a))
        self.assertEqual(float(np.sum(a*a)),float(np.sum(s.hadamard256(a)**2)))
    def test_exact_spectral_residual(self):
        rng=np.random.default_rng(3516)
        raw=s.round_bf16(rng.normal(0,.03,8192).astype(np.float32)).tobytes()
        for k in s.RANKS:
            b,m=s.encode(raw,128,k)
            self.assertEqual(s.decode(b),raw)
            self.assertEqual(m["archive_bytes_with_index"],len(b)+16)
            self.assertEqual(m["coeff_only_bits_per_weight"],24*k/256)
    def test_bf16_roundtrip(self):
        u=np.array([0,0x8000,0x3f80,0xbf80,0x7f7f,0x0001],dtype="<u2")
        self.assertTrue(np.array_equal(s.round_bf16(s.bf16_float(u)),u))
    def test_bad_data(self):
        raw=bytes(512);b,_=s.encode(raw,128,1)
        bad=bytearray(b);bad[30]^=1
        with self.assertRaises(ValueError):s.decode(bytes(bad))
        with self.assertRaises(ValueError):s.decode(b+b"x")
        with self.assertRaises(ValueError):s.encode(bytes(514),1,1)
if __name__=="__main__":unittest.main()

