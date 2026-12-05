import unittest,hashlib
import numpy as np
import shared_codec_v36 as c
class Tests(unittest.TestCase):
    def pair(self):
        rng=np.random.default_rng(36)
        a=rng.integers(0,65536,(16,128),dtype=np.uint16)
        b=a^rng.integers(0,16,a.shape,dtype=np.uint16)
        return a.astype("<u2").tobytes(),b.astype("<u2").tobytes()
    def test_all_modes(self):
        a,b=self.pair();groups,m=c.encode_pair(a,b,128)
        self.assertEqual(len(groups),4)
        for k,g in groups.items():
            self.assertEqual(c.decode_pair(g),(a,b))
            self.assertEqual(len(g)+c.INDEX_BYTES,m["candidate_bytes"][c.MODES[k]])
            self.assertEqual(c.read_word(g,1,123),int.from_bytes(b[246:248],"little"))
    def test_all_bf16_patterns(self):
        a=np.arange(65536,dtype="<u2");b=a[::-1].copy()
        groups,_=c.encode_pair(a.tobytes(),b.tobytes(),128)
        for g in groups.values():self.assertEqual(c.decode_pair(g),(a.tobytes(),b.tobytes()))
    def test_context_variants(self):
        rng=np.random.default_rng(361)
        for ref in (np.zeros(256,np.uint8),np.arange(256,dtype=np.uint8)):
            target=ref^rng.integers(0,4,len(ref),dtype=np.uint8)
            blob,mode=c.pack_conditioned(target,ref)
            out,end=c.unpack_conditioned(blob,0,ref)
            self.assertEqual(end,len(blob));self.assertTrue(np.array_equal(out,target))
            ctx=c.context(ref)
            forced=b"\x02"+b"".join(c.v35._pack(target[ctx==k].tobytes()) for k in range(4) if np.any(ctx==k))
            out,end=c.unpack_conditioned(forced,0,ref)
            self.assertEqual(end,len(forced));self.assertTrue(np.array_equal(out,target))
    def test_corruption_bounds(self):
        a,b=self.pair();g=c.encode_pair(a,b,128)[0][2];bad=bytearray(g);bad[26]^=1
        with self.assertRaises(ValueError):c.decode_pair(bytes(bad))
        with self.assertRaises(ValueError):c.decode_pair(g+b"x")
        with self.assertRaises(ValueError):c.encode_pair(a,b[:256],128)
        with self.assertRaises(IndexError):c.read_word(g,2,0)
    def test_binary_prototype(self):
        a=np.array([[0,65535],[1,65534]],dtype="<u2");b=a.copy()
        p=c.prototype(a,b)
        self.assertTrue(np.array_equal((a^p)^p,a))
    def test_correlated_synthetic_improvement(self):
        rng=np.random.default_rng(3602);a=rng.integers(0,65536,16384,dtype=np.uint16);b=a^np.uint16(1)
        g,m=c.encode_pair(a.astype("<u2").tobytes(),b.astype("<u2").tobytes(),128)
        self.assertLess(m["candidate_bytes"]["peer_xor"],m["independent_v35_bytes"])
        self.assertEqual(c.decode_pair(g[1]),(a.astype("<u2").tobytes(),b.astype("<u2").tobytes()))
if __name__=="__main__":unittest.main()

