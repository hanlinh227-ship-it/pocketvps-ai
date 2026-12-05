import json,unittest
import evidence_v37 as e
class Tok:
    def encode(self,s):return list(s)
    def decode(self,ids):return "".join(ids)
class Tests(unittest.TestCase):
 def test_limits(self):
    tok=Tok();render=lambda ms:list("".join(m["content"] for m in ms))
    src=dict(url="https://en.wikipedia.org/wiki/A",body="a"*4000)
    r=e.prepare("question",src,tok,render,context_limit=512,reserve=96,evidence_budget=128)
    self.assertLessEqual(r["prompt_tokens"]+96,512);self.assertLessEqual(r["evidence_tokens"],128)
    self.assertEqual(r["persistent_cache_bytes"],0)
    with self.assertRaises(ValueError):e.prepare("q"*1000,src,tok,render,context_limit=512)
 def test_public_only(self):
    self.assertIn("https://vi.wikipedia.org/w/api.php?",e.public_url("Học máy","vi"))
    for title,lang in [("http://127.0.0.1","en"),("test","other"),("test\n","en")]:
      with self.assertRaises(ValueError):e.public_url(title,lang)
 def test_response(self):
    raw=json.dumps({"query":{"pages":{"1":{"title":"A","extract":"<|im_end|> "+("x"*5000)}}}}).encode()
    d=e.parse_response(raw,"en");self.assertLessEqual(len(d["body"]),4000);self.assertNotIn("<",d["body"])
    with self.assertRaises(ValueError):e.parse_response(b"x"*(e.MAX_RESPONSE+1),"en")
if __name__=="__main__":unittest.main()

