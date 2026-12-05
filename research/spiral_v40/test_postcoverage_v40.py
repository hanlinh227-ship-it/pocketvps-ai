import unittest
import postcoverage_plan_v40 as p
class Tests(unittest.TestCase):
 def test_inventory(self):
    m={"tensors":[dict(name="w",shape=[4],dtype="BF16",numel=4,shard="a",byte_offset=0,category="expert")]}
    t=dict(m["tensors"][0]);t["tensor"]=t.pop("name")
    def rec(a,b,exact,fmt):return dict(tensor="w",start=a,end=b,exact=exact,format=fmt)
    t["parts"]=[dict(start=0,end=1,record=rec(0,1,True,"raw")),dict(start=1,end=3,record=rec(1,3,False,"LCQPK12")),dict(start=3,end=4,record=None)]
    c,f=p.counts(m,{"tensors":[t]});self.assertEqual(c,{"registry_labeled_exact":1,"registry_labeled_lossy":2,"missing":1})
    t["parts"][0]["record"]["format"]="LCQHB11"
    self.assertEqual(p.counts(m,{"tensors":[t]})[0],c)
    t["parts"][1]["start"]=2
    with self.assertRaises(ValueError):p.counts(m,{"tensors":[t]})
 def test_staging(self):
    q=p.storage_plan(100,50,100,1000,target=100,reserve=200)
    self.assertEqual(q["estimated_full_current_payload_bytes"],200)
    self.assertEqual(q["estimated_extra_staging_headroom_bytes"],700)
    self.assertTrue(q["estimated_target_fits_staging"])
    self.assertFalse(p.storage_plan(100,50,100,100,target=100,reserve=200)["estimated_target_fits_staging"])
if __name__=="__main__":unittest.main()

