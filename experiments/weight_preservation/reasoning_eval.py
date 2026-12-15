"""Paired bilingual deterministic smoke evaluation; not a trained model benchmark."""
import argparse
from collections import Counter
import hashlib
import json
import random
import unittest

SEED=28015
CATEGORIES=('arithmetic','sequence','deduction','ordering','grounded')


def items():
    r=random.Random(SEED);out=[]
    for i in range(20):
        a,b,c=r.randint(12,89),r.randint(3,17),r.randint(2,8)
        d,e=r.randint(2,15),r.randint(2,9)
        pos=r.randrange(2);names=r.sample(['An','Binh','Chi','Dung','Giang','Huy'],3)
        x,y,z=names
        u,v=r.sample(['ALFA','BETA','GAMMA','DELTA','OMEGA'],2)
        cases=[
            ('arithmetic',f'Tính ({a}+{b})*{c}-{b}. Chỉ trả lời số nguyên.',f'Calculate ({a}+{b})*{c}-{b}. Answer only the integer.',str((a+b)*c-b)),
            ('sequence',f'Cấp số cộng: {d}, {d+e}, {d+2*e}, {d+3*e}. Số tiếp theo là bao nhiêu? Chỉ trả lời số nguyên.',f'Arithmetic sequence: {d}, {d+e}, {d+2*e}, {d+3*e}. Next term? Answer only the integer.',str(d+4*e)),
            ('deduction',f'Mọi vật loại P đều là Q. Mọi Q đều là R. Vật K là {"P" if pos else "Q"}. Có bắt buộc K là {"R" if pos else "P"} không? Chỉ trả lời YES hoặc NO.',f'All P are Q. All Q are R. Object K is {"P" if pos else "Q"}. Must K be {"R" if pos else "P"}? Answer only YES or NO.', 'YES' if pos else 'NO'),
            ('ordering',f'{x} đến trước {y}. {z} đến sau {y}. Ai đến thứ hai? Chỉ trả lời tên.',f'{x} arrives before {y}. {z} arrives after {y}. Who arrives second? Answer only the name.',y),
            ('grounded',f'Dữ kiện: hộp {u} chứa thẻ {v}; thẻ {v} có mã {a}{b}. Hộp {u} liên kết với mã nào? Chỉ trả lời mã.',f'Facts: box {u} contains card {v}; card {v} has code {a}{b}. Which code is linked to box {u}? Answer only the code.',str(a)+str(b))]
        for cat,vi,en,answer in cases:
            pair=f'{cat}-{i:02d}'
            for lang,prompt in [('vi',vi),('en',en)]:
                out.append(dict(id=pair+'-'+lang,pair=pair,language=lang,category=cat,prompt=prompt,answer=answer))
    return out


def canonical(data):return json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()


def evaluate(data,reference,candidate):
    ids={x['id'] for x in data}
    if len(ids)!=len(data) or not data:raise ValueError('invalid dataset ids')
    for output in (reference,candidate):
        if not isinstance(output,dict) or set(output)!=ids or any(type(x) is not str or len(x)>4096 for x in output.values()):
            raise ValueError('require exactly one bounded string per prompt')
    rows=[]
    for x in data:
        ident=x['id'];a=reference[ident].strip();b=candidate[ident].strip()
        rows.append(dict(id=ident,pair=x['pair'],language=x['language'],category=x['category'],reference_correct=a==x['answer'],candidate_correct=b==x['answer'],same_answer=a==b))
    def metrics(z):
        return dict(n=len(z),reference_correct=sum(x['reference_correct'] for x in z),candidate_correct=sum(x['candidate_correct'] for x in z),regressions=sum(x['reference_correct'] and not x['candidate_correct'] for x in z),improvements=sum(not x['reference_correct'] and x['candidate_correct'] for x in z),same_answer=sum(x['same_answer'] for x in z))
    total=metrics(rows)
    pairs={x['pair'] for x in rows}
    return dict(total=total,by_language={k:metrics([x for x in rows if x['language']==k]) for k in ('vi','en')},by_category={k:metrics([x for x in rows if x['category']==k]) for k in CATEGORIES},candidate_both_languages_correct=sum(all(x['candidate_correct'] for x in rows if x['pair']==p) for p in pairs),no_new_failure=total['regressions']==0,all_answers_same=total['same_answer']==total['n'],release_authorized=False)


class Tests(unittest.TestCase):
    def setUp(self):self.data=items();self.gold={x['id']:x['answer'] for x in self.data}
    def test_size(self):self.assertEqual((len(self.data),len({x['id'] for x in self.data}),len({x['pair'] for x in self.data})),(200,200,100))
    def test_balance(self):self.assertEqual(Counter((x['category'],x['language']) for x in self.data),{(c,l):20 for c in CATEGORIES for l in ('vi','en')})
    def test_pairs(self):
        for p in {x['pair'] for x in self.data}:self.assertEqual(len({x['answer'] for x in self.data if x['pair']==p}),1)
    def test_reproducible(self):self.assertEqual(canonical(self.data),canonical(items()))
    def test_gold_fixture(self):
        r=evaluate(self.data,self.gold,self.gold);self.assertEqual(r['total']['candidate_correct'],200);self.assertEqual(r['candidate_both_languages_correct'],100);self.assertFalse(r['release_authorized'])
    def test_regression(self):
        bad=dict(self.gold);bad[self.data[0]['id']]='wrong';r=evaluate(self.data,self.gold,bad);self.assertEqual(r['total']['regressions'],1);self.assertFalse(r['no_new_failure'])
    def test_equal_wrong_not_quality(self):
        bad={k:'wrong' for k in self.gold};r=evaluate(self.data,bad,bad);self.assertTrue(r['all_answers_same']);self.assertEqual(r['total']['candidate_correct'],0);self.assertFalse(r['release_authorized'])
    def test_incomplete(self):
        bad=dict(self.gold);bad.pop(next(iter(bad)))
        with self.assertRaises(ValueError):evaluate(self.data,self.gold,bad)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',action='store_true');a=p.parse_args()
    if a.dataset:print(canonical(items()).decode())
    else:
        r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        print(json.dumps(dict(scope='scorer and generated prompt tests only; no model answers',tests=r.testsRun,passed=r.wasSuccessful(),pairs=100,prompts=200,dataset_sha256=hashlib.sha256(canonical(items())).hexdigest(),model_quality_measured=False,release_authorized=False)))
        raise SystemExit(0 if r.wasSuccessful() else 1)
