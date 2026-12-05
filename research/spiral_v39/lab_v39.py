"""Train four new rank-one directions on one full verified expert matrix.
Synthetic compatible projection targets only; not language-model training.
"""
import hashlib,json,os,pathlib,tempfile,time
import numpy as np
import micro_v39 as c
ROOT=pathlib.Path("/workspace/data/lcqe");OUT=ROOT/"weights-v39"
def sha(b):return hashlib.sha256(b).hexdigest()
def save(r):
    p=OUT/"micro-report.json";q=p.with_suffix(".tmp");q.write_text(json.dumps(r,indent=2,allow_nan=False));os.chmod(q,0o600);os.replace(q,p)
def main():
    mf=ROOT/"weights-v11/tensor-manifest.json";m=json.loads(mf.read_text());src=ROOT/"weights-v14";j=json.loads((src/"fetch-report.json").read_text())
    assert m["target"]==j["target"] and m["revision"]==j["revision"] and sha(mf.read_bytes())==j["manifest_sha256"]
    r=next(a for a in j["results"] if a["id"]=="l0-e73-down_proj")
    raw=(src/r["source_path"]).read_bytes();assert len(raw)==r["bytes"] and sha(raw)==r["source_sha256"]
    digest=hashlib.sha256(raw).digest()
    w=(np.frombuffer(raw,"<u2").astype(np.uint32)<<16).view(np.float32).reshape(r["shape"])
    assert w.shape==(2048,512)
    rng=np.random.default_rng(3901)
    bt=np.linalg.qr(rng.normal(size=(w.shape[1],4)))[0].T.astype(np.float32)
    at=rng.normal(0,.03,(4,w.shape[0])).astype(np.float32)
    def sample(task,n):
        x=(rng.normal(size=(n,1)).astype(np.float32)*bt[task]).astype(np.float32)
        y=x@w.T+(x@bt.T)@at
        return x,y
    valid=[sample(k,32) for k in range(4)]
    heldout=[sample(k,48) for k in range(4)]
    report=dict(status="running",model=m["target"],revision=m["revision"],manifest_sha256=sha(mf.read_bytes()),scope="full original 2048x512 expert down-projection; four compatible synthetic rank-one tasks with orthogonal input directions; no language training",base_sha256=digest.hex(),base_shape=list(w.shape),base_raw_bytes=len(raw),training_batch=64,validation_examples=128,heldout_examples=192,proposed_per_session_growth_bytes=c.PAGE,max_research_pages=c.MAX_PAGES,updates=[],production_enabled=False,actual_model_1GB_verified=False)
    save(report)
    with tempfile.TemporaryDirectory(dir=OUT) as t:
        bank=pathlib.Path(t)/"micro.bank";old=[];prev=bytes(32);previous=[];old_alloc=0
        for k in range(4):
            x,y=sample(k,64);page,choices=c.choose(w,x,y,old,valid[:k+1],previous,digest,prev)
            if page is None:
                report.update(status="update_rejected",rejected_session=k+1,candidates=choices);save(report);raise RuntimeError("compatible update rejected")
            logical,allocated=c.append(bank,page,digest,w.shape,k);old,prev,verified=c.read(bank,digest,w.shape)
            assert logical==verified==(k+1)*c.PAGE
            previous=[c.ratio(w,x,y,old) for x,y in valid[:k+1]]
            row=dict(session=k+1,mode=next(x["mode"] for x in choices if x["accepted"]),serialized_bytes=next(x["serialized_bytes"] for x in choices if x["accepted"]),logical_growth_bytes=c.PAGE,allocated_growth_bytes=allocated-old_alloc,logical_bank_bytes=logical,allocated_bank_bytes=allocated,heldout_ratios=[c.ratio(w,x,y,old) for x,y in heldout[:k+1]],validation_ratios=previous,candidates=choices)
            old_alloc=allocated;report["updates"].append(row);save(report)
            print("V39_SESSION",json.dumps(row),flush=True)
        # Mixed directions test independent of all acceptance examples.
        x=rng.normal(size=(64,4)).astype(np.float32)@bt;y=x@w.T+(x@bt.T)@at
        mixed=c.ratio(w,x,y,old)
        x,y=sample(0,64);opposite=2*(x@w.T)-y
        before=bank.stat().st_size;before_sha=sha(bank.read_bytes())
        page,rejections=c.choose(w,x,opposite,old,valid+[(x,opposite)],previous,digest,prev)
        assert page is None and bank.stat().st_size==before and sha(bank.read_bytes())==before_sha
        assert sha(raw)==digest.hex()
        report.update(status="complete",sessions=len(old),training_examples=256,mixed_heldout_examples=64,mixed_heldout_ratio=mixed,conflicting_update_rejected=True,conflict_candidates=rejections,base_unchanged=True,final_logical_bytes=before,final_allocated_bytes=old_alloc,actual_full_model_training_verified=False)
    report["process_peak_rss_kib"]=int(next(a.split()[1] for a in pathlib.Path("/proc/self/status").read_text().splitlines() if a.startswith("VmHWM:")))
    save(report);print("V39_COMPLETE",json.dumps({k:report[k] for k in ("sessions","training_examples","mixed_heldout_ratio","conflicting_update_rejected","base_unchanged","final_logical_bytes","final_allocated_bytes","process_peak_rss_kib")}),flush=True)
if __name__=="__main__":main()

