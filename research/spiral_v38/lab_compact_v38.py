"""20 continual updates on real BF16 submatrix; synthetic compatible tasks."""
import hashlib,json,os,pathlib,tempfile,time,collections
import numpy as np
import continual_v38 as c
import compact_v38 as compact
ROOT=pathlib.Path("/workspace/data/lcqe");OUT=ROOT/"weights-v38"
def sha(b):return hashlib.sha256(b).hexdigest()
def save(r):
    p=OUT/"compact-report.json";q=p.with_suffix(".tmp");q.write_text(json.dumps(r,indent=2,allow_nan=False));os.chmod(q,0o600);os.replace(q,p)
def main():
    mf=ROOT/"weights-v11/tensor-manifest.json";m=json.loads(mf.read_text())
    src=ROOT/"weights-v14";j=json.loads((src/"fetch-report.json").read_text())
    assert m["target"]==j["target"] and m["revision"]==j["revision"] and sha(mf.read_bytes())==j["manifest_sha256"]
    r=next(a for a in j["results"] if a["id"]=="l0-e73-down_proj")
    raw=(src/r["source_path"]).read_bytes();assert len(raw)==r["bytes"] and sha(raw)==r["source_sha256"]
    u=np.frombuffer(raw,"<u2").reshape(r["shape"])[:32,:64].copy();del raw
    base_sha=hashlib.sha256(u.tobytes()).digest()
    w=(u.astype(np.uint32)<<16).view(np.float32);m_dim,n=w.shape;rank=4
    rng=np.random.default_rng(3801)
    bt=np.linalg.qr(rng.normal(size=(n,rank)))[0].T.astype(np.float32)
    at=rng.normal(0,.025,(m_dim,rank)).astype(np.float32)
    def teacher(x):return c.forward(w,bt,at,x)
    # Learn feature basis on separate calibration data; freeze quantized B.
    xc=rng.normal(size=(128,n)).astype(np.float32);qb,sb=c.initial_basis(w,xc,teacher(xc),rank);b=c.basis(qb,sb)
    inv=np.linalg.solve(b@b.T,b).astype(np.float32)
    def sample(task,amount):
        h=np.zeros((amount,rank),np.float32)
        h[:,task]=rng.normal(size=amount)
        x=(h@inv).astype(np.float32)
        return x,teacher(x)
    valid=[sample(k,64) for k in range(rank)]
    heldout=[sample(k,128) for k in range(rank)] # never used in mode selection
    report=dict(status="running",model=m["target"],revision=m["revision"],manifest_sha256=sha(mf.read_bytes()),scope="real 32x64 BF16 expert submatrix, learned/frozen rank-4 feature basis and synthetic compatible linear tasks; four disjoint feature directions, not language-model training",base_sha256=base_sha.hex(),rank=rank,validation_examples=256,heldout_examples=512,calibration_examples=128,training_batch=64,validation_threshold_ratio=.01,max_previous_regression_ratio=.005,updates=[],production_enabled=False,full_model_verified=False)
    save(report)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        p=pathlib.Path(tmp)/"continual.arena";slot=4096
        # Illustrative archive budget only. All moments and rollback slot count.
        size,allocated=compact.reserve(p,slot,900_000_000,99_000_000);report["preallocated_bytes"]=allocated
        state=c.empty(m_dim,rank);seen=[];previous=None
        for generation in range(1,21):
            task=(generation-1)%rank
            if task not in seen:seen.append(task)
            if generation>1:
                g,pay=c.arena.read(p);assert g==generation-1
                q,s,state,old_a,old_bits=compact.unpack(pay,base_sha)
                assert np.array_equal(q,qb) and np.array_equal(s,sb)
            x,y=sample(task,64)
            state_new=c.accumulate(state,w,b,x,y)
            checks=[valid[k] for k in seen]
            payload,candidates=compact.choose(qb,sb,state_new,w,base_sha,checks,previous)
            if payload is None:
                report.update(status="rejected_compatible_update",rejected_generation=generation,candidates=candidates);save(report);raise RuntimeError("compatible task gate rejected")
            assert c.arena.commit(p,payload,generation-1)==generation
            g,pay=c.arena.read(p);q,s,state,a,bits=compact.unpack(pay,base_sha)
            assert g==generation and p.stat().st_size==size and p.stat().st_blocks*512<=allocated
            previous=[c.error_ratio(w,b,a,*valid[k]) for k in seen]
            last=c.solve(c.accumulate(c.empty(m_dim,rank),w,b,x,y))
            row=dict(generation=g,task=task+1,examples_seen=state[0],bits=bits,payload_bytes=len(pay),arena_bytes=size,training_moment_bytes=(state[1].size+state[2].size)*4,allocated_bytes=p.stat().st_blocks*512,validation_max_ratio=max(previous),heldout_ratios=[c.error_ratio(w,b,a,*heldout[k]) for k in seen],last_batch_only_heldout_ratios=[c.error_ratio(w,b,last,*heldout[k]) for k in seen],candidate_modes=candidates)
            report["updates"].append(row);save(report)
            print("V38_COMPACT_UPDATE",g,"task",task+1,"bits",bits,"payload",len(pay),"arena",size,"heldout_max",round(max(row["heldout_ratios"]),7),flush=True)
        # Incompatible task: require opposite correction in already learned direction.
        generation,payload_before=c.arena.read(p)
        x,y=sample(0,64);opposite=2*(x@w.T)-y
        conflict=c.accumulate(state,w,b,x,opposite)
        reject,decisions=compact.choose(qb,sb,conflict,w,base_sha,valid+[(x,opposite)],previous)
        assert reject is None and c.arena.read(p)==(generation,payload_before) and p.stat().st_size==size
        report.update(status="complete",committed_generations=generation,final_examples_seen=state[0],arena_bytes=size,rollback_slot_capacity=slot,mode_counts=dict(collections.Counter(str(x["bits"]) for x in report["updates"])),final_heldout_ratios=report["updates"][-1]["heldout_ratios"],final_last_batch_only_ratios=report["updates"][-1]["last_batch_only_heldout_ratios"],conflicting_update_rejected=True,conflict_candidates=decisions,base_unchanged=sha(u.tobytes())==base_sha.hex(),target_total_bytes=10**9,actual_full_model_budget_verified=False)
    rss=next(x for x in pathlib.Path("/proc/self/status").read_text().splitlines() if x.startswith("VmHWM:"))
    report["process_peak_rss_kib"]=int(rss.split()[1]);save(report)
    print("V38_COMPACT_COMPLETE",json.dumps({k:report[k] for k in ("committed_generations","final_examples_seen","arena_bytes","mode_counts","final_heldout_ratios","final_last_batch_only_ratios","conflicting_update_rejected","base_unchanged","process_peak_rss_kib")}),flush=True)
if __name__=="__main__":main()

