import pathlib,json,os,hashlib,tempfile,time
import numpy as np
import adapter_v37 as l,update_arena_v37 as a
ROOT=pathlib.Path("/workspace/data/lcqe");OUT=ROOT/"weights-v37"
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    mf=ROOT/"weights-v11/tensor-manifest.json";m=json.loads(mf.read_text());src=ROOT/"weights-v14";j=json.loads((src/"fetch-report.json").read_text());r=next(x for x in j["results"] if x["id"]=="l0-e73-down_proj")
    assert j["target"]==m["target"] and j["revision"]==m["revision"] and j["manifest_sha256"]==sha(mf.read_bytes())
    raw=(src/r["source_path"]).read_bytes();assert sha(raw)==r["source_sha256"] and len(raw)==r["bytes"]
    words=np.frombuffer(raw,"<u2").reshape(r["shape"])[:32,:64].copy();w=(words.astype(np.uint32)<<16).view(np.float32);digest=hashlib.sha256(words.tobytes()).digest()
    rng=np.random.default_rng(3703);x=rng.normal(size=(384,64)).astype(np.float32)
    # Synthetic teacher changes the selected projection only. Not language tasks.
    a0=rng.normal(0,.02,(32,2)).astype(np.float32);b0=rng.normal(0,.12,(2,64)).astype(np.float32)
    y=l.forward(w,x,a0,b0);report=[]
    with tempfile.TemporaryDirectory(dir=OUT) as d:
        p=pathlib.Path(d)/"adapter.arena"
        # Hypothetical inclusive ledger; this is NOT a measured 1 GB base model.
        base_budget=900_000_000;other_budget=99_000_000;cap=4096
        a.init(p,cap,base_budget,other_budget);size=p.stat().st_size
        for epoch in range(1,4):
            z,b=l.fit(w,x[:128*epoch if epoch<3 else 256],y[:128*epoch if epoch<3 else 256],2)
            payload=l.pack(z,b,digest);g=a.commit(p,payload,epoch-1);rev,pay=a.read(p);za,zb=l.unpack(pay,digest)
            assert g==rev==epoch and p.stat().st_size==size
            before=float(np.mean((x[256:]@w.T-y[256:])**2));after=float(np.mean((l.forward(w,x[256:],za,zb)-y[256:])**2))
            assert after<before
            report.append(dict(generation=rev,serialized_adapter_bytes=len(payload),arena_bytes=size,heldout_mse_before=before,heldout_mse_after=after))
        try:a.commit(p,bytes(cap+1),3)
        except ValueError:rejected=True
        else:rejected=False
        assert rejected and a.read(p)[0]==3 and p.stat().st_size==size
    out=dict(status="complete",model=m["target"],revision=m["revision"],manifest_sha256=sha(mf.read_bytes()),scope="32x64 submatrix from a verified original expert receipt; rank-2 synthetic projection adaptation, 256 training and 128 held-out synthetic examples; no whole model training",base_submatrix_sha256=digest.hex(),base_unchanged=True,assumed_base_bytes=base_budget,assumed_other_bytes=other_budget,arena_bytes=size,ledger_total=base_budget+other_budget+size,limit=10**9,oversize_rejected=True,results=report,production_enabled=False)
    p=OUT/"adapter-report.json";t=p.with_suffix(".tmp");t.write_text(json.dumps(out,indent=2,allow_nan=False));os.chmod(t,0o600);os.replace(t,p)
    print("V37_ADAPTER",json.dumps(out),flush=True)
if __name__=="__main__":main()

