"""Compare V35 against V34 on the exact same verified source tile addresses."""
import pathlib,sys,json,hashlib,os,time,collections
import numpy as np
import matrix_codec_v35 as q
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent/"spiral_v34"))
import convective_codec_v34 as old
ROOT=pathlib.Path("/workspace/data/lcqe");OUT=ROOT/"weights-v35"
def sha(x):return hashlib.sha256(x).hexdigest()
def save(j):
    p=OUT/"matrix-lab-report.json";t=p.with_suffix(".tmp")
    t.write_text(json.dumps(j,indent=2,allow_nan=False));os.chmod(t,0o600);os.replace(t,p)
def entropy(x):
    h=np.bincount(x,minlength=256);p=h[h>0]/len(x)
    return float(-np.sum(p*np.log2(p)))
def conditional_exp(e,ctx):
    # Empirical H(exponent|context byte), optimistic in-sample diagnostic,
    # not a rate guarantee or decoder model.
    h=np.bincount(ctx.astype(np.uint32)*256+e,minlength=65536).reshape(256,256)
    r=h.sum(axis=1);a,b=np.nonzero(h)
    p=h[a,b]/len(e)
    return float(-np.sum(p*np.log2(h[a,b]/r[a])))
def main():
    mpath=ROOT/"weights-v11/tensor-manifest.json";m=json.loads(mpath.read_text())
    src=ROOT/"weights-v14";j=json.loads((src/"fetch-report.json").read_text())
    prior=json.loads((ROOT/"weights-v34/exact-lab-report.json").read_text())
    assert j["target"]==m["target"]==prior["model"] and j["revision"]==m["revision"]==prior["revision"] and j["manifest_sha256"]==sha(mpath.read_bytes())==prior["manifest_sha256"]
    idx={t["name"]:t for t in m["tensors"]};receipts={x["id"]:x for x in j["results"]}
    r=dict(status="running",model=m["target"],revision=m["revision"],manifest_sha256=sha(mpath.read_bytes()),target_total_bytes=10**9,target_weight_bpp=7.2e9/prior["logical_elements"],production_enabled=False,scope="same 6 original BF16 tiles as V34; independently verified source bits; no full model extrapolation",samples=[])
    save(r);rng=np.random.default_rng(3501)
    for i,p in enumerate(prior["samples"]):
        rec=receipts[p["source_id"]];t=idx[rec["tensor"]]
        source=(src/rec["source_path"]).read_bytes()
        assert t["dtype"]=="BF16" and len(source)==rec["bytes"] and sha(source)==rec["source_sha256"]
        cols=rec["shape"][-1];rows=min(rec["shape"][0],q.MAX_RAW//(2*cols));a=(rec["shape"][0]-rows)//2
        raw=source[2*cols*a:2*cols*(a+rows)];del source
        assert sha(raw)==p["source_tile_sha256"]
        u=np.frombuffer(raw,"<u2");e=((u>>7)&255).astype(np.uint8);s=((u&127)|((u>>8)&128)).astype(np.uint8)
        start=time.perf_counter();b,all_modes=q.encode_tile(raw,2,cols);enc=time.perf_counter()-start
        start=time.perf_counter();y=q.decode_tile(b);dec=time.perf_counter()-start
        assert y==raw and q.read_word(b,len(u)//2)==int(u[len(u)//2])
        w=(u.astype(np.uint32)<<16).view(np.float32).reshape(rows,cols)
        probes=rng.normal(size=(3,cols)).astype(np.float32)
        assert all(np.array_equal(q.project_bf16(b,x),w@x) for x in probes)
        base,base_modes=old.encode_tile(raw,2,cols);assert old.decode_tile(base)==raw
        old_bytes=len(base)+old.INDEX_BYTES;assert old_bytes==p["tile_bytes"]+p["index_bytes"]
        new_bytes=len(b)+q.INDEX_BYTES;mode=q.MODES[q.HEADER.unpack_from(b)[2]]
        er=e.reshape(rows,cols)
        sample=dict(source_id=p["source_id"],source_tile_sha256=sha(raw),elements=len(u),old_bytes_with_index=old_bytes,new_bytes_with_index=new_bytes,old_bpp=8*old_bytes/len(u),new_bpp=8*new_bytes/len(u),best_mode=mode,all_modes_bytes_with_index=all_modes,exponent_entropy=entropy(e),phase_mantissa_entropy=entropy(s),conditional_exp_given_previous_column=conditional_exp(er[:,1:].ravel(),er[:,:-1].ravel()) if cols>1 else None,conditional_exp_given_previous_row=conditional_exp(er[1:].ravel(),er[:-1].ravel()) if rows>1 else None,exact_wrong_words=0,three_projections_bitwise_equal=True,encode_seconds=enc,decode_seconds=dec)
        r["samples"].append(sample);save(r)
        print("V35_TILE",sample["source_id"],"mode",mode,"old",round(sample["old_bpp"],5),"new",round(sample["new_bpp"],5),"candidate_bytes",all_modes,"Hexp",round(sample["exponent_entropy"],4),"Hphase",round(sample["phase_mantissa_entropy"],4),flush=True)
    n=sum(a["elements"] for a in r["samples"]);oldb=sum(a["old_bytes_with_index"] for a in r["samples"]);newb=sum(a["new_bytes_with_index"] for a in r["samples"])
    rss=next(x for x in pathlib.Path("/proc/self/status").read_text().splitlines() if x.startswith("VmHWM:"))
    r.update(status="complete",elements=n,v34_bytes=oldb,v35_bytes=newb,v34_bpp=8*oldb/n,v35_bpp=8*newb/n,saving_vs_v34_pct=100*(oldb-newb)/oldb,exact_wrong_words=0,process_peak_rss_kib=int(rss.split()[1]),target_met=False,native_verified=False,full_model_verified=False)
    save(r);print("V35_COMPLETE",json.dumps({k:r[k] for k in ("elements","v34_bytes","v35_bytes","v34_bpp","v35_bpp","saving_vs_v34_pct","exact_wrong_words","process_peak_rss_kib")}),flush=True)
if __name__=="__main__":main()

