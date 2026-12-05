"""Paired original BF16 tiles, no production writes or additional downloads."""
import hashlib,json,os,pathlib,time
import numpy as np
import shared_codec_v36 as c
ROOT=pathlib.Path("/workspace/data/lcqe");OUT=ROOT/"weights-v36"
def sha(x):return hashlib.sha256(x).hexdigest()
def save(r):
    p=OUT/"shared-report.json";t=p.with_suffix(".tmp")
    t.write_text(json.dumps(r,indent=2,allow_nan=False));os.chmod(t,0o600);os.replace(t,p)
def main():
    mf=ROOT/"weights-v11/tensor-manifest.json";model=json.loads(mf.read_text());src=ROOT/"weights-v14";j=json.loads((src/"fetch-report.json").read_text());v=json.loads((ROOT/"weights-v35/matrix-lab-report.json").read_text())
    assert v["status"]=="complete" and model["target"]==j["target"]==v["model"] and model["revision"]==j["revision"]==v["revision"] and j["manifest_sha256"]==sha(mf.read_bytes())==v["manifest_sha256"]
    idx={t["name"]:t for t in model["tensors"]};rec={a["id"]:a for a in j["results"]};prev={a["source_id"]:a for a in v["samples"]}
    pairs=[("ple4","ple5"),("l0-e73-down_proj","l0-e77-down_proj"),("l0-e73-gate_up_proj","l0-e77-gate_up_proj"),("l0-e81-down_proj","l0-e85-down_proj")]
    r=dict(status="running",model=model["target"],revision=model["revision"],manifest_sha256=sha(mf.read_bytes()),scope="six V35 baseline tiles plus two distinct extra expert tiles; bounded exact pairs; no model-wide extrapolation",production_enabled=False,target_met=False,pairs=[])
    save(r);rng=np.random.default_rng(3601)
    for names in pairs:
        def load(name):
            x=rec[name];t=idx[x["tensor"]];raw=(src/x["source_path"]).read_bytes()
            assert t["dtype"]=="BF16" and sha(raw)==x["source_sha256"] and len(raw)==x["bytes"]
            cols=x["shape"][-1];nr=min(x["shape"][0],c.MAX_RAW//(cols*2));start=(x["shape"][0]-nr)//2
            tile=raw[2*cols*start:2*cols*(start+nr)]
            if name in prev:assert sha(tile)==prev[name]["source_tile_sha256"]
            return tile,cols
        a,cols=load(names[0]);b,cols2=load(names[1]);assert cols==cols2 and len(a)==len(b)
        start=time.perf_counter();ba=c.v35.encode_tile(a,2,cols)[0];bb=c.v35.encode_tile(b,2,cols)[0];base_time=time.perf_counter()-start
        start=time.perf_counter();g,stats=c.encode_pair(a,b,cols,baseline=(ba,bb));enc=time.perf_counter()-start
        for name,raw,base in zip(names,(a,b),(ba,bb)):
            if name in prev:assert len(base)+16==prev[name]["new_bytes_with_index"]
        wa=np.frombuffer(a,"<u2");wb=np.frombuffer(b,"<u2")
        af=(wa.astype(np.uint32)<<16).view(np.float32).reshape(-1,cols);bf=(wb.astype(np.uint32)<<16).view(np.float32).reshape(-1,cols)
        x=rng.normal(size=cols).astype(np.float32)
        dec={}
        for k,blob in g.items():
            t=time.perf_counter();u,vv=c.decode_pair(blob);dec[c.MODES[k]]=time.perf_counter()-t
            assert (u,vv)==(a,b)
            for raw,ref in ((u,af),(vv,bf)):
                f=(np.frombuffer(raw,"<u2").astype(np.uint32)<<16).view(np.float32).reshape(-1,cols)
                assert np.array_equal(f@x,ref@x)
        base_bytes=stats["independent_v35_bytes"];candidates=stats["candidate_bytes"]
        winner=min(candidates,key=candidates.get);best=candidates[winner]
        # No new archive format admitted unless it beats independent baseline.
        selected=winner if best<base_bytes else "retain_v35"
        chosen=min(base_bytes,best)
        row=dict(source_ids=list(names),source_tile_sha256=[sha(a),sha(b)],elements=len(a),raw_bytes=len(a)+len(b),**stats,best_pair_mode=winner,selected=selected,selected_bytes=chosen,selected_bpp=8*chosen/len(a),delta_vs_v35_pct=100*(base_bytes-chosen)/base_bytes,peer_word_equal_fraction=float(np.mean(wa==wb)),peer_weight_cosine=float(np.sum(af*bf)/(max(float(np.linalg.norm(af)*np.linalg.norm(bf)),1e-30))),exact_wrong_words=0,all_modes_projection_bitwise_equal=True,baseline_encode_seconds=base_time,pair_encode_seconds=enc,decode_seconds=dec)
        r["pairs"].append(row);save(r)
        print("V36_PAIR",names,"base",base_bytes,"candidates",candidates,"selected",selected,"cosine",round(row["peer_weight_cosine"],6),"saving_pct",round(row["delta_vs_v35_pct"],5),flush=True)
    n=sum(p["elements"] for p in r["pairs"]);old=sum(p["independent_v35_bytes"] for p in r["pairs"]);new=sum(p["selected_bytes"] for p in r["pairs"])
    rss=next(x for x in pathlib.Path("/proc/self/status").read_text().splitlines() if x.startswith("VmHWM:"))
    r.update(status="complete",elements=n,baseline_bytes=old,selected_bytes=new,baseline_bpp=8*old/n,selected_bpp=8*new/n,saving_pct=100*(old-new)/old,new_mode_admitted_count=sum(p["selected"]!="retain_v35" for p in r["pairs"]),exact_wrong_words=0,process_peak_rss_kib=int(rss.split()[1]),full_model_verified=False,native_verified=False)
    save(r);print("V36_COMPLETE",json.dumps({k:r[k] for k in ("elements","baseline_bytes","selected_bytes","baseline_bpp","selected_bpp","saving_pct","new_mode_admitted_count","exact_wrong_words","process_peak_rss_kib")}),flush=True)
if __name__=="__main__":main()

