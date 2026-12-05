"""Exact source-receipt comparison; bounded families, no downloads."""
import hashlib,json,os,pathlib,time,io
import numpy as np
import centered_codec_v37 as c
ROOT=pathlib.Path("/workspace/data/lcqe");OUT=ROOT/"weights-v37"
def sha(x):return hashlib.sha256(x).hexdigest()
def save(j):
    p=OUT/"centered-report.json";t=p.with_suffix(".tmp");t.write_text(json.dumps(j,indent=2,allow_nan=False));os.chmod(t,0o600);os.replace(t,p)
def main():
    mf=ROOT/"weights-v11/tensor-manifest.json";m=json.loads(mf.read_text());src=ROOT/"weights-v14";j=json.loads((src/"fetch-report.json").read_text());prior=json.loads((ROOT/"weights-v36/family-report.json").read_text())
    assert prior["status"]=="complete" and m["target"]==j["target"]==prior["model"] and m["revision"]==j["revision"]==prior["revision"] and sha(mf.read_bytes())==j["manifest_sha256"]==prior["manifest_sha256"]
    receipts={x["id"]:x for x in j["results"]}
    idx={x["name"]:x for x in m["tensors"]}
    groups=[(a["family"],a["source_ids"],a["selected_bytes"]) for a in prior["families"]]
    # Independent additional layers and receipt identities, not selected by result.
    extra=[x for x in j["results"] if x["id"].endswith("down_proj") and x["id"].startswith(("l12-","l24-","l39-"))]
    assert len(extra)>=3
    groups.append(("stratified_down",[sorted([x["id"] for x in extra if x["id"].startswith(f"l{layer}-")])[0] for layer in (12,24,39)],None))
    report=dict(status="running",model=m["target"],revision=m["revision"],manifest_sha256=sha(mf.read_bytes()),scope="eight V36 tiles and three additional layer-stratified original BF16 tiles",production_enabled=False,groups=[])
    save(report)
    for name,ids,old_size in groups:
        tiles=[];digests=[]
        for ident in ids:
            a=receipts[ident];raw=(src/a["source_path"]).read_bytes()
            assert idx[a["tensor"]]["dtype"]=="BF16" and len(raw)==a["bytes"] and sha(raw)==a["source_sha256"]
            cols=a["shape"][-1];nr=min(a["shape"][0],c.v.MAX_RAW//(2*cols));start=(a["shape"][0]-nr)//2
            tile=raw[2*cols*start:2*cols*(start+nr)]
            tiles.append((tile,cols));digests.append(sha(tile));del raw
        b0,s0=c.base.encode(tiles);base=s0["archive_bytes_with_index"]
        if old_size is not None:assert base==old_size
        sizes={"v36":base};timing={};reads={}
        for mode in (False,True):
            key="centered_conditional" if mode else "centered"
            t=time.perf_counter();b,s=c.encode(tiles,mode);timing[key]=time.perf_counter()-t
            sizes[key]=s["archive_bytes_with_index"]
            class Counter(io.BytesIO):
                total=0
                def read(self,n=-1):
                    a=super().read(n);self.total+=len(a);return a
            reads[key]=[]
            for i,(raw,cols) in enumerate(tiles):
                f=Counter(b);assert c.decode_from_file(f,i)==raw;reads[key].append(f.total)
        for i,(raw,cols) in enumerate(tiles):assert c.base.decode_tile(b0,i)==raw
        selected=min(sizes,key=sizes.get);n=sum(len(raw)//2 for raw,_ in tiles)
        row=dict(family=name,source_ids=ids,source_tile_sha256=digests,elements=n,sizes_with_index=sizes,selected=selected,selected_bytes=sizes[selected],bpp=8*sizes[selected]/n,saving_pct=100*(base-sizes[selected])/base,exact_wrong_words=0,encode_seconds=timing,random_access_bytes=reads)
        report["groups"].append(row);save(report)
        print("V37_CENTER",name,sizes,selected,round(row["saving_pct"],6),flush=True)
    n=sum(x["elements"] for x in report["groups"]);a=sum(x["sizes_with_index"]["v36"] for x in report["groups"]);b=sum(x["selected_bytes"] for x in report["groups"])
    report.update(status="complete",elements=n,baseline_bytes=a,selected_bytes=b,bpp=8*b/n,saving_pct=100*(a-b)/a,exact_wrong_words=0,target_met=False,native_verified=False,full_model_verified=False)
    save(report);print("V37_CENTER_COMPLETE",n,a,b,report["bpp"],report["saving_pct"],flush=True)
if __name__=="__main__":main()

