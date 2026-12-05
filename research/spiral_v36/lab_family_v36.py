"""Test family-conditioned shared tables to avoid distribution mismatch."""
import hashlib,json,pathlib,os,time
import shared_tables_v36 as q
ROOT=pathlib.Path("/workspace/data/lcqe");OUT=ROOT/"weights-v36"
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    mf=ROOT/"weights-v11/tensor-manifest.json";m=json.loads(mf.read_text());src=ROOT/"weights-v14";j=json.loads((src/"fetch-report.json").read_text());prior=json.loads((OUT/"shared-report.json").read_text())
    assert prior["status"]=="complete" and m["target"]==j["target"]==prior["model"] and m["revision"]==j["revision"]==prior["revision"] and sha(mf.read_bytes())==j["manifest_sha256"]==prior["manifest_sha256"]
    rec={x["id"]:x for x in j["results"]}
    groups={"ple":[],"down_proj":[],"gate_up_proj":[]}
    for pair in prior["pairs"]:
        for name,digest in zip(pair["source_ids"],pair["source_tile_sha256"]):
            x=rec[name];raw=(src/x["source_path"]).read_bytes();assert sha(raw)==x["source_sha256"] and len(raw)==x["bytes"]
            cols=x["shape"][-1];nr=min(x["shape"][0],q.v.MAX_RAW//(2*cols));start=(x["shape"][0]-nr)//2
            tile=raw[2*cols*start:2*cols*(start+nr)];assert sha(tile)==digest
            family="ple" if name.startswith("ple") else ("gate_up_proj" if name.endswith("gate_up_proj") else "down_proj")
            groups[family].append((name,tile,cols));del raw
    rows=[]
    for family,group in groups.items():
        tiles=[(raw,cols) for name,raw,cols in group]
        t=time.perf_counter();blob,stat=q.encode(tiles);elapsed=time.perf_counter()-t
        for i,(raw,cols) in enumerate(tiles):assert q.decode_tile(blob,i)==raw
        ids=[x[0] for x in group];base=sum(p["independent_v35_bytes"] for p in prior["pairs"] if all(n in ids for n in p["source_ids"]))
        size=stat["archive_bytes_with_index"];elements=sum(len(raw)//2 for raw,cols in tiles)
        row=dict(family=family,source_ids=ids,elements=elements,baseline_bytes=base,shared_bytes=size,shared_bpp=8*size/elements,saving_pct=100*(base-size)/base,selected="shared_tables" if size<base else "retain_v35",selected_bytes=min(size,base),exact_wrong_words=0,encode_seconds=elapsed,**stat)
        rows.append(row);print("V36_FAMILY",family,base,size,round(row["saving_pct"],5),row["selected"],flush=True)
    n=sum(x["elements"] for x in rows);base=sum(x["baseline_bytes"] for x in rows);selected=sum(x["selected_bytes"] for x in rows)
    assert n==prior["elements"] and base==prior["baseline_bytes"]
    r=dict(status="complete",model=m["target"],revision=m["revision"],manifest_sha256=sha(mf.read_bytes()),scope="same eight BF16 tiles grouped by tensor role; all exact source bytes verified",families=rows,elements=n,baseline_bytes=base,selected_bytes=selected,selected_bpp=8*selected/n,saving_pct=100*(base-selected)/base,target_met=False,production_enabled=False)
    p=OUT/"family-report.json";tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(r,indent=2,allow_nan=False));os.chmod(tmp,0o600);os.replace(tmp,p)
    print("V36_FAMILY_COMPLETE",n,base,selected,r["selected_bpp"],r["saving_pct"],flush=True)
if __name__=="__main__":main()
