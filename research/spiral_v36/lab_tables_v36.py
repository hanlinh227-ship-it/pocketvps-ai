import hashlib,json,pathlib,os,time,io
import numpy as np
import shared_tables_v36 as q
ROOT=pathlib.Path("/workspace/data/lcqe");OUT=ROOT/"weights-v36"
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
    mf=ROOT/"weights-v11/tensor-manifest.json";m=json.loads(mf.read_text());src=ROOT/"weights-v14";j=json.loads((src/"fetch-report.json").read_text());prior=json.loads((OUT/"shared-report.json").read_text())
    assert prior["status"]=="complete" and m["target"]==j["target"]==prior["model"] and m["revision"]==j["revision"]==prior["revision"] and sha(mf.read_bytes())==j["manifest_sha256"]==prior["manifest_sha256"]
    rec={a["id"]:a for a in j["results"]};tiles=[];names=[]
    for pair in prior["pairs"]:
        for name,digest in zip(pair["source_ids"],pair["source_tile_sha256"]):
            a=rec[name];raw=(src/a["source_path"]).read_bytes();assert sha(raw)==a["source_sha256"] and len(raw)==a["bytes"]
            cols=a["shape"][-1];nr=min(a["shape"][0],q.v.MAX_RAW//(2*cols));start=(a["shape"][0]-nr)//2
            tile=raw[2*cols*start:2*cols*(start+nr)];assert sha(tile)==digest
            tiles.append((tile,cols));names.append(name);del raw
    t=time.perf_counter();blob,s=q.encode(tiles);elapsed=time.perf_counter()-t
    class Counter(io.BytesIO):
        reads=0
        def read(self,n=-1):
            x=super().read(n);self.reads+=len(x);return x
    random_access=[]
    for i,(raw,cols) in enumerate(tiles):
        f=Counter(blob);t=time.perf_counter();decoded=q.decode_from_file(f,i);dt=time.perf_counter()-t
        assert decoded==raw and f.reads<len(blob)
        random_access.append(dict(source_id=names[i],bytes_read=f.reads,decode_seconds=dt,exact=True))
    n=sum(len(raw)//2 for raw,_ in tiles);base=prior["baseline_bytes"];size=s["archive_bytes_with_index"]
    report=dict(status="complete",model=m["target"],revision=m["revision"],manifest_sha256=sha(mf.read_bytes()),production_enabled=False,scope="eight same verified V36 tiles; one shared entropy model; independently indexed tile reads",elements=n,baseline_bytes=base,**s,bpp=8*size/n,saving_vs_v35_pct=100*(base-size)/base,exact_wrong_words=0,selected="shared_tables" if size<base else "retain_v35",encode_seconds=elapsed,random_access=random_access,target_met=False,full_model_verified=False,native_verified=False)
    p=OUT/"table-report.json";tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(report,indent=2,allow_nan=False));os.chmod(tmp,0o600);os.replace(tmp,p)
    print("V36_TABLES",json.dumps({k:report[k] for k in ("elements","baseline_bytes","archive_bytes_with_index","bpp","saving_vs_v35_pct","selected","table_bytes","directory_bytes","stream_modes","exact_wrong_words","encode_seconds")}),flush=True)
    print("V36_RANDOM_ACCESS",random_access,flush=True)
if __name__=="__main__":main()

