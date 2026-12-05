"""Same pinned V34 tiles, real spectral predictor and exact residual bytes."""
import json,hashlib,pathlib,os,time
import numpy as np
import spectral_codec_v35 as s
ROOT=pathlib.Path("/workspace/data/lcqe");OUT=ROOT/"weights-v35"
def sha(b):return hashlib.sha256(b).hexdigest()
def save(r):
    p=OUT/"spectral-report.json";t=p.with_suffix(".tmp")
    t.write_text(json.dumps(r,indent=2,allow_nan=False));os.chmod(t,0o600);os.replace(t,p)
def main():
    mf=ROOT/"weights-v11/tensor-manifest.json";model=json.loads(mf.read_text());src=ROOT/"weights-v14";receipts=json.loads((src/"fetch-report.json").read_text())
    prior=json.loads((OUT/"matrix-lab-report.json").read_text())
    assert prior["status"]=="complete" and model["target"]==receipts["target"]==prior["model"] and model["revision"]==receipts["revision"]==prior["revision"] and receipts["manifest_sha256"]==sha(mf.read_bytes())==prior["manifest_sha256"]
    srcs={x["id"]:x for x in receipts["results"]};idx={t["name"]:t for t in model["tensors"]}
    report=dict(status="running",model=model["target"],revision=model["revision"],manifest_sha256=sha(mf.read_bytes()),scope="two original source tiles, H256 sparse FP16 predictors plus exact serialized residuals",production_enabled=False,results=[])
    save(report)
    for case in ("ple4","l0-e73-down_proj"):
        p=next(x for x in prior["samples"] if x["source_id"]==case)
        rec=srcs[case];raw=(src/rec["source_path"]).read_bytes()
        assert idx[rec["tensor"]]["dtype"]=="BF16" and len(raw)==rec["bytes"] and sha(raw)==rec["source_sha256"]
        cols=rec["shape"][-1];nrows=min(rec["shape"][0],s.m.MAX_RAW//(2*cols));start=(rec["shape"][0]-nrows)//2
        tile=raw[2*cols*start:2*cols*(start+nrows)];del raw
        assert sha(tile)==p["source_tile_sha256"]
        for rank in s.RANKS:
            begin=time.perf_counter();blob,z=s.encode(tile,cols,rank);enc=time.perf_counter()-begin
            begin=time.perf_counter();out=s.decode(blob);dec=time.perf_counter()-begin
            assert out==tile
            row=dict(source_id=case,source_tile_sha256=sha(tile),elements=len(tile)//2,exact_wrong_words=0,baseline_split_bpp=p["new_bpp"],encode_seconds=enc,decode_seconds=dec,**z)
            report["results"].append(row);save(report)
            print("V35_SPECTRAL",case,"rank",rank,"predictor_nominal",round(z["coeff_only_bits_per_weight"],5),"predictor_serialized",round(z["serialized_predictor_bits_per_weight"],5),"approx_error",round(z["approximate_relative_weight_error"],5),"exact_bpp",round(z["exact_bits_per_weight"],5),"wrong_words",0,flush=True)
    report.update(status="complete",target_met=False,full_model_verified=False);save(report)
if __name__=="__main__":main()

