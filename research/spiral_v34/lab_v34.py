"""Exact residual trial on bounded original BF16 source receipts.
Never commits weights, modifies coverage, or promotes a candidate.
"""
import pathlib,json,hashlib,os,time,math,collections
import numpy as np
from convective_codec_v34 import *

ROOT=pathlib.Path("/workspace/data/lcqe")
OUT=ROOT/"weights-v34"
def sha(x):return hashlib.sha256(x).hexdigest()
def save(j):
    p=OUT/"exact-lab-report.json";q=p.with_suffix(".tmp")
    q.write_text(json.dumps(j,indent=2,allow_nan=False))
    os.chmod(q,0o600);os.replace(q,p)
def entropy(counts):
    p=counts[counts>0]/counts.sum()
    return float(-(p*np.log2(p)).sum())
def main():
    mf=ROOT/"weights-v11/tensor-manifest.json";m=json.loads(mf.read_text())
    src=ROOT/"weights-v14";j=json.loads((src/"fetch-report.json").read_text())
    assert j["target"]==m["target"] and j["revision"]==m["revision"] and j["manifest_sha256"]==sha(mf.read_bytes())
    index={t["name"]:t for t in m["tensors"]}
    rows=sorted(j["results"],key=lambda a:a["id"])
    selected=[next(x for x in rows if x["id"]==s) for s in ("ple4","ple5","l0-e73-down_proj","l0-e77-down_proj","l0-e73-gate_up_proj","l0-e77-gate_up_proj")]
    groups=collections.Counter()
    for t in m["tensors"]:groups[t["dtype"]]+=t["numel"]
    N=sum(groups.values());S=sum(t["bytes"] for t in m["tensors"])
    report=dict(status="running",model=m["target"],revision=m["revision"],manifest_sha256=sha(mf.read_bytes()),logical_elements=N,source_bytes=S,target_archive_bytes=10**9,overhead_reserve_bytes=10**8,target_total_bpp=8e9/N,target_weight_bpp=7.2e9/N,production_enabled=False,scope="six distinct original BF16 bounded tiles; exact byte verification, not full model or speed proof",samples=[])
    save(report)
    rng=np.random.default_rng(3401)
    for rec in selected:
        t=index[rec["tensor"]];raw=(src/rec["source_path"]).read_bytes()
        assert t["dtype"]=="BF16" and len(raw)==rec["bytes"] and sha(raw)==rec["source_sha256"]
        cols=rec["shape"][-1];width=2;nr=min(rec["shape"][0],MAX_RAW//(cols*width));r0=(rec["shape"][0]-nr)//2
        tile=raw[r0*cols*width:(r0+nr)*cols*width];del raw
        u=np.frombuffer(tile,"<u2");start=time.perf_counter()
        blob,choices=encode_tile(tile,width,cols);enc_s=time.perf_counter()-start
        start=time.perf_counter();decoded=decode_tile(blob);dec_s=time.perf_counter()-start
        assert decoded==tile
        for p in (0,len(u)//2,len(u)-1):
            assert read_word(blob,p)==int(u[p])
        x=rng.standard_normal(cols).astype(np.float32)
        w=(u.astype(np.uint32)<<16).view(np.float32).reshape(nr,cols)
        y=project_bf16(blob,x);ref=w@x
        assert np.array_equal(y,ref)
        mode=MODES[HEADER.unpack_from(blob)[2]]
        row=dict(source_id=rec["id"],category=t["category"],elements=len(u),raw_bytes=len(tile),tile_bytes=len(blob),index_bytes=INDEX_BYTES,effective_bpp=storage_bits(len(blob),len(u),1),chosen_mode=mode,all_mode_bytes_with_index=choices,source_tile_sha256=sha(tile),exact_bits=True,wrong_words=0,projection_bitwise_equal=True,encode_seconds=enc_s,decode_seconds=dec_s,marginal_word_entropy_bits=entropy(np.bincount(u,minlength=65536)),marginal_exponent_entropy_bits=entropy(np.bincount((u>>7)&255,minlength=256)))
        report["samples"].append(row);save(report)
        print("V34_EXACT",rec["id"],mode,round(row["effective_bpp"],5),"exact",True,"encode_s",round(enc_s,4),"decode_s",round(dec_s,4),flush=True)
    n=sum(a["elements"] for a in report["samples"]);b=sum(a["tile_bytes"]+a["index_bytes"] for a in report["samples"])
    rss=next(x for x in pathlib.Path("/proc/self/status").read_text().splitlines() if x.startswith("VmHWM:"))
    report.update(status="complete",tested_elements=n,total_sample_bytes=b,sample_effective_bpp=8*b/n,exact_wrong_words=0,sample_payload_target_met=8*b/n<=report["target_weight_bpp"],process_peak_rss_kib=int(rss.split()[1]),native_kernel_verified=False,full_model_verified=False)
    save(report);print("V34_COMPLETE",n,b,8*b/n,"wrong_words",0,"peak_rss_kib",report["process_peak_rss_kib"],flush=True)
if __name__=="__main__":main()

