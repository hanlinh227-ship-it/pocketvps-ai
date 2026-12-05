"""V40 measured real layer-0 activations and original BF16 receipt tiles."""
import hashlib,json,os,pathlib,sys,tempfile,time
import numpy as np
import progressive_v40 as q
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import forward_parallel_v22 as f
import forward_v20 as v
import prepare_v20 as p
ROOT=f.ROOT;OUT=ROOT/"weights-v40"
def sha(x):return hashlib.sha256(x).hexdigest()
def save(r):
    p=OUT/"progressive-report.json";t=p.with_suffix(".tmp");t.write_text(json.dumps(r,indent=2,allow_nan=False));os.chmod(t,0o600);os.replace(t,p)
class Capture:
    def __init__(self,pk):self.pk=pk;self.inputs={}
    def __getattr__(self,k):return getattr(self.pk,k)
    def project(self,name,x,expert=-1):
        self.inputs.setdefault((name,-1 if expert is None else int(expert)),[]).append(np.asarray(x,np.float32).copy())
        return self.pk.project(name,x,expert)
def main():
    m,idx,mh=p.r.manifest();assert m["target"]==f.TARGET and m["revision"]==f.REV and mh==f.MH
    receipts=json.loads((ROOT/"weights-v15/latest-report.json").read_text())
    assert receipts["target"]==f.TARGET and receipts["revision"]==f.REV and receipts["manifest_sha256"]==mh and receipts["status"]=="complete"
    blob=f.REG.read_bytes();by,covered=f.parse_snapshot(blob)
    cfg=p.load(ROOT/"weights-v11/source-config.json")["text_config"]
    report=dict(status="running",model=f.TARGET,revision=f.REV,manifest_sha256=mh,registry_sha256=sha(blob),covered_elements=covered,scope="three actual fixed-token layer-0 activations from current packed runtime; independent original BF16 receipts; 12 synthetic probes per sampled projection; not full model or held-out language tasks",production_enabled=False,samples=[])
    save(report)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        snap=pathlib.Path(td)/"registry.lcqrg19";snap.write_bytes(blob);pk=f.provider(idx,snap,1);cp=Capture(pk)
        try:
            ids=list(v.TOK);name="model.language_model.embed_tokens.weight"
            res=np.repeat(np.stack([pk.vec(name,int(t)*v.H,(int(t)+1)*v.H) for t in ids])[:,None,:],v.HC,axis=1)
            layer=v.Layer(0,cp,cfg);fr=layer.front20(res,ids)
            es=sorted(set(map(int,fr["top"].ravel())));assert not f.missing(by,p.needs_experts(idx,0,es))
            layer.finish20(fr)
            report.update(real_token_count=len(ids),active_experts_count=len(es),captured_projection_count=len(cp.inputs));save(report)
            # Predefined categories, pick first covered matching receipt for each.
            groups=[("hc","attn_hyper_connection.input_mix_weight_down.weight"),("attention","linear_attn.in_proj_qkv.weight"),("shared","mlp.shared_expert.down_proj.weight"),("routed_down","mlp.experts.down_proj"),("routed_up","mlp.experts.gate_up_proj")]
            rng=np.random.default_rng(4001)
            for role,suffix in groups:
                candidates=sorted([r for r in receipts["regions"] if r["tensor"].endswith(suffix) and (r["tensor"],-1 if r.get("expert") is None else int(r["expert"])) in cp.inputs],key=lambda r:r["id"])
                assert candidates,(role,"no matching receipt")
                r=candidates[0];name=r["tensor"];t=idx[name];rows,cols=r["shape"];key=(name,-1 if r.get("expert") is None else int(r["expert"]))
                raw=(ROOT/"weights-v15"/r["source_path"]).read_bytes()
                assert t["dtype"]=="BF16" and sha(raw)==r["source_sha256"] and len(raw)==r["bytes"]==rows*cols*2
                assert r["offset"]==t["byte_offset"]+2*r["element_offset"]
                nr=min(rows,max(1,32768//cols));r0=(rows-nr)//2;start=r["element_offset"]+r0*cols;end=start+nr*cols
                assert not f.missing(by,[(name,start,end)])
                tile=raw[2*r0*cols:2*(r0+nr)*cols];del raw
                u=np.frombuffer(tile,"<u2").reshape(nr,cols);w=q.fp32(u);old=pk.vec(name,start,end).reshape(w.shape)
                x=np.concatenate(cp.inputs[key],axis=0);assert x.ndim==2 and x.shape[1]==cols
                synthetic=np.stack([rng.standard_normal(cols) for _ in range(8)]+[rng.standard_t(4,cols) for _ in range(4)]).astype(np.float32)
                baseline=q.v.encode_tile(tile,2,cols)[0]
                row=dict(role=role,tensor=name,expert=r.get("expert"),source_sha256=sha(tile),elements=u.size,real_activations=len(x),v35_exact_bytes=len(baseline)+q.INDEX,current_real=q.projection_error(w,old,x),current_synthetic=q.projection_error(w,old,synthetic),modes=[])
                for k in (0,2,4,6,7):
                    b,stats=q.encode(tile,cols,k);z=q.decode(b);pred=q.decode(b,False)
                    assert z==tile
                    approximate=q.fp32(np.frombuffer(pred,"<u2").reshape(w.shape))
                    real=q.projection_error(w,approximate,x);synth=q.projection_error(w,approximate,synthetic)
                    exact_parity=bool(np.array_equal(x@q.fp32(np.frombuffer(z,"<u2").reshape(w.shape)).T,x@w.T));assert exact_parity
                    row["modes"].append(dict(mantissa_bits=k,**stats,real=real,synthetic=synth,exact_wrong_words=0,exact_projection_equal=True))
                report["samples"].append(row);save(report)
                print("V40_TILE",role,u.size,len(x),"current_real",row["current_real"]["projection_rel"],"modes",[(a["mantissa_bits"],round(a["base_bpp"],4),round(a["exact_bpp"],4),round(a["real"]["projection_rel"],6)) for a in row["modes"]],flush=True)
            # Real router matrix and observed actual activations. Keep original
            # router exact in production, regardless of these diagnostics.
            r=next(r for r in receipts["regions"] if r["tensor"]=="model.language_model.layers.0.mlp.gate.weight")
            raw=(ROOT/"weights-v15"/r["source_path"]).read_bytes();assert sha(raw)==r["source_sha256"] and len(raw)==r["bytes"]
            u=np.frombuffer(raw,"<u2").reshape(r["shape"]);w=q.fp32(u)
            x=np.concatenate(cp.inputs[(r["tensor"],-1)],axis=0).astype(np.float64)
            y=x@w.astype(np.float64).T
            # Compare selected expert sets against original receipt and the
            # actual packed front, accounting for floating-point differences.
            baseline=q.margin_gate(y,np.asarray(fr["router_logits"],np.float64),8)
            modes=[]
            for k in (0,2,4,6,7):
                z=x@q.fp32(q.preview_words(u,k)).astype(np.float64).T
                modes.append(dict(mantissa_bits=k,**q.margin_gate(y,z,8)))
            report["router"]=dict(source_sha256=sha(raw),shape=list(w.shape),current_packed_vs_original=baseline,modes=modes,production_policy="keep_exact")
            print("V40_ROUTER",json.dumps(report["router"]),flush=True)
        finally:pk.close()
    total=sum(a["elements"] for a in report["samples"])
    agg=[]
    for k in (0,2,4,6,7):
        modes=[next(z for z in a["modes"] if z["mantissa_bits"]==k) for a in report["samples"]]
        agg.append(dict(mantissa_bits=k,base_bpp=8*sum(z["base_bytes"] for z in modes)/total,correction_bpp=8*sum(z["correction_bytes"] for z in modes)/total,exact_bpp=8*sum(z["full_bytes"] for z in modes)/total,max_real_projection_rel=max(z["real"]["projection_rel"] for z in modes),max_synthetic_projection_rel=max(z["synthetic"]["projection_rel"] for z in modes)))
    report.update(status="complete",sample_elements=total,aggregate=agg,v35_exact_bpp=8*sum(a["v35_exact_bytes"] for a in report["samples"])/total,exact_wrong_words=0,full_model_verified=False,native_verified=False,target_met=False,process_peak_rss_kib=int(next(z.split()[1] for z in pathlib.Path("/proc/self/status").read_text().splitlines() if z.startswith("VmHWM:"))))
    save(report);print("V40_COMPLETE",json.dumps(agg),flush=True)
if __name__=="__main__":main()

