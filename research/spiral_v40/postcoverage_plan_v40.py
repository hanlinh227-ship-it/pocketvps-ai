"""V40 read-only post-coverage plan. No downloads, writes to production, or promotion.

Distinguish byte-exact transport of the current lossy codec from bit-exact
original BF16/I64. Registry labels are not independent source proof.
"""
import collections,hashlib,json,os,pathlib,sys,time
ROOT=pathlib.Path("/workspace/data/lcqe")
PIN="a427076a16ab9e5daf3027c19bc8813dba6f1ebcde0b51402280ec938d02054c"
REV="849378c8db0d4537b7c6731738147378729d8920"
MODEL="Qwen/Qwen4-35B-A3B"
TOTAL=56823261843
TARGET=10**9
RESERVE=15*1024**3

def counts(manifest,registry):
    src={t["name"]:t for t in manifest["tensors"]}
    seen=set();classes=collections.Counter();families=collections.defaultdict(collections.Counter)
    for t in registry["tensors"]:
        name=t["tensor"]
        if name in seen or name not in src:raise ValueError("duplicate/unknown tensor")
        seen.add(name);a=src[name];n=t["numel"]
        if any(t[k]!=a[k] for k in ("shape","dtype","numel","shard","byte_offset","category")):raise ValueError("tensor inventory mismatch")
        pos=0
        for part in t["parts"]:
            lo,hi=part["start"],part["end"]
            if lo!=pos or not lo<hi<=n:raise ValueError("partition mismatch")
            rec=part.get("record");kind="missing"
            if rec:
                if rec["tensor"]!=name or not rec["start"]<=lo<hi<=rec["end"]:
                    raise ValueError("record range mismatch")
                kind="registry_labeled_exact" if rec.get("exact") is True else "registry_labeled_lossy"
                if kind=="registry_labeled_exact" and rec.get("format") not in ("raw","LCQEX18","LCQHB11"):
                    raise ValueError("unrecognized exact codec")
            classes[kind]+=hi-lo;families[t["category"]][kind]+=hi-lo;pos=hi
        if pos!=n:raise ValueError("incomplete partition")
    if seen!=set(src):raise ValueError("manifest inventory missing")
    return dict(classes),{k:dict(v) for k,v in families.items()}

def storage_plan(total,covered,payload,free,target=TARGET,reserve=RESERVE):
    if not 0<covered<=total or min(payload,free,target,reserve)<0:raise ValueError("ledger")
    rate=payload/covered
    remaining_est=int((total-covered)*rate+.999999)
    full=payload+remaining_est
    post=free-remaining_est
    headroom=max(0,post-reserve)
    return dict(sample_payload_bits_per_element=8*rate,estimated_remaining_payload_bytes=remaining_est,estimated_full_current_payload_bytes=full,estimated_free_at_100_bytes=post,estimated_extra_staging_headroom_bytes=headroom,target_archive_bytes=target,estimated_target_fits_staging=headroom>=target,estimated_required_reduction_current_to_target=full/max(target,1),disk_reserve_bytes=reserve,excludes_future_growth_and_filesystem_overhead=True)

def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def make_plan(root=ROOT):
    root=pathlib.Path(root);mf=root/"weights-v11/tensor-manifest.json";mb=mf.read_bytes();m=json.loads(mb)
    if sha(mb)!=PIN or m["target"]!=MODEL or m["revision"]!=REV or sum(t["numel"] for t in m["tensors"])!=TOTAL:
        raise ValueError("manifest pin")
    # Read a single immutable JSON snapshot. Export can lag it; do not
    # attribute stale export bytes to the newer registry coverage.
    reg=read(root/"weights-v18/registry.json");s=reg["summary"]
    if (s["target"],s["revision"],s["manifest_sha256"])!=(MODEL,REV,PIN):raise ValueError("registry pin")
    c,f=counts(m,reg);exact=c.get("registry_labeled_exact",0);lossy=c.get("registry_labeled_lossy",0);missing=c.get("missing",0)
    if exact+lossy+missing!=TOTAL or exact+lossy!=s["verified"]:raise ValueError("summary count")
    e=read(root/"weights-v19/export-report.json")
    if (e["target"],e["revision"],e["manifest_sha256"])!=(MODEL,REV,PIN):raise ValueError("export pin")
    ec=e["verified_elements"];ep=e["files_payload_bytes"]
    disk=os.statvfs(root);free=disk.f_bavail*disk.f_frsize
    # Forecast starts from actual free at read time, uses export ratio
    # for estimated additional uncovered bytes (not stale covered count).
    rate=ep/ec
    estimated_current_payload=round(rate*(exact+lossy))
    st=storage_plan(TOTAL,exact+lossy,estimated_current_payload,free)
    return dict(status="plan_only_no_migration",model=MODEL,revision=REV,manifest_sha256=PIN,checked_at=time.time(),registry_counts=c,by_category=f,address_coverage_pct=100*(exact+lossy)/TOTAL,registry_labeled_original_exact_pct=100*exact/TOTAL,export_verified_elements=ec,export_matches_registry_count=ec==exact+lossy,export_payload_bytes=ep,free_bytes=free,storage_forecast=st,original_exact_source_required_elements=lossy+missing,original_exact_source_note="Lossy capsules do not contain discarded BF16 bits. Re-read pinned verified source receipts/ranges for exact reconstruction; no remote weight dependency at inference.",compression_lanes=[dict(lane="A_exact_transport_current_capsules",source="current verified capsule bytes",preserves="existing decoded values only; does not restore original BF16",condition="per-capsule source SHA, byte-identical decode, native random access and measured net savings"),dict(lane="B_exact_original_source",source="verified pinned BF16/I64 source words",preserves="every original word",condition="complete source-byte proof plus true inclusive archive ledger")],stages=["finish_100_percent_address_coverage","verify_final_rust_audit_on_same_registry_sha","freeze_immutable_reference_snapshot","run_complete_local_generation_and_task_baseline","stage_candidate_outside_active_registry","verify_each_source_range_and_exact_decoder","independent_full_graph_and_generation_parity","measure_actual_total_bytes_RAM_latency_and_disk_reserve","atomic_registry_switch_only_after_all_gates_and_rollback_proof"],blockers=["no_complete_exact_1gb_candidate","native_progressive_decoder_not_verified","full_original_model_parity_not_verified"]+(["address_coverage_incomplete"] if missing else []),migration_enabled=False,production_enabled=False)
def main():
    report=make_plan();p=ROOT/"weights-v40/postcoverage-plan.json";t=p.with_suffix(".tmp")
    t.write_text(json.dumps(report,indent=2,allow_nan=False));os.chmod(t,0o600);os.replace(t,p)
    print("V40_PLAN",json.dumps({k:report[k] for k in ("registry_counts","address_coverage_pct","registry_labeled_original_exact_pct","export_matches_registry_count","storage_forecast","blockers","migration_enabled")}),flush=True)
if __name__=="__main__":main()

