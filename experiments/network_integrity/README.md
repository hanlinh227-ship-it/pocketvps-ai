# NET-02 — verified block manifest prototype (offline)
Run ID: NET02-SYNTH-20261215-001; Python 3.13.5; status: local synthetic checks pass, awaiting review.
Run: `python experiments/network_integrity/block_integrity.py`
Observed: 24 tests, 24 passed, 0 failures (0.005s in this run, not a performance benchmark).
Tested source SHA-256: 20741694b0b51862bb6235cf776398e3561329c7dd9e49df782791c625930c6b
Verified Git blob: 6f5f1327c73218b2868430a5fe4d07a915e00e87
Source commit: 0289f50beaec35dd555a5ccf62b2af417e1abb4f

## Evidence
- Three synthetic tensors (two expert IDs and one shared tensor), six logical block mappings and two distinct content objects. Lossless reconstruction exact; intentional content deduplication is permitted, duplicate logical mapping is rejected. This tiny repeated fixture is NOT a whole-model compression estimate.
- Manifest pin, canonical JSON, schema version, source revision, required inventory, expert ID, dtype/shape, contiguous aligned byte ranges, missing/duplicate/overlapping blocks, block-size limit, and known codec/hash fields checked.
- Wire and decoded SHA-256 independently checked. Bounded decompression rejects excessive output and trailing streams. Truncated and corrupt wire data rejected.
- Simulated missing and corrupt replicas followed by a valid approved replica: recovery succeeds; if all fail, the reader aborts. At most four distinct approved replica attempts. No real server or network contacted.

## Remaining risks and next gates
The trusted manifest digest and independent expected inventory are supplied by the caller. This prototype has no signature/trust distribution, real Qwen4 tensor inventory, authenticated transport, persistent store, deadline enforcement, or real node failover. Verify manifest scaling: 4 MiB cap may not cover a real checkpoint; use bounded hierarchical manifests/Merkle proof after benchmarking. A mutable caller must not replace validated mappings; production API should hold verified descriptors privately. Codec supports raw/zlib only; INT4 requires separate quality gates. No change to Atom Core lineage or any deployed device. ZERO BILLING.
Next: independent review; NET-03 synthetic cache/prefetch experiment; then authorized LAN microbenchmark with verified inventory, timeouts, bandwidth/RAM/thermal limits and fail-closed policy. No model-quality or device-speed claims.
