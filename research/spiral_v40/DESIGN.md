# SpiralDrive V40 — progressive error ledger and post-coverage plan

2026-12-06. Experimental continuation of V34–V39.
Only the pinned Qwen/Qwen4-35B-A3B model and original source inventory.
The base target remains a self-contained 1,000,000,000-byte archive,
including required side information; V39 allows approved KiB-scale
post-training increments, separately measured. No replacement model,
remote weight oracle, or cloud inference. Never change production solely
because a local diagnostic or address-coverage counter passed.

## Error contracts

Distinguish three cases:
 (A) Exact transport of existing LCQPK12/LCQEX18/current capsule bytes.
     Preserves current decoded weights, not necessarily original BF16.
 (B) Exact original-source archive. Every BF16/I64 word must match.
 (C) Approximate preview or task-level equivalence research. Not admitted
     under the current exact-source requirement. A matching benchmark is
     not proof of equality on every possible prompt.
Weight coverage is the address count, not a measure of intelligence or
original-bit identity. Registry flags are labels, not independent proof.

For finite normal BF16 w with sign s, biased exponent e, fraction f:
 w=(-1)^s 2^(e-127)(1+f/128).
Keep sign, exponent and top k fraction bits, k in [0,7].
For k<7 let m=7-k, f_hi=f>>m, f_lo=f mod 2^m.
Use midpoint prediction f_p=(f_hi<<m)+2^(m-1).
Then |w_p-w|<=2^(-k-1)|w| for finite normal w.
Non-normal patterns use truncation for the preview; all patterns restored
by exact decoding. Exact reconstruction f=(f_hi<<m)|f_lo.
The correction bits are serialized; all headers, hashes, entropy frames
and planned logical index charges count. Every exact decode validates
source SHA-256; preview SHA is separate. Preview never treated as exact.
The reference uses V35 rANS/zlib/raw frames and bounded bit planes.
Raw tile <=262144 bytes, with two independent streams (base and correction).
No claim that discarding low bits meets original-word exactness.

For a projection W and candidate Q, Delta=Q-W, y=Wx:
 ||Delta x||_2 <= ||Delta||_2 ||x||_2 <= ||Delta||_F ||x||_2.
 Per-output infinity error <= max_j ||Delta[j,:]||_2 ||x||_2.
 For a batch X, D_X=||X Delta^T||_F^2/n measures activation-weighted
 projection error. Do not infer arbitrary-input quality from observed X.
 For layers f_l, if a bound L_l applies to the relevant domain and
 delta_l bounds local compression error, epsilon_(l+1)<=L_l epsilon_l+delta_l.
 Unroll: epsilon_L <= sum_j delta_j product_(l>j) L_l when initial error 0.
 A useful global L_l is not yet established; route switches and recurrence
 can invalidate a smooth local sensitivity estimate. This is a conditional
 bound, not a measured whole-model guarantee.
 For router/logit vector z, margin gamma_k=z_(k)-z_(k+1) in descending order.
 With epsilon=max_i |z_hat_i-z_i|, 2 epsilon < gamma_k suffices for
 preservation of top-k membership at that particular input (not order,
 probabilities, other inputs, or downstream generation). For greedy
 output use k=1; exact weight and graph/kernel parity is a separate gate.
 Keep router/norm/sensitive integer metadata exact.

## Real-weight observations

Pinned V15 source receipts and immutable registry snapshot; replay three
actual fixed tokens through packed layer 0, capture projection inputs
from the existing runtime. Five tiles of 32768 original words:
 HC, attention, shared expert, routed down, routed up. Actual activations
 3,3,3,1,1 respectively; 12 synthetic probes per tile. These are not
 independent language prompts or original-model activation trajectories.
 Current lossy packed real projection relative errors:
 HC .00329319, attention .00337236, shared .00435439,
 routed down .00665014, routed up .01029071.
 For each k test exact decoded bytes and bitwise local NumPy projection.
All modes recover original bits. Measured aggregate bytes including planned
16-byte index and per-tile headers:
 k | base bpp | correction bpp | exact bpp | max real projection relative
 0 | 3.7055664 | 7.0012207 | 10.7067871 | .30509404
 2 | 5.7053711 | 5.0012207 | 10.7065918 | .06176683
 4 | 7.7062988 | 3.0012207 | 10.7075195 | .01783965
 6 | 9.7056152 | 1.0012207 | 10.7068359 | .00381095
 7 |10.7064453 | 0         | 10.7064453 | 0
 V35 independent exact baseline on these same five tiles 10.7022949 bpp.
 Progressive archive did not beat baseline; do not replace production.
 Worst observed error decreases in this aggregate, not necessarily every
 projection or individual token. Original-source exact sample != whole model.
 Full 256x2048 original layer-0 router, same three packed inputs:
 original top-8 minimum margin .0070618224; current exact-router runtime
 maximum logit difference ~1.68456e-6, 3/3 membership, 3/3 certified.
 k=0,2: 0/3 same top-8 sets; k=4,6: 3/3 observed but 0/3 margin
 certificates; k=7: 3/3 same and certified. Keep router exact.
 Four progressive tests passed including all 65536 BF16 word patterns
 for each k, bounded normal midpoint error, malformed data, margin math.
 Reference lab peak RSS 129780 KiB, not a native kernel/production claim.

## After address coverage reaches 100%

postcoverage_plan_v40.py reads pinned manifest and registry snapshots,
validates exact tensor inventory and contiguous address partitions,
counts registry-labeled exact (raw, LCQEX18, LCQHB11), lossy and missing
regions, and estimates disk capacity from the latest export's actual
bytes/element. LCQHB11 was initially absent from the planner allowlist;
added after inspecting the router record, reran two planner tests.
Export may lag registry; report mismatch, use export ratio only for
estimate, not a claim that newer registry payload was measured.

Observed planner snapshot at ~04:55 +07:
 33,050,630,144 lossy-labeled elements, 162,462,355 exact-labeled,
 23,610,169,344 missing. Address coverage 58.44981689%;
 exact-labeled 0.28590818% of total, not independent original parity.
 Full current payload estimated 59,059,554,444 bytes at ~8.31484 bpp.
 Estimated free at 100% 31,938,650,185 bytes (~29.74 GiB),
 extra staging headroom after 15 GiB reserve 15,832,522,825 bytes
 (~14.75 GiB). Estimates exclude future growth and filesystem overhead.
 Target 1 GB candidate could fit this headroom if actually achieved.
 Current exact sample rates ~10.7 bpp cannot be assumed feasible at 1 GB.
 Discarded original bits cannot be recovered from lossy capsule alone;
 use pinned verified source receipts or re-fetch original source ranges
 for exact coding, never require remote weights during final inference.
 Need preserve 100% address coverage and final audited registry SHA,
 finish actual full-graph generation/task baseline, stage candidate
 independently, verify each exact source range, all model-dependent
 bytes, native random access, full graph/output parity, peak RSS,
 throughput, thermal and disk reserve. Atomic registry transition only
 with proven rollback and complete candidate. No delete active weights
 to make room for an unverified candidate. If full staging won't fit,
 use a separately authorized bounded migration with independent
 retained verified rollback, or sufficient storage; never claim a
 partial registry is a complete 1 GB archive.

Current planned migration is disabled. No complete exact 1 GB candidate,
native progressive decoder, or independent full original-model parity.
The V21 writer, active registry, final readiness gate, and existing
codec were not altered. Six total reference tests passed.

Reproduce from this directory in the Linux workspace with NumPy, sibling
V35 codec and original verified receipts:
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest test_progressive_v40 test_postcoverage_v40 -v
 python3 lab_v40.py
 python3 postcoverage_plan_v40.py
Labs are local read-only w.r.t. production; private reports under
weights-v40. No weights or private credentials published.
Next: exact entropy of correction planes, cross-layer source correlation
and actual activation sensitivity on larger stratified inventory; retain
best measured exact candidate. Prepare native indexed lossless transport
for current capsules separately. Do not relax exact source requirement
or imply 100% coverage makes complete original source available locally.

