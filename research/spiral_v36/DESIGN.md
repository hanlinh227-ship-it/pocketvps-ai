# SpiralDrive V36 — Shared Binary Matrix and family entropy

2026-12-06. Research continuation of V34 exact-bit contract and V35 QMF.
Use only the original pinned Qwen/Qwen4-35B-A3B source inventory, including
all expert IDs, PLE addresses, graph and dtypes. No fallback, hidden weight
oracle or external inference. Target inclusive 1,000,000,000 bytes; tile
budget 900,000,000 bytes, 0.12670867117578116 bits/logical element.
No approximate candidate may silently relax exact original word recovery.
Not a physical quantum device or a claim of lossless 1 GB feasibility.

## V36 mathematical design

Represent each BF16 word u as a 16-bit binary column:
 B_j(u)=(u>>j)&1, u=sum_{j=0}^{15} 2^j B_j(u).
For same-shape tiles A and B, shared column predictor
 P[i]=sum_j 2^j 1[sum_rows (B_j(A[:,i])+B_j(B[:,i])) > nrows].
This is the bit-majority predictor over both matrices; ties choose zero.
R_A=A XOR P, R_B=B XOR P. Decode A=P XOR R_A, B=P XOR R_B exactly.
The predictor bytes and both residuals are part of the serialized group.
Peer XOR alternative: save A and R=A XOR B, decode B=A XOR R.
A third alternative encodes B's exponent and sign/mantissa fields
conditioned on four quantile buckets of the decoded A field. Bucket
thresholds are deterministically derived from A, not external state.
Only one reference tile dependency, never an unbounded chain.

Let q_f(s) be the probability of a field symbol s in tensor family f.
Use integer normalized rANS frequencies summing to 4096. The ideal
symbol coding rate for a target distribution p is
 H(p,q_f)=H(p)+D_KL(p||q_f).
Sharing a table lowers table overhead but can increase code lengths
through distribution mismatch. Choose groups by measured complete bytes,
not nominal bits or assumption of shared semantics. The learned table,
every stream, offsets, source digests and logical address-index charge
must be counted. Independent streams allow reading one target tile
without reading/decompressing peer weights.

For each bounded group compare
 S_base=sum independent V35 archive sizes + global address-index charge
 S_candidate=header+local directory+table/predictor+encoded streams
             +global address-index charge.
Check decoded bits and actual bytes. Keep candidate only if
 S_candidate < S_base and all original source bits match; a real
 production admission additionally requires the complete V34 gates.
The per-group format experiments below do not install a production codec.

## Implementations

shared_codec_v36.py: two-tile shared binary prototype, peer XOR, and
peer-conditioned field coding. All four modes independently recover
both exact source tiles, with SHA-256 and bounded decoding. Group size
at most two 256 KiB raw tiles. Paired read_word decodes both tiles.
shared_tables_v36.py: share exponent and phase/mantissa probability
tables across at most eight 256 KiB BF16 tiles; each field stream chooses
raw, zlib or shared rANS. Has a real bounded group directory with each
tile's offset/length/shape and source SHA. decode_from_file seeks to
the requested tile and reads only that payload plus tables/directory,
not other tiles. The reference encoder holds a bounded group in memory.
Current group format has an additional planned 16-byte global logical
address record per tile, charged to all baselines/candidates. Complete
model-wide index, Rust/NEON kernels and end-to-end timing not implemented.

Reproduction on the existing pinned receipt inventory and V35 report:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest test_shared_v36 test_tables_v36 -v
  python3 lab_v36.py
  python3 lab_tables_v36.py
  python3 lab_family_v36.py
Uses Python/NumPy and V35 local sibling source only. No weight downloads.
9/9 new tests passed. Includes all 65,536 BF16 bit patterns, reversible
binary predictors, context variants, independent seek-based tile read,
corruption/bounds and a correlated synthetic positive-control pair.

## Verified observations

Eight distinct original 256 KiB BF16 tiles: 1,048,576 words. Six are the
same V35 tiles and two additional layer-0 down-projection experts.
Independent V35 total 1,388,407 bytes (including planned index).
All four paired groups, all four modes: exact source bytes and bitwise
identical tested NumPy projections. Pair-wise cosine values approximately
0.01687 (PLE), -0.00077 (down 73/77), -0.00205 (gate/up 73/77), 0.00374
(down 81/85). Equal source-word fractions <0.1% in these pairs.
No paired group beat independent V35; retain V35. This is a small sample,
not proof all model expert matrices are uncorrelated.
Pair benchmark process VmHWM 46,072 KiB; no full-model RSS claim.

One common entropy model over all eight tiles:
  1,435,922 bytes, 10.95521545 bpp, 3.42227% larger than V35.
  All eight independent seek reads reconstructed exactly; counted
  bytes read 178,428–185,533 per requested tile in BytesIO, not disk I/O
  or native token latency. Reject this mixed-family group.

Separate probability tables by family, all exact source bytes:
 family             V35 bytes   V36 bytes   savings
 PLE (2 tiles)       345978      345783     0.05636%
 down (4 tiles)      694604      693417     0.17089%
 gate/up (2 tiles)   347825      347638     0.05376%
 Total             1388407     1386838     0.11300720898%
 Effective rate: 10.580734252929688 bits/word, including group directories,
 tables, stream framing, source digests and planned global index charge.
 Zero wrong words. This is a measured small improvement in exact sample
 storage, NOT evidence of 1 GB, native speed, intelligence parity, or
 a whole-model rate. The existing ~8.3 bpp lossy codec is smaller;
 V36 exact-bit lane remains independent and not admitted.

## Continuation

Read V34 and V35 design records and this policy before another chat
extends research. Preserve the running coverage writer and current
registry. Next: assess other layers and tensor families on stratified
original receipts; test bounded exponent-center normalization and
conditional coding against V36 family tables. Count transforms, seeds
and tables. Reject if cost grows, stop if RAM/thermal safety fails.
Only migrate after 100% exact source and independent archive/graph
verification, full generation tests and measured native speed/memory.
Never upload model weights, private logs or machine credentials.

