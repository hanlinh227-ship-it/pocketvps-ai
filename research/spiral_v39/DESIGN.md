# SpiralDrive V39 — KiB-scale incremental learning

2026-12-06. Experimental continuation of V38.
User clarification: the model is allowed to grow after training, but the
increment per training session should be measured in KB, not MB or GB.
The 1,000,000,000-byte self-contained base-model compression goal remains
a research target, not an achieved archive size. Account separately for
the base archive and all later learned increments; the total may exceed
1 GB by the cumulative approved increments. Do not imply unlimited
learning at a fixed information capacity.

## Policy and mathematical design

Try consolidation/retraining within existing reserved state first (V37/V38).
When a new compatible direction cannot fit existing rank, allow a compact
rank-one increment:
 W_t = W_0 + sum_{j=1}^t a_j b_j^T,
 y = W_0 x + sum_j a_j (b_j^T x).
The pinned original BF16 base is immutable. Adapted inference is NOT
bitwise equal to unadapted inference. No full W_t materialization.
Fit a rank-one correction to the observed residual using a leading
eigenvector of a small batch Gram matrix and bounded least squares.
Quantize each factor separately (one FP32 scale per vector at INT4/INT8;
FP16 otherwise). Choose the lowest precision passing decoded validation.
Validation ratio MSE(updated,target)/MSE(base,target) <= 0.01 on each
anchor group, and increase <= 0.005 on previous anchors.
Reject incompatible targets or a candidate exceeding its byte budget.
These are synthetic experiment thresholds, not guarantees of intelligence.

Proposed research budget per admitted session: one 4096-byte page,
including all metadata and padding. For this single-matrix bank:
 117-byte header = magic, generation, matrix shape, precision, payload
 length, pinned original receipt SHA-256, previous page SHA-256,
 payload SHA-256.
 INT4 payload = 8+ceil(m/2)+ceil(n/2).
 INT8 payload = 8+m+n.
 FP16 payload = 2(m+n).
 A 2048x512 expert can fit INT8 at 2685 serialized bytes before padding.
 A single matrix bank has a fixed 256-page experimental limit (1 MiB);
 this is a lab safety bound, not a user-specified lifetime cap.
 Each accepted update adds 4 KiB logically; report actual filesystem
 allocated bytes as well, not merely payload length.
 Future global bank must count routing/tensor IDs, indexes, metadata,
 anchor records and rollback storage too. Never conceal added model
 weights or persist unbounded optimizer/data histories.
 At the bank limit, consolidate and independently validate or reject
 further writes pending an explicit larger budget. No automatic deletion
 or approximation of the original base.

## Implementation

micro_v39.py supports page encoding/decoding, source and chain hashes,
bounded shape/generation checks, fixed page size, advisory locking,
append/read-back verification and ordinary write-error rollback.
It rejects invalid or partial tails rather than silently accepting them.
A process/power failure may leave a bad tail; automatic crash recovery
and production integration are NOT proven.
The entire experimental bank is capped at 256 pages. This bounds scan
and factor memory but compute cost still grows with rank; consolidation
is necessary before practical large-scale use.
No persistent optimizer history or per-epoch checkpoint is appended.
No general multi-matrix router or whole-model training implementation yet.

## Reproducible result

Source: verified full 2048x512 original BF16 layer-0 expert 73 down
projection (1,048,576 weights, 2,097,152 source bytes).
Four compatible synthetic rank-one tasks with orthogonal input directions.
Training 4*64=256 examples, separate validation 4*32=128 and held-out
4*48=192, plus 64 mixed-direction held-out examples.
3 unit tests passed. Four accepted sessions each INT8:
 2685 serialized bytes and 4096 logical/allocated growth bytes.
 Four pages total 16384 logical and allocated bytes.
 INT4 candidates were rejected by the validation threshold.
 Final worst individual held-out error ratio = 8.499304762842001e-5;
 mixed held-out ratio = 7.533454977195375e-5 (relative to the unadapted
 projection's error on these synthetic targets).
 Conflicting fifth update rejected; bank bytes unchanged.
 Original receipt bytes unchanged; process VmHWM 46100 KiB.
This is learning on an original expert matrix with synthetic targets,
not actual language-model training or a no-forgetting proof.
Current reference validation arrays are temporary; production persistent
anchors and model-wide addresses must be budgeted before admission.
No model-specific payload or source weights are committed to GitHub.
The production codec and coverage writer remain unchanged.

Run with Python/NumPy and existing verified receipts:
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest test_micro_v39 -v
 python3 lab_v39.py

Next: bounded multi-tensor routing, compact page consolidation, actual
activation/task validation and time/RAM accounting; keep the verified
coverage and final base-model readiness gate independent.

