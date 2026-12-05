# SpiralDrive V38 — constant-capacity continual learning

2026-12-06. Isolated research continuation of V37.
Preserve the V34 exact original-source archive contract and pinned Qwen4-only
target. The immutable BF16 base is not modified. A trained revision is not
bitwise equal to the original model, even if the original base is recoverable.
The 1,000,000,000-byte inclusive model target remains unachieved.
All persistent learned coefficients, training state, metadata, validation
anchors and rollback reserves must be accounted for. No remote weight oracle,
hidden auxiliary model or growing adapter collection.

## Fixed-rank model and sufficient statistics

For a bounded linear projection, W_t=W_0+A_t B, with W_0 in R^(m x n),
B in R^(r x n), A in R^(m x r), r<=4. Obtain B from the leading right
singular vectors of a least-squares correction on separate calibration
examples. Quantize B to INT8 with one FP32 scale per row and freeze it.
Inference y=W_0 x+A_t(Bx); no full updated matrix needs to be materialized.

For input x_i, target y_i, h_i=B x_i, d_i=y_i-W_0 x_i.
For N examples the sufficient statistics are
 C_N=(1/N) sum_i h_i h_i^T,
 D_N=(1/N) sum_i h_i d_i^T.
For a new batch of k examples:
 C_next=N/(N+k) C_N + (H^T H)/(N+k),
 D_next=N/(N+k) D_N + (H^T Delta)/(N+k).
 H and Delta are row-oriented batch matrices of h and d.
 A_next=[(C_next+lambda I)^(-1) D_next]^T, lambda=1e-6.
Use a linear solve, not explicit matrix inverse. Normalization avoids
growing moment magnitude. Accumulate and solve in FP64; serialize moments
as FP64 or rounded FP32. Only  r*r+r*m moments are stored; no growing
training-example or optimizer-history file. Batch<=512, m,n<=512, r<=4,
total accepted examples<=1,000,000 in this reference. Stop at count cap.
Changing the frozen basis invalidates these moments; do not reuse them
with another B. This is bounded regression, not full neural backpropagation.

## Size accounting and update admission

CLR38/CLF38 state record:
 54-byte header (shape/rank/mode/count/base SHA-256),
 r*n bytes INT8 basis + 4*r bytes basis scales,
 moment_bytes = f*(r*r+r*m), f=8 or 4,
 A_bytes = 4*r+ceil(m*r/2) for INT4, 4*r+m*r for INT8,
 or 2*m*r for FP16.
INT4 uses nibbles 0..14 for -7..7; unused nibble validated. INT8 uses
-127..127; scales positive finite. Check exact shapes, source identity,
finite values, symmetric PSD C; reject invalid states. Compact FP32 moment
rounding can be rejected if it violates these checks. No claim of exact
moment arithmetic. Choose smallest actual serialized A precision passing
decoded-adapter validation.

For every accepted task anchor, measure MSE(updated,target)/MSE(base,target).
Reference acceptance: ratio<=0.01 and prior validation ratio increase<=0.005.
These thresholds are experiment choices, not universal language-model
quality guarantees. Test up to eight validation groups. Reject conflicting
or excessive updates before commit; old state remains intact. Use distinct
held-out data for final evaluation, not for mode selection.

Reuse V37 fixed-length two-slot arena. The compact lab preallocates the
entire file with posix_fallocate and fsync, rejects unsupported reservation,
checks st_size and st_blocks*512 against the initial allocation each commit.
Both slots count. Filesystem overhead beyond the file allocation and actual
power-loss recovery still require device validation. A fixed logical file
size alone does not prove fixed disk allocation.
No persistent per-update weight snapshot. No full-copy training workflow.
Global inclusive ledger must be independently verified for a full model.
For the proposed 1 MB update reserve, the V37 logical two-slot formula
140+2*slot allows at most 499930 bytes per slot before filesystem rounding,
directory/index overhead or other allocations. This is a planning bound,
not a measured Qwen4-wide capacity. The lab uses 4096-byte slots.

## Reproducible observations

Source: a verified 32x64 BF16 submatrix from layer-0 expert 73 down_proj,
pinned source receipt and source SHA checked. A rank-4 synthetic teacher
generates compatible linear tasks in four feature directions. The learned
basis uses 128 distinct calibration examples from the same synthetic
teacher; validation 4*64, held-out 4*128, training 20*64=1280 examples.
Training batches cover one direction at a time. No real Qwen4 language
training, no deployment, no full-model intelligence claim.

7 unit tests passed across continual and compact suites. Two identical
20-generation lab runs: FP64 moments versus compact FP32 moments.
 INT4 selected for generations 1–2; INT8 for generations 3–20.
 Final FP64 state: 1622 bytes (1152-byte moments).
 Final FP32 state: 1046 bytes (576-byte moments), 35.51171393% smaller.
 Both slots reserved: 8332 logical bytes. Compact run: 12288 bytes file
 allocation at start and after every commit. Process VmHWM 34528 KiB.
 Compact final held-out error ratios:
 [2.8257667911e-5,2.2279326569e-5,2.9591665500e-5,1.9201385694e-5].
 Worst ratio ~0.002959% of the original projection MSE.
 Last-batch-only comparison, with the same frozen basis but unquantized A:
 [~1,~1,~1,6.8671e-13], demonstrating forgetting in this constructed case.
 Deliberately incompatible target for an already learned direction was
 rejected; committed generation and payload unchanged. Source base unchanged.
 No cumulative replay dataset is stored in the arena. Lab validation and
 held-out arrays are bounded temporary synthetic data, not a demonstration
 of production anchor storage. Any required persistent anchor data must
 count toward the model budget.

## Next gate and limits

Fixed rank limits the learnable subspace. Arbitrarily many incompatible
tasks cannot be memorized at unchanged finite storage without loss.
For knowledge outside the subspace, test bounded basis replacement or
fixed-rank consolidation and independently verify retained tasks, otherwise
reject. External evidence may provide fresh facts without changing weights,
but cannot substitute for absent base weights. Keep V37 ephemeral evidence
lane separate. No learning on private prompts by default.

Run from this directory with sibling V37 source, Python >=3.10 and NumPy:
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest test_continual_v38 test_compact_v38 -v
 python3 lab_v38.py
 python3 lab_compact_v38.py
Both labs require the verified local BF16 receipt inventory; no downloads.
Reserve/commit is exercised on temporary research files only. The production
coverage writer and inference gate remain untouched. Native implementation,
real multi-layer activation capture, task evaluation, real archive/RAM
ledger, whole-model training and full base-model acceptance remain blockers.

