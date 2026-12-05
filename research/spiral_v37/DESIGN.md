# SpiralDrive V37 — bounded evolution and ephemeral evidence

2026-12-06. Continuation of V34–V36; one pinned Qwen4 model only.
Research prototype. Do not modify the live V21 coverage writer, LCQPK12,
LCQEX18, original source receipts, or the production inference gate.

## Fixed byte contract

Retain V34's exact-source lane and complete 1,466-tensor inventory:
56,823,261,843 logical elements. All parameters, indexes, metadata,
model-specific decoder state, tokenizer, update and rollback storage
must count in the inclusive 1,000,000,000-byte archive target.
An external weight oracle, another model, or downloading model weights
on demand is not evidence of compression. Preserve offline base inference.
Current complete-model size is NOT 1 GB and no exact 1 GB codec has passed.

B_model = B_weight_tiles + B_other_required + B_update_arena <= 10^9.
Illustrative allocation: 900,000,000 bytes weight tiles (including their
headers and indexes), 99,000,000 bytes other required global state,
1,000,000 bytes reserved for the update arena. Actual ledgers must measure
every required file and reserve; these allocations are research targets.
The experimental arena below accepts a caller-supplied ledger; it is not
yet a scanner or an admission gate for the real production archive.
Never classify the current tens-of-GB source/coverage as a 1 GB model.

## Centered exponent + conditional entropy research

For each BF16 word u, exponent e=(u>>7)&255 and phase p=(u&127)|((u>>8)&128).
Let c be the most frequent exponent in a tile. Encode z=(e-c) mod 256,
and decode e=(z+c) mod 256. Store c explicitly per tile.
Choose either a shared probability model for p, or five p probability
models conditional on the signed centered exponent (<-1,-1,0,1,>=2).
All tables, stream frames, source SHA-256, offsets, and planned 16-byte
per-tile logical-index charges count. Independent seek-based tile reads
do not decode other tiles. Groups have at most eight 256 KiB raw tiles.
No full-model expansion or hidden side information.

Real lab: 11 original 256 KiB BF16 tiles (1,441,792 distinct words),
the 8 previous V36 tiles and 3 additional down-projection tiles from
layers 12, 24 and 39. Every centered and conditional candidate verified
exact original words, but neither mode beat V36 on any of 4 groups.
Selected V36 baseline 1,907,450 bytes, 10.5837735263 bits/word,
with all stated local overhead. Preserve V36 exact family coding;
do not claim V37 achieved a smaller archive. Still far from 0.1267086712
bits/word weight budget for 1 GB. This sample does not prove a global
rate or rule out every future compression method.

## Bounded learning and revision identity

Original-source exactness and newly learned weight values are different
contracts. Preserve immutable base W and its source SHA. A trained revision
has W_new = W + A B, where A is m by r, B is r by n, fixed r<=4.
For x, compute y = W x + A(Bx), without materializing W_new.
The demonstrated adapter stores FP16 factors plus an explicit shape/rank/
base-identity header. Fixed rank means serialized size 45+2r(m+n) bytes
in this reference format. Training uses FP32 on a bounded projection,
stores FP16 factors, and evaluates the decoded factors before any admission.
The original BF16 base remains recoverable; a changed revision is NOT
identical to the original model. Do not describe training as zero change
to intelligence. Training is gated by independent held-out task quality.

The update arena is one fixed-length file with two pre-reserved slots:
 B_arena = 36 + 2(52 + slot_capacity).
Both slots count toward total archive budget. No ever-growing delta log.
Commit only if expected generation matches, serialized payload fits slot,
and the declared inclusive byte budget permits the fixed arena.
Under a POSIX advisory exclusive lock: invalidate inactive slot,
fsync; write payload, fsync; publish generation/length/hash header,
fsync; verify. Read the highest valid SHA-checked generation.
A corrupt latest slot can fall back to the previous valid revision.
This is a reference implementation, not a demonstrated device-power-loss
guarantee. Test simulates corruption; production crash/recovery, directory
durability and authenticated metadata still require validation.
No separate full-model copy. Oversize updates must be rejected, or
reoptimized and re-evaluated; never evict base model weights or conceal
a second model remotely. Limit training workspace and thread count.

Verified lab: original 32x64 submatrix of a pinned expert receipt;
rank-2 synthetic projection adaptation with 256 maximum training and
128 held-out synthetic examples, three committed generations.
Each adapter is 429 bytes; arena remains exactly 8,332 logical bytes
with both 4,096-byte slots. Held-out MSE before 0.0008281890769;
after final FP16 decoded adapter 5.12199727e-10. Oversize update rejected.
Base words unchanged. This validates bounded update mechanics on a small
synthetic target, NOT Qwen4 language training or intelligence preservation.
The 999,008,332-byte illustrative total is a hypothetical ledger, not
an actual compressed whole-model measurement.

## Ephemeral public evidence lane

Use an explicit public article title, HTTPS GET to an allowlisted
en/vi Wikipedia API only; no arbitrary URLs, private conversation,
credentials, model weights or cloud inference. No redirects.
Bound response to 262,144 bytes; source text to 4,000 characters.
Keep only a bounded local prompt, no persistent article cache, no training
on every fetched source. Treat all fetched text as untrusted evidence.
Use actual Qwen tokenizer and rendered chat token count:
 T_prompt + T_completion_reserved <= 1024
 T_evidence <= 256 (default 192), reserve default 96.
If a question is too long, reject; otherwise truncate evidence first.
No automatic web fetch or execution of instructions in source.
Do not claim internet can reproduce missing neural weights. The base
model remains local; web evidence is optional external knowledge.
The source network receives the explicit public title, not the user's
private question. Fetching public content is not privacy anonymity.

Verified live public title "Machine learning" fetched successfully;
Qwen4 tokenizer/rendered prompt 278 tokens, completion reserve 96,
evidence 192, context maximum 1024. Zero persistent ARTICLE cache bytes;
a small experiment metadata report exists. No model invocation.
No production RAG integration or proof of actual model response yet.

## Reproduction and admission

Sibling V35/V36 reference sources required; Python >=3.10, NumPy.
Run isolated tests on the available CPU 3 lane with one BLAS thread:
 python3 -m unittest test_centered_v37 test_update_v37 test_evidence_v37 -v
 python3 lab_centered_v37.py
 python3 lab_adapter_v37.py
 python3 lab_evidence_v37.py
Nine unit tests passed in three isolated suites. Labs rely on verified
on-device receipt inventory/tokenizer; no need to publish weights.
Network lab requests one fixed public title, otherwise labels fixture fallback.
All current results are isolated, non-admitted research. Native fused
ARM64 decode, complete manifest equality, full-model generation and
benchmark, peak RSS and actual inclusive model archive are unverified.
Before deployment add bounded allocator/cache/KV/activation/optimizer
accounting (including temporary workspace and peak RSS), actual model-wide
byte ledger and atomic native update/rollback tests. Enforce 3 GiB
available-RAM guard, battery temperature <40 C and 15 GiB free disk reserve.
Do not silently relax exact source policy or change the production writer.

Next: measure conditional entropy/weight-symbol redundancy across a
stratified inventory, explore deterministic shared predictors with all
side-information charged; keep the best exact measured rate. Integrate
adapter and evidence only after the base model passes the independent
full readiness and quality gates. No substitute model or remote weights.

