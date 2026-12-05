# SpiralDrive V34 — Convective Residual Flow (CRF)

Status: experimental, not admitted to production. 2026-12-06.
Read this record before extending the PocketVPS compression research in another chat.
The live pinned manifest and on-device audit remain authoritative for actual coverage.

## 1. Fixed research contract

Only Qwen/Qwen4-35B-A3B, revision 849378c8db0d4537b7c6731738147378729d8920.
Manifest SHA-256 a427076a16ab9e5daf3027c19bc8813dba6f1ebcde0b51402280ec938d02054c.
The inventory contains 1,466 tensors, 56,823,261,808 BF16 words and 35 I64
words: N=56,823,261,843 logical elements, 113,646,523,896 source bytes.
Keep all tensor addresses, shapes, dtypes, 40 text layers, PLE addresses, router,
expert IDs and other manifest regions; no expert deletion, smaller student,
fallback model, external weight oracle, cloud inference or hidden side information.
Target device RG406V, local execution on ordinary ARM64. Quantum-inspired
factorization is classical mathematics, not quantum hardware or free storage.

The research target is an independently decodable complete 1,000,000,000-byte
archive (decimal GB), including all model-specific predictors, seeds, coefficients,
codebooks, residuals, indexes, metadata, tokenizer and decoder dependencies.
A 100 MB global-overhead reserve is a planning assumption, not measured size.
Reserve at most 900 MB for weight tiles, including their local headers/indexes.
Do not claim a model is 1 GB by excluding any required side information.

## 2. Rate calculation first

B_total=1,000,000,000; b_total_max=8 B_total/N=0.14078741241753462 bit/element.
B_tiles=900,000,000; b_tiles_max=0.12670867117578116 bit/element.
Required source-to-total ratio = 113.646523896:1 (99.120078674% reduction).
Tentative tile allocation: routed MoE 400 MB (33,017,561,088 elements),
PLE n-gram 250 MB (20,480,458,752 elements), all other tensors 250 MB
(3,325,242,003 elements). Shared side data/global reserve 100 MB.
Approximate per-group effective rates: 0.09691812, 0.09765406, 0.60145998.
These are budgets, not achieved rates. All 35 I64 words must remain exact.

The complete byte ledger is B_total = B_global + sum over tiles of
(B_local_predictor + B_residual + B_header + B_index + B_padding).
Use actual serialized byte counts, not nominal bit widths or floating precision.
With 256 KiB maximum raw tile, 52-byte header and 16-byte index record,
the optimistic minimum of 433,529 tiles already costs 29,479,972 bytes
of header/index overhead; real tensor and row boundaries can increase this.
Global directories, tokenizer, code, model-specific dictionaries and caches on
disk must be counted separately. No hidden full-size data or growing math cache.

## 3. Information-theoretic boundary

No fixed reversible code can map all possible 113,646,523,896-byte inputs into
1,000,000,000 bytes: there are more possible inputs than distinct shorter codes.
A particular fixed model may have compressible structure, so this counting
argument does not prove impossibility for this model. It does forbid a universal
guarantee. A learned predictor, shared dictionary or seed is part of the code;
its bytes must be counted, including all model-dependent decoder state.
Marginal symbol entropy is a diagnostic, not a lower bound on compressibility
of a correlated tensor sequence. The exact conditional structure must be
measured and the decoded source bytes independently verified.

## 4. Convective Residual Flow: coupled prediction and exact feedback

Let u_i be the unsigned bit pattern of source word w_i (16-bit BF16 or
64-bit I64), and p_i=P_theta(address_i) be a deterministic predictor word.
The predictor can use already decoded local rows, a shared expert basis,
a tensor-train contraction, reversible integer transform or a stored prototype.
Its representation and deterministic rounding rules are fully included.

Exact residual:
    r_i = u_i XOR p_i
    decode_i = p_i XOR r_i
    decode_i = u_i   (word-for-word, independent of floating point rounding).

For a sequence of bit masks M_k:
    c_i,k = (u_i XOR p_i,k) AND M_k              # encoder
    p_i,k+1 = p_i,k XOR c_i,k                   # decoder with stored correction
    E_i,k = popcount(u_i XOR p_i,k)
    E_i,k+1 = E_i,k - popcount(c_i,k)
For disjoint masks whose union covers the complete word, E_i,K=0.
This is exact bit-error feedback, not proof of monotone absolute numeric error.
Unknown source bits cannot be inferred from a partial reconstruction alone.
The encoder needs the original source and every necessary correction is stored.

The name "convective" denotes alternating forward prediction and reverse
residual feedback, with local cross-block predictors; it is not a physical
convection law. The self-operating flow is a deterministic compression scheduler,
not an independent thinking process inside each weight.

For learned factors or phase transforms:
    P_theta(e,a) = round_to_source_word(
        [U_e Lambda_e V_c^T + sum_j C_j[z_e,j] + E_e] R_e A_e^-1 at address a)
    u_hat(e,a) = P_theta(e,a) XOR r(e,a)
All model-dependent coefficients, precision, rounding and side information count.
Low-rank approximation alone does not meet the exact gate.

Alternate steps (future implementation):
  A. Fit candidate theta using bounded source tiles and activation diagnostics.
  B. Compute exact XOR residuals against the original pinned words.
  C. Entropy-code residuals and serialize predictor, index, all metadata.
  D. Decode independently, verify source-byte SHA and zero wrong words.
  E. Retain only a measured byte improvement under RAM/time gates. Otherwise
     reject the candidate without changing production. Iterate bounded times.
The V34 reference implements a finite per-tile candidate selection, not the
future cross-expert optimization or a trained factorization.

Formally minimize S(theta,R)+lambda*T_decode under:
    coverage=1; every u_hat_i=u_i; S<=B_total;
    M_peak<=device_budget; no missing graph operators.
Rate, not an activation proxy, is the acceptance objective for exact coding.
D_X=tr((W_hat-W) H (W_hat-W)^T) with H=XX^T/n is a useful diagnostic.
Activation/logit/task equivalence is independently tested; even exact weight
bits do not prove correct graph execution. Approximate compression is a separate
research lane and cannot silently relax the current exact-word requirement.

## 5. Bounded decoding and arithmetic

Partition into independently indexed tiles, max raw payload 262,144 bytes.
Decode and verify one tile; address lookup returns exact original word bits.
For BF16 projection, expand only the current tile to FP32 (at most 524,288 bytes)
and execute y_rows = W_tile @ x. Release scratch before the next tile.
A future native fused kernel must preserve reference accumulation and rounding.
No decoded full-model file, unbounded cache, or full-matrix materialization.
For PLE, use the original address lookup and decode only the required tile.
For MoE, use the original router and selected experts; inactive expert weights
still exist in the archive. Use exact I64 for address metadata.

Memory ledger:
    M_peak = M_runtime + M_hot + M_input + M_KV/GDN + M_output
             + sum_workers(M_encoded_tile + M_decoded_tile + M_scratch)
Set bounded scratch/cache budgets and measure actual RSS/high-water marks.
The Python reference has bounded tile input/output, not a proved native
scratch bound or a production speed result. Do not confuse RAM with archive size.

## 6. Reference implementation and observations

The SCF34 reference tests raw, zlib, shuffled bytes, preceding-row XOR,
per-column bit-majority prototype XOR, and bit-plane coding. It chooses the
shortest actual serialized candidate, including predictor bytes, a 52-byte
header and planned 16-byte index record. Source SHA-256 in every header
rejects incorrect reconstructed bits. Raw fallback bounds encoded payload
length, but its header/index still add overhead; do not call it zero expansion.
A true random-access archive index, native Rust and streaming whole-model
reader remain future work; read_word() currently addresses one tile.

Run: python3 -m unittest test_convective_v34 -v
Run local sample receipt benchmark: python3 -u lab_v34.py
Python/NumPy reference, single worker, no downloads or cloud inference.
6/6 tests passed: exhaustive 65,536 BF16 bit patterns, I64, per-word feedback,
all six decoder modes, corruption/bounds, exact sampled matrix projection.
Six verified original BF16 tiles, 786,432 elements total:
  PLE4 11.30798 bpp, PLE5 11.31342 bpp;
  layer0 expert73 down 11.46918, expert77 down 11.48273;
  expert73 gate_up 11.50305, expert77 gate_up 11.46362.
Total 1,122,959 bytes including 6 planned index records, 11.42332967 bpp,
zero wrong words and bitwise identical sampled FP32 projection output.
Encoding about 0.137–0.144 s and tile decoding about 0.004–0.010 s in
this isolated sample. Process VmHWM 39,328 KiB; not native-kernel RSS.
Effective sample rate is ~90.15 times the reserved weight budget rate.
Do NOT extrapolate this limited sample to a proved full-model compression rate.
The 1 GB goal has NOT passed. No candidate replaced the active codec.

Earlier counterexamples:
V31 tested 24 vector codebook configurations on 524,288 original values:
0 passed the existing numerical gate. V33 four-expert binary factors at
0.09619 bpp had ~97.96% relative weight error. A PLE TT rank-8 example at
0.078613 bpp had ~98.79% relative error. Those are approximate candidates,
not exact encodings. Storing exact residuals can remove the error only if
their full size is counted; not a proof of ultra-low-rate compression.

## 7. Continuation and promotion policy

Keep coverage writer V21 and current LCQPK12/LCQEX18 registry unchanged
while V34 is isolated. Existing coverage denotes verified address coverage,
not bitwise original BF16 equality. Never relabel the existing lossy capsules
as lossless. Use pinned original BF16 receipts or re-fetch verified source
for exact experiments; the lost low bits cannot be recovered from lossy capsules
alone. Do not launch duplicate writers, overwrite working capsules or download
a full BF16 copy just for a trial. Preserve thermal/RAM/disk safety.
Next experiment: compare real entropy-coded predictor+exact residual byte
cost with exact baselines on larger stratified tiles, test conditional entropy
and cross-expert redundancy; stage Rust tile indexing only if measured useful.
Target 1 GB is a research goal, not a promised milestone.

Promotion requires 100% address/dtype/shape coverage, byte-for-byte source
verification across all tensors, complete independent archive byte ledger,
native random-access/fused-kernel tests, independent original-model 40-layer
and full generation parity, held-out quality evaluation, memory/thermal
checks, and atomic reversible migration. Never activate from unit tests alone.
No new model/fallback, cloud inference or weights uploaded to GitHub.

