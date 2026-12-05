# SpiralDrive V35 — Quantum Matrix Flow (QMF)

2026-12-06. Experimental continuation of V34 Convective Residual Flow.
Only the pinned Qwen/Qwen4-35B-A3B target. Read ../spiral_v34/DESIGN.md first.
No production changes, no new model, no cloud inference or external weight oracle.
The 1 GB inclusive archive budget and exact-word constraint remain unchanged.
The word "quantum" here means classical quantum-inspired matrix arithmetic,
not a physical quantum computer, quantum speedup, or information-limit bypass.

## Mathematical representation

A BF16 source word u in [0,65535] is split reversibly into
 e=(u>>7)&255, m=u&127, s=(u>>15)&1, p=(s<<7)|m.
 u=(e<<7)|(p&127)|((p&128)<<8).
All bits, including noncanonical patterns and signed zero, are retained.
Reshape these words/fields as independently bounded matrices; never claim
that re-indexing weights alone reduces information content.

Tested field-matrix transformations:
- CNOT-inspired binary linear butterfly T=[[1,0],[1,1]] over GF(2).
  (a,b)->(a,a XOR b). Each stage is self-inverse, invert stages in reverse order.
- Modular Haar lifting on Z/256Z. d=(b-a) mod 256; let d_s be its signed
  representative in [-128,127]. t=(a+floor(d_s/2)) mod 256.
  a=(t-floor(d_s/2)) mod 256; b=(a+d) mod 256. No bit-width growth.
- Integer H16=H2 tensor-product four times; H2=[[1,1],[1,-1]].
  H16^2=16I. Predict exponent blocks from DC or DC+strongest AC; store
  coefficient bytes and all XOR correction bits. These are exact predictors
  plus residual, not exact sparse representations without the residual.

Encode each byte stream independently with the shortest of raw, zlib,
or static rANS, counting table metadata. rANS total F=4096, frequencies
f>0 for observed symbols, cumulative c. After byte renormalization:
 x' = floor(x/f)*F + (x mod f) + c.
 Decode slot=x' mod F, symbol from cumulative interval, x=f*floor(x'/F)+slot-c.
 Exact end state, stream length, bounded output length and source SHA required.
 The normalized frequency table is stored; no hidden decoder statistics.

Real-weight spectral lane: classical normalized Walsh-Hadamard
 Q=H256/16 (H256=H2 tensor-product eight times), Q^T Q=I.
 On each 256-weight block w, a=Qw. Store the largest k coefficient indices
 and FP16 coefficients, set other coefficients to zero. Prediction
 p=BF16_RNE(Q a_sparse) expressed as its original 16-bit word pattern.
 Exact output: u_hat=p XOR r, r=u XOR p.
 All coefficient indices, values, entropy frames, header and residual count.
 Finite-source reference only; deterministic ARM native parity remains untested.
 Nominal coefficient-only rate =24k/256=0.09375k bits/weight, not total rate.
 The full archive must satisfy the V34 byte ledger and zero wrong words.
 Pure approximation and exact compression must be reported separately.

## Reproducible scope

matrix_codec_v35.py: bounded 256 KiB raw tile; seven candidate modes,
52-byte header, 16-byte planned index charge. No true model-wide index yet.
spectral_codec_v35.py: separate experimental H256 predictor with complete
serialized residual; rank k in {1,2,4}; expanded candidates are measurable,
not approved. FP32 scratch is bounded by tile, not a demonstrated native
memory bound. Never store the entire decoded model.
lab_v35.py: six original source tile addresses exactly match V34;
requires V34 and local verified BF16 receipts, no downloading.
lab_spectral_v35.py: two of those same tiles, six spectral candidates.
test_matrix_v35.py and test_spectral_v35.py: seven plus four tests passed.
Run in the V35 directory with Python >=3.10, NumPy and standard library:
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest test_matrix_v35 test_spectral_v35 -v
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 lab_v35.py
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 lab_spectral_v35.py
The labs assume the existing pinned on-device receipt inventory and reports.
Do not publish model weights, local receipt contents or private logs.

## Observations on verified original BF16 samples

Six same-size original V34 tiles: 786,432 distinct BF16 words, raw
1,572,864 bytes. V34 1,122,959 bytes incl planned indexes (11.42332967 bpp).
V35 1,040,953 bytes incl planned indexes (10.58912150 bpp), 7.30267089%
less than V34, 0 wrong words; three real-weight tile projections each
matched the same uncompressed NumPy reference bitwise.
Process VmHWM 42,268 KiB in this bounded reference benchmark.
Each tile selected direct field splitting with entropy coding, not CNOT,
Haar or spectral transforms. Do not attribute the measured byte savings
to quantum computation. Every transformation has a reversible test.
Exponent marginal entropy ~2.547–2.634 bits/weight; combined sign+mantissa
marginal entropy ~7.969–7.971. Marginal/empirical conditional entropy is
a diagnostic, not a global impossibility proof. Near-random residual bits
are a severe obstacle to the 0.1267086712-bit weight-tile budget.

Real H256 sparse predictors (exact same PLE4 and expert73 down tiles):
 group k | nominal predictor bpp | approximate relative weight error | full exact bpp
 PLE4 1  | 0.09375 | 0.98152 | 10.64886
 PLE4 2  | 0.18750 | 0.96650 | 11.95398
 PLE4 4  | 0.37500 | 0.94044 | 11.94183
 expert 1 | 0.09375 | 0.98081 | 10.71881
 expert 2 | 0.18750 | 0.96548 | 12.01526
 expert 4 | 0.37500 | 0.93928 | 11.91870
All six corrected candidates recovered exact source bytes; coefficient-only
values were grossly approximate and cannot be admitted. Full exact bytes
were larger than the respective V35 direct split baseline.
No full-model or intelligence parity result. No native runtime speed claim.
No claim that a weight has individual intelligence: knowledge is distributed
through the model; exact bits preserve the source weights, and graph/runtime
execution and task behavior must still be independently validated.

## Next research gates

Continue existing coverage independently. V35 does NOT replace LCQPK12,
LCQEX18 or the production Rust kernel; current coverage is address coverage,
not original bitwise equality. Keep 1 GB as a research goal rather than a
promised outcome. Compare conditional cross-expert predictor entropy on
stratified original tiles, then count real entropy tables and residuals.
Any future shared basis must amortize all coefficients and dependencies,
support bounded address reads, and outperform measured exact baselines.
Separate approximate experiments from exact admission. No silent relaxation
of zero wrong words, original tensor inventory, or full archive byte ledger.
Require full independent source and graph parity, RAM and speed verification
and reversible atomic migration before changing production.

