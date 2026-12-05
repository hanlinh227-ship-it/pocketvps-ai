# Mathematical Design — Qwen4 Compression and Direct Execution

## 1. Objective

The target is the complete Qwen4-35B-A3B model on RG406V. Select a compressed representation that minimizes storage and memory cost subject to structural coverage and Qwen4 reference-quality constraints.

\[
\min_{\{b_i,\phi_i\}} S(\{b_i,\phi_i\})
\]

subject to:

\[
C_{\mathrm{tensor}}=1,\quad C_{\mathrm{element}}=1,
\]

\[
D_{\mathrm{layer}}\le\epsilon_{\mathrm{layer}},
\quad
D_{\mathrm{logits}}\le\epsilon_{\mathrm{logits}},
\quad
\Delta Q_{\mathrm{tasks}}\le\epsilon_{\mathrm{tasks}},
\]

\[
M_{\mathrm{weights,hot}}+M_{\mathrm{PLE,hot}}+
M_{\mathrm{QSA,KV}}+M_{\mathrm{GDN,state}}+
M_{\mathrm{activations}}+M_{\mathrm{runtime}}+M_{\mathrm{reserve}}
\le M_{\mathrm{available}}.
\]

Here b_i is the precision of tensor/block i and phi_i is its encoding profile. Thresholds must be measured and declared before final evaluation.

## 2. Quantization and storage

For N values at b bits per value, the ideal packed payload is:

\[
S_{\mathrm{payload}}\approx\frac{Nb}{8}\;\text{bytes}.
\]

Actual storage includes scales, zero-points, block headers, alignment, indexes, hashes and tensors retained at higher precision:

\[
S_{\mathrm{actual}}=
S_{\mathrm{payload}}+S_{\mathrm{scales}}+
S_{\mathrm{index}}+S_{\mathrm{metadata}}+
S_{\mathrm{high\ precision}}.
\]

Compression ratio:

\[
R=\frac{S_{\mathrm{source}}}{S_{\mathrm{compressed}}},
\qquad
\mathrm{reduction}=1-\frac{S_{\mathrm{compressed}}}{S_{\mathrm{source}}}.
\]

Always report actual file bytes, not only theoretical bits per weight.

## 3. Group-wise affine quantization

For group g with scale s_g and zero point z_g:

\[
q_i=\operatorname{clip}\left(
\operatorname{round}(w_i/s_g)+z_g,
q_{\min},q_{\max}
\right),
\]

\[
\hat w_i=s_g(q_i-z_g).
\]

Group size controls the trade-off between scale metadata, local dynamic range and quantization error. The exact LCQPK12/LCQEX18 formula must be taken from the real encoder implementation; this generic equation is a baseline, not a claim about those internal formats.

## 4. Activation-weighted distortion

For a linear layer Y=XW and quantized weights W_hat:

\[
\Delta W=\hat W-W,
\]

\[
D_X=\frac{1}{n}\|X\Delta W\|_F^2
=\operatorname{tr}(\Delta W^TC_X\Delta W),
\quad C_X=\frac{X^TX}{n}.
\]

This measures the effect of weight error on layer outputs under calibration activations. It is more useful than weight-only MSE, but still requires held-out task evaluation.

## 5. Sensitivity-aware bit allocation

Let D_i(b) be measured activation-weighted distortion for tensor group i at bit width b. Allocate bits by minimizing:

\[
\min_{\{b_i\}}\sum_i\lambda_iN_iD_i(b_i)
\]

subject to:

\[
\sum_iS_i(b_i)\le B_W.
\]

The marginal value of adding precision is:

\[
\rho_i=
\frac{\lambda_iN_i[D_i(b)-D_i(b+\Delta b)]}
{S_i(b+\Delta b)-S_i(b)}.
\]

High-sensitivity tensors receive more bits when the measured quality improvement per additional byte is high. For Qwen4, the public Q4 reference provides a starting policy: retain hc_*, ssm_beta, ssm_alpha and ple_conv1d at BF16 and use Q5_0 for the per-layer token embedding tensor. PocketVPS must validate this policy on its own reference and runtime.

## 6. Output and distribution fidelity

Layer relative error:

\[
e_l=\frac{\|Y_l^{\mathrm{ref}}-Y_l^{\mathrm{compressed}}\|_2}
{\|Y_l^{\mathrm{ref}}\|_2+\epsilon}.
\]

Logit distribution divergence:

\[
D_{KL}(P_{\mathrm{ref}}\|P_{\mathrm{compressed}})
=\sum_jP_{\mathrm{ref},j}
\log\frac{P_{\mathrm{ref},j}}{P_{\mathrm{compressed},j}}.
\]

Top-1 agreement:

\[
A_{\mathrm{top1}}=
\frac{1}{T}\sum_{t=1}^{T}
\mathbf{1}\left[
\arg\max P_{\mathrm{ref},t}
=
\arg\max P_{\mathrm{compressed},t}
\right].
\]

Zero tensor reconstruction error is not required for useful quantization; however, any claimed quality preservation must be supported by layer, logits and task-level tests. A small KL on a few tokens is not a proof of equal reasoning ability.

## 7. Full inventory coverage

\[
C_{\mathrm{tensor}}=
\frac{N_{\mathrm{represented\ tensors}}}
{N_{\mathrm{source\ tensors}}},
\qquad
C_{\mathrm{element}}=
\frac{N_{\mathrm{represented\ logical\ elements}}}
{N_{\mathrm{source\ logical\ elements}}}.
\]

The project source inventory is 1,466 tensors and 56,823,261,843 logical elements. Both coverage measures must reach 1.0. Coverage is a structural property and must not be presented as a quality score.

## 8. Qwen4 memory model

For QSA KV cache:

\[
M_{\mathrm{QSA,KV}}=
2L_{\mathrm{QSA}}TH_{KV}d_hBs,
\]

where L_QSA is the number of QSA layers, T is cached sequence length, H_KV is the KV-head count, d_h is head dimension, B is batch size and s is bytes per cache element.

GDN uses recurrent state rather than a conventional per-token full KV cache for each GDN layer. Its state size and precision must be measured from the actual implementation.

For MoE, the hot expert cache is bounded:

\[
\sum_{e\in\mathcal{C}}S_e\le B_{\mathrm{expert-cache}}.
\]

All expert weights remain on storage; only the currently selected experts are resident.

Total memory:

\[
M_{\mathrm{total}}=
M_{\mathrm{hot\ weights}}+M_{\mathrm{PLE,hot}}+
M_{\mathrm{QSA,KV}}+M_{\mathrm{GDN,state}}+
M_{\mathrm{activations}}+M_{\mathrm{runtime}}+M_{\mathrm{reserve}}.
\]

## 9. Direct block execution

For input blocks I_k:

\[
Y=XW\approx\sum_kX_{[:,I_k]}\hat W_{[I_k,:]}.
\]

LCQE must read, verify and execute a bounded block, not expand the complete W matrix. Measure storage page-in, decode, kernel and accumulation time separately.

## 10. Compression quality objective

The practical target is:

\[
\min S_{\mathrm{compressed}}
\]

subject to:
- complete tensor and expert coverage;
- decoder correctness;
- all 40 layers executing;
- reference-level reasoning/coding/Vietnamese/English quality within declared tolerances;
- RG406V memory, thermal and latency constraints.

“Zero intelligence loss” is an objective to test, not a property that can be guaranteed by a compression formula alone.
