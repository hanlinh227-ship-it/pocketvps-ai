# Advanced Tensor Transformations

This document extends the baseline group-wise quantization design. Every method here is an experiment until it is implemented for a supported tensor layout and passes coverage, quality, speed and memory tests.

## 1. Orthogonal channel rotation

For a linear layer \(Y=XW\), choose an orthogonal matrix \(R\) such that \(R^TR=I\):

\[
Y=XW=(XR)(R^TW).
\]

The full-precision output is unchanged by the transform. A rotation can redistribute concentrated channel outliers before quantization, potentially making a low-bit representation more uniform. The quantized output is

\[
\hat Y=(XR)Q(R^TW),
\]

where \(Q(\cdot)\) is the quantizer. The remaining error is

\[
E_R=\|XW-(XR)Q(R^TW)\|_F^2.
\]

Candidate rotations include structured Hadamard-like transforms when dimensions and backend kernels support them. The transform is useful only if its application can be fused or amortized; a separate dense rotation at every token can cost more than it saves.

## 2. Codebook and vector quantization

Instead of assigning an independent scalar code to every weight, group a vector \(v_i\) and select the nearest codebook entry:

\[
a(i)=\arg\min_{k\in\{1,\ldots,K\}}\|v_i-c_k\|_2^2,
\qquad
\hat v_i=c_{a(i)}.
\]

If each index requires \(\lceil\log_2 K\rceil\) bits, the approximate storage is

\[
S\approx N_v\lceil\log_2K\rceil/8+K d c,
\]

where \(N_v\) is the number of vectors, \(d\) is vector width and \(c\) is bytes per codebook component. The codebook overhead must be included. Lookup and dequantization cost must be benchmarked on ARM; a compact file is not necessarily a fast kernel.

## 3. Additive / residual codebooks

A weight vector may be represented as a sum of codebook entries:

\[
v\approx c^{(1)}_{a_1(v)}+
c^{(2)}_{a_2(v)}+\cdots+
c^{(m)}_{a_m(v)}.
\]

Each additional codebook can reduce distortion but adds index storage and decode work. This can be compared against a simple group-wise quantizer using the same held-out evaluation set.

## 4. Entropy coding

Quantized integer codes often have a non-uniform distribution. If code \(k\) occurs with probability \(p_k\), its Shannon entropy is

\[
H(Q)=-\sum_k p_k\log_2p_k.
\]

Arithmetic or range coding can approach the entropy rate plus framing overhead. Entropy coding mainly reduces storage and transfer volume; random access and fast per-token decoding can become harder. For PocketVPS, entropy coding should be applied to independently addressable blocks, with an index table, rather than one monolithic stream.

## 5. Low-rank plus quantized residual

For a matrix \(W\), compute a rank-\(r\) approximation and residual:

\[
W=U_r\Sigma_rV_r^T+E_r.
\]

Encode the base factors and quantize the residual:

\[
\hat W=Q(U_r\Sigma_rV_r^T)+Q_R(E_r).
\]

Choose \(r\) and residual precision by minimizing measured output distortion under a storage and latency budget. If the factorized representation increases multiply operations or memory traffic on the target CPU, reject it.

## 6. Expert-aware paging

For a MoE model, the router selects a subset of experts for a token. The total expert bank remains part of the model. Let \(s_e\) be the encoded size of expert \(e\), \(f_e\) its observed use frequency and \(t_e\) its load latency. A simple cache priority score is

\[
P_e=\frac{f_e\,u_e}{t_e+\epsilon},
\]

where \(u_e\) is a reuse or recency factor. The cache admits an expert only when

\[
\sum_{e\in\mathcal{C}}s_e\le M_{\mathrm{expert-cache}}.
\]

The cache must never delete an expert from the model index. A cache miss pages the required expert from local storage; the latency penalty is recorded. The router and expert IDs must remain stable across conversion.

## 7. Precision policy as a constrained multi-objective problem

A practical edge configuration balances quality, latency, memory, energy and temperature:

\[
J(\theta)=
\alpha D_{\mathrm{quality}}(\theta)+
\beta L_{\mathrm{latency}}(\theta)+
\gamma M_{\mathrm{peak}}(\theta)+
\delta E_{\mathrm{energy}}(\theta)+
\zeta T_{\mathrm{thermal}}(\theta).
\]

The weights depend on the deployment mode. An always-on phone service should penalize energy and temperature more heavily than a short offline conversion job. All terms should be measured or normalized from actual benchmarks.

## 8. What not to do

- Do not drop experts to claim that the full model was compressed.
- Do not prune tensor rows or columns in the full-coverage profile.
- Do not report active parameter count as the model's disk footprint.
- Do not use entropy-coded blocks without an index and corruption checks.
- Do not claim that orthogonal transformations or distillation preserve quality without held-out evaluation.
- Do not trade memory reserve or thermal safety for a temporary tokens/s peak.
