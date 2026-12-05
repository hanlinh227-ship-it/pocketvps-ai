# Mathematical Design: Adaptive Compression Without Losing Model Structure

**Status:** research and engineering specification. The equations below define measurable objectives; they are not a claim that every algorithm is already implemented in this repository.

## 1. The optimization problem

Let a model contain tensors \(W_1,\ldots,W_L\). We seek encoded tensors \(\hat W_l\) with a bounded storage and runtime footprint while minimizing task-relevant distortion:

\[
\min_{\{\hat W_l,b_l\}}\quad
\sum_{l=1}^{L}\lambda_l D_l(W_l,\hat W_l)
\]

subject to

\[
S(\{\hat W_l\})\le B_W,\qquad
M_{\mathrm{weights}}+M_{\mathrm{KV}}+M_{\mathrm{activations}}+
M_{\mathrm{runtime}}+M_{\mathrm{reserve}}\le M_{\mathrm{available}}.
\]

Here \(b_l\) is the selected precision for layer or tensor group \(l\), \(D_l\) is measured distortion, and \(\lambda_l\) is a sensitivity weight. The goal is not simply the smallest file: it is the best quality and throughput under the device's real memory, bandwidth, compute and thermal limits.

## 2. Uniform and affine quantization

For a tensor value \(w\), affine quantization maps floating-point values to integer codes:

\[
q=\operatorname{clip}\left(\operatorname{round}\left(\frac{w}{s}\right)+z,
q_{\min},q_{\max}\right),
\qquad
\hat w=s(q-z).
\]

For symmetric signed \(b\)-bit quantization, a common scale is

\[
s=\frac{\max_i |w_i|}{2^{b-1}-1},
\qquad
q_i=\operatorname{clip}\left(\operatorname{round}(w_i/s),
-2^{b-1},2^{b-1}-1\right).
\]

The nominal packed payload is approximately

\[
S_{\mathrm{payload}}=\left\lceil\frac{N b}{8}\right\rceil
\text{ bytes}
\]

for \(N\) values. Real files are larger because they also store scales, zero-points, block metadata, alignment and tensor metadata.

## 3. Group-wise quantization

A single scale for a large tensor can be dominated by outliers. Divide a tensor into groups \(G_k\), and calculate a scale for each group:

\[
s_k=\frac{\max_{i\in G_k}|w_i|}{2^{b-1}-1},
\qquad
\hat w_i=s_k q_i,\quad i\in G_k.
\]

If each group contains \(g\) values and each scale occupies \(s_{\mathrm{bytes}}\) bytes, an approximate storage estimate is

\[
S\approx \left\lceil\frac{Nb}{8}\right\rceil+
\left\lceil\frac{N}{g}\right\rceil s_{\mathrm{bytes}}+
S_{\mathrm{other\ metadata}}.
\]

Smaller groups can reduce local quantization error but increase scale overhead and can reduce kernel efficiency. Group size must therefore be benchmarked, not assumed.

## 4. Activation-aware distortion

Weight-only mean-squared error is not always a good proxy for layer output error. For calibration inputs \(X\), let \(\Delta W=\hat W-W\). The average linear-layer output error is

\[
D_X=\frac{1}{n}\|X\Delta W\|_F^2
=\operatorname{tr}\left(\Delta W^T
\left(\frac{X^T X}{n}\right)\Delta W\right).
\]

Define the activation covariance

\[
C_X=\mathbb{E}[x^T x].
\]

Then the expected output distortion is proportional to

\[
D_X=\operatorname{tr}(\Delta W^T C_X\Delta W).
\]

This weights errors by how strongly the corresponding input channels are used. The project should collect calibration statistics with llama.cpp's importance-matrix tooling and use representative, licence-compatible, privacy-safe text. Calibration data must not contain private prompts unless the operator explicitly chooses to use them.

## 5. Activation-aware channel scaling

For a linear map \(Y=XW\), any invertible diagonal matrix \(D\) gives an equivalent floating-point factorization:

\[
Y=XW=(XD^{-1})(DW).
\]

A channel scale can move quantization difficulty between activations and weights without changing the pre-quantization product. A useful search family is

\[
d_j(\alpha)=
\frac{\left(\max |X_{:,j}|+\epsilon\right)^\alpha}
{\left(\max |W_{j,:}|+\epsilon\right)^{1-\alpha}},
\qquad 0\le\alpha\le1.
\]

The best \(\alpha\) and scale must be selected on calibration data, then evaluated on held-out data. AWQ and SmoothQuant are important prior methods for this family of activation-aware transformations. The project must not assume that a scale derived for one architecture or backend is valid for another.

## 6. Second-order sensitivity

Near a reference parameter vector \(w\), a loss change can be approximated by

\[
\Delta\mathcal{L}\approx
g^T\Delta w+\frac{1}{2}\Delta w^T H\Delta w.
\]

Near a local optimum, the first-order term may be small. The Hessian \(H\) then describes how sensitive the loss is to perturbations. GPTQ uses an approximate second-order formulation to guide post-training quantization.

A cheaper diagonal proxy is the empirical Fisher:

\[
F_i=\mathbb{E}_{x}\left[
\left(\frac{\partial\log p_\theta(x)}{\partial w_i}\right)^2
\right],
\qquad
D_F\approx\sum_i F_i(w_i-\hat w_i)^2.
\]

This project can begin with activation covariance and calibration error, then add Fisher/Hessian estimates only where compute permits. Do not label an unmeasured heuristic as a true Hessian-aware quantizer.

## 7. Mixed-precision bit allocation

Different layers, channels and experts have different sensitivity. Let \(N_l\) be the number of parameters in group \(l\), \(b_l\) its bit width, and \(D_l(b_l)\) its measured normalized distortion. A constrained allocation is

\[
\min_{b_l\in\mathcal{B}}\quad
\sum_l \lambda_l N_l D_l(b_l)
\]

subject to

\[
\sum_l \left(\frac{N_l b_l}{8}+S_l^{\mathrm{metadata}}\right)
\le B_W.
\]

The marginal value of upgrading a group from \(b\) to \(b+\Delta b\) is

\[
\rho_l=
\frac{\lambda_l N_l[D_l(b)-D_l(b+\Delta b)]}
{S_l(b+\Delta b)-S_l(b)}.
\]

A high \(\rho_l\) means that extra bits buy a larger reduction in measured distortion. A greedy \(\rho_l\) planner is a useful baseline; a multiple-choice knapsack solver can be used when a more exact allocation is required. Distortion curves must come from measurements, not invented constants.

Recommended policy to test:
- Keep embeddings, normalization tensors, output heads and routing-critical tensors at higher precision when validation shows they are sensitive.
- Quantize large matrix tensors group-wise.
- Allocate more bits to layers with higher calibration-weighted distortion or task regression.
- Store the chosen precision per tensor in a machine-readable manifest.

## 8. Residual and low-rank representations

A low-rank approximation writes

\[
W\approx U_r\Sigma_rV_r^T,
\qquad
E_r=W-U_r\Sigma_rV_r^T.
\]

The relative residual energy is

\[
\eta_r=\frac{\|E_r\|_F^2}{\|W\|_F^2+\epsilon}.
\]

This is useful only when the factorized representation plus residual metadata is smaller and faster on the target kernel. It is not automatically a win on a CPU-only phone.

A base-plus-correction representation can be written as

\[
W=\hat W_{\mathrm{base}}+R.
\]

The base is quantized; selected high-sensitivity corrections may be stored at higher precision. Every logical source element must still have a defined representation. If corrections are omitted, the result is an approximation, not lossless recovery.

## 9. Distillation and quality recovery

When a teacher model is available, a student can be optimized using a combination of task loss, teacher-distribution matching and hidden-state alignment:

\[
\mathcal{L}=
\lambda_{\mathrm{CE}}\mathcal{L}_{\mathrm{CE}}+
\lambda_{\mathrm{KL}}T^2
D_{\mathrm{KL}}\left(
p_T^{(T)}\parallel p_S^{(T)}
\right)+
\lambda_H\sum_l
\|h_l^T-P_lh_l^S\|_2^2.
\]

Here \(T\) is the distillation temperature and \(P_l\) aligns hidden dimensions if required. Distillation requires training data, compute and a teacher; it is not a free post-processing step and cannot guarantee identical intelligence.

## 10. Mixture-of-Experts integrity

For a MoE router with logits \(g(x)\),

\[
p(e\mid x)=\operatorname{softmax}(g(x))_e,
\qquad
\mathcal{E}_k(x)=\operatorname{TopK}_e p(e\mid x).
\]

Sparse activation means only selected experts execute for a token. It does **not** mean the inactive experts can be deleted if the objective is to preserve the full model. The repository's invariant is:
- retain every expert tensor and its stable expert ID;
- preserve router-to-expert mappings;
- allow expert paging or memory mapping;
- record which experts were loaded for each benchmark;
- never equate active-parameter count with total model storage.

## 11. KV-cache memory

For a decoder with \(L\) layers, context length \(T\), \(H_{KV}\) key/value heads, head dimension \(d_h\), batch size \(B\), and \(s\) bytes per cache element:

\[
M_{KV}=2LTH_{KV}d_hBs.
\]

The factor 2 accounts for keys and values. Cache quantization can reduce this term, but it introduces a separate approximation error and must be validated independently from weight quantization.

## 12. Runtime memory budget

A conservative budget is

\[
M_{\mathrm{total}}=
M_{\mathrm{weights}}+M_{KV}+M_{\mathrm{activations}}+
M_{\mathrm{runtime}}+M_{\mathrm{reserve}}.
\]

Admission is allowed only when

\[
M_{\mathrm{total}}\le M_{\mathrm{available}}.
\]

The reserve protects the OS, UI, networking, allocator fragmentation and temporary spikes. A model that fits only when reserve is zero is not a reliable mobile deployment.

## 13. Throughput and energy limits

A roofline-style upper bound is

\[
P\le\min(P_{\mathrm{compute}}, BW_{\mathrm{memory}}\cdot AI),
\]

where \(AI\) is arithmetic intensity. For decode workloads that repeatedly read large weights, memory bandwidth can dominate. A simple lower-bound estimate for token time is

\[
t_{\mathrm{token}}\gtrsim
\frac{\text{bytes moved per token}}{BW_{\mathrm{effective}}}.
\]

Real performance also depends on cache reuse, kernel efficiency, thread scheduling, thermal throttling and context length. Benchmark sustained tokens/s, not only a short peak.

## 14. Quality and coverage are separate gates

Structural coverage is

\[
C_{\mathrm{tensor}}=
\frac{\#\text{source tensors represented}}
{\#\text{source tensors}},
\qquad
C_{\mathrm{element}}=
\frac{\sum\text{represented logical elements}}
{\sum\text{source logical elements}}.
\]

The structural gate requires both values to equal 1.0 and all expert IDs to remain mapped. This proves manifest coverage only; it does not prove numerical fidelity.

Numerical and task-quality gates include:
- relative reconstruction error per layer;
- held-out perplexity change, \(\Delta\mathrm{PPL}\);
- KL divergence of teacher and quantized logits;
- instruction-following, coding and reasoning evaluation;
- end-to-end latency and thermal stability.

For a token sequence, perplexity is

\[
\mathrm{PPL}=
\exp\left(-\frac{1}{N}\sum_{i=1}^{N}
\log p(x_i\mid x_{<i})\right).
\]

**Acceptance rule:** never trade a failed tensor-coverage gate for a better compression ratio. Only compare quality after structural coverage is complete.

## 15. Research references

See [REFERENCES.md](REFERENCES.md) for the source papers and implementation documentation behind AWQ, GPTQ, SmoothQuant and llama.cpp importance matrices.
