# Reproducible Benchmark Protocol

## Why this exists

Compression claims are only meaningful when the source model, workload, hardware, context length and runtime are known. This protocol prevents a smaller artifact from being called "smarter" or "faster" without evidence.

## 1. Record the exact configuration

- model ID, revision, architecture and licence;
- source and quantized file SHA-256;
- converter/runtime version and build flags;
- quantization type, group size, calibration corpus hash and command;
- device, OS build, CPU architecture, RAM and storage;
- context length, batch size, prompt length and generated token count;
- thread count, affinity settings if applicable, and backend flags;
- temperature, battery state and charging state.

## 2. Separate datasets

Use three disjoint sets:
1. calibration set for activation or importance statistics;
2. validation set for selecting precision and transformations;
3. held-out test set for final reporting.

Do not tune against the held-out set. Do not put private conversations into public benchmark artifacts.

## 3. Structural tests

- source tensor manifest created before conversion;
- encoded manifest maps all logical source tensors;
- tensor count coverage equals 100%;
- logical element coverage equals 100%;
- all expert IDs and router mappings retained;
- all model file hashes verified.

The coverage audit checks metadata claims. Decoder correctness still requires a real load and numerical tests.

## 4. Numerical tests

For each candidate, record:
- per-tensor and per-layer reconstruction MSE;
- activation-weighted output error;
- held-out perplexity and relative delta;
- KL divergence between reference and candidate logits;
- task scores for instruction following, coding, mathematics and multilingual prompts;
- consistency across multiple seeds where generation is stochastic.

Use the same tokenizer, prompt, decoding parameters and test cases for every candidate.

## 5. Runtime tests

Measure:
- cold model load time;
- warm model load time;
- time to first token;
- sustained generation tokens/s;
- peak RSS and total process memory;
- KV-cache growth at multiple context lengths;
- storage read throughput and page-in stalls;
- temperature and thermal throttling over a sustained run;
- battery drain and service survival with screen off;
- crash recovery and model integrity after restart.

Run long enough to expose thermal throttling; a short peak is not a sustained benchmark.

## 6. Comparison table

Each report should include:

| Field | Reference | Candidate |
|---|---:|---:|
| Model / revision | exact ID | exact ID |
| File size | measured | measured |
| Tensor / element coverage | 100% target | measured |
| Held-out PPL | measured | measured |
| Task score | measured | measured |
| Peak RAM | measured | measured |
| First-token latency | measured | measured |
| Sustained tokens/s | measured | measured |
| Temperature | measured | measured |
| Battery drain | measured | measured |

## 7. Release labels

- EXPERIMENTAL: incomplete structural, numerical or device validation.
- STRUCTURE-VERIFIED: manifests cover all tensors, but quality/runtime may be unverified.
- QUALITY-VALIDATED: held-out quality gates pass on the declared evaluation.
- DEVICE-VALIDATED: quality and sustained runtime gates pass on a named device profile.
- STABLE: repeatable installation, restart, recovery and security checks pass.

Do not label a model stable from a single successful generation.
