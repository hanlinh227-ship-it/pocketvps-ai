# PocketVPS AI

**Can an 8 GB Android handheld run a large language model locally while preserving answer quality in Vietnamese and English?**

This independent research project uses an Anbernic RG406V as a test device for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). It studies which weights can be compressed, how to read them within a small memory budget, and where the resulting errors affect answers.

[Try the interactive routing lab](https://huggingface.co/spaces/hanlinh/pocketvps-ai) · [Methods and raw results / Hướng dẫn tiếng Việt](experiments/routing/README.md)

[Run the checks](#reproduce-the-codec-experiment) · [Device evidence](#device-evidence) · [Research archive](#research-archive) · [MIT license](LICENSE)

## Reviewer guide · Hồ sơ thẩm định

**Documentation update — 23 December 2026:** [Research dossier / Hồ sơ nghiên cứu](docs/RESEARCH_DOSSIER.md) brings together the research question, source-to-claim evidence map, reproduction commands, proposed execution diagram, open limitations and intended use of Claude.

![Synthetic routing control: historical CSV, not answer accuracy](docs/figures/routing-control-20261223.svg)

The figure recalculates the 35 recorded CSV rows from 15 December; it is not a new model or device benchmark. At every precision there are 20,480 synthetic inputs. See the [method and raw measurements](experiments/routing/README.md).

For reviewers: start with the [dossier](docs/RESEARCH_DOSSIER.md), follow the [immutable experiment links](docs/RESEARCH_PROGRESS_AND_SUPPORT.md), then reproduce the public controls. Full Qwen4 generation, whole-model quality parity and a 1 GB archive remain unverified. The Claude for Open Source application has been submitted; approval and sponsorship have not been established.

## Project website and contact

Official domain: `pocketvps.bbroot.com` (GitHub Pages; public HTTP site deployed, HTTPS certificate provisioning is being repaired as of 15 December 2026). The HTTPS link will be enabled here after certificate validation. [Website source and documentation](https://github.com/hanlinh227-ship-it/pocketvps-ai/tree/website-public-20261215/docs). Research contact: `contact@pocketvps.bbroot.com`; technical contributions: [GitHub issues](https://github.com/hanlinh227-ship-it/pocketvps-ai/issues).

## Research progress and sponsorship

**Updated 15 December 2026:** [Research evidence register, exact experiment revisions, open blockers and sponsorship pilot](docs/RESEARCH_PROGRESS_AND_SUPPORT.md). This is the current entry point for independent reviewers and research sponsors. It includes NET-01–04, NET-06 and EDGE20–21; the experimental PRs remain under review, and full Qwen4 inference on the target device is not verified. Sponsored compute is requested, not approved.

## What works today

| Scope | Evidence | Open question |
|---|---|---|
| Public Python codec | Five offline tests pass on synthetic data, including a BF16 projection and damaged inputs. | How do representative model tensors behave? |
| Device packaging | The device recorded 33 verified shards and 56,823,261,808 weight elements. | Why does the earlier count exceed this by 35? |
| Expert routing | The router-only check completed 40 stages. | How often does a routing change affect the final answer? |
| Full inference | Release remains on hold. | End-to-end text generation, quality, memory use and sustained speed are unverified. |

The public repository contains experimental code and engineering records. The active Android runtime and model weights are outside this release. A 1 GB archive remains a research target.

## How often does compression change the selected experts?

In a synthetic CPU control, 14,597 of 20,480 inputs kept the same pair of experts at 4 bits (71.27%). At 8 bits, 20,100 kept the same pair (98.14%). This measures routing stability on random matrices. Answer quality on the handheld remains open.

[Reproduce the experiment](experiments/routing/README.md) · [Download all 35 measurements](experiments/routing/results.csv)

## Reproduce the codec experiment

From the repository root, with Python 3.10+ and NumPy installed, run:

```sh
python checks/test_public_codec.py -v
python checks/test_public_codec.py --report
```

The [test runner](checks/test_public_codec.py) calls the [V34 reference implementation](research/spiral_v34/convective_codec_v34.py) locally. It needs no API key, GPU, model download or device. The report includes input hashes. Each row uses 4,096 synthetic 16-bit words. Stored bytes include the tile header and a 16-byte index entry.

| Input | Raw bytes | Stored bytes | Bits per word | Selected encoding |
|---|---:|---:|---:|---|
| Zeros | 8,192 | 127 | 0.248 | zlib |
| Ascending integers | 8,192 | 221 | 0.432 | Bit planes |
| Deterministic noise | 8,192 | 8,260 | 16.133 | Raw |

Measured on 15 December 2026 with Python 3.12.16, NumPy 2.3.5 and zlib 1.4. Compressed sizes can vary by library version. Noise expanded by 68 bytes because storing the original data was the cheapest option and metadata still costs space. These controls explain why a result on repetitive data cannot predict model size.

## Device evidence

Source: RG406V telemetry read on 15 December 2026 at 00:28 UTC through the direct MCP connection. The router record is dated 13 December. The following values are device reports, awaiting independent replication.

| Router diagnostic | First reported value | Second reported value |
|---|---:|---:|
| Top-1 | 88.80% | 88.92% |
| Top-8 | 92.21% | 92.49% |
| Relative L2 | 0.05519 | 0.05330 |

The two entries lack documented input labels. Neither measures answer accuracy. An earlier check found SSH running. The connection demonstrates remote monitoring only.

## Next experiment and support sought

1. Reconcile the 56,823,261,843-element [historical inventory](docs/PROJECT_STATE_2026-12-05.md) against the pack manifest. Publish missing or duplicated tensor names and counting rules.
2. Freeze the checkpoint, tokenizer and decoding settings. Run 100 matched English and Vietnamese prompt pairs on reference hardware, varying router precision first.
3. Compare expert-set overlap with task accuracy. For successful device runs, record peak RAM, time to first token and sustained decoding rate. Publish the first failing operation when execution stops.

I’m seeking a capped pilot of 200 A100 80 GB GPU-hours, with 40 for baselines, 120 for precision sweeps and 40 for replication. This estimate covers the first phase. Expansion depends on reproducible results. Independent reviewers can help by reproducing the checks or proposing paired prompts with unambiguous answers.

**Contributing:** Open an issue with the command, software versions, input hash, expected result and actual output. Include a minimal synthetic example for a fix. Keep model files, credentials and private device addresses out of reports. The MIT license covers project code. Third-party models retain their own terms.

## Network-native AI research

[Research plan and cross-chat work packages NET-01 through NET-07](docs/NETWORK_NATIVE_AI_RESEARCH.md). This complementary research track studies compressed distributed memory, network-aware paging and authorized compute pooling; it does not replace the current local Qwen4/RG406V target or its evidence gates. Start with CPU-only synthetic baselines and preserve ZERO BILLING.

## Research archive

The sections below preserve earlier designs, targets and dated observations. Start with [the benchmark protocol](docs/BENCHMARK_PROTOCOL.md) for evaluation details.

## Project objective

Run Qwen4-35B-A3B locally on RG406V with:
- the complete source tensor and expert inventory retained;
- ultra-low storage representation selected by measured tensor sensitivity;
- direct blockwise operations on compressed weights, without expanding the whole model into RAM;
- on-demand MoE expert and PLE block loading;
- QSA/GDN state and cache handling that matches the reference path;
- complete final norm, LM head, logits and text generation;
- a persistent, authenticated local API and service supervisor;
- no paid cloud dependency and no substitute model.

The quality objective is **the lowest measured storage cost that passes Qwen4 reference-quality gates**. We do not call a model lossless based on compression ratio, tensor coverage or a small unit test.

## Exact target model

- Model ID: Qwen/Qwen4-35B-A3B
- Official release notice: 2026-12-04
- 35B main parameters, about 3.8B activated per token in the HF release blog (the model card rounds this to 3B)
- about 20.5B PLE n-gram embedding parameters
- about 2B MTP parameters
- 40 layers; 10 repeated blocks of 3 GDN layers and 1 QSA layer
- 256 routed experts; top-8 routed plus 1 shared expert per token
- four gated residual branches, rank-256 gates
- BPE vocabulary: 248,320
- native model context: 1,048,576 tokens

See [Qwen4 model specification](docs/QWEN4_MODEL_SPEC.md).

## Historical RG406V progress · 5 December 2026

The earlier session snapshot is recorded in [Project State — 2026-12-05](docs/PROJECT_STATE_2026-12-05.md).

| Metric | Historical result |
|---|---:|
| Source tensor inventory | 1,466 |
| Logical source elements | 56,823,261,843 |
| Coverage | 26.59% |
| Forward execution | 18 / 40 layers |
| Available RAM in that run | 5.39 GB |
| End-to-end generation | Not complete |

Previously verified in limited test scopes:
- Rust tensor/address mapping for all 1,466 tensor names.
- Direct compressed block reads, matrix multiplication, integrity checks and on-demand loading.
- V20 partial forward test: 4/40 layers, 96/96 expert selections matched, maximum tested layer error 0.883%, and 48.06% weight reduction in that tested scope.
- QSA grouped-attention and GDN recurrent-state comparisons reported zero observed difference on short tests.
- A 36-token prompt test resolved 576 PLE addresses; the lookup matched the reference in that test.
- The same prompt test reported 102 unique experts and 114 expert weight regions; layer-0 prefill succeeded.

These are partial tests. They do not prove 100% model coverage, 40-layer correctness or full reasoning parity.

## Compression and execution research

The project’s current internal codec names are **LCQPK12** and **LCQEX18**. Rust/LCQE work targets direct blockwise execution from compressed weights. The active RG406V implementation has not yet been published as a reproducible LCQE source tree in this repository; the public byte-level codec specification still needs to be extracted from the encoder/decoder implementation. See [LCQPK12 / LCQEX18 status](docs/LCQPK12_LCQEX18_STATUS.md). We do not guess the format layout.

Key research:
- activation/importance-aware mixed precision;
- 4-bit and 6-bit expert-matrix experiments;
- preserving quality-sensitive Qwen4 tensors at higher precision;
- PLE block indexing and on-demand reads;
- MoE expert paging with all 256 expert IDs retained;
- QSA grouped attention and GDN recurrent-state correctness;
- direct compressed-weight matrix operations;
- memory-mapped storage, bounded LRU/hot-block cache and checkpoint/resume.

The isolated early expert-matrix test used 2,097,152 parameters: 4-bit reduced 4.194 MB BF16 to 1.115 MB (73.41%) with 9.76–9.84% output matmul error; 6-bit used 1.640 MB with 2.85–2.88% error. These figures are not whole-model quality results.

## Repository map

| Path | Purpose |
|---|---|
| docs/QWEN4_MODEL_SPEC.md | Official Qwen4 architecture and implications for RG406V |
| docs/PROJECT_STATE_2026-12-05.md | Recovered project progress and verified/unverified boundaries |
| docs/LCQPK12_LCQEX18_STATUS.md | Current codec evidence and missing reproducibility details |
| docs/QWEN4_ULTRA_LOW_BIT_RESEARCH.md | Recovered LCQE V19–V22 results, ultra-low-bit rate targets and research hypotheses |
| docs/MATHEMATICAL_DESIGN.md | Compression, distortion, coverage and memory equations |
| docs/COMPRESSION_PIPELINE.md | Qwen4-specific full-coverage compression workflow |
| docs/LCQE_EXECUTION_ENGINE.md | Qwen4 forward execution, QSA/GDN/PLE/MoE and paging |
| docs/RG406V_PROFILE.md | Hardware and rootless Android constraints |
| docs/INTEGRATION_AND_OPERATIONS.md | On-device services, API, scheduling and recovery |
| docs/BENCHMARK_PROTOCOL.md | BF16 parity, task quality, latency and thermal tests |
| docs/REAL_WORLD_RESEARCH.md | Qwen4-specific public research and GGUF baseline |
| docs/ROADMAP.md | Completion milestones and release gates |
| docs/ARCHITECTURE.md | RG406V system architecture |
| docs/REFERENCES.md | Official Qwen4 and llama.cpp sources |
| docs/GROK_FOR_BUILDERS_PITCH.md | Technical brief for xAI |

## Non-negotiable constraints

- Qwen4-35B-A3B is the only model target.
- No smaller-model fallback or alternate model family.
- Preserve the complete tensor, PLE and 256-expert inventory; page data rather than deleting inactive regions.
- Rootless Android / locked bootloader operation is the target.
- No unsupported overclocking or bypassing thermal protection.
- No paid cloud requirement.
- Generation policy: n_predict=-1 and reasoning_budget=-1; device memory still bounds feasible context and runtime state.
- Report verified results separately from proposals and unfinished work.

## xAI / Grok for Builders

Start with the [Qwen4-35B-A3B technical brief](docs/GROK_FOR_BUILDERS_PITCH.md), which includes the model architecture, RG406V progress, custom compression work, benchmark plan and open engineering questions.

## Primary references

- Official Qwen4: https://github.com/QwenLM/Qwen4
- Official model: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Qwen4 architecture / deployment notes: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- Qwen4 GGUF quantized reference: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
- llama.cpp Android build: https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md
- llama.cpp quantization: https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize
- llama.cpp importance matrix: https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix

## Focused research record for xAI

[Qwen4 ultra-low-bit research and execution record](docs/QWEN4_ULTRA_LOW_BIT_RESEARCH.md) consolidates the LCQE V19–V22 history, LCQPK12/LCQEX18 evidence, actual-rate optimization, full-model quality gates and RG406V execution design. This is the active Qwen4-only research track; earlier generic student-model examples are not the target.

## SpiralDrive V34 — exact-residual research (2026-12-06)

**Read the [V34 research contract](research/spiral_v34/DESIGN.md) before continuing compression research.** The 1 GB complete-archive target requires 0.1407874 bits/logical element including side information. V34 requires exact original word reconstruction. [Policy](research/spiral_v34/policy.json) and [reference codec](research/spiral_v34/convective_codec_v34.py) are isolated experiments, not production. Six real BF16 sample tiles passed exact recovery at 11.42333 effective bpp; the 1 GB target was not met. The active coverage writer and inference gate are unchanged. Do not interpret historical snapshots above as current telemetry.

## SpiralDrive V35 — Quantum Matrix Flow (2026-12-06)

The [V35 research design](research/spiral_v35/DESIGN.md) and [policy](research/spiral_v35/policy.json) continue V34's exact-bit, inclusive 1 GB archive objective. Implemented classical reversible CNOT/Haar transforms, Walsh-Hadamard predictors and rANS field coding. Six original BF16 tiles recovered exactly at 10.58912150 bpp (7.30% smaller than V34); direct field splitting won on all six. Real H256 coefficient-only rates as low as 0.09375 bpp caused about 98% weight error without residuals; corrected archives exceeded 10 bpp. 11 reference tests passed; full-model quality, native speed and 1 GB remain unverified. Experimental only; no production codec change. See the V34 contract before continuing.

## SpiralDrive V36 — Shared Binary Matrix and family entropy (2026-12-06)

Read the [V36 design](research/spiral_v36/DESIGN.md) and [policy](research/spiral_v36/policy.json) for exact binary shared-basis experiments and independent indexed entropy streams. Eight original BF16 tiles (1,048,576 distinct words) recovered exactly. Direct peer XOR, shared binary prototypes, peer-conditioned codes, and one mixed-family entropy table did not improve the independent V35 baseline. Separate shared tables by PLE/down/gate-up family saved 1,569 bytes (0.113%) on these same tiles, reaching 10.58073425 bpp with all stated metadata charges. 9 new tests passed. This remains isolated research, not a whole-model compression rate, 1 GB achievement, production codec, or intelligence/throughput claim. The V34 exact-word contract remains binding. No weights committed.

## SpiralDrive V37 — bounded evolution and ephemeral evidence (2026-12-06)

Read [V37 design](research/spiral_v37/DESIGN.md) and [policy](research/spiral_v37/policy.json). Eleven verified original BF16 tiles (1,441,792 words) were reconstructed exactly; centered exponent and conditional coding did not improve V36 family entropy (selected 10.58377353 bpp). A bounded two-slot update arena retained its 8,332-byte logical size over three synthetic rank-2 projection adaptations, rejected oversize updates, and preserved the original base. A public Wikipedia title was fetched and prepared using the actual Qwen4 tokenizer (278 prompt tokens, 96 reserved completion, no persistent article cache). Nine reference tests passed. The inclusive 1 GB allocation is a proposed budget, not a measured model size. Neither full-model training, model-level intelligence parity, native throughput, nor production RAG is verified. No external weight oracle or remote model substitute; all model-specific state and update reserves must count toward the limit. Isolated research only.

## SpiralDrive V38 — constant-capacity continual learning (2026-12-06)

Read [V38 design](research/spiral_v38/DESIGN.md) and [policy](research/spiral_v38/policy.json). A frozen INT8 rank-4 feature basis with cumulative bounded sufficient statistics was tested on a real 32x64 Qwen4 BF16 expert submatrix and synthetic compatible tasks: 20 updates, 1,280 training examples, 512 separate held-out examples, 7 reference tests passed. FP32 moment serialization reduced final learned state from 1,622 to 1,046 bytes (35.51%); both rollback slots stayed at 8,332 logical bytes and 12,288 allocated bytes after preallocation. Conflicting update rejected; base words unchanged. Fixed rank limits learnable capacity; this is not whole-model backpropagation, a guarantee of no forgetting, or a 1 GB archive result. Include all persistent state/anchors and rollback reserves in the total budget. Research only; production writer and readiness gate unchanged.

## SpiralDrive V39 — KiB-scale incremental learning (2026-12-06)

Read [V39 design](research/spiral_v39/DESIGN.md) and [policy](research/spiral_v39/policy.json). Following the user's clarification, the base archive retains the self-contained 1 GB research goal, while approved post-training increments may increase total storage by KiB. Four compatible synthetic rank-one tasks on a full verified 2048x512 BF16 expert matrix each produced a 2,685-byte INT8 record in one 4,096-byte page, including metadata/padding; measured logical and file allocation growth both 4 KiB per session. Four pages total 16 KiB. Three unit tests passed; conflicting fifth update rejected; original base unchanged. Try bounded consolidation before allocating more pages. Full-model training, actual model-wide byte accounting, persistent validation anchors and power-loss recovery remain unverified. Research only; active coverage and inference gate unchanged. No weights committed.

## SpiralDrive V40 — progressive error ledger and post-coverage plan (2026-12-06)

Read [V40 design](research/spiral_v40/DESIGN.md) and [policy](research/spiral_v40/policy.json). Progressive BF16 mantissa previews plus exact correction planes were evaluated on 163,840 verified source words in five projections using actual packed layer-0 activations from three fixed tokens and synthetic probes. Exact source reconstruction passed; total rates ~10.706–10.708 bpp did not beat V35 on the same tiles. Original router top-8 changed at all three positions for k=0 and k=2 mantissa previews; retain exact router. The read-only post-coverage plan distinguishes lossless transport of current lossy capsules from original-source equality, checks inventory and disk forecast, and disables migration pending complete audited reference, actual inclusive archive, native decoder and full original-model parity. Six tests passed. No 1 GB result or model-wide intelligence guarantee; active registry/coverage unchanged. No source weights committed.

## Independent personal research project status (2026-12-15)

See [Independent personal research project status](docs/PERSONAL_PROJECT_STATUS_2026-12-15.md). This is a dated documentation record; it does not change runtime authority or certify a release.
