# Qwen4-35B-A3B on RG406V — Project State

**Snapshot date:** 2026-12-05  
**Target device:** Anbernic RG406V / Unisoc T820 / Android 13 / 8 GB nominal RAM  
**Target model:** Qwen4-35B-A3B only  
**Current status:** partial compressed-weight coverage and partial forward execution; full text generation is not yet complete.

This document records the latest project progress recovered from the 2026-12-05 working conversations. Values are historical session measurements, not live telemetry.

## 1. Latest reported checkpoint

| Metric | Latest reported state |
|---|---:|
| Source tensor inventory | 1,466 tensors |
| Logical source elements | 56,823,261,843 |
| Compressed / covered elements | 26.59% |
| Forward execution | 18 / 40 layers |
| Available RAM reported during that run | 5.39 GB |
| Verified tokenizer | BPE, 248,320 vocabulary entries |
| Full end-to-end text generation | Not yet achieved |
| Final norm + LM head + logits + sampler/EOS | Still incomplete as a complete generation path |

**Interpretation:** 26.59% is coverage of the source weight inventory, not “26.59% of the model’s intelligence.” 18/40 means partial forward-layer execution, not a working 40-layer model.

## 2. Progress history recovered from the working sessions

| Stage | Reported result | What it proves |
|---|---|---|
| Rust V19 mapping | All 1,466 tensor names and 56.823B logical element addresses mapped; 393/393 files reported verified; a separate verification run reported 51.97M elements/s | Complete address-map construction and file-level verification; not complete compression coverage |
| Early V19 verification | 550.32M elements verified (0.9685%); direct compressed reads, matrix multiplication, integrity checks and on-demand loading were exercised. An isolated 131,072-weight read was reported at 2.38 ms in Rust vs 668.27 ms in Python | Early direct-read path works on a limited subset; the read comparison is not token throughput |
| V20 | 4/40 layers; 710M verified elements (1.2495%); 96/96 expert selections matched; per-layer errors reported as 0.801%, 0.821%, 0.820% and 0.883%; 48.06% weight reduction in the tested scope; a partial three-token workload took 4.71 s | Partial forward integration and router agreement in the tested scope; not full-model generation throughput |
| V21 | 3.7681% coverage (2,141,151,907 / 56,823,261,843); 1,466 tensors; 0 reported batch errors | Automated download/compress/verify/address-map loop was operating |
| V22 parallel pipeline | 14.2448% (8.094B / 56.823B); 4/40 inference layers; independent Rust audit 147.85M elements | Parallel coverage and partial inference progressed |
| Later QSA/GDN/PLE tests | QSA and GDN small-sequence tests reported zero difference; PLE address lookup matched on the tested prompt | These components passed specific reference comparisons, not full-model validation |
| Later LCQPK12/LCQEX18 checkpoint | 22.98% coverage and 13/40 layers; a historical MATBATCH 2 failure was reported at input_mix_weight_down.weight | Intermediate checkpoint; the failure must be re-tested, not assumed resolved |
| Subsequent progress reports | 26.15% / 17 layers, followed by 26.59% / 18 layers | Progression reported in later working messages |
| 36-token prompt test | Layer 0 prefill succeeded; router reported 104 selections / 102 unique experts / 114 weight regions; 576 PLE addresses were resolved; Rust batch split 32 + remainder | One prompt traversed the first layer’s tested pipeline |
| Latest reported checkpoint | 26.59% coverage; 18/40 forward layers; 5.39 GB available RAM | Most recent recovered progress snapshot |

The figures above are intentionally kept as a timeline. A later coverage percentage does not retroactively prove that all earlier inference tests were rerun at the later checkpoint.

## 3. Early compression microbenchmarks

An isolated Qwen4 expert-matrix experiment used 2,097,152 parameters:

| Representation | Size | Reduction vs BF16 | Reported output matmul error |
|---|---:|---:|---:|
| BF16 reference | 4.194 MB | — | Reference |
| 4-bit test | 1.115 MB | 73.41% | 9.76–9.84% |
| 6-bit test | 1.640 MB | 60.90% | 2.85–2.88% |

These are early isolated expert-matrix measurements. They are **not** whole-Qwen4 quality results and do not establish that 4-bit preserves reasoning quality. A later V20 report gave a maximum tested layer error of 0.883% in its own partial execution scope; the two measurements must not be conflated.

## 4. Architecture components tested

### QSA
- Grouped by four-token blocks.
- Compared against the reference full-attention path on a short eight-token test.
- Reported zero observed difference in that test and its batched/step variants.
- Long-context and full-model equivalence remain unverified.

### GDN
- Recurrent state/cache path compared against the reference sequence path on small tests.
- Reported zero observed difference in those tests.
- Full 40-layer state propagation remains unverified.

### PLE
- The tokenizer and address lookup path were exercised.
- The 36-token prompt resolved 576 n-gram addresses and matched the reference lookup in that test.
- Full PLE table coverage, full-table paging correctness and long-context performance remain unverified.

### MoE routing and expert reads
- Router selections were compared in the V20 partial integration: 96/96 matched.
- A later 36-token run reported 102 unique experts and 114 weight regions.
- This does not mean all 256 experts have been compressed or tested end-to-end.

## 5. Runtime / VPS state recovered

The working sessions reported:
- Rootless PRoot/Linux execution on Android; bootloader remained locked.
- A local API bound to 127.0.0.1 with Bearer-token protection.
- Runit/watchdog supervision and ADB connectivity were operating in the reported setup.
- The V22 parallel lane design assigned compression to CPU workers 4–6, inference to 0–1 and Rust audit to 2, with priority queues, checkpoints and safety pauses. A later plan referred to 40 logical work lanes; this is not evidence of 40 simultaneous CPU threads or independent model instances.
- A prior batch report recorded about 1.89M weights/s, zero errors in five batches, 5.10 GiB RAM, 73.07 GiB storage, 98% battery and 31.9°C. These are historical readings from that earlier run, not current device readings.

## 6. Explicitly not complete

- 100% compressed coverage of all 56,823,261,843 logical elements.
- Reproducible byte-level public specification for LCQPK12 and LCQEX18.
- Publication of the active RG406V LCQE encoder/kernel source as a reproducible public build.
- Full 40/40 forward execution.
- Final normalization, LM head and full logits path.
- Sampling, stop/EOS handling and complete text generation.
- Full 50–100 question Vietnamese/English benchmark.
- Quality parity against the BF16 reference across reasoning, coding and multilingual tasks.
- Long-running 24/7 RG406V service validation under sustained thermal and memory load.
- Qwen4 vision encoder, multimodal projector and image/video input path on RG406V.

## 7. Project acceptance definition

The project is complete only when all of these are independently demonstrated:

1. **Coverage:** 100% source tensor and logical-element address coverage, including every expert and PLE region.
2. **Integrity:** every compressed block has reproducible metadata, checksum and a verified decoder.
3. **Forward:** all 40 layers execute in order from compressed storage.
4. **Generation:** final norm, LM head, logits, sampling, stop/EOS and unbounded-by-policy generation work end-to-end.
5. **Quality:** held-out outputs remain within predeclared Qwen4 BF16 parity thresholds for reasoning, coding, Vietnamese and English.
6. **Device:** RAM, storage I/O, temperature, battery and restart behavior pass sustained RG406V tests.
7. **VPS:** local authenticated API and service supervisor recover cleanly after process/device interruptions.

No individual percentage or short unit test is a substitute for these gates.
