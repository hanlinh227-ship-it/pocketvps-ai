# PocketVPS AI — research dossier / Hồ sơ nghiên cứu
Documentation assembled: **23 December 2026 (Asia/Ho_Chi_Minh)**. Measurement dates are stated separately. This dossier adds navigation, interpretation and visual presentation; it does not report a new device or model run.

[Project](../README.md) · [Evidence and immutable experiment revisions](RESEARCH_PROGRESS_AND_SUPPORT.md) · [Contribution guide](../CONTRIBUTING.md) · [License](../LICENSE)

## 1. Research question and public value
Can a resource-constrained ARM64 Android handheld execute a pinned large-language-model checkpoint with bounded memory while preserving measured Vietnamese and English task quality? PocketVPS explores compression, expert routing, demand paging and reproducible evaluation on the RG406V. The intended beneficiaries are independent developers and researchers with limited hardware budgets. This is an intended benefit, not evidence of established adoption.

The code is MIT-licensed; third-party models retain their own terms. The public release contains experiments and documentation. The active device runtime and full model weights are not included. A subscription to a coding assistant supports development and review; it does not itself supply reference GPU compute.

## 2. Evidence map
| Question | Inspectable artifact | What it supports | What remains open |
|---|---|---|---|
| Does the public codec round-trip its fixtures? | [Five test methods](../checks/test_public_codec.py), [V34 implementation](../research/spiral_v34/convective_codec_v34.py) | Synthetic byte recovery, bounds, corrupted/truncated input, random access and one BF16 projection | Representative full-tensor coverage and whole-model execution |
| Does precision affect routing? | [Method](../experiments/routing/README.md), [source](../experiments/routing/routing_control.py), [35 CSV rows](../experiments/routing/results.csv) | Random-matrix routing sensitivity over five seeds and seven precisions | Relationship to real-model answer quality |
| Is low-memory execution being studied? | EDGE20–21 entries in [evidence register](RESEARCH_PROGRESS_AND_SUPPORT.md) | Synthetic file readers and resource-budget checks on research branches | Native full-model memory and performance |
| Were synthetic tests executed on the device? | [Pinned RG23 record](https://github.com/hanlinh227-ship-it/pocketvps-ai/blob/f02304dcaaca178595d4c43f5d2a3ad7f6d17e9b/experiments/edge_readiness/README.md) | Historical owner-reviewed report of 76/76 non-TLS ARM64 tests | Nine TLS cases were not run on device; independent replication |
| Has a complete model generated validated answers? | [Progress and release gates](RESEARCH_PROGRESS_AND_SUPPORT.md) | An explicit record of unresolved readiness | End-to-end inference, bilingual quality, sustained throughput and energy |

The register contains research-branch links. A linked branch result is not necessarily merged into the default branch. Test totals overlap; do not add every published count to manufacture an independent-evidence total.

## 3. Visual evidence: recorded routing control
![Historical synthetic routing stability](figures/routing-control-20261223.svg)

**Figure 1.** Replotted from the repository CSV on 23 December; the underlying measurements are dated 15 December. Each precision pools 20,480 inputs across seeds 40–44. Agreement compares the unordered pair of selected experts. All inputs and weights are synthetic. Floating-point rounding simulates precision; the experiment does not measure packed storage, device RAM, decoding speed or answer correctness.

| Bits | Same pair / inputs | Agreement |
|---:|---:|---:|
| 2 | 1,270 / 20,480 | 6.20% |
| 3 | 8,956 / 20,480 | 43.73% |
| 4 | 14,597 / 20,480 | 71.27% |
| 5 | 17,518 / 20,480 | 85.54% |
| 6 | 18,988 / 20,480 | 92.71% |
| 7 | 19,770 / 20,480 | 96.53% |
| 8 | 20,100 / 20,480 | 98.14% |

Aggregation: group CSV rows by bits; sum same_top2_set and inputs; compute 100 × sum(same_top2_set) / sum(inputs). Chart and table were recalculated from all 35 recorded rows during this documentation update. No new experiment was executed.

## 4. Proposed execution path
The diagram describes the engineering target. It is not a measured working deployment.

```mermaid
flowchart TD
    A["Pinned checkpoint and tokenizer"] --> B["Inventory and provenance checks"]
    B --> C["Compression and indexed storage"]
    C --> D["Bounded paging and ARM execution"]
    D --> E["Paired reference evaluation"]
    E --> F{"Quality and resource gates"}
    F -->|Fail| G["Publish failure and retain HOLD"]
    F -->|Pass| H["Independent reproduction"]
```

See [architecture](ARCHITECTURE.md), [compression pipeline](COMPRESSION_PIPELINE.md), [execution design](LCQE_EXECUTION_ENGINE.md) and [benchmark protocol](BENCHMARK_PROTOCOL.md) for existing proposals and historical records.

## 5. Reproduce the public controls
Start with a clean checkout and record the exact commit, OS, CPU architecture, Python, NumPy and compression-library versions. Existing documentation specifies Python 3.10+ and NumPy for the codec controls.

```sh
git rev-parse HEAD
python --version
python checks/test_public_codec.py -v
python checks/test_public_codec.py --report
OPENBLAS_NUM_THREADS=1 python experiments/routing/routing_control.py > local-results.csv
```

The public controls do not require model weights, an API key, a GPU or device access. The commands above are instructions, not a claim that this update reran them. Compare local outputs with the recorded reports; retain unexpected results and library differences. SHA-256 values in fixture reports identify inputs; successful hash checks are provenance checks, not independent proof of model quality.

For branch-specific NET/EDGE tests, use the immutable revisions and instructions in the [evidence register](RESEARCH_PROGRESS_AND_SUPPORT.md). Do not assume their files exist on main.

## 6. Limitations and next evidence
1. Reconcile the historical 56,823,261,843 logical elements with the device-reported 56,823,261,808. The difference is 35; no cause is asserted.
2. Publish reproducible active runtime and codec specifications before claiming an independently buildable full device implementation.
3. Freeze model and tokenizer revisions, prompts, decoding, quality thresholds and resource limits before comparative runs.
4. Evaluate held-out Vietnamese/English pairs; record route changes and answer changes as separate outcomes.
5. Report peak RAM, time to first token, sustained tokens/s and thermal conditions only for successful measured end-to-end runs.
6. Retain negative results, incomplete runs and scheduler HOLD. A 1 GB archive, preserved whole-model quality and a real two-device run remain unverified.

## 7. How Claude would support the work
The application requests assistance with Python/Rust review, bug reproduction, test quality, memory-management analysis and bilingual documentation. Reviewable outputs would be commits, minimal reproducers and benchmark reports. Program acceptance, funding and affiliation are not implied. Adding documentation cannot establish eligibility thresholds or guarantee approval.

## 8. Vietnamese reviewer summary
PocketVPS AI nghiên cứu AI cục bộ trên máy Android ARM64 có bộ nhớ hạn chế. Repo có mã thí nghiệm, dữ liệu CSV, hướng dẫn chạy và báo cáo thiết bị theo ngày. Biểu đồ trên chỉ mô tả độ ổn định chọn chuyên gia trên ma trận ngẫu nhiên, không phải độ chính xác trả lời. Chưa xác minh chạy toàn bộ Qwen4, chất lượng tương đương bản tham chiếu, tốc độ sinh token bền vững hoặc nén toàn mô hình xuống 1 GB. Người thẩm định có thể đi từ bảng bằng chứng tới từng tệp và commit để kiểm tra phạm vi.

## 9. Documentation provenance
This dossier and SVG were prepared with AI assistance from the repository files linked above. No new device photographs, screenshots, laboratory setup or benchmark runs were produced. The figure is a data visualization, not a photograph or instrument capture. Historical results remain attributed to their original reports and dates.
