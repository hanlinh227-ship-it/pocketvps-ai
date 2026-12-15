# Routing lab · Thí nghiệm định tuyến

[Open the live demo](https://huggingface.co/spaces/hanlinh/pocketvps-ai) · [Space source at measurement](https://huggingface.co/spaces/hanlinh/pocketvps-ai/blob/9f9682e7951726bcd11cf8ec05b598ca0b1ac32a/app.py) · [Project overview](../../README.md)

**Tiếng Việt** — Chọn 4 bit, giữ seed 42 và bấm **Compare routes**. Sau đó đổi sang 8 bit và chạy lại. Chỉ số đầu tiên đếm số đầu vào giữ nguyên cả hai chuyên gia, kể cả khi thứ tự đảo ngược. Chỉ số thứ hai đếm số lần vị trí đầu tiên thay đổi. Hai nhóm này có thể giao nhau. Dữ liệu được tạo ngẫu nhiên nên các tỷ lệ dưới đây không thể hiện độ chính xác câu trả lời của Qwen hay tốc độ trên RG406V.

## Live GPU run · 15 December 2026

Set seed 42 and compare 4 and 8 bits. Each run uses the same 4,096 Gaussian input vectors with 512 features and 64 random expert weight rows.

| Bits | Same unordered pair | First choice changed | Mean absolute score error |
|---:|---:|---:|---:|
| 4 | 2,922 (71.34%) | 705 | 2.4306 |
| 8 | 4,014 (98.00%) | 51 | 0.1331 |

## Independent CPU control

From the repository root with Python 3 and NumPy (tested with 2.3.5), run

```sh
OPENBLAS_NUM_THREADS=1 python experiments/routing/routing_control.py > local-results.csv
```

[Python source](routing_control.py) · [Recorded CSV](results.csv)

Each of five seeds (40–44) generates fresh inputs and weights, reused across seven precisions. Each row below pools 20,480 inputs. NumPy and PyTorch generate different samples for the same seed. Small numerical differences can also arise across hardware and libraries.

| Bits | Same pair | Same pair (%) | First choice changed |
|---:|---:|---:|---:|
| 2 | 1,270 | 6.20 | 15,686 |
| 3 | 8,956 | 43.73 | 7,212 |
| 4 | 14,597 | 71.27 | 3,406 |
| 5 | 17,518 | 85.54 | 1,609 |
| 6 | 18,988 | 92.71 | 811 |
| 7 | 19,770 | 96.53 | 395 |
| 8 | 20,100 | 98.14 | 199 |

For each expert, divide the largest absolute weight by `2^(bits-1) - 1` to obtain the scale. Round scaled weights to integers and multiply back by the scale. Compare the two highest dot products before and after rounding. The CPU implementation resolves ties by lower expert ID. Score error averages absolute differences across all scores.

The bit setting simulates rounding in floating point. It gives no measurement of packed storage, latency, energy, or RAM. A changed route can still produce the same answer.

## Next test

Compare a full-precision router with one quantized variant on paired Vietnamese and English prompts while keeping decoding settings fixed. Record route changes and answer changes separately, including examples where they disagree. Publish peak memory and sustained throughput only after an end-to-end device run.
