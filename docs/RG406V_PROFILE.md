# RG406V — Qwen4-35B-A3B Target Device Profile

## 1. Target hardware

| Field | Project target |
|---|---|
| Device | Anbernic RG406V |
| SoC | Unisoc T820 |
| OS | Android 13 |
| RAM | 8 GB nominal |
| Earlier observed usable RAM | about 4.78 GiB |
| Latest recovered available RAM | 5.39 GB in the 2026-12-05 session |
| Runtime environment | Rootless PRoot/Linux on Android |
| Bootloader | Locked in the recovered project state |
| Model | Qwen4-35B-A3B only |

Available RAM varies with Android services, launcher, runtime, storage cache and workload. The reported values are historical snapshots, not fixed device capacity.

## 2. Core hardware problem

The Qwen4-35B-A3B official GGUF reference reports about 36.0 GB for Q4_K_M and about 21.9 GB resident in its tested environment. This is far beyond the RG406V's nominal RAM.

The RG406V must not load the entire model into memory. The project design is:
- full tensor/expert inventory on local storage;
- stable tensor and logical-element address map;
- blockwise compressed reads;
- direct compressed-weight matrix operations;
- only current-layer and selected expert blocks in the hot cache;
- PLE blocks accessed by indexed reads;
- QSA KV cache and GDN recurrent state managed separately;
- a hard reserve for Android and service processes.

## 3. Rootless operation

The recovered project sessions used PRoot/Linux on Android while the bootloader remained locked. Root, custom firmware and bootloader unlock are not requirements of the current target architecture.

The runtime must respect Android process lifecycle and vendor thermal controls. It must not require unsupported CPU overclocking or thermal-limit bypasses.

## 4. Resource admission

Before admitting a generation step, estimate:

\[
M_{\mathrm{required}}=
M_{\mathrm{hot\ weights}}+
M_{\mathrm{PLE\ blocks}}+
M_{\mathrm{QSA\ KV}}+
M_{\mathrm{GDN\ state}}+
M_{\mathrm{activations}}+
M_{\mathrm{runtime}}+
M_{\mathrm{reserve}}.
\]

Admit work only when the estimate fits measured available memory. The reserve must protect Android, network, allocator fragmentation and temporary allocations.

When memory pressure rises:
1. stop new background compression batches;
2. evict only unreferenced cache blocks;
3. keep in-use expert blocks pinned until the current kernel completes;
4. reduce prefetch depth;
5. checkpoint the compression/coverage state;
6. report pressure rather than claiming the model is ready.

## 5. Storage and I/O

Measure real storage throughput and random-read latency. A memory-mapped file does not make storage reads free. Every page-in benchmark must record:
- block size and bytes read;
- cold and warm latency;
- cache hit rate;
- decode time;
- kernel time;
- page faults / I/O stalls;
- peak resident memory.

The PLE table and MoE expert bank are the main paging targets. Never remove an expert simply because it is inactive for the current token.

## 6. Thermal and battery operation

Use Android/vendor thermal state as the authority. PocketVPS may reduce worker concurrency, batch size, prefetch or background compression; it must not bypass thermal controls.

The earlier V22 run reported 98% battery and 31.9°C during a particular batch session. That is a historical observation, not a current temperature guarantee.

## 7. Device validation

The RG406V is validated only when the exact Qwen4 build:
- executes all 40 layers;
- generates text end-to-end;
- passes held-out quality tests;
- stays within measured RAM reserve;
- sustains operation without unacceptable thermal throttling;
- survives screen-off, process restart and service recovery;
- exposes only an authenticated local API.

A successful small prompt or partial forward pass is not device validation.
