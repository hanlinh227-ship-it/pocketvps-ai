# Qwen4-35B-A3B / RG406V — Integration and Operations

## 1. Operating scope

The only model target is Qwen4-35B-A3B. The only deployment target is the Anbernic RG406V. The system is designed to run rootless on Android 13 with a locked bootloader.

## 2. Startup sequence

1. Probe Android memory, free storage, CPU load, battery and thermal state.
2. Load the Qwen4 tokenizer and model metadata.
3. Verify the 1,466-tensor source map and compressed block manifest.
4. Verify checksums for blocks required by the first layer.
5. Start the Rust/LCQE block reader and bounded cache.
6. Initialize PLE address index, GDN recurrent state and QSA KV state.
7. Execute a small readiness pass against the reference test vector.
8. Start the local API only after the model readiness test succeeds.
9. Start watchdog supervision and publish service state.

Gateway health, backend health, model readiness and generation readiness are separate states.

## 3. Rootless Android operation

The recovered working sessions used PRoot/Linux on Android with the bootloader still locked. The runtime must not require root, firmware replacement, kernel changes or unsupported overclocking.

Respect Android background execution rules. Use the existing runit/watchdog direction for process supervision and persist only the minimal state required to recover compression and inference.

## 4. Compression workers and inference priority

The V22 design used separate resource lanes:
- compression workers: CPU 4–6;
- inference: CPU 0–1;
- independent Rust audit: CPU 2.

These were historical scheduling assignments, not a universal affinity policy. Runtime scheduling must probe actual CPU topology and thermal state before applying worker limits. Inference should receive priority over background compression. Audit and compression must pause under memory or thermal pressure.

Every batch must checkpoint:
- tensor ID and logical element range;
- source and output hashes;
- compressed block offsets;
- verified element count;
- error count;
- restart/resume cursor.

## 5. Memory manager

Use a strict byte budget for:
- active layer blocks;
- selected expert blocks;
- PLE blocks;
- QSA KV cache;
- GDN recurrent state;
- activations and accumulators;
- runtime and Android reserve.

The cache may evict only blocks with no active kernel references. Expert cache eviction never deletes the expert from the model index. PLE cache eviction never changes the logical address map.

## 6. Local VPS API

The recovered project state reported:
- local API bound to 127.0.0.1;
- Bearer-token protection;
- runit/watchdog process supervision;
- ADB connectivity for maintenance.

The API must not be exposed to the public internet without a separately reviewed secure tunnel/TLS design. Do not log bearer tokens or private prompts.

Required API states:
- service process alive;
- model manifest valid;
- inference backend ready;
- all requested layer blocks available;
- generation request running;
- generation completed/failed/cancelled.

A healthy HTTP process must not be labelled “model ready” unless the model passes a real inference probe.

## 7. Generation policy

The selected policy is no artificial output-token cap: n_predict=-1 and reasoning_budget=-1. The device's actual memory and model context remain finite. The runtime must reject or backpressure requests that exceed the measured context/resource budget rather than silently truncate or pretend to support the full 1M context.

Generation requires:
- all 40 layers;
- final normalization;
- LM head and logits;
- sampling;
- stop/EOS handling;
- streaming;
- recurrent GDN state and QSA KV-cache lifecycle.

This path is not yet complete in the recovered project state.

## 8. Recovery

On restart:
1. load last committed coverage checkpoint;
2. verify output block hashes;
3. discard or quarantine incomplete temporary blocks;
4. rebuild the hot cache from the manifest;
5. restore model runtime state only if its format/version matches;
6. rerun the readiness probe;
7. reconcile interrupted tasks and report exact state.

Never mark stale progress as live.

## 9. Operational telemetry

Record:
- available RAM and peak RSS;
- storage free space and I/O latency;
- block cache hit/miss and bytes read;
- compression throughput and error count;
- layer forward latency;
- tokens/s after generation is complete;
- QSA KV bytes and GDN state bytes;
- CPU utilization, temperature, throttling and battery drain;
- service restart and recovery count.

The latest recovered state was 26.59% coverage, 18/40 forward layers and 5.39 GB available RAM. This is a historical snapshot, not live telemetry.
