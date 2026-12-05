# RG406V Reference Device Profile

This profile is a target-device specification, not a claim that PocketVPS has passed a complete device validation.

## Known hardware and software profile

| Field | Reference value |
|---|---|
| Device | Anbernic RG406V |
| SoC | Unisoc T820 |
| OS | Android 13 |
| RAM | 8 GB nominal |
| Observed usable memory | Approximately 4.6 GiB in the reported session; varies with services and workload |
| CPU architecture | ARM64 |
| Privilege | Rootless; bootloader remains locked |
| Initial runtime direction | Native ARM64 / Termux-compatible llama.cpp plus Rust supervisor |

No device serial number, account identifier, ADB key, Wi-Fi credential or private log belongs in this repository.

## Engineering constraints

- Do not require root, bootloader unlocking, custom firmware or kernel modification.
- Do not attempt unsupported overclocking or bypass vendor thermal controls.
- Treat the observed available RAM as dynamic, not a fixed hardware guarantee.
- Keep a memory reserve for Android, the launcher, networking and service recovery.
- Use foreground-service behavior and persistent status reporting where required by Android.
- Expect vendor-specific process suspension and battery optimization behavior.

## Practical model-size implications

For \(N\) parameters at \(b\) bits, raw weight payload is approximately \(Nb/8\) bytes before metadata.

Examples:
- 1.7B parameters at 4 bits: approximately 0.85 GB decimal raw payload.
- 7B parameters at 4 bits: approximately 3.5 GB decimal raw payload.
- 35B parameters at 4 bits: approximately 17.5 GB decimal raw payload.

These are storage estimates, not RAM estimates. Runtime memory also includes scales, KV cache, activations, allocator overhead, application memory and safety reserve. A 35B total-parameter MoE model with fewer active parameters per token still has a much larger total weight bank; it needs disk-backed expert paging or another explicit storage strategy. Paging from flash may make generation too slow for interactive use.

## Benchmark protocol

For every run record:
- Android build and runtime version;
- available RAM before and during inference;
- model name, revision, licence, quantization and checksum;
- context length, batch size, thread count and backend flags;
- first-token latency and sustained tokens/s over at least several minutes;
- peak memory, temperature and throttling;
- battery level and charging state;
- quality metrics against the original or higher-precision baseline.

A device is validated only for the exact model, quantization, context and runtime combination tested.
