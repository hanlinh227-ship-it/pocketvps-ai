# RG406V Resource Scheduler — Qwen4-35B-A3B

## Goal

Protect interactive Qwen4 inference while the device also performs compressed-block preparation, PLE indexing, expert audits and local VPS service work.

## State vector

At time t, collect:

\[
r_t=(M_{\mathrm{available}},M_{\mathrm{free}},CPU,T_{\mathrm{thermal}},B_{\mathrm{battery}},S_{\mathrm{free}},IO_{\mathrm{latency}}).
\]

Unknown sensor values must be treated as unknown, not safe.

## Memory admission

For a generation request:

\[
M_{\mathrm{need}}=
M_{\mathrm{layer}}+M_{\mathrm{expert}}+
M_{\mathrm{PLE}}+M_{\mathrm{QSA,KV}}+
M_{\mathrm{GDN,state}}+M_{\mathrm{activation}}+
M_{\mathrm{runtime}}+M_{\mathrm{reserve}}.
\]

Admit only if M_need fits measured available memory. The reserve must include Android, networking, allocator fragmentation and transient buffers.

## Work classes

1. Interactive inference — highest priority.
2. Blocks required by the next forward layer — high priority.
3. Selected expert and PLE prefetch — medium priority, bounded.
4. Background compression and full inventory audit — low priority, checkpointed.

The historical V22 lane split used compression workers 4–6, inference 0–1 and audit 2. Recalculate CPU placement from the actual device topology; do not assume those core numbers are universal.

## Cache policy

- Pin blocks while a kernel uses them.
- Evict only unreferenced blocks.
- Keep all expert IDs and PLE addresses in the manifest.
- Use LRU/frequency-aware hot cache under a strict byte budget.
- Record cache hits, misses, page-in time and read bytes.
- Do not prefetch more than the current measured memory budget permits.

## Thermal and battery policy

Use Android/vendor thermal state as the authority. When temperature rises or throttling begins:
- pause background compression;
- reduce prefetch;
- reduce audit concurrency;
- preserve interactive request integrity;
- checkpoint before pausing.

Do not overclock or bypass thermal controls.

## Failure and recovery

- Out-of-memory: stop new block admissions, release unreferenced cache blocks, preserve current task checkpoint and report failure.
- Storage read/hash error: quarantine the block and do not execute it.
- Thermal pressure: pause background work and retain progress.
- Process restart: restore manifest/checkpoint, verify hashes, rebuild cache and rerun readiness probe.
