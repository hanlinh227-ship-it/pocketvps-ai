# Resource-Aware Local Agent Scheduler

## Goals

The scheduler keeps a local AI service responsive without exhausting memory, overheating a phone or allowing unbounded agent activity.

## 1. Resource state

At time \(t\), collect a state vector:

\[
r_t=(M_t^{free},M_t^{available},C_t,T_t,B_t,S_t),
\]

where memory, CPU load, temperature, battery and storage signals are device-specific. Treat missing sensors as unknown, not as a safe value.

## 2. Task admission

For task \(j\), estimate:

\[
\hat M_j=M_{\mathrm{weights},j}+M_{\mathrm{KV},j}
+M_{\mathrm{activation},j}+M_{\mathrm{runtime},j}.
\]

Admit the task only if

\[
\hat M_j+M_{\mathrm{reserve}}\le M_{\mathrm{available}}
\]

and the device is not in a thermal or low-battery restriction state. Use a conservative reserve because allocator fragmentation and background Android services can change available memory.

## 3. Concurrency

For tasks \(j=1,\ldots,n\), enforce

\[
\sum_j \hat M_j\le M_{\mathrm{budget}},
\qquad
n_{\mathrm{active}}\le n_{\max}.
\]

Start with one generation at a time on low-memory phones. Increase concurrency only after sustained benchmarks demonstrate headroom. Parallel agent reasoning can increase KV cache and activation memory even when all agents share one model.

## 4. Priority and fairness

A task priority can combine user priority, deadline and waiting time:

\[
P_j=w_u U_j+w_d\frac{1}{D_j+\epsilon}+w_w W_j.
\]

Apply aging to prevent background tasks from starving. High-priority interactive requests may pre-empt background indexing or calibration, but must not interrupt an active model write or corrupt a conversion artifact.

## 5. Thermal and battery control

A simple throttling policy uses measured temperature \(T\), a device-specific soft limit \(T_s\), and a hard stop \(T_h\):

\[
f_T(T)=
\begin{cases}
1,&T<T_s\\
\frac{T_h-T}{T_h-T_s},&T_s\le T<T_h\\
0,&T\ge T_h.
\end{cases}
\]

This is a policy model, not a hardware control command. The OS and vendor thermal framework remain authoritative. PocketVPS should reduce concurrency, threads or background work; it must not bypass thermal limits or overclock.

For battery state \(b\), a low-battery policy can scale background-job admission:

\[
f_B(b)=\operatorname{clip}\left(
\frac{b-b_{\min}}{b_{\mathrm{normal}}-b_{\min}},0,1
\right).
\]

The combined background budget may be

\[
Q_{\mathrm{background}}=Q_0 f_T(T)f_B(b).
\]

## 6. Model and expert cache

- Keep the active model metadata and tokenizer available.
- Load weights lazily where the backend supports it.
- Cache hot expert or layer blocks under a strict byte budget.
- Use reference counts so an in-use block cannot be evicted.
- Verify checksums on first load and after a failed read.
- Track cache hit rate, page-in latency and storage bandwidth.

## 7. Agent tool permissions

Each tool has a capability declaration:
- allowed input schema;
- filesystem roots, if any;
- allowed network destinations, if any;
- timeout and output-size ceiling;
- cancellation behavior;
- audit event fields.

Default policy is deny. A model response is not authorization. No autonomous trading, firmware modification, bootloader operation, unrestricted shell or arbitrary file deletion is enabled by this project.

## 8. State machine

- STARTING: inspect hardware and validate model metadata.
- READY: backend healthy and resource budget available.
- BUSY: accepted work is executing.
- MEMORY_PRESSURE: stop new loads and unload idle models.
- THERMAL_LIMIT: reduce or pause background work.
- LOW_BATTERY: suspend nonessential tasks.
- RECOVERING: restart services and reconcile task state.
- STOPPED: graceful shutdown completed.

Report gateway health separately from model readiness and agent readiness.
