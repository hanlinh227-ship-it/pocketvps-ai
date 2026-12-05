# Local Multi-Agent Orchestration

## Purpose

PocketVPS should coordinate several small, bounded AI tasks on one device without pretending that an 8 GB phone can run unlimited parallel model copies. Agent parallelism is a scheduling problem constrained by memory, compute, bandwidth, battery and thermal headroom.

## 1. Logical agent roles

The first runtime may use role profiles over one shared model rather than separate model copies:
- Planner: decomposes a user goal into a task graph.
- Researcher: gathers approved local or network information.
- Executor: performs an explicitly authorized tool action.
- Verifier: checks outputs, invariants and evidence.
- Monitor: watches service health, task state and resource limits.

Roles are policies and prompts, not proof that separate independent models are running.

## 2. Task graph

Represent a workflow as a directed acyclic graph \(G=(V,E)\). Each node is a task; an edge \(u\to v\) means task \(v\) depends on \(u\).

A task envelope should contain:
- task ID and parent/workflow ID;
- role and objective;
- input references and expected output schema;
- priority, deadline and timeout;
- model profile and context budget;
- memory estimate and concurrency class;
- tool capabilities and allowed destinations;
- cancellation token and retry policy.

Tasks are idempotent where possible. Retries must not duplicate an external side effect.

## 3. Local message bus

The agent bus carries structured events such as:
- task.created;
- task.accepted;
- task.started;
- tool.requested;
- tool.completed;
- task.completed;
- task.failed;
- task.cancelled;
- resource.pressure;
- model.ready.

Each event includes an event ID, workflow ID, task ID, timestamp, schema version and trace/correlation ID. Persist only the minimum state needed for recovery; redact prompts and credentials by default.

## 4. Model selection and resource admission

Choose a model profile based on task quality requirements and device headroom. A simple score is

\[
S(m,j)=
w_q Q(m,j)-w_r R(m)-w_l L(m)-w_e E(m),
\]

where \(Q\) is measured task quality, \(R\) estimated RAM, \(L\) latency and \(E\) energy. All weights are deployment-specific.

Admit a task only when

\[
M_{\mathrm{current}}+\hat M_j+M_{\mathrm{reserve}}
\le M_{\mathrm{available}}.
\]

On a low-memory device, use sequential agent stages over one resident model before attempting multiple concurrent generations. A planner and verifier can run as separate steps without requiring separate copies of the model.

## 5. Tool authorization

The model may propose a tool call; the policy engine decides whether it is allowed. A tool is denied unless:
- its capability is explicitly enabled;
- arguments pass schema validation;
- path/network scopes match policy;
- timeout and output-size limits are set;
- the operation is auditable and cancellable.

No unrestricted shell, arbitrary file deletion, bootloader/firmware changes or automatic trading execution is enabled by default. Financial integrations remain read-only unless a separate, explicit authorization policy is designed and reviewed.

## 6. Memory model

Use separate stores for:
- workflow state: task graph, status and retry metadata;
- short-term context: bounded working memory for the active workflow;
- durable notes: user-approved, minimal and searchable records;
- model cache: weights, tokenizer and quantization metadata.

Keep user data local by default. Encrypt sensitive durable state at rest where supported. Do not place personal data, API keys or trading history in Git or public benchmark reports.

## 7. Failure handling

- A failed subtask should not corrupt unrelated tasks.
- A verifier checks schema and evidence before the workflow is marked complete.
- Tool calls have explicit timeouts and cancellation.
- Restart recovery reconciles started/completed events and avoids duplicate side effects.
- If memory or temperature pressure rises, stop background tasks before interactive work.
- If the model backend is unavailable, report unavailable; do not silently route private prompts to a cloud model.

## 8. Cloud boundary

The default architecture is local-only and free/open tooling first. Any cloud fallback must be separately configured by the operator, clearly disclose what data leaves the device, and be disabled by default. A local AI VPS must continue to provide useful functions without a paid cloud service.

## 9. Initial implementation order

1. Single-process task queue and typed task envelope.
2. Planner -> executor -> verifier pipeline using one model.
3. Event log and cancellation.
4. Capability-based tool registry.
5. Resource admission integrated with the device manager.
6. Optional concurrent agents only after measured memory and thermal headroom.
