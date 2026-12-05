# Local Agent Service — Qwen4-35B-A3B on RG406V

## Scope

The local agent service is a serving layer around the single Qwen4-35B-A3B model. It is not a multi-model router and does not fall back to a smaller model or cloud model.

## Runtime roles

The service may schedule sequential roles over the same resident Qwen4 model:
- planner: decompose a user task;
- executor: prepare a permitted action;
- verifier: check the result;
- monitor: report service and resource state.

These are workflow stages, not separate model copies. On an 8 GB device, sequential execution is the default until measured headroom proves concurrency safe.

## Request lifecycle

1. Authenticate the local API request.
2. Validate prompt and context budget.
3. Check model readiness and resource headroom.
4. Schedule the next Qwen4 generation step.
5. Resolve required layer, expert and PLE blocks.
6. Stream tokens when the generation engine supports it.
7. Apply stop/EOS and cancellation semantics.
8. Persist minimal task state and return final status.

## Tool permissions

- Deny by default.
- Each tool declares input schema, timeout, output limit and allowed path/network scope.
- A model-generated tool call is a proposal, not authorization.
- Every side effect requires explicit policy.
- No unrestricted shell, arbitrary file deletion, firmware modification or automatic trading is part of the default service.

## Reliability

- Distinguish process health from model readiness and generation readiness.
- Use bounded queues and cancellation.
- Avoid duplicate side effects after retry.
- Checkpoint long-running jobs.
- Do not send private prompts to remote APIs silently.
- Expose the service on loopback by default; LAN access requires explicit authentication and firewall controls.

## Current status

The recovered sessions report a local API on 127.0.0.1 with Bearer-token protection and runit/watchdog supervision. Full Qwen4 generation is still incomplete, so the VPS layer must not advertise model-ready until the 40-layer path and generation probe pass.
