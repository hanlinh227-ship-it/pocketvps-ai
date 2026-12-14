# Personal project status — 2026-12-15

PocketVPS AI is an independent personal research project. It is not presented as an incorporated startup, funded company, or commercial product. No investor backing or approved grant is claimed.

## Research objective

Investigate efficient low-bit compression, compressed-weight execution and resource-aware local inference on the Anbernic RG406V. Continue the documented Qwen4 research target and reference-quality gates. The local administration layer is separate from model execution. A working device connection does not establish whole-model compression quality, a 1 GB archive, production readiness or reasoning parity.

## Local-first administration

A private, authenticated MCP connection now supports device diagnostics, scoped project-file management, selected service operations, owner-reviewed terminal requests and bounded Android UI interaction. The design uses the official OpenAI Secure MCP Tunnel with a locally supervised stdio server. Routine management can work without a separate PC or USB cable. Headless diagnostics and permitted file operations have been tested while Android is locked and the screen is off; UI interaction requires local unlock and authorization.

The MCP control layer is not an unrestricted shell. Private implementation details, credentials, pairing configuration, exact endpoints and device identifiers are deliberately excluded from this public repository. Long-duration and reboot recovery remain open validation gates. Source of the full active control runtime is not published here.

Public technical references:
- https://developers.openai.com/api/docs/guides/secure-mcp-tunnels
- https://github.com/openai/tunnel-client

## Research support

The project is seeking legitimate no-cost research or community compute, GPU and model-API support. Individual/community programs are the priority. Startup-only programs require separate eligibility verification; no claim of legal entity, venture funding, or partner affiliation is made. An inquiry about independent developer support has been sent; no grant or credit has been approved. No paid membership or cloud resource is required or authorized.

Public community resource: https://huggingface.co/docs/hub/spaces-gpus

The earlier model metrics in the README and historical project-state documents remain dated observations. This update does not supersede them with unverified inference or weight-coverage figures.
