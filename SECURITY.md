# Security Policy

## Supported scope

This project is experimental. Security reports are welcome for the gateway, scheduler, model handling and tool sandbox.

## Reporting

Please do not publish secrets, personal data, private device logs or exploitable details in a public issue. Use GitHub's private vulnerability reporting feature if enabled for this repository; otherwise contact the repository owner privately through GitHub.

## Deployment defaults

- Bind inference APIs to loopback.
- Do not expose unauthenticated services to the LAN or internet.
- Keep credentials outside source control and use environment variables or an OS secret store.
- Treat model files and prompts as untrusted input.
- Disable tools by default and enforce least privilege.
- Set request size, timeout, concurrency and memory limits.
- Do not commit API keys, SSH keys, access tokens, personal data, device IDs, trading history or raw logs.

## Model supply chain

Verify model source, licence, checksums and quantization provenance. Do not redistribute model weights unless their licence explicitly permits it.
