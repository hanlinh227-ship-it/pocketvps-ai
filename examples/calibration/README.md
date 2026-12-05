# Qwen4-35B-A3B Calibration Data

Calibration data is used to measure activation/importance statistics for Qwen4-35B-A3B compression. It must reflect the intended RG406V workloads.

Recommended coverage:
- Vietnamese instruction and reasoning prompts;
- English instruction and reasoning prompts;
- mathematics and code;
- multi-step tool-planning prompts;
- realistic prompt lengths for the target device.

Keep calibration, validation and held-out test sets separate. Record corpus licence, preprocessing, language/task mix, token count and SHA-256 hash.

Never commit private conversations, customer data, account details, API keys or personal files. The repository intentionally contains no real calibration corpus; provide an approved local corpus when running the calibration process.
