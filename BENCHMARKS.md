# Local validation · 2026-12-29
Python 3.10.11 on Windows x64. All 14 unittest cases passed, including seven video pipeline tests and seven text helper tests. The video test uses synthetic frames. The 10,124,581,504-byte Wan file matched the manifest SHA-256 and tensor layout. No video inference was measured.

|Perceptron split|Before|After|
|---|---:|---:|
|Training|6/18|18/18|
|Validation|unmeasured|3/3|
|Test|unmeasured|3/3|

These scores concern three-way intent routing only. Three held-out prompts provide little evidence of generalization. The local environment could not resolve the package or model hosts. Browser delivery of GGUF was blocked. Qwen inference, adapter training and export remain unverified.

After setup, run `python vanitas.py benchmark`. It replaces models/benchmark.jsonl with paired baseline and system-prompt trials on the same weights. Each row includes response, simple match, first visible text latency, elapsed time, retokenized output tokens per elapsed second excluding tool mode, process CPU and RSS at completion. GPU utilization is unmeasured. First visible text can lag the first internal token. Review code manually. String matches are smoke checks. No model quality or speed numbers are available yet.
