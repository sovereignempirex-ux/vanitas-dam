# Local execution
vanitas-dam.cmd and vanitas.mjs forward arguments to vanitas.py. Setup uses the existing weights.py range downloader, checks the official SHA-256 before publishing and rechecks on load. If a completed partial fails integrity, quarantine it before retrying.

The CPU llama.cpp binding loads lazily with mmap, up to four threads, 64-token batches and a 2048-token context bounding KV storage. CPU only avoids competing with an integrated GPU for shared memory. Require 3 GiB available at load and 1.5 GiB before turns. The model closes when the command exits. No server or telemetry is required for inference.

Qwen chat delimiters disable thinking. A 200-token reserve permits 192 generated tokens. Up to twelve complete turns live in memory. Oldest pairs are dropped first. Text streams, JSON is buffered for parsing, and tool mode only dispatches validated integer addition. No shell, MCP transport or remote API is exposed. The existing video CLI remains independent.
