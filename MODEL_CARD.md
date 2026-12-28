# Vanitas DAM · vanitas-dam
Vanitas · 1.0.0 Experimental · Text

Target derivative of [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache-2.0. The shipped component is software. No tuned Qwen checkpoint is released. The optional learned router is external to the transformer.

The [configuration](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) implies 596,049,920 unique parameters with tied embeddings. Count = 151936 × 1024 + 28 × (6144 × 1024 + 3 × 3072 × 1024 + 2048 + 256) + 1024. [Official Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/main) is about 639 MB. The file digest is pinned in vanitas.py.

## Selection under memory pressure
These are qualitative expectations. No local ranking of Arabic, coding, reasoning or throughput has been measured.

|Candidates|Trade-off|
|---|---|
|Qwen2.5 0.5B / 1.5B|Small CPU candidates. The 0.5B has limited reasoning capacity.|
|Qwen3 0.6B / Qwen3.5 0.8B|Selected the former for a first text run with official GGUF and a simple matching PEFT path. The newer multimodal model needs separate validation.|
|Qwen3 1.7B / Qwen3.5 2B|Next trials for Arabic and code if more memory becomes available. Higher expected latency.|
|Qwen2.5 3B / Qwen3 4B|More room for multi-step tasks. Even a nominal four bits per weight leaves little room for caches and Windows. Review the 3B license separately.|
|Qwen2.5 7B / Qwen3 8B|At four bits the weights alone nominally need 3.5–4 GB. Excluded under observed load.|

Q4_K_M favors footprint, Q5_K_M is intermediate and Q8_0 trades more memory for less quantization error. Speed depends on kernels. Only Q8_0 was listed in this official GGUF repo. Check each candidate's own license before redistribution. Small models can hallucinate, misunderstand Egyptian Arabic and output unsafe code. Review all generated code. No automatic execution.
