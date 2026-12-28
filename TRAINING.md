# Local adaptation

examples.txt contains 24 original synthetic demonstrations. No private logs are read. Each row is category|question|answer. NFC normalization and case-insensitive question deduplication precede a seeded split with one validation and one test item per category. Conflicts abort. Keep this smoke set separate from any quality study.

Run `python vanitas.py train router` to fit an eight-pass word perceptron on CPU. Its optional weights in models/router.json choose a prompt hint. This is independent of Qwen.

## Qwen supervised LoRA
Use a Python virtual environment with at least 7 GiB available RAM before loading. Reserve disk for originals, PyTorch, merged weights and exports. The threshold is a guard, not a guarantee. Run fetch online once. Subsequent training uses local files.

```powershell
python -m pip install -r training-requirements.txt
python vanitas.py train fetch
python vanitas.py train
python vanitas.py train --resume
python vanitas.py export
python vanitas.py export --converter C:\llama.cpp\convert_hf_to_gguf.py
```

Use resume only after interruption with unchanged data and dependencies. The converter is optional and requires a trusted local llama.cpp checkout and its dependencies. The last command writes models/dam-f16.gguf. Keep the original verified Q8 file intact. The CLI currently loads only that baseline. Test exported models separately with llama.cpp.

The experiment freezes original Safetensors and adapts q_proj and v_proj in layer 27 at rank 4 in FP32, batch one, one pass, masking prompt labels. Checkpoints in models/lora include optimizer state after each example. Compare mean per-example validation loss before and after in loss.json. Keep the adapter private until separately reviewed. No CUDA was available to justify QLoRA. No licensed local teacher was selected for distillation. This dataset cannot establish general improvements.
