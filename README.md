# Vanitas DAM

A local text-to-video model bundle for Vanitas. This release packages the existing [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) model in a CPU-friendly format. Vanitas DAM names the bundle and inference settings. No new training or fine-tuning was performed.

[Download v1.0.0](https://github.com/sovereignempirex-ux/vanitas-dam/releases/tag/v1.0.0) · [Pinned sources and SHA-256 checksums](manifest.json)

| Component | Format | Source |
| --- | --- | --- |
| Wan 2.1 text-to-video | Q4_K_M GGUF | [samuelchristlie](https://huggingface.co/samuelchristlie/Wan2.1-T2V-1.3B-GGUF) |
| UMT5 XXL text encoder | Q3_K_S GGUF | [city96](https://huggingface.co/city96/umt5-xxl-encoder-gguf) |
| Wan 2.1 VAE | safetensors | [Comfy-Org](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged) |

## Loading the weights

Download the four release assets. Join the two encoder parts in numeric order. On Windows use the following command in Command Prompt.

```bat
copy /b umt5-xxl-encoder-Q3_K_S.gguf.001+umt5-xxl-encoder-Q3_K_S.gguf.002 umt5-xxl-encoder-Q3_K_S.gguf
```

On Linux or macOS use

```sh
cat umt5-xxl-encoder-Q3_K_S.gguf.001 umt5-xxl-encoder-Q3_K_S.gguf.002 > umt5-xxl-encoder-Q3_K_S.gguf
```

Alternatively, use the three direct URLs in the manifest to download the original files without splitting. Verify the SHA-256 of each complete file before loading. Use a Wan 2.1-compatible inference engine that supports GGUF, such as [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp). Supply the diffusion model, text encoder and VAE separately.

## Suggested settings

The lightweight preset uses Euler, CFG 5.5, flow shift 3, 10 steps and 29 frames at 352 × 208. For a longer clip try 41 frames. For more detail try 15 steps. Playback at 9 fps produces about 3.2 or 4.6 seconds. CPU rendering can take tens of minutes. Low resolution and quantization can affect fine textures, motion and text. Video encoding, interpolation and platform services are separate from these weights.

## License and provenance

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). This repository contains only the model distribution and documentation.
