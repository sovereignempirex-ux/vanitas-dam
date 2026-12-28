# Vanitas DAM · Local text 1.0.0 Experimental

The Qwen text CLI is experimental. Setup requires network access and a compatible CPU wheel or C++ build tools. Run in PowerShell from this directory with Python 3.10+. After setup, chat works from local files only. See [validation status](BENCHMARKS.md) before use.

~~~powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python vanitas.py setup
python vanitas.py status
python vanitas.py train router
python vanitas.py chat
python vanitas.py run "اشرحلي الفرق بين القائمة والمجموعة"
python vanitas.py run "Add 4 and 8" --mode tool
python vanitas.py run "Return a JSON object with key city" --mode json
python vanitas.py benchmark
node vanitas.mjs config
python -m unittest
~~~

Use /exit to unload. The Windows launcher vanitas-dam.cmd accepts the same arguments. [Model card](MODEL_CARD.md) · [Training and export](TRAINING.md) · [Architecture](ARCHITECTURE.md) · [Attribution](THIRD_PARTY_NOTICES.md)

# Vanitas DAM 2.0 · Wan 2.1 T2V 14B

[Download the 14B weights](https://github.com/sovereignempirex-ux/vanitas-dam/releases/tag/v2.0.0) · [Manifest and checksums](manifest.json) · [Previous 1.3B release](https://github.com/sovereignempirex-ux/vanitas-dam/releases/tag/v1.0.0)

Vanitas DAM 2.0 packages the [Wan 2.1 text-to-video 14B model](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) using [city96's Q4_K_M GGUF](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf). The video generator replaces the 1.3B version. The two models are independent. No additional training, coding model, or application service is included.

The GGUF tensor table contains 1,095 tensors across the model, including 40 transformer blocks. The shapes total 14,288,491,584 parameter entries. The complete bundle is 13,236,886,518 bytes. File size alone does not determine memory requirements.

| Required file | Bytes | Download from GitHub |
| --- | ---: | --- |
| `wan2.1-t2v-14b-Q4_K_M.gguf` | 10,124,581,504 | [v2.0.0](https://github.com/sovereignempirex-ux/vanitas-dam/releases/tag/v2.0.0), parts 001–010 |
| `umt5-xxl-encoder-Q3_K_S.gguf` | 2,858,489,696 | [v1.0.0](https://github.com/sovereignempirex-ux/vanitas-dam/releases/tag/v1.0.0), parts 001–002 |
| `wan_2.1_vae.safetensors` | 253,815,318 | [v1.0.0](https://github.com/sovereignempirex-ux/vanitas-dam/releases/tag/v1.0.0), one file |

## Download and verify

If upgrading from 1.0, keep the existing UMT5 encoder and VAE. Only the new video model is needed. For an initial installation, obtain all three files. Each component in [manifest.json](manifest.json) also has a pinned upstream URL for the complete file.

## Run the model

Use Python 3.10+ and install [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) with Wan video generation support, plus FFmpeg with libx264. Make `sd-cli` and `ffmpeg` available on PATH or pass their paths via `--sd-cli` and `--ffmpeg`. The Python code has no pip dependencies.

```sh
python dam.py download
python dam.py verify
python dam.py generate --prompt "A red sailboat glides past a pine forest at sunrise, wide shot" --output sailboat.mp4
```

The default download uses pinned upstream files. For automatic downloads from GitHub use `python dam.py download --source github`. Allow 27 GB if you keep split and joined files. If you have the numbered GitHub parts in `models/`, run `python dam.py join`. For a different directory put `--weights PATH` before the subcommand. Interrupted upstream downloads can be resumed with the same command. Generation runs offline, checks the model, invokes sd-cli, checks the frame sequence and encodes an H.264 MP4. Choose a new output filename each time.

For a short smoke test after installation try

```sh
python dam.py generate --prompt "Waves on a rocky coast" --output test.mp4 --frames 9 --steps 6 --width 320 --height 192 --low-memory
```

Use `python dam.py generate --help` for tuning options. The CLI uses Euler, 50 steps, 16 fps and 81 frames by default. RAM and runtime depend heavily on hardware and backend. The low-memory preset uses disk-backed weights and VAE tiles. It cannot guarantee a fit on a particular device.

Run `python -m unittest -v test_dam` for offline tests. The video test uses simulated renderer frames and real FFmpeg when FFmpeg and FFprobe are installed. It does not measure generation quality.

## Inference

Use a Wan-compatible runtime with GGUF support such as [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp). Load the joined 14B diffusion file, UMT5 encoder and VAE into their respective slots. Do not load a numbered part as a standalone model.

The upstream model supports 480p and 720p. The manifest includes a suggested 480p configuration based on [Wan's reference settings](https://github.com/Wan-Video/Wan2.1). Adjust for available memory and runtime support. Release checks cover weight structure and file integrity. Inference speed, memory use and output quality have not been benchmarked on this distribution.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for upstream credits. No server code or user data is distributed here.
