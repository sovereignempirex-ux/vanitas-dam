# Vanitas DAM 2.0 · Wan 2.1 T2V 14B

Vanitas DAM 2.0 packages the [Wan 2.1 text-to-video 14B model](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) using [city96's Q4_K_M GGUF](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf). The video generator replaces the 1.3B version. The two models are independent. No additional training, coding model, or application service is included.

The GGUF tensor table contains 1,095 tensors across the model, including 40 transformer blocks. The shapes total 14,288,491,584 parameter entries. The complete bundle is 13,236,886,518 bytes. File size alone does not determine memory requirements.

## Run the model

Use Python 3.10+ and install [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) with Wan video generation support, plus FFmpeg with libx264. Make `sd-cli` and `ffmpeg` available on PATH or pass their paths via `--sd-cli` and `--ffmpeg`. The Python code has no pip dependencies.

```sh
python dam.py download
python dam.py verify
python dam.py generate --prompt "A red sailboat glides past a pine forest at sunrise, wide shot" --output sailboat.mp4
```

The default download uses pinned upstream files. For a different directory put `--weights PATH` before the subcommand. Interrupted upstream downloads can be resumed with the same command. Generation runs offline, checks the model, invokes sd-cli, checks the frame sequence and encodes an H.264 MP4. Choose a new output filename each time.

For a short smoke test after installation try

```sh
python dam.py generate --prompt "Waves on a rocky coast" --output test.mp4 --frames 9 --steps 6 --width 320 --height 192 --low-memory
```

Use `python dam.py generate --help` for tuning options. The CLI uses Euler, 50 steps, 16 fps and 81 frames by default. RAM and runtime depend heavily on hardware and backend. The low-memory preset uses disk-backed weights and VAE tiles. It cannot guarantee a fit on a particular device.

Run `python -m unittest -v test_dam` for offline tests. The video test uses simulated renderer frames and real FFmpeg when FFmpeg and FFprobe are installed. It does not measure generation quality.


## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for upstream credits. No server code or user data is distributed here.
