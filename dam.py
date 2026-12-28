"""Vanitas DAM 2.x CLI. Python 3.10+, stable-diffusion.cpp and FFmpeg."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from weights import components, inspect_wan, install


def generate(weights, prompt, output, *, sd_cli="sd-cli", ffmpeg="ffmpeg",
             width=832, height=480, frames=81, steps=50, seed=42, fps=16,
             guidance=5.0, shift=5.0, threads=4, low_memory=False):
    """Generate an MP4 with the local 14B bundle. No network requests."""
    prompt = prompt.strip()
    if not prompt or len(prompt) > 4000 or "\0" in prompt or "<lora:" in prompt.lower():
        raise ValueError("Use a plain text prompt of 1 to 4000 characters")
    if min(width, height) < 128 or max(width, height) > 1280 or width % 16 or height % 16:
        raise ValueError("Use dimensions divisible by 16 between 128 and 1280")
    if not (5 <= frames <= 81 and frames % 4 == 1):
        raise ValueError("Wan needs 4n+1 frames, from 5 to 81")
    if not (1 <= steps <= 100 and 1 <= fps <= 60 and 1 <= threads <= 128
            and 0 <= seed < 2**31 and 0 < guidance <= 20 and 0 < shift <= 20):
        raise ValueError("Invalid sampling parameters")
    output = Path(output).resolve()
    if output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("Choose a new .mp4 output path")
    for binary in (sd_cli, ffmpeg):
        if not shutil.which(binary):
            raise FileNotFoundError(f"Missing executable: {binary}")
    paths = {k: install(Path(weights).resolve(), item) for k, item in components().items()}
    inspect_wan(paths["diffusion"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        root = Path(scratch)
        prompt_path = root / "prompt.txt"
        prompt_path.write_text(" ".join(prompt.splitlines()), encoding="utf-8")
        pattern = str(root / "frame_%03d.png")
        cmd = [sd_cli, "-M", "vid_gen", "--diffusion-model", str(paths["diffusion"]),
               "--t5xxl", str(paths["text_encoder"]), "--vae", str(paths["vae"]),
               "--prompt-file", str(prompt_path), "-W", str(width), "-H", str(height),
               "--video-frames", str(frames), "--fps", str(fps), "--steps", str(steps),
               "--cfg-scale", str(guidance), "--flow-shift", str(shift), "-s", str(seed),
               "--threads", str(threads), "--sampling-method", "euler",
               "-n", "blur, flicker, watermark, subtitles, duplicate frames", "-o", pattern]
        if low_memory:
            cmd.extend(["--mmap", "--params-backend", "disk", "--disable-prefetch",
                        "--vae-tiling", "--vae-tile-size", "256x256"])
        subprocess.run(cmd, check=True)
        if not all((root / f"frame_{i:03d}.png").is_file() for i in range(frames)):
            raise RuntimeError("Renderer returned an incomplete frame sequence")
        video = root / "result.mp4"
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-framerate", str(fps),
                        "-start_number", "0", "-i", pattern, "-frames:v", str(frames),
                        "-map_metadata", "-1", "-an", "-pix_fmt", "yuv420p", "-c:v",
                        "libx264", "-crf", "16", "-movflags", "+faststart", str(video)], check=True)
        with video.open("rb") as file:
            if file.read(8)[4:] != b"ftyp":
                raise RuntimeError("Invalid MP4 output")
        # Publish atomically without replacing an existing user file.
        import os
        if os.name == "nt":
            os.rename(video, output)  # Windows refuses an existing destination
        else:
            os.link(video, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("models"))
    sub = parser.add_subparsers(dest="task", required=True)
    fetch = sub.add_parser("download")
    fetch.add_argument("--source", choices=["upstream", "github"], default="upstream")
    sub.add_parser("verify")
    sub.add_parser("join")
    render = sub.add_parser("generate")
    render.add_argument("--prompt", required=True)
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--sd-cli", default="sd-cli")
    render.add_argument("--ffmpeg", default="ffmpeg")
    render.add_argument("--low-memory", action="store_true")
    for name, value in dict(width=832, height=480, frames=81, steps=50, seed=42,
                            fps=16, guidance=5.0, shift=5.0, threads=4).items():
        render.add_argument("--"+name, type=type(value), default=value)
    args = vars(parser.parse_args())
    task = args.pop("task")
    try:
        if task == "generate":
            print(generate(**args))
        else:
            for role, item in components().items():
                path = install(args["weights"], item, args.get("source", task))
                if role == "diffusion":
                    print(json.dumps(inspect_wan(path)))
                print("Verified", path)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Vanitas DAM: {exc}\n")


if __name__ == "__main__":
    main()
