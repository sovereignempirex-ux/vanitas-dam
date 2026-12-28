"""Weight verification and installation. No imports outside the standard library."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import struct
from urllib.request import Request, urlopen

MANIFEST = Path(__file__).with_name("manifest.json")
CHUNK = 4 * 1024 * 1024


def components():
    catalog = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {entry["role"]: entry for entry in catalog["components"]}


def filename(entry):
    name = entry["name"]
    if not name or name in (".", "..") or any(c in name for c in "/\\:"):
        raise ValueError("Invalid component filename")
    return name


def verify(path, info, output=None):
    if path.stat().st_size != info["bytes"]:
        raise ValueError(f"Wrong length for {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(CHUNK), b""):
            digest.update(block)
            if output is not None:
                output.write(block)
    if digest.hexdigest() != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def download(url, temp, size):
    if not url.startswith(("https://huggingface.co/", "https://github.com/")):
        raise ValueError("Unexpected download host")
    offset = temp.stat().st_size if temp.exists() else 0
    if offset == size:
        return
    if offset > size:
        raise ValueError("Partial file exceeds expected size")
    req = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    with urlopen(req, timeout=120) as response:
        if response.status == 200:
            offset = 0
        elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError("Invalid byte range")
        with temp.open("ab" if offset else "wb") as dst:
            for block in iter(lambda: response.read(CHUNK), b""):
                offset += len(block)
                if offset > size:
                    raise ValueError("Unexpected response size")
                dst.write(block)


def install(root, info, source="verify"):
    """Only publish a complete verified file. Interrupted downloads can resume."""
    dest = root / filename(info)
    if dest.exists() or source == "verify":
        verify(dest, info)
        return dest
    root.mkdir(parents=True, exist_ok=True)
    if source == "upstream":
        tmp = dest.with_name(dest.name + ".download")
        download(info["url"], tmp, info["bytes"])
    elif source in ("github", "join"):
        parts = info.get("assets", [])
        if not parts:
            raise ValueError("No GitHub parts in this manifest")
        if len(parts) == 1:
            item = parts[0]
            if (filename(item), item["sha256"], item["bytes"]) != (dest.name, info["sha256"], info["bytes"]):
                raise ValueError("Inconsistent single asset")
            if source == "join":
                raise FileNotFoundError(dest)
            return install(root, item, "upstream")
        tmp = dest.with_name(dest.name + ".joining")
        with tmp.open("wb") as output:
            for index, part in enumerate(parts, 1):
                if filename(part) != f"{dest.name}.{index:03d}":
                    raise ValueError("Unexpected part order")
                if source == "github":
                    install(root, part, "upstream")
                verify(root / part["name"], part, output)
    else:
        raise ValueError("Unsupported source")
    try:
        verify(tmp, info)
    except ValueError:
        if tmp.stat().st_size >= info["bytes"]:
            tmp.unlink()
        raise
    tmp.replace(dest)
    return dest


def inspect_wan(path):
    """Read GGUF tensor shapes without materializing the weights in RAM."""
    with path.open("rb") as stream:
        def number(fmt):
            return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

        def string():
            size = number("Q")
            if size > 4096:
                raise ValueError("Invalid header string")
            return stream.read(size).decode()

        if stream.read(4) != b"GGUF" or number("I") != 3:
            raise ValueError("Expected GGUF v3")
        tensors, fields = number("Q"), number("Q")
        if tensors > 10000 or fields > 256:
            raise ValueError("Unexpected GGUF header")
        meta = {}
        for _ in range(fields):
            key, kind = string(), number("I")
            if kind not in (4, 8):
                raise ValueError("Unsupported metadata type")
            meta[key] = string() if kind == 8 else number("I")
        if meta.get("general.architecture") != "wan":
            raise ValueError("Expected a Wan checkpoint")
        blocks = set()
        count = 0
        for _ in range(tensors):
            key, rank = string(), number("I")
            if not 1 <= rank <= 5:
                raise ValueError("Unexpected tensor rank")
            count += math.prod(number("Q") for _ in range(rank))
            number("I")  # storage type
            number("Q")  # data offset
            if key.startswith("blocks."):
                blocks.add(int(key.split(".")[1]))
        if blocks != set(range(40)) or count != 14288491584:
            raise ValueError("Expected the Vanitas DAM 2.0 14B tensor layout")
        return {"tensors": tensors, "blocks": len(blocks), "parameters": count}
