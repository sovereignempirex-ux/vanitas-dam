"""Offline checks. The integration test simulates sd-cli, then runs real FFmpeg."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zlib

import dam
import weights


def info(name, data):
    return dict(name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def png(value):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data))
    rows = (b"\0" + bytes([value, 128, 64])*128)*128
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B",128,128,8,2,0,0,0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class DamTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parts = [info("model.001", b"abc"), info("model.002", b"def")]
        self.entry = dict(info("model", b"abcdef"), assets=self.parts)
        for part, data in zip(self.parts, (b"abc", b"def")):
            (self.root / part["name"]).write_bytes(data)

    def test_join(self):
        result = weights.install(self.root, self.entry, "join")
        self.assertEqual(result.read_bytes(), b"abcdef")
        self.assertEqual(weights.install(self.root, self.entry), result)

    def test_corruption(self):
        (self.root / "model.002").write_bytes(b"zzz")
        with self.assertRaises(ValueError):
            weights.install(self.root, self.entry, "join")
        self.assertFalse((self.root / "model").exists())

    def test_wrong_order(self):
        self.parts.reverse()
        with self.assertRaises(ValueError):
            weights.install(self.root, self.entry, "join")

    def test_traversal(self):
        with self.assertRaises(ValueError):
            weights.install(self.root, info("../escape", b""), "verify")

    def test_bad_frames(self):
        with self.assertRaises(ValueError):
            dam.generate(self.root, "Waves", self.root/"sample.mp4", frames=18)

    def test_overwrite(self):
        dest = self.root/"sample.mp4"
        dest.write_bytes(b"saved")
        with self.assertRaises(ValueError):
            dam.generate(self.root, "Waves", dest)
        self.assertEqual(dest.read_bytes(), b"saved")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_video_pipeline(self):
        real_run = subprocess.run
        def renderer(cmd, **kwargs):
            if "vid_gen" not in cmd:
                return real_run(cmd, **kwargs)
            self.assertEqual(Path(cmd[cmd.index("--prompt-file")+1]).read_text(encoding="utf-8"), "بحر وسماء")
            self.assertEqual(cmd[cmd.index("--video-frames")+1], "5")
            pattern = cmd[cmd.index("-o")+1]
            for i in range(5):
                Path(pattern % i).write_bytes(png(40*i))
        with patch("dam.install", return_value=self.root/"model"), patch("dam.inspect_wan"), patch("dam.subprocess.run", renderer):
            output = dam.generate(self.root, "بحر وسماء", self.root/"example.mp4",
                                  sd_cli="ffmpeg", width=128, height=128, frames=5)
        probe = subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(output)])
        stream = json.loads(probe)["streams"][0]
        self.assertEqual((stream["codec_name"], int(stream["nb_frames"])), ("h264",5))


if __name__ == "__main__":
    unittest.main()
