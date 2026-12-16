"""Blender 子进程失败和产物校验，无需安装 Blender。"""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_sim


class RenderOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.video = Path(tmp.name) / "demo.mp4"
        self.stills = self.video.parent / "stills"

    def render(self, frames=None):
        run_sim.render_video("blender", "scene.json", "poses.json", str(self.video), frames)

    @patch.object(subprocess, "run")
    def test_publish_complete_batch(self, run):
        video_header = b"\x00\x00\x00\x18ftypisom" + bytes(12)
        png_header = b"\x89PNG\r\n\x1a\n" + bytes(32)

        def produce(cmd, **kwargs):
            output = Path(cmd[cmd.index("--out") + 1])
            if "--still-frames" in cmd:
                frames = cmd[cmd.index("--still-frames") + 1]
                self.assertEqual(frames, "0,2")
                directory = output.parent / "stills"
                directory.mkdir()
                for i in (0, 2):
                    (directory / f"frame_{i:04d}.png").write_bytes(png_header)
            else:
                output.write_bytes(video_header)
            return subprocess.CompletedProcess(cmd, 0)

        run.side_effect = produce
        self.video.write_bytes(b"old")
        self.render()
        self.render([0, 2, 0])
        self.assertEqual(self.video.read_bytes(), video_header)
        for i in (0, 2):
            self.assertEqual((self.stills / f"frame_{i:04d}.png").read_bytes(), png_header)
        self.assertFalse(list(self.video.parent.glob(".render-*")))

    @patch.object(subprocess, "run")
    def test_script_failure_propagates(self, run):
        run.return_value.returncode = 1
        with self.assertRaisesRegex(RuntimeError, "退出码 1"):
            self.render()
        cmd = run.call_args.args[0]
        index = cmd.index("--python-exit-code")
        self.assertEqual(cmd[index + 1], "1")
        self.assertLess(index, cmd.index("--python"))

    @patch.object(subprocess, "run")
    def test_zero_exit_cannot_reuse_old_video(self, run):
        run.return_value.returncode = 0
        self.video.write_bytes(b"old")
        with self.assertRaises(RuntimeError):
            self.render()
        self.assertEqual(self.video.read_bytes(), b"old")

    @patch.object(subprocess, "run")
    def test_empty_or_invalid_video(self, run):
        for data in (b"", b"Blender log instead of video"):
            def produce(cmd, **kwargs):
                Path(cmd[cmd.index("--out") + 1]).write_bytes(data)
                return subprocess.CompletedProcess(cmd, 0)

            run.side_effect = produce
            with self.subTest(data=data), self.assertRaises(RuntimeError):
                self.render()

    @patch.object(subprocess, "run")
    def test_all_stills_must_be_new(self, run):
        self.stills.mkdir()
        stale = self.stills / "frame_0002.png"
        stale.write_bytes(b"old")

        def incomplete(cmd, **kwargs):
            folder = Path(cmd[cmd.index("--out") + 1]).parent / "stills"
            folder.mkdir(exist_ok=True)
            (folder / "frame_0000.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(32))
            return subprocess.CompletedProcess(cmd, 0)

        run.side_effect = incomplete
        with self.assertRaisesRegex(RuntimeError, "frame_0002.png"):
            self.render([0, 2])
        self.assertEqual(stale.read_bytes(), b"old")
        self.assertFalse((self.stills / "frame_0000.png").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
