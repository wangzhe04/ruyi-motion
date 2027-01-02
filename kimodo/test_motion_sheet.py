"""The contact sheet of a review: which frames are allowed, what is refused, what reaches the renderer."""
import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import engine
import motion_hyperlink as link
import plugin


class SheetFrameTests(unittest.TestCase):
    def test_the_film_shows_the_frames_of_its_window(self):
        self.assertEqual(plugin.review_window(dict(), 70), (0, 69))
        self.assertEqual(plugin.review_window(dict(start=1, seconds=.5), 300), (30, 44))
        self.assertEqual(plugin.review_window(dict(start=1, seconds=.5, fps=24), 300), (30, 43))
        # A clip that ends first ends the film.
        self.assertEqual(plugin.review_window(dict(start=1, seconds=5), 60), (30, 59))

    def test_frames_after_the_film_use_its_last_sample(self):
        near, notes = dict(frames=[60, 62, 65]), []
        self.assertEqual(plugin.check_sheet_frames(near, 60, notes=notes), [59])
        self.assertEqual(near["frames"], [59])
        self.assertEqual(len(notes), 3)
        # The clip has these, so another picture would pass for them.
        with self.assertRaisesRegex(ValueError, "Frame 60 .*frames 0 to 59"):
            plugin.check_sheet_frames(dict(seconds=2, frames=[60, 62, 65]), 300)
        for frames in ([0, 69, 70, 72], [90], [3, 500]):
            self.assertEqual(plugin.check_sheet_frames(dict(frames=frames), 70)[-1], 69)
        with self.assertRaisesRegex(ValueError, "Frame 29 is not in the film. It shows frames 30 to 44"):
            plugin.check_sheet_frames(dict(frames=[29], start=1, seconds=.5), 300)
        with self.assertRaisesRegex(ValueError, "Frame 60 .*frames 0 to 59"):
            plugin.check_sheet_frames(dict(frames=[60], start=2), 60)

    def test_film_ends_before_the_frame_count(self):
        self.assertEqual(plugin.check_sheet_frames(dict(frames=[123]), 123), [122])
        self.assertEqual(plugin.review_window(dict(fps=60), 70), (0, 69))

    def test_sheet_uses_nearest_film_samples(self):
        for frames in ([1], [0, 1, 2]):
            with self.subTest(frames=frames):
                args = dict(sourceFps=60, fps=30, frames=frames)
                self.assertEqual(plugin.check_sheet_frames(dict(args), 60), [0] if len(frames) == 1 else [0, 1])
                self.assertEqual(plugin.check_sheet_frames(dict(args, fps=60), 60), frames)
        self.assertEqual(plugin.check_sheet_frames(dict(sourceFps=60, fps=30, frames=[4, 0, 2]), 60), [0, 1, 2])

    def test_start_retry_includes_the_requested_frame(self):
        args = dict(source="inbox/motion.npz", start=45, sourceFps=24, fps=24, frames=[45])
        with (patch.object(plugin, "source", return_value=Path(args["source"])),
              patch.object(Path, "is_file", return_value=True),
              patch.object(plugin, "read", return_value=dict(frames=60)),
              self.assertRaisesRegex(ValueError, "Frame 45 is start") as error):
            plugin.submit("kimodo_review", args, {}, None)
        args["start"] = float(re.search(r"is start ([0-9]+\.[0-9]+)", str(error.exception))[1])
        self.assertEqual(plugin.check_sheet_frames(args, 60), [0])
        self.assertEqual(args["start"], 1.875)

    def test_start_advice_uses_the_source_rate(self):
        args = dict(source="inbox/motion.npz", start=48, sourceFps=24)
        with (patch.object(plugin, "source", return_value=Path(args["source"])),
              patch.object(Path, "is_file", return_value=True),
              patch.object(plugin, "read", return_value=dict(frames=120)),
              self.assertRaisesRegex(ValueError, "Frame 48 is start 2.00")):
            plugin.submit("kimodo_review", args, {}, None)

    def test_the_tool_accepts_longer_lists_and_shows_sixteen_frames(self):
        from jsonschema import ValidationError, validate
        schema = plugin.TOOLS["kimodo_review"]["inputSchema"]
        validate(dict(source="a.npz", view="follow", frames=list(range(16))), schema)
        request = dict(source="a.npz", frames=list(range(35)))
        validate(request, schema)
        notes = []
        plugin.review_request(request, notes)
        self.assertEqual((len(request["frames"]), request["frames"][-1]), (16, 34))
        self.assertIn("16", notes[0])
        for bad in (dict(view="left"), dict(frames=[]), dict(frames=[-1]), dict(frames=[1.5])):
            with self.assertRaises(ValidationError):
                validate(dict(source="a.npz", **bad), schema)

    def test_review_refuses_before_the_renderer_starts_and_numbers_a_cut_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            job = root / "jobs" / ("5" * 32)
            job.mkdir(parents=True)
            source = root / "source.npz"
            np.savez(source, posed_joints=np.zeros((9600, 22, 3), dtype=np.float32))
            seen = []

            def renderer(*args, input, **kwargs):
                folder = Path(json.loads(input)["directory"])
                seen.append(plugin.read(folder / "request.json"))
                plugin.save(folder / "report.json", dict(summary=dict(frameCount=15, fps=30)))
                for name in ("motion.json", "review.mp4", "sheet.png", "animation.blend"):
                    (folder / name).write_bytes(b"fixture")
                return SimpleNamespace(returncode=0)
            with patch.object(engine, "HOME", root), patch.object(engine.subprocess, "run", side_effect=renderer) as proc:
                with self.assertRaisesRegex(ValueError, "Frame 100 is not in the film. It shows frames 4500 to 4514"):
                    engine.review(job, source, dict(start=150, seconds=.5, frames=[100]))
                proc.assert_not_called()
                engine.review(job, source, dict(start=150, seconds=.5, frames=[4500, 4514], view="side"))
            options = seen[0]
            # The renderer gets frames as numbered in the source, and how far its own copy starts from the source's first frame.
            self.assertEqual((options["frames"], options["view"], options["frameOffset"]), ([4500, 4514], "side", 4499))
            self.assertAlmostEqual(options["start"] * 30 + options["frameOffset"], 4500)

    def test_what_the_renderer_cannot_do_is_said_in_words(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            job, source = root / "jobs" / ("6" * 32), root / "source.npz"
            job.mkdir(parents=True)
            np.savez(source, posed_joints=np.zeros((60, 22, 3), dtype=np.float32))

            def old(*args, input, **kwargs):
                folder = Path(json.loads(input)["directory"])
                plugin.save(folder / "report.json", dict(summary=dict(frameCount=15, fps=30)))
                for name in ("motion.json", "review.mp4", "animation.blend"):
                    (folder / name).write_bytes(b"fixture")
                return SimpleNamespace(returncode=0)
            with patch.object(engine, "HOME", root):
                with patch.object(engine.subprocess, "run", side_effect=old), self.assertRaisesRegex(RuntimeError, "Motion Reference is older than this engine"):
                    engine.review(job, source, dict(seconds=.5))
                said = SimpleNamespace(returncode=1, stdout=b'{"code": "frames_outside"}')
                with patch.object(engine.subprocess, "run", return_value=said), self.assertRaisesRegex(ValueError, "A frame in frames is not in the film"):
                    engine.review(job, source, dict(seconds=.5))

    def test_the_sheet_is_an_artifact_of_the_job(self):
        self.assertEqual(link.kind("sheet.png", {}), ("image", "preview"))
        self.assertEqual(link.kind("review.mp4", {}), ("video", "preview"))


if __name__ == "__main__":
    unittest.main()
