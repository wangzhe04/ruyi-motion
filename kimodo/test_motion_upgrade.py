"""Read-only 1.2 receipt replay and frame-budget admission in an upgraded studio."""
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import motion_hyperlink as link
import plugin


def link_directory(actual, alias):
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(actual), str(alias))
    else:
        alias.symlink_to(actual, target_is_directory=True)


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        self.home = root / "1.2" / "studio"
        self.home.mkdir(parents=True)
        installed = root / "2.0"
        installed.mkdir()
        link_directory(self.home, installed / "studio")
        for name in ("plugin.py", "models.json"):
            shutil.copyfile(Path(__file__).with_name(name), installed / name)
        spec = importlib.util.spec_from_file_location("upgraded_motion", installed / "plugin.py")
        self.engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.engine)
        self.key = "b"*32
        self.identity = hashlib.sha256(("ruyi.hyperlink.v1/motion/"+self.key).encode()).hexdigest()[:32]
        self.job = self.home / "jobs" / self.identity
        clip = self.job / "01/motion.npz"
        clip.parent.mkdir(parents=True)
        np.savez(clip, local_rot_mats=np.tile(np.eye(3), (45, 77, 1, 1)), root_positions=np.zeros((45, 3)))
        self.preview = self.home / "motions" / self.identity / "review.mp4"
        self.preview.parent.mkdir(parents=True)
        self.preview.write_bytes(b"legacy preview")
        self.name = clip.relative_to(self.home).as_posix()
        self.digest = link.sha256(clip)
        self.args = dict(segments=[dict(text="Wave", seconds=1.5)], review=True, samples=1,
                         quality=dict(maxRootStepMetres=1., attempts=1))
        movie = self.preview.relative_to(self.home).as_posix()
        files = [self.name, movie]
        items = [dict(path=self.name, type="motion.clip", role="master", candidate=1, fidelity="generated",
                      frames=45, fps=30, skeleton="somaskel77", joints=77, **link.fingerprint(self.job, self.name)),
                 dict(path=movie, type="video", role="preview", candidate=1, **link.fingerprint(self.job, movie))]
        manifest = dict(schema=link.SCHEMA, profile="motion", operation="kimodo_generate", artifacts=items,
                        sources=[], sourceHashes={}, checks=[dict(name="artifact_integrity", status="passed")])
        self.original = dict(id=self.identity, state="done", files=files, result=dict(samples=1, frames=45), rlink=manifest)
        plugin.save(self.job / "request.json", dict(name="kimodo_generate", args=self.args, expectedSources={}))
        plugin.save(self.job / "status.json", self.original)
        plugin.save(self.job / "delivery.json", dict(sha256=link.delivery_digest(self.original)))

    def test_linked_studio_replays_legacy_delivery_without_inventing_metadata(self):
        call = self.engine.call
        original = [(self.job / name).read_bytes() for name in ("status.json", "delivery.json")]
        with patch.object(self.engine.subprocess, "Popen", side_effect=AssertionError("unexpected rerun")):
            replay = call("kimodo_generate", dict(self.args, idempotencyKey=self.key))
            short = dict(self.original, shortId=self.identity[:6])
            self.assertEqual(replay, short)
            self.assertEqual(call("kimodo_generate", dict(self.args, idempotencyKey=self.key, wait=1)), short)
            self.assertNotIn("metrics", replay["rlink"]["artifacts"][0])
            self.assertNotIn("sourceSha256", replay["rlink"]["artifacts"][1])
            self.assertEqual(link.source_fidelity(self.engine.HOME, self.name, self.digest), "generated")
            self.preview.unlink()
            self.assertEqual(call("kimodo_status", dict(id=self.identity))["code"], "motion.artifact_changed")
            view = call("kimodo_status", dict(id=self.identity, scope="masters"))
            self.assertEqual(view["state"], "done")
            self.assertEqual(view["files"], [self.name])
            self.assertEqual(view["rlink"]["artifacts"], self.original["rlink"]["artifacts"][:1])
            self.assertEqual(original, [(self.job / name).read_bytes() for name in ("status.json", "delivery.json")])

    def test_only_entire_studio_can_be_linked(self):
        link_directory(self.job, self.job.parent / ("f"*32))
        with self.assertRaisesRegex(ValueError, "invalid job"):
            self.engine.call("kimodo_status", dict(id="f"*32))

    def test_impossible_patch_never_starts_model_worker(self):
        args = dict(segments=[dict(text="Wave", seconds=1.)], expectedSources={self.name: self.digest})
        span = dict(source=self.name, startFrame=15, endFrame=45)
        robot = "Kimodo-G1-RP-v1"
        with patch.object(self.engine, "ready_models", return_value=[plugin.DEFAULT, robot]), \
                patch.object(self.engine.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())) as launch:
            with self.assertRaisesRegex(ValueError, "exceeds"):
                self.engine.call("kimodo_generate", dict(args, replaceRange=dict(span, startFrame=30, endFrame=60)))
            with self.assertRaisesRegex(ValueError, "skeleton family"):
                self.engine.call("kimodo_generate", dict(args, model=robot, replaceRange=span))
            launch.assert_not_called()
            self.assertEqual(list(self.job.parent.iterdir()), [self.job])
            self.engine.call("kimodo_generate", dict(args, replaceRange=span))
            launch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
