"""Master-only recovery never overwrites a receipt or promotes a partial batch."""
from contextlib import redirect_stderr
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jsonschema import ValidationError
import numpy as np

import engine
import motion_hyperlink as link
import plugin


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.enterContext(patch.object(plugin, "HOME", self.home))
        self.job = self.home / "jobs" / ("7"*32)
        self.args = dict(id=self.job.name, scope="masters")
        self.job.mkdir(parents=True)
        self.status = self.job / "status.json"
        self.stamp = self.job / "delivery.json"
        self.preview = self.home / "motions" / self.job.name / "review.mp4"
        self.preview.parent.mkdir(parents=True)
        self.preview.write_bytes(b"preview")
        def item(path, role, kind, **attrs):
            name = path.relative_to(self.home).as_posix()
            return dict(path=name, role=role, type=kind, **link.fingerprint(self.job, name), **attrs)
        self.masters = []
        for i in (1, 2):
            path = self.job / f"{i:02d}" / "motion.npz"
            path.parent.mkdir()
            path.write_bytes(bytes([i]))
            self.masters.append(item(path, "master", "motion.clip", candidate=i, frames=60))
        files = self.masters + [item(self.preview, "preview", "video", candidate=2)]
        manifest = dict(operation="kimodo_generate", profile="motion", schema=link.SCHEMA,
                        artifacts=files, checks=[dict(name="artifact_integrity", status="passed")])
        self.record = dict(id=self.job.name, state="done", files=[f["path"] for f in files],
                           result=dict(samples=2, review=dict(frameCount=60)), rlink=manifest)
        plugin.save(self.status, self.record)
        self.digest = link.delivery_digest(self.record)
        plugin.save(self.stamp, dict(sha256=self.digest))

    def test_missing_movie_can_never_be_confused_with_full_receipt(self):
        original = (self.status.read_bytes(), self.stamp.read_bytes())
        scope = plugin.call("kimodo_status", self.args)
        self.assertEqual(scope["code"], "motion.master_verified")
        self.assertEqual(scope["scope"], "masters")
        self.assertEqual(scope["rlink"]["scope"], "masters")
        self.assertNotIn("result", scope)
        self.assertEqual(scope["rlink"]["originDigest"], self.digest)
        self.assertEqual(scope["rlink"]["artifacts"], self.masters)
        checks = {c["name"]: c["status"] for c in scope["rlink"]["checks"]}
        self.assertEqual(checks, dict(artifact_integrity="passed", master_integrity="passed",
                                      auxiliary_integrity="not_verified"))
        self.preview.unlink()
        self.assertEqual(plugin.call("kimodo_status", self.args), scope)
        for name in ("kimodo_status", "kimodo_cancel"):
            regular = plugin.call(name, dict(id=self.job.name))
            self.assertEqual(regular["code"], "motion.artifact_changed")
            self.assertNotIn("scope", regular)
        self.assertEqual((self.status.read_bytes(), self.stamp.read_bytes()), original)
        self.preview.write_bytes(b"preview")
        self.assertEqual(plugin.call("kimodo_status", dict(id=self.job.name)), dict(self.record, shortId=self.job.name[:6]))

    def test_any_bad_master_or_metadata_invalidates_recovery(self):
        for master in self.masters:
            path = self.home / master["path"]
            content = path.read_bytes()
            path.write_bytes(b"x")
            rejected = plugin.call("kimodo_status", self.args)
            self.assertEqual(rejected["code"], "motion.artifact_changed")
            self.assertNotIn("rlink", rejected)
            path.write_bytes(content)
        record = self.record
        record["rlink"]["artifacts"].pop(0)
        record["files"].pop(0)
        plugin.save(self.status, record)
        self.assertEqual(plugin.call("kimodo_status", self.args)["state"], "failed")
        plugin.save(self.stamp, dict(sha256=link.delivery_digest(record)))
        self.assertEqual(plugin.call("kimodo_status", self.args)["state"], "failed")
        plugin.save(self.status, dict(id=self.job.name, state="done", files=[]))
        self.stamp.unlink()
        self.assertEqual(plugin.call("kimodo_status", self.args)["state"], "failed")
        self.assertEqual(plugin.call("kimodo_status", dict(id=self.job.name))["state"], "done")

    def test_scope_only_valid_on_explicit_status_requests(self):
        for name in ("kimodo_cancel", "motion_analyze"):
            with self.assertRaises(ValidationError):
                plugin.call(name, self.args if name == "kimodo_cancel" else
                            dict(source="inbox/test.npz", scope="masters"))
        with self.assertRaises(ValidationError):
            plugin.call("kimodo_status", dict(self.args, scope="file"))


class AutomaticReviewTests(unittest.TestCase):
    def setUp(self):
        from compose import skeleton
        from motion_quality import pose_tracks
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.enterContext(patch.object(plugin, "HOME", self.home))
        self.enterContext(patch.object(engine, "HOME", self.home))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.args = dict(samples=2, review=True, reviewCandidate=2,
                         segments=[dict(text="Wave gently.", seconds=1)])
        rot = np.tile(np.eye(3), (30, 77, 1, 1))
        self.batch = [pose_tracks(rot, np.tile([x, .97, 0.], (30, 1)), skeleton(77), 30) for x in (0., .1)]
        self.enterContext(patch.object(engine, "convert", side_effect=lambda src, dst, args: dst.write_text("bvh")))

    def run_generation(self, token, failure, policy=None):
        from motion_revise import search
        job = self.home / "jobs" / (token*32)
        job.mkdir(parents=True)
        batch, seed, quality = search(lambda seed: self.batch, policy, 42, samples=2)
        prepared = dict(batch=batch, original=None, quality=quality, tracks=[], device="cpu", fps=30,
                        segmentFrames=[30], meta=dict(model=plugin.DEFAULT, seed=seed, diffusion_steps=10))
        args = dict(self.args, quality=policy) if policy else self.args
        plugin.save(job / "request.json", dict(name="kimodo_generate", args=args, expectedSources={}))
        with patch.object(engine, "run_model", return_value=prepared), patch.object(engine, "review", side_effect=failure):
            engine.work(job)
        return job, plugin.call("kimodo_status", dict(id=job.name))

    def test_missing_optional_preview_yields_explicit_partial_masters(self):
        for token, policy in (("1", None), ("2", dict(maxRootStepMetres=.02))):
            job, status = self.run_generation(token, RuntimeError("renderer unavailable"), policy)
            self.assertEqual((status["state"], status["code"]), ("partial", "motion.partial"), status)
            self.assertIsNone(status["timing"]["firstPreviewMs"])
            reason = dict(candidate=2, reason="preview_failed")
            self.assertEqual(status["result"]["reviewUnavailable"], reason)
            check = dict(name="preview_unavailable", status="not_verified", **reason)
            self.assertIn(check, status["rlink"]["checks"])
            if policy:
                self.assertTrue(status["rlink"]["quality"]["passed"])
            else:
                self.assertNotIn("quality", status["rlink"])
            view = plugin.call("kimodo_status", dict(id=job.name, scope="masters"))
            self.assertEqual((view["state"], view["code"]), ("partial", "motion.partial"))
            self.assertIn(check, view["rlink"]["checks"])
            masters = view["rlink"]["artifacts"]
            self.assertEqual([m["candidate"] for m in masters], [1, 2])
            self.assertNotEqual(masters[0]["generationFingerprint"], masters[1]["generationFingerprint"])
            with self.assertRaisesRegex(ValueError, "requested candidate"):
                link.describe(job, "kimodo_generate", dict(self.args, reviewCandidate=3),
                              dict(status["result"], reviewUnavailable=dict(reason, candidate=3)), {})
            self.assertFalse((self.home / "motions" / job.name).exists())
            (job / "02/motion.npz").write_bytes(b"changed")
            self.assertEqual(plugin.call("kimodo_status", dict(id=job.name))["state"], "failed")
            self.assertEqual(plugin.call("kimodo_status", dict(id=job.name, scope="masters"))["state"], "failed")

    def test_cancellation_master_changes_and_explicit_review_failures_do_not_downgrade(self):
        job, cancelled = self.run_generation("3", InterruptedError())
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertNotIn("rlink", cancelled)
        def corrupt(job, master, args):
            master.write_bytes(b"bad")
            raise RuntimeError("renderer stopped")
        _, status = self.run_generation("4", corrupt)
        self.assertEqual(status["state"], "failed")
        self.assertNotIn("rlink", status)
        def swap_other(job, master, args):
            (job / "01/motion.npz").write_bytes(master.read_bytes())
            raise RuntimeError("renderer stopped")
        _, swapped = self.run_generation("7", swap_other)
        self.assertEqual(swapped["state"], "failed")
        self.assertIn("identity changed", swapped["error"])
        job, partial = self.run_generation("5", RuntimeError("renderer unavailable"))
        master = next(a for a in partial["rlink"]["artifacts"] if a["role"] == "master")
        retry = self.home / "jobs" / ("6"*32)
        retry.mkdir()
        plugin.save(retry / "request.json", dict(name="kimodo_review", args=dict(source=master["path"]),
                                               expectedSources={master["path"]: master["sha256"]}))
        with patch.object(engine, "review", side_effect=RuntimeError("failed standalone render")):
            engine.work(retry)
        self.assertEqual(plugin.call("kimodo_status", dict(id=retry.name))["state"], "failed")


if __name__ == "__main__":
    unittest.main()
