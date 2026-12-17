"""Master-only recovery never overwrites a receipt or promotes a partial batch."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jsonschema import ValidationError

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
        self.assertEqual(plugin.call("kimodo_status", dict(id=self.job.name)), self.record)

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


if __name__ == "__main__":
    unittest.main()
