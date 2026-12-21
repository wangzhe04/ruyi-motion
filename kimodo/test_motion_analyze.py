"""Check diagnostic provenance and quality assessments using real CPU FK."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import engine
import motion_hyperlink as link
import plugin


class AnalyzeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for folder in ("jobs", "motions", "inbox"):
            (self.root / folder).mkdir()
        for module in (engine, plugin):
            self.enterContext(patch.object(module, "HOME", self.root))
        self.job = self.root / "jobs" / ("d" * 32)
        self.job.mkdir()
        self.source = self.root / "inbox/clip.npz"
        self.create_clip()

    def create_clip(self, n=77):
        r = np.tile(np.eye(3), (41, n, 1, 1))
        p = np.tile([0., .85, 0.], (41, 1))
        p[:, 0] = .003*np.arange(41)
        # Deliberately stale auxiliary positions must not become contact evidence.
        np.savez(self.source, local_rot_mats=r, root_positions=p, posed_joints=np.zeros((41, n, 3)))

    def run_report(self, **params):
        args = dict(source="inbox/clip.npz", **params)
        digest = link.sha256(self.source)
        plugin.save(self.job / "request.json",
                    dict(name="motion_analyze", args=args, expectedSources={args["source"]: digest}))
        engine.work(self.job)
        status = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(status["state"], "done", status)
        self.assertEqual(link.sha256(self.source), digest)
        item, = status["rlink"]["artifacts"]
        self.assertEqual(item["sourceSha256"], digest)
        self.assertEqual(item["metrics"], status["result"]["metrics"])
        self.assertEqual(plugin.read(self.job / "analysis.json"), status["result"])
        return status["rlink"]["analysis"]

    def test_real_fk_and_original_frame_markers(self):
        result = self.run_report(startFrame=5, endFrame=36, groundMetres=0, loopMode="travel",
                                 limits={"maxContactDriftMetres": .03, "maxContactStepMetres": .005},
                                 targets=[dict(frame=12, joint="left-hand", position=[0, 8, 0])])
        self.assertEqual(result["frames"], 31)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["metrics"]["contactPairs"], 30)
        self.assertEqual(result["metrics"]["driftWindow"], [5, 36])
        self.assertEqual(result["metrics"]["driftPeakFrame"], 35)
        self.assertAlmostEqual(result["metrics"]["maxContactDriftMetres"], .09)
        self.assertAlmostEqual(result["loop"]["rootGapMetres"], 0.)
        self.assertAlmostEqual(result["loop"]["travelMetres"][0], .09)
        self.assertAlmostEqual(result["profile"]["averageSpeedMetresPerSecond"], .09)
        self.assertEqual([i["frames"] for i in result["issues"]], [[5, 36], [12, 13]])

    def test_native_rate_and_missing_contacts(self):
        for n in (22, 30, 34, 77):
            with self.subTest(joints=n):
                self.create_clip(n)
                result = self.run_report(sourceFps=60, loopMode="inPlace", limits={"maxContactStepMetres": .05})
                self.assertEqual(result["status"], "inconclusive")
                self.assertEqual(result["frames"], 41)
                self.assertEqual(result["fps"], 60)
                self.assertAlmostEqual(result["loop"]["rootGapMetres"], .12)
                self.assertEqual(result["issues"][0]["action"], "missing_evidence")

    def test_a_teleport_fails_though_nobody_asked(self):
        r = np.tile(np.eye(3), (41, 77, 1, 1))
        p = np.tile([0., .85, 0.], (41, 1))
        p[20:, 2] = 3.8
        np.savez(self.source, local_rot_mats=r, root_positions=p)
        result = self.run_report(startFrame=5)
        self.assertEqual((result["status"], result["issues"][0]["metric"], result["issues"][0]["frames"]), ("failed", "rootLeapMetres", [19, 21]))

    def test_no_limits_no_pass(self):
        self.assertEqual(self.run_report()["status"], "measured")
        self.assertEqual(self.run_report(limits=dict(maxRootStepMetres=.01))["status"], "passed")
        (self.job / "analysis.json").write_text("changed")
        status = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(status["code"], "motion.artifact_changed")

    def test_reject_before_submission(self):
        for args in ({"source": "inbox/clip.npz", "limits": {"maxPenetrationMetres": .01}},
                     {"source": "inbox/clip.npz", "groundMetres": float("nan")}):
            with self.assertRaises(ValueError):
                plugin.call("motion_analyze", args)

    def test_schema_integer_literals_are_normalized_before_worker_submission(self):
        args = dict(clips=[dict(source="inbox/clip.npz", startFrame=1., endFrame=36.)], blendFrames=12.,
                    phaseSearchFrames=3., targets=[dict(joint="left-hand", frame=14., position=[0., 1.2, .3])])
        with patch.object(plugin, "submit", return_value={}) as submit:
            plugin.call("motion_compose", args)
        received = submit.call_args.args[1]
        self.assertIs(type(received["clips"][0]["startFrame"]), int)
        self.assertIs(type(received["targets"][0]["frame"]), int)
        self.assertIs(type(received["phaseSearchFrames"]), int)
        self.assertIs(type(received["targets"][0]["position"][0]), float)
        self.assertIs(type(args["clips"][0]["startFrame"]), float)

    def test_read_retries_temporary_windows_sharing_failure_only(self):
        status = self.job / "status.json"
        with patch("time.sleep") as sleep, patch.object(Path, "read_text",
                side_effect=[PermissionError(), PermissionError(), '{"state":"done"}']):
            self.assertEqual(plugin.read(status)["state"], "done")
            self.assertEqual(sleep.call_count, 2)
        with patch("time.sleep") as sleep, patch.object(Path, "read_text", side_effect=PermissionError()):
            with self.assertRaises(PermissionError):
                plugin.read(status)
            self.assertEqual(sleep.call_count, 9)
        with patch("time.sleep") as sleep:
            with self.assertRaises(FileNotFoundError):
                plugin.read(status)
            sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
