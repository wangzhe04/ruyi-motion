"""Check diagnostic provenance and quality assessments using real CPU FK."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import engine
import motion_hyperlink as link
import plugin


class AnalysisChecks(unittest.TestCase):
    def test_ankle_advice_does_not_fail_a_passing_take(self):
        from test_motion_craft import Actor
        import motion_quality as quality
        import motion_readback as read
        args = dict(source="inbox/example.npz", limits=dict(maxRootStepMetres=.1), craft=dict(types=["everyday"]))
        for joints in (30, 77):
            with self.subTest(joints=joints):
                a = Actor(48, joints=joints).turn("LeftFoot", y=150.)
                a.fps = 24
                data = a.tracks()
                report = quality.analyze_tracks(data, a.sk, a.fps, args, 0)
                self.assertEqual((report["status"], report["craft"]["hardStatus"], report["issues"]), ("passed", "passed", []))
                advice = next(row["try"] for row in report["craft"]["general"]["findings"] if row["kind"] == "ankle_wrung")
                self.assertIn("swivelDegrees", advice)
                self.assertNotIn("The take fails", advice)
                self.assertIn(advice+read.FAILS, next(read.wringing(read.wrung(data, a.sk)))[3])

    def test_penetration_runs_use_source_frames(self):
        from test_motion_craft import Actor
        import motion_quality as quality
        a = Actor(30)
        a.p[:, 1] += .1
        a.p[5:10, 1] -= .8
        args = dict(source="inbox/example.npz", groundMetres=0.)
        report = quality.analyze_tracks(a.tracks(0.), a.sk, a.fps, args, 100)
        metrics = report["metrics"]
        self.assertEqual(metrics["penetrationFrame"], 105)
        self.assertIn(105, report["bodyFloor"]["frames"])
        self.assertEqual([(r["firstFrame"], r["lastFrame"]) for r in metrics["penetrationRuns"]], [(105, 109)])

    def test_body_floor_advice_keeps_foot_measurement(self):
        from test_motion_craft import Actor
        import motion_quality as quality
        import motion_readback as read
        args = dict(source="inbox/example.npz", groundMetres=0., limits=dict(maxPenetrationMetres=.01),
                    craft=dict(types=["everyday"]))
        for end in (6, 20):
            with self.subTest(end=end):
                a = Actor(30).squat(.46)
                a.p[:, 1] += .045
                bend = np.where((a.t >= 5) & (a.t < end), 91.5, 73.)
                a.turn("Spine1", x=bend).turn("LeftArm", x=-bend)
                data = a.tracks(0.)
                report = quality.analyze_tracks(data, a.sk, 30, args, 10)
                self.assertEqual(report["metrics"]["maxPenetrationMetres"], 0.)
                self.assertEqual(report["status"], "passed")
                self.assertEqual(read.grounded(data, a.sk)[1], [5])
                self.assertIn("bodyFloor", report)
                advice = report["bodyFloor"]
                self.assertTrue(advice["advisoryOnly"])
                self.assertEqual(advice["frames"], [15])
                self.assertIn("left hand is 0.083 m below the floor at frame 15", advice["notes"][0])
        limits = plugin.TOOLS["motion_analyze"]["inputSchema"]["properties"]["limits"]["properties"]
        self.assertIn("foot", limits["maxPenetrationMetres"]["description"])

    def test_body_floor_uses_available_joints_only(self):
        import compose
        import motion_quality as quality
        for n in (22, 30, 77):
            sk = compose.skeleton(n)
            data = quality.pose_tracks(np.tile(np.eye(3), (30, n, 1, 1)), np.tile([0., 1.1, 0.], (30, 1)), sk, 24, 0.)
            args = dict(source="inbox/example.npz", groundMetres=0., craft=dict(types=["everyday"]))
            report = quality.analyze_tracks(data, sk, 24, args, 0)
            self.assertEqual(report["bodyFloor"]["notes"], [])
            self.assertEqual("unavailable" in report["bodyFloor"], n == 22)
            self.assertIn("unavailableChecks", report["craft"]["general"]["facts"])
            data["posed_joints"][4, quality.effector_index(sk, "left-hand"), 1] = -.08
            report = quality.analyze_tracks(data, sk, 24, args, 0)
            self.assertTrue(any("left hand" in s for s in report["bodyFloor"]["notes"]))

    def test_validation_names_fields_and_corrections(self):
        import compose
        import motion_audition as audition
        import motion_quality as quality
        for criteria, message in (
                (dict(speedMin=3, speedMax=1), r"criteria.speedMin.*3.*speedMax.*1.*no higher"),
                (dict(grip=dict(distanceMetres=.1, toleranceMetres=.02, startFrame=5, endFrame=5)),
                 r"criteria.grip.*startFrame.*5.*endFrame.*5.*exclusive"),
                (dict(grip=dict(distanceMetres=.1, toleranceMetres=-1)), r"criteria.grip.toleranceMetres.*-1.*0.*1"),
                (dict(grip=dict(distanceMetres=.1)), r"criteria.grip.toleranceMetres")):
            with self.subTest(criteria=criteria), self.assertRaisesRegex(ValueError, message):
                audition.validate(dict(motions=["clip.npz"], criteria=criteria))
        for row, message in ((dict(startFrame=5, endFrame=4), r"scene\[1\].*startFrame.*5.*endFrame.*4.*exclusive"),
                             (dict(boxMin=[0, 2, 0], boxMax=[1, 1, 1]), r"scene\[1\].*boxMin\[1\].*2.*boxMax\[1\].*1")):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, message):
                plugin.submit("motion_analyze", dict(scene=[{}, row]), {}, None)
        data = dict(posed_joints=np.zeros((10, 22, 3)))
        with self.assertRaisesRegex(quality.TargetWindowError, r"targets\[0\].*left-hand.*51.*outside.*10.*19"):
            quality.target_evidence(data, None, [dict(joint="left-hand", frame=51)], offset=10)
        with self.assertRaisesRegex(quality.TargetWindowError, "left-hand.*palm.*rotations"):
            quality.target_evidence(dict(posed_joints=np.zeros((10, 77, 3))), compose.skeleton(77),
                                    [dict(joint="left-hand", frame=5, position=[0, 1, 0])])
        r = np.tile(np.eye(3), (10, 22, 1, 1))
        r[7, 9, 0, 0], r[8, 1] = -1., 0.
        with patch.object(compose, "source", return_value=Path("clip.npz")), patch.object(
                compose, "arrays", return_value=dict(local_rot_mats=r, root_positions=np.zeros((10, 3)))):
            with self.assertRaisesRegex(ValueError, r"local_rot_mats.*frame 7.*joint 9.*3.*3.*rotation"):
                compose.load_clip(dict(source="clip.npz", startFrame=3))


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
