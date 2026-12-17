"""Audition uses the same CPU FK as full analysis and never mutates masters."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jsonschema
import numpy as np

import engine
import motion_audition as audition
import motion_hyperlink as rlink
import plugin


class AuditionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for folder in ("inbox", "jobs", "motions"):
            (self.home / folder).mkdir()
        for component in (engine, plugin):
            self.enterContext(patch.object(component, "HOME", self.home))
        self.sources = ["inbox/candidate-%d.npz" % i for i in range(3)]
        self.expected = {}
        self.count = 0
        for i, name in enumerate(self.sources):
            n = [31, 61, 61][i]
            p = np.tile([0., .85, 0.], (n, 1))
            p[:, 0] = np.arange(n) * [0, .02, .04][i]
            p[:, 1] += np.arange(n) * [0, 0, .005][i]
            np.savez(self.home / name, local_rot_mats=np.tile(np.eye(3), (n, 77, 1, 1)),
                     root_positions=p, posed_joints=np.zeros((n, 77, 3)))
            self.expected[name] = rlink.sha256(self.home / name)

    def exercise(self, **params):
        args = dict(motions=self.sources, briefId="f"*64, **params)
        jsonschema.validate(args, plugin.TOOLS["motion_audition"]["inputSchema"])
        audition.validate(args)
        self.count += 1
        self.job = self.home / "jobs" / f"{self.count:032x}"
        self.job.mkdir()
        plugin.save(self.job / "request.json",
                    dict(name="motion_audition", args=args, expectedSources=self.expected))
        with patch.object(engine, "generate", side_effect=AssertionError("Unexpected inference")):
            engine.work(self.job)
        result = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(result["state"], "done", result)
        report = result["result"]
        self.assertEqual(plugin.read(self.job / "audition.json"), report)
        self.assertFalse((self.job / "analysis.json").exists())
        self.assertEqual(report, result["rlink"]["audition"])
        self.assertTrue(rlink.cpu_task("motion_audition", args))
        self.assertEqual(result["rlink"]["sourceHashes"], self.expected)
        for row in report["candidates"]:
            name = self.sources[row["index"]-1]
            self.assertEqual(row["sha256"], self.expected[name])
            self.assertEqual(rlink.sha256(self.home / name), self.expected[name])
        schema = Path(__file__).resolve().parents[1] / "docs/ruyi-hyperlink-v1.schema.json"
        if schema.is_file():
            jsonschema.validate(result["rlink"], json.loads(schema.read_text("utf8")))
        return report

    def test_frozen_pose_does_not_win_a_walk(self):
        result = self.exercise(criteria=dict(speedMin=.5, speedMax=.8, displacementMinMetres=1.,
                                             framesMin=60, riseMaxMetres=.1))
        self.assertEqual((result["status"], result["recommendedIndex"], result["eligibleCount"]), ("passed", 2, 1))
        self.assertEqual([a["index"] for a in result["candidates"]], [2, 1, 3])
        self.assertEqual(result["briefId"], "f"*64)
        self.assertTrue(result["reviewRequired"])
        self.assertAlmostEqual(result["candidates"][0]["metrics"]["displacementMetres"], 1.2)
        self.assertAlmostEqual(result["candidates"][2]["metrics"]["riseMetres"], .3)
        self.assertNotIn("inbox", json.dumps(result))

    def test_missing_support_and_unmeasured_are_not_passed(self):
        measured = self.exercise()
        self.assertEqual(measured["status"], "inconclusive")
        self.assertEqual([r["index"] for r in measured["candidates"]], [1, 2, 3])
        no_contact = self.exercise(limits={"maxContactDriftMetres": .005}, groundMetres=-10)
        self.assertEqual((no_contact["status"], no_contact["recommendedIndex"]), ("inconclusive", None))
        self.assertFalse(any(r["eligible"] for r in no_contact["candidates"]))

    def test_grip_full_interval_and_rise(self):
        report = self.exercise(criteria=dict(grip=dict(distanceMetres=.1, toleranceMetres=.005,
                                                       startFrame=25, endFrame=50)))
        self.assertIsNone(report["recommendedIndex"])
        by_id = {r["index"]: r for r in report["candidates"]}
        self.assertEqual(by_id[1]["status"], "inconclusive")
        self.assertEqual(by_id[3]["issues"][0]["action"], "review_grip")
        error = by_id[2]["metrics"]["gripErrorMetres"]
        self.assertGreater(error, .1)
        report = self.exercise(criteria=dict(grip=dict(distanceMetres=error+.1, toleranceMetres=.001),
                                             riseMinMetres=.2, riseMaxMetres=.31))
        self.assertEqual((report["recommendedIndex"], report["eligibleCount"]), (3, 1))

    def test_grip_checks_closest_approach_without_extending_the_window(self):
        from types import SimpleNamespace
        sk = SimpleNamespace(bone_order_names=["a", "b"], left_hand_joint_names=["a"], right_hand_joint_names=["b"])
        xyz = np.zeros((5, 2, 3))
        xyz[:, 0, 0] = [3., 1., -2., -2., 3.]
        xyz[:, 0, 1] = .2
        data = dict(root_positions=np.zeros((5, 3)), posed_joints=xyz)
        grip = dict(distanceMetres=1.5, toleranceMetres=.55, startFrame=1, endFrame=4)
        values = audition._measure(data, sk, grip)
        self.assertAlmostEqual(values["gripErrorMetres"], 1.3)
        self.assertEqual(values["gripPeakFrame"], 1)
        self.assertAlmostEqual(values["gripPeakFraction"], 1./3.)
        issue = next(audition._gates(dict(measurements=values), dict(grip=grip)))
        self.assertEqual(issue["frames"], [1, 3])
        for start, end in ((1, 2), (2, 4)):
            window = dict(grip, startFrame=start, endFrame=end)
            row = audition._measure(data, sk, window)
            self.assertEqual(row["gripPeakFraction"], 0.)
            self.assertEqual(list(audition._gates(dict(measurements=row), dict(grip=window))), [])
        xyz[2, 1] = np.nan
        self.assertIsNone(audition._measure(data, sk, grip)["gripPeakFraction"])
        self.assertTrue(rlink.capabilities()["capabilities"]["gripSweep"])

    def test_grip_is_checked_between_real_fk_samples_and_reported_by_worker(self):
        import compose
        import motion_biomechanics as bio
        from motion_quality import effector_index, pose_tracks
        from scipy.spatial.transform import Rotation
        sk = compose.skeleton(77)
        p = np.tile([0., .85, 0.], (5, 1))
        r = np.tile(np.eye(3), (5, 77, 1, 1))
        for arm in ("leftUpperArm", "rightUpperArm"):
            r[2:, bio._references(sk)[arm][0]] = Rotation.from_euler("y", 180., degrees=True).as_matrix()
        xyz = pose_tracks(r, p, sk, 30.)["posed_joints"]
        span = xyz[:, effector_index(sk, "left-hand")] - xyz[:, effector_index(sk, "right-hand")]
        d1, d2 = map(float, np.linalg.norm(span[1:3], axis=1))
        gate = dict(distanceMetres=.5*(d1+d2), toleranceMetres=.5*abs(d1-d2)+.01)
        self.sources = self.sources[:1]
        name = self.sources[0]
        np.savez(self.home/name, root_positions=p, local_rot_mats=r)
        self.expected = {name: rlink.sha256(self.home/name)}
        result = self.exercise(criteria=dict(grip=gate))
        self.assertEqual((result["status"], result["recommendedIndex"]), ("failed", None))
        row = result["candidates"][0]
        self.assertEqual(row["issues"][0]["frames"], [1, 3])
        self.assertTrue(0. < row["metrics"]["gripPeakFraction"] < 1.)
        self.assertEqual(self.exercise(criteria=dict(grip=dict(gate, endFrame=2)))["status"], "passed")
        self.assertEqual(self.exercise(criteria=dict(grip=dict(gate, endFrame=6)))["status"], "inconclusive")

    def test_scene_and_loop_conditions(self):
        report = self.exercise(loopMode="inPlace", criteria=dict(maxLoopRootGapMetres=.001),
                               scene=[dict(joint="pelvis", mode="avoid", radiusMetres=.025, toleranceMetres=0,
                                           boxMin=[-.01, .84, -.05], boxMax=[.01, .86, .05])])
        self.assertEqual((report["status"], report["recommendedIndex"]), ("failed", None))
        self.assertTrue(all(r["checks"]["scene"] == "failed" for r in report["candidates"]))
        report = self.exercise(loopMode="travel", criteria=dict(maxLoopRootGapMetres=.001, framesMin=50))
        self.assertEqual((report["status"], report["recommendedIndex"]), ("passed", 2))

    def test_missing_or_aliased_wrist_cannot_satisfy_zero_grip(self):
        from types import SimpleNamespace
        data = dict(root_positions=np.zeros((8, 3)), posed_joints=np.zeros((8, 2, 3)))
        grip = dict(distanceMetres=0., toleranceMetres=0.)
        sk = SimpleNamespace(bone_order_names=["a", "b"], left_hand_joint_names=["a"])
        for right in ([], ["missing"], ["a"]):
            sk.right_hand_joint_names = right
            values = audition._measure(data, sk, grip)
            self.assertIsNone(values["gripErrorMetres"])
            gate = next(audition._gates(dict(measurements=values), dict(grip=grip)))
            self.assertEqual(gate["action"], "missing_evidence")

    def test_short_source_does_not_discard_entire_batch(self):
        report = self.exercise(targets=[dict(joint="left-hand", frame=36, position=[0, 1, 0], toleranceMetres=5)])
        self.assertEqual(report["eligibleCount"], 2)
        self.assertEqual(report["candidates"][-1]["status"], "inconclusive")

    def test_trajectory_uses_whole_source_window_and_localizes_largest_deviation(self):
        route = dict(points=[dict(frame=10, x=.2, z=0.), dict(frame=60, x=1.2, z=0.)],
                     toleranceMetres=.0001, mode="linear")
        report = self.exercise(criteria=dict(trajectoryXZ=route), sourceFps=60)
        self.assertEqual((report["status"], report["eligibleCount"], report["recommendedIndex"]), ("passed", 1, 2))
        passed, short, outside = report["candidates"]
        self.assertEqual(passed["metrics"]["trajectoryMeasuredFrames"], 51)
        self.assertAlmostEqual(passed["metrics"]["trajectoryErrorMetres"], 0.)
        self.assertEqual(short["status"], "inconclusive")
        self.assertIsNone(short["metrics"]["trajectoryErrorMetres"])
        self.assertEqual(short["issues"][0]["action"], "missing_evidence")
        self.assertEqual(outside["metrics"]["trajectoryPeakFrame"], 60)
        self.assertAlmostEqual(outside["issues"][0]["value"], 1.2)
        self.assertEqual(outside["issues"][0]["frames"], [60, 61])
        self.assertEqual(outside["issues"][0]["action"], "review_trajectory")
        unknown = self.exercise(criteria=dict(trajectoryXZ=dict(route, points=[dict(frame=61, x=0., z=0.)])))
        self.assertEqual((unknown["status"], unknown["eligibleCount"], unknown["recommendedIndex"]),
                         ("inconclusive", 0, None))

    def test_open_ended_source_specific_intervals(self):
        for family in ("space", "scene"):
            blocker = dict(joint="pelvis", mode="avoid", startFrame=36, radiusMetres=.05,
                           boxMin=[-10, 0, 0], boxMax=[-9, .5, 1])
            result = self.exercise(**{family: [blocker]})
            self.assertEqual(result["eligibleCount"], 2)
            self.assertEqual(result["candidates"][-1]["issues"][0]["metric"], family+"PenetrationMetres")

    def test_hard_limits_precede_aesthetics(self):
        a = dict(status="passed", score=3, index=2)
        b = dict(status="failed", score=100, index=1)
        c = dict(status="inconclusive", score=100, index=3)
        self.assertEqual(sorted([b, c, a], key=audition._rank), [a, c, b])

    def test_changed_output_invalidates_delivery(self):
        self.exercise(criteria=dict(speedMax=1))
        (self.job / "audition.json").write_text("{}", encoding="utf8")
        again = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(again["code"], "motion.artifact_changed")

    def test_validation_rejects_empty_duplicate_unsafe_or_contradictory_requests(self):
        for patch_args in [dict(motions=[]), dict(motions=["a.npz"]*2), dict(motions=["x.json"]),
                           dict(motions=[str(i)+".npz" for i in range(13)]), dict(briefId="abc"),
                           dict(startFrame=0), dict(limits={"maxPenetrationMetres": 0}),
                           dict(criteria=dict(framesMin=100, framesMax=50)), dict(criteria=dict(speedMax=True)),
                           dict(criteria=dict(maxLoopFootGapMetres=.02)), dict(criteria={"other": 1}),
                           dict(criteria={}), dict(criteria=dict(speedMin=float("nan"))),
                           dict(criteria=dict(grip=dict(distanceMetres=1, toleranceMetres=.1, endFrame=0))),
                           dict(targets=[dict(frame=3, joint="left-foot")]*2)]:
            with self.subTest(patch_args=patch_args), self.assertRaises(ValueError):
                audition.validate({"motions": self.sources, **patch_args})


if __name__ == "__main__":
    unittest.main()
