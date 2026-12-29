"""Retiming validation, original-frame evidence, monotonicity, and conservative fallback."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jsonschema
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

import engine
import motion_hyperlink as link
import motion_quality as quality
import motion_time_map as timing
import plugin
from test_motion_ik import pose


SLOW = [(55, 58), (59, 60.5), (64, 60.5), (70, 62)]
FAST = [(49, 45), (69, 75)]
NAME = "inbox/gesture.npz"


def spec(keys, a=10, b=120):
    return dict(startFrame=a, endFrame=b, keys=[dict(frame=x, sourceFrame=y) for x, y in keys])


def request(keys=SLOW):
    return dict(timeMap=spec(keys), groundMetres=0., clips=[dict(source=NAME, sourceFps=30.)],
                expectedFrames=130, blender=False, unreal=False)


def fixture(n=77):
    sk, r, p = pose(n, frames=130)
    feet, _ = quality.contact_tracks(quality.pose_tracks(r, p, sk, 30.), sk)
    p[:, 1] -= feet[..., 1].min()
    name = "right_shoulder" if n == 22 else "RightArm"
    joint = sk.bone_order_names.index(name)
    r[:, joint] = Rotation.from_euler("z", (.9*np.tanh((np.arange(130)-60)/4))[:, None]).as_matrix()
    return sk, r, p


class TimeCurve(unittest.TestCase):
    def test_capability_scope_and_strict_admission(self):
        self.assertTrue(link.capabilities()["capabilities"]["timeMap"])
        schema = plugin.TOOLS["motion_compose"]["inputSchema"]
        hashes = {NAME: "0"*64}
        for op, tool in plugin.TOOLS.items():
            self.assertEqual("timeMap" in tool["inputSchema"]["properties"], op == "motion_compose")
        args = request()
        timing.validate(args, hashes)
        jsonschema.validate(dict(args, expectedSources=hashes), schema)
        jsonschema.validate(dict(args, expectedSources=hashes, wait=50), schema)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(args, schema)
        for value in ({}, {"inbox/other.npz": "1"*64}):
            with self.assertRaises(ValueError):
                timing.validate(args, value)
        for change in (dict(clips=[]), dict(clips=args["clips"]*2), dict(clips=[dict(source="inbox/estimated.json")]),
                       dict(clips=[dict(source=NAME, startFrame=0)]), dict(clips=[dict(source=NAME, sourceFps=24)]),
                       dict(groundMetres=None), dict(groundMetres=True), dict(groundMetres=float("nan")),
                       dict(loopMode="travel"), dict(targets=[]), dict(repair=True), dict(lockFeet=True),
                       dict(expectedFrames=110), dict(phaseSearchFrames=8)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                timing.validate(dict(args, **change), hashes)

    def test_rejects_reversed_overspeed_and_degenerate_segments_even_between_keys(self):
        # The secants in the last two cases are positive and <=2 but the
        # derivative of a cubic goes negative or exceeds 2 between keys.
        bad = [[], [(15, 15)], [(31, 30), (29, 32)], [(32, 38), (33, 37)], [(10, 13)],
               [(35, 119)], [(40, 8)], [(120, 115)], [(50.5, 51.)], [(True, 40)], [(65, True)],
               [(35, float("nan"))], [(29, float("inf"))], [(x, x+.25) for x in range(30, 47)],
               [(50, 14)], [(50, 88)]]
        for keys in bad:
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                timing.segments(spec(keys))
        with self.assertRaises(ValueError):
            timing.curve(spec(SLOW), 119)
        with self.assertRaises(ValueError):
            timing.curve(spec(SLOW), 3601)

    def test_analytic_curve_matches_independent_hermite_with_fractional_holds(self):
        q, held, report = timing.curve(spec(SLOW), 130)
        x, y = np.array([(10, 10), *SLOW, (119, 119)]).T
        slopes = PchipInterpolator(x, y).derivative()(x)
        slopes[[0, -1]] = 1.
        expected = CubicHermiteSpline(x, y, slopes)
        self.assertTrue(np.allclose(q[10:120], expected(np.arange(10, 120)), atol=1.e-12, rtol=0.))
        self.assertTrue(np.array_equal(q[59:65], np.full(6, 60.5)))
        self.assertTrue(np.all(np.diff(q) >= 0))
        self.assertTrue(np.all(np.diff(q) <= 2.))
        self.assertEqual(report["holdFrames"], 6)
        self.assertEqual(report["minRate"], 0.)
        self.assertEqual(np.flatnonzero(held).tolist(), list(range(59, 65)))
        self.assertAlmostEqual(report["maxRate"], expected.derivative()(np.linspace(10, 119, 100001)).max(), places=6)

    def test_fractional_rotation_uses_the_short_arc_at_the_yaw_wrap(self):
        r = Rotation.from_euler("y", [[179.], [-179.]], degrees=True).as_matrix()[:, None]
        p = np.array([[0., 0., 0.], [1., 0., 2.]])
        u, v = timing.sample(r, p, np.array([0., .5, 1.]))
        self.assertTrue(np.allclose(u[1, 0], np.diag([-1., 1., -1.])))
        self.assertTrue(np.array_equal(v[1], [.5, 0., 1.]))
        self.assertTrue(np.array_equal(u[::2], r))


class TimeSafety(unittest.TestCase):
    def test_preserves_pinned_poses_and_quantizes_before_the_guard(self):
        for size in (22, 30, 77):
            for dtype in (np.float32, np.float64):
                sk, r, p = fixture(size)
                r, p = r.astype(dtype), p.astype(dtype)
                u, v, proof = timing.apply(r, p, sk, request())
                self.assertEqual(proof["status"], "applied", proof)
                self.assertEqual(proof["regressions"], [])
                self.assertEqual((u.dtype, v.dtype), (dtype, dtype))
                for original, output in ((r, u), (p, v)):
                    self.assertTrue(np.array_equal(original[:11], output[:11]))
                    self.assertTrue(np.array_equal(original[119:], output[119:]))
                    self.assertTrue(np.all(output[59:65] == output[59]))
                self.assertLess(proof["trial"]["peakRotationDegrees"], proof["before"]["peakRotationDegrees"])
                self.assertNotEqual(float(np.linalg.norm(u[59]-r[60])), 0.)
                self.assertEqual(proof["trial"]["contactStatus"], "estimated")

    def test_regression_unknown_evidence_and_static_content_keep_original(self):
        sk, r, p = fixture()
        for poses, roots, keys, reason in [
                (r, p, FAST, "regression"), (r, p+[0., 3., 0.], SLOW, "missing_evidence"),
                (np.repeat(r[:1], len(r), axis=0), p, SLOW, "no_change")]:
            u, v, proof = timing.apply(poses, roots, sk, request(keys))
            self.assertEqual((proof["status"], proof["reason"]), ("reverted", reason), proof)
            self.assertTrue(np.array_equal(poses, u))
            self.assertTrue(np.array_equal(roots, v))
            if reason == "regression":
                self.assertIn("peakRotationDegrees", proof["regressions"])
        robot, r, p = pose(34, frames=130)
        with self.assertRaises(ValueError):
            timing.apply(r, p, robot, request())

    def test_projection_protects_landing_and_does_not_bridge_missing_samples(self):
        source = np.zeros((10, 4), bool)
        source[3:5, 0] = True
        source[6:, 2] = True
        projected, frames, runs = timing._loss(source, source, np.arange(10.))
        self.assertTrue(np.array_equal(projected, source))
        self.assertEqual((frames, runs), (0, 0))
        q = np.array([0., 1., 2.5, 4.5, 5., 5.5, 6., 7., 8., 9.])
        trial = source.copy()
        trial[6, 2] = False
        projected, frames, runs = timing._loss(source, trial, q)
        self.assertFalse(projected[:, 0].any())
        self.assertEqual((frames, runs), (1, 1))

    def test_pausing_in_mid_air_cannot_manufacture_new_ground_support(self):
        sk, r, p = fixture()
        p[40:80, 1] += 1.
        u, v, report = timing.apply(r, p, sk, request())
        self.assertEqual(report["status"], "reverted")
        self.assertTrue(np.array_equal(u, r) and np.array_equal(v, p))


class TimeWorker(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        for sub in ("inbox", "jobs", "motions"):
            (self.home/sub).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))
        _, r, p = fixture()
        np.savez(self.home/NAME, local_rot_mats=r, root_positions=p)
        self.expected = {NAME: link.sha256(self.home/NAME)}

    def test_a_reverted_time_map_says_so_at_the_top_of_the_result(self):
        import compose
        for keys, reason in ((FAST, "worse"), (SLOW, None)):
            out = self.home / "jobs" / f"{len(keys):032x}"
            out.mkdir()
            report = compose.compose(out, request(keys), lambda stage: None)
            if reason is None:
                self.assertEqual(report["timeMap"]["status"], "applied")
                self.assertNotIn("warnings", report)
                continue
            self.assertEqual(report["timeMap"]["status"], "reverted")
            text, = report["warnings"]
            self.assertTrue(text.startswith("Nothing was retimed"), text)
            self.assertIn(reason, text)
            self.assertIn("speed", text)
            self.assertIn("1.2 for 20 % faster", text)

    def test_worker_recalculates_guards_and_rejects_broken_hashes_and_rewritten_poses(self):
        for i, (keys, guard) in enumerate(((SLOW, "passed"), (FAST, "failed")), 1):
            job = self.home/"jobs"/f"{i:032x}"
            job.mkdir()
            args = request(keys)
            plugin.save(job/"request.json", dict(name="motion_compose", args=args, expectedSources=self.expected))
            with patch.object(engine, "generate", side_effect=AssertionError("Unexpected model")):
                engine.work(job)
            result = plugin.call("kimodo_status", dict(id=job.name))
            self.assertEqual(result["state"], "done", result)
            self.assertEqual(result["timing"]["modelLoadMs"], 0)
            for state in (result, plugin.call("kimodo_status", dict(id=job.name, scope="masters"))):
                manifest = state["rlink"]
                self.assertEqual(manifest["settings"]["timeMap"], args["timeMap"])
                checks = {c["name"]: c["status"] for c in manifest["checks"]}
                self.assertEqual((checks["outside_unchanged"], checks["time_map_guard"]), ("passed", guard))
                master, = [row for row in manifest["artifacts"] if row["role"] == "master"]
                self.assertEqual(master["sourceSha256"], self.expected[NAME])
            tampered = deepcopy(result["result"])
            tampered["timeMap"]["trial"]["contactPairs"] = 0
            with self.assertRaises(ValueError):
                link.describe(job, "motion_compose", args, tampered, self.expected)
            content = engine.arrays(job/"motion.npz")
            content["root_positions"][0, 2] += 1.
            np.savez(job/"motion.npz", **content)
            with self.assertRaisesRegex(ValueError, "out-of-window"):
                link.describe(job, "motion_compose", args, result["result"], self.expected)
            self.assertEqual(plugin.call("kimodo_status", dict(id=job.name))["code"], "motion.artifact_changed")
            self.assertEqual(self.expected[NAME], link.sha256(self.home/NAME))

    def test_missing_or_changed_pins_refused_before_worker_launch(self):
        for hashes, error in (({}, jsonschema.ValidationError), ({NAME: "7"*64}, ValueError)):
            with self.assertRaises(error), patch.object(plugin.subprocess, "Popen", side_effect=AssertionError):
                plugin.call("motion_compose", dict(request(), expectedSources=hashes))
        self.assertEqual(list((self.home/"jobs").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
