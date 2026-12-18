"""Synthetic calibration independent of any project, model or running editor."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import refine_motion_sole as cli
import numpy as np
from scipy.spatial.transform import Rotation

import motion_sole as sole


def fixture():
    n = 40
    t = np.arange(n)
    flexion = np.where(t < 15, 24.+14.*np.sin(t*.9), 25.)
    floor = np.where(t < 15, .08+.04*np.sin(.7*t), .001-.003*np.exp(-((t-25.)/3.)**2))
    local = np.zeros((n, 2, 3, 3))
    local[..., 0] = np.stack([-.5*flexion, flexion, -.5*flexion], axis=-1)[:, None]
    matrix = Rotation.from_euler("xyz", local.reshape(-1, 3), degrees=True).as_matrix().reshape(n, 2, 3, 3, 3)
    p = np.zeros((n, 2, 4, 3))
    p[:, :, 0, 0] = [-.11, .11]
    world = np.broadcast_to(np.eye(3), (n, 2, 3, 3))
    for j, offset in enumerate(([0, -.44, 0], [0, -.44, 0], [0, -.02, .12])):
        world = world @ matrix[:, :, j]
        p[:, :, j+1] = p[:, :, j] + world @ offset
    p[..., 1] += (floor[:, None]+.07-p[:, :, 2, 1])[..., None]
    vertices = [[-.04, -.07, -.05], [.04, -.07, .13], [.04, -.07, -.05], [0., .02, 0.]]
    return dict(fps=30, parent_rotations=np.tile([0., 0., 0., 1.], (n, 2, 1)),
                leg_rotations=sole.quaternions(matrix), joints=p, foot_vertices=[vertices]*2,
                source_contacts=np.broadcast_to((t >= 17)[:, None], (n, 2)),
                lowest_y=np.broadcast_to(floor[:, None], (n, 2)),
                point_speed=np.broadcast_to(np.abs(np.diff(floor))[:, None]*30, (n-1, 2)),
                top_y=p[:, 0, 0, 1]+.86)


class RigidSoles(unittest.TestCase):
    def test_independent_solve_and_round_trip(self):
        inputs = fixture()
        old = inputs["joints"].copy()
        cal = sole.calibrate(**inputs)
        plan = sole.solve(cal, 0, 40)
        self.assertAlmostEqual(plan.lift.max(), .0021)
        self.assertAlmostEqual(plan.solved.floor.min(), .0001)
        self.assertFalse(plan.lift[:18].any())
        np.testing.assert_array_equal(inputs["joints"], old)
        np.testing.assert_array_equal(plan.solved.joints[..., 0, :], old[..., 0, :])
        np.testing.assert_array_equal(plan.solved.joints[..., 2:, 0], old[..., 2:, 0])
        np.testing.assert_array_equal(plan.solved.joints[..., 2:, 2], old[..., 2:, 2])
        np.testing.assert_allclose(plan.solved.world[..., 2, :, :], cal.pose.world[..., 2, :, :])
        self.assertTrue(np.all(sole.solve(cal, 0, 40).lift == plan.lift))
        result = sole.readback(cal, replace(cal, pose=plan.solved), 0, 40)
        self.assertEqual(result["lowSpeedBefore"], result["lowSpeedAfter"])
        self.assertLess(result["maxBoneLengthChangeMetres"], 1.e-10)
        sole.readback(cal, cal, 0, 40, unchanged=True)

    def test_local_window_must_pass_its_own_peaks(self):
        cal = sole.calibrate(**fixture())
        with self.assertRaisesRegex(sole.Rejected, "window kneeMax"):
            sole.solve(cal, 15, 35)
        with self.assertRaisesRegex(sole.Rejected, "window localSpeed"):
            sole.solve(cal, 20, 32)
        with self.assertRaisesRegex(sole.Rejected, "already clear"):
            sole.solve(cal, 0, 15)
        with self.assertRaisesRegex(sole.Rejected, "locked entry"):
            sole.solve(cal, 25, 40)
        for a, b in [(-1, 25), (33, 15), (0, 41), (True, 29), (15.5, 30), (20, 20)]:
            with self.assertRaisesRegex(sole.Rejected, "invalid window"):
                sole.solve(cal, a, b)

    def test_fractional_evidence_is_measured_and_bound_to_the_window(self):
        raw = fixture()
        cal = sole.calibrate(**raw)
        with self.assertRaisesRegex(sole.Rejected, "missing measured interpolation"):
            sole.solve(cal, 0, 40, reserve_eighths=True)
        # Independent, synthetic samples at each eighth of a frame.
        def sampled(height):
            t = np.arange(len(height))
            return np.stack([np.interp(np.arange(8*39+1)/8., t, column)
                             for column in height.T], axis=1)
        old = sampled(raw["lowest_y"])
        old[8*24+4, 0] -= .0002
        cal = sole.calibrate(**raw, eighths=old)
        plan = sole.solve(cal, 0, 40, reserve_eighths=True)
        saved = replace(cal, pose=plan.solved, eighths=sampled(plan.solved.floor))
        report = sole.readback(cal, saved, 0, 40)
        self.assertEqual(report["eighths"]["after"]["sampleTimes"], 313)
        with self.assertRaisesRegex(sole.Rejected, "missing eighth-frame scan"):
            sole.readback(cal, replace(saved, eighths=None), 0, 40)
        with self.assertRaisesRegex(sole.Rejected, "fractional seek mismatch"):
            sole.calibrate(**raw, eighths=old+.001)
        worse = saved.eighths.copy()
        worse[8*25+1, 0] = -.01
        with self.assertRaisesRegex(sole.Rejected, "increased fractional penetration"):
            sole.readback(cal, replace(saved, eighths=worse), 0, 40)
        outside = saved.eighths.copy()
        outside[7, 0] += .0001
        with self.assertRaisesRegex(sole.Rejected, "fractional motion outside"):
            sole.readback(cal, replace(saved, eighths=outside), 1, 40)

    def test_malformed_evidence(self):
        raw = fixture()
        for key, value in [("fps", 25), ("joints", raw["joints"][:-1]),
                           ("source_contacts", np.zeros((40, 2), dtype=float)),
                           ("parent_rotations", raw["parent_rotations"]*.5),
                           ("leg_rotations", raw["leg_rotations"]*np.nan),
                           ("top_y", np.zeros(40)), ("foot_vertices", [[]]*2),
                           ("point_speed", raw["point_speed"]+.01),
                           ("lowest_y", raw["lowest_y"]+.001),
                           ("foot_vertices", [raw["foot_vertices"][0]]),
                           ("joints", np.zeros((361, 2, 4, 3)))]:
            with self.subTest(key=key), self.assertRaises(sole.Rejected):
                sole.calibrate(**dict(raw, **{key: value}))
        raw["joints"][2, 0, 2, 0] += .001
        with self.assertRaisesRegex(sole.Rejected, "inconsistent leg"):
            sole.calibrate(**raw)

    def test_no_adoption_of_unrelated_result(self):
        cal = sole.calibrate(**fixture())
        plan = sole.solve(cal, 0, 40)
        with self.assertRaisesRegex(sole.Rejected, "zero-edit"):
            sole.readback(cal, replace(cal, pose=plan.solved), 0, 40, unchanged=True)
        with self.assertRaisesRegex(sole.Rejected, "different calibration"):
            sole.readback(cal, replace(cal, labels=~cal.labels), 0, 40)
        with self.assertRaisesRegex(sole.Rejected, "penetration remains"):
            sole.readback(cal, cal, 0, 40)
        altered = plan.solved.joints.copy()
        altered[10, 0, 2, 0] += .0001
        with self.assertRaisesRegex(sole.Rejected, "foot path"):
            sole.readback(cal, replace(cal, pose=replace(plan.solved, joints=altered)), 0, 40)
        modified = plan.solved.vertex_velocity.copy()
        modified[25, 0, 0] = .25
        with self.assertRaisesRegex(sole.Rejected, "lost low-speed"):
            sole.readback(cal, replace(cal, pose=replace(plan.solved, vertex_velocity=modified)), 0, 40)

    def test_refuse_rigid_near_straight_knee_or_large_lift(self):
        raw = fixture()
        raw["joints"][25, ..., 1] -= .062
        raw["lowest_y"] = raw["lowest_y"].copy()
        raw["lowest_y"][25] -= .062
        raw["point_speed"] = np.abs(np.diff(raw["lowest_y"], axis=0))*30
        cal = sole.calibrate(**raw)
        with self.assertRaisesRegex(sole.Rejected, "lift limit"):
            sole.solve(cal, 0, 40)
        static = fixture()
        for key in ["joints", "leg_rotations", "lowest_y", "top_y", "source_contacts"]:
            static[key] = np.repeat(static[key][25:26], 40, axis=0)
        static["point_speed"] = np.zeros((39, 2))
        with self.assertRaisesRegex(sole.Rejected, "knee limit"):
            sole.solve(sole.calibrate(**static), 0, 40)


class OfflineSample(unittest.TestCase):
    def sample(self):
        hashes = dict.fromkeys(cli.TRACKS, "a"*64)
        tracks = [dict(name=k, keys=[[i/30, 1, 0, 0, 0] + ([] if k == "RootPosition" else [1])
                                      for i in range(4)]) for k in sorted(cli.TRACKS)]
        return dict(schema=cli.SCHEMA, fps=30, frames=4, sceneSha256="a"*64, masterSha256="b"*64,
                    tracks=tracks, hashes=hashes, sourceContacts=[[False, True]]*4)

    def test_scene_is_built_only_from_numeric_fields(self):
        data = self.sample()
        data["path"] = "unauthorized.gd"
        data["script"] = "unexpected.gd"
        scene = cli.scene_text(data)
        self.assertNotIn(".gd", scene)
        self.assertEqual(scene.count("PackedFloat32Array"), 22)
        self.assertEqual(scene.count("ext_resource"), 1)
        for name in ["../file", 'Head")\nscript=load("a.gd")', "Hips"]:
            raw = self.sample()
            raw["tracks"][0]["name"] = name
            with self.assertRaises(sole.Rejected):
                cli.scene_text(raw)
        for value in ("nan", np.inf, -np.inf, 999., 4., False):
            raw = self.sample()
            raw["tracks"][1]["keys"][2][1] = value
            with self.assertRaises(sole.Rejected):
                cli.scene_text(raw)

    def test_hash_and_output_checks_precede_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sample = root/"sample.json"
            cli.save(sample, self.sample())
            with self.assertRaisesRegex(sole.Rejected, "digest mismatch"):
                cli.execute(sample, "0"*64, [sample], 0, 4, root/"output")
            self.assertFalse((root/"output").exists())
            with self.assertRaisesRegex(sole.Rejected, "new review"):
                cli.execute(sample, cli.digest(sample), [sample], 0, 4, root)

    def test_protected_hashes(self):
        row = dict(frameHashes=["123", "456"], interpolation=1)
        channels = dict.fromkeys(cli.TRACKS, row)
        original = dict(names=[], rootPositions=[], channels=channels)
        changed = dict(frameHashes=["123", "789"], interpolation=1)
        for key in ("RootPosition", "LeftFoot"):
            edited = dict(original, channels=dict(channels, **{key: changed}))
            with self.assertRaisesRegex(sole.Rejected, "unrequested"):
                cli.check_keys(original, edited, {})
        with self.assertRaisesRegex(sole.Rejected, "protected"):
            edited = dict(original, channels=dict(channels, RootPosition=changed))
            cli.check_keys(original, edited, {"RootPosition": [[1]]})


if __name__ == "__main__":
    unittest.main()
