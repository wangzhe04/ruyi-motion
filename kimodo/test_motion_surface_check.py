"""Contact evidence from the skin and the solids of a delivered take, independent of support and pin labels."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_keys
import motion_rules
import motion_skin
import motion_surface_check as check
from motion_around import Stage
from motion_quality import pose_tracks
from motion_solids import Solid, turned
from test_motion_keys import KeyTests
from test_motion_readback import body, box, SK


def window(part, a, b, surface="ground", **more):
    return dict(part=part, startFrame=a, endFrame=b, surface=surface, **more)


def bottom(name, a, b):
    return dict(solid=name, startFrame=a, endFrame=b, surface="ground")


def skin(stage, part):
    return motion_skin.all_of(part, stage.turned, stage.xyz, stage.size)


def knee(stage, side):
    points = skin(stage, side+"-leg")
    at = stage.joint(side.capitalize()+"Shin")
    near = np.linalg.norm(points-at[:, None], axis=2) < .14*stage.size
    return np.where(near, points[:, :, 1], np.inf).min(axis=1)


class SurfaceChecks(unittest.TestCase):
    def test_admission_names_an_obstacle_and_one_subject(self):
        slab = box("pad", [-1, 0, -1], [1, .04, 1], object="carrier", ghost=True)
        row = window("left-hand", 1, 5, "pad", face="top")
        check.validate({})
        check.validate(dict(obstacles=[slab], surfaceChecks=[row, bottom("pad", 2, 3)]), 5)
        check.validate(dict(surfaceChecks=[window("either-knee", 4, 6)]), None)
        for bad in ([], [row]*25, [None], [dict(row, solid="pad")], [dict(row, surface="carrier")], [dict(row, surface="ground")],
                    [dict(row, startFrame=True)], [dict(row, startFrame=-1)], [dict(row, endFrame=6)], [dict(row, startFrame=5)],
                    [dict(row, part="hip")], [dict(row, step=3)], [dict(row, toleranceMetres=float("nan"))], [dict(row, toleranceMetres=.101)],
                    [dict(bottom("pad", 2, 3), surface="pad")], [dict(surface="ground", startFrame=0, endFrame=2)]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "surfaceChecks"):
                check.validate(dict(obstacles=[slab], surfaceChecks=bad), 5)
        with self.assertRaisesRegex(ValueError, "box"):
            check.validate(dict(obstacles=[dict(name="pad", shape="capsule")], surfaceChecks=[row]))

    def test_no_inference_from_a_hold_or_a_floor_label(self):
        stage = Stage(body(8), SK, poses=[dict(frame=3, support=["right-hand@ground"])],
                      contacts=[dict(joint="right-hand", startFrame=0, endFrame=8)])
        result = check.report(stage, [])
        self.assertEqual(result["checks"], [])
        self.assertFalse(result["passed"])

    def test_exact_window_and_signed_failures_even_for_one_frame(self):
        errors = np.array([.4, .003, .015, .021, -.001, -.034, -.002, .001, .004, .2])
        stage = Stage(body(len(errors), yaw=120.), SK, size=1.7, ground=-.34)
        stage.xyz[:, :, 1] += (errors+stage.ground-skin(stage, "right-hand")[:, :, 1].min(axis=1))[:, None]
        stage.xyz[:, :, 0] += np.arange(len(errors))[:, None]*.03  # sliding is allowed
        before = stage.xyz.copy()
        rows = [window("right-hand", 1, 9), window("right-hand", 6, 9), window("right-hand", 1, 9, toleranceMetres=.04)]
        result = check.report(stage, rows, every=True)
        json.dumps(result, allow_nan=False)
        self.assertFalse(result["passed"])
        bad, good, loose = result["checks"]
        np.testing.assert_allclose(bad["signedMetres"], errors[1:9])
        self.assertEqual((bad["measuredFrames"], bad["withinToleranceFrames"], bad["longestWithinToleranceFrames"]), (8, 5, 3))
        self.assertEqual((bad["maxGapMetres"], bad["maxPenetrationMetres"], bad["maxDeviationMetres"]), (.021, .034, .034))
        self.assertEqual([(r["kind"], r["startFrame"], r["endFrame"], r["frame"]) for r in bad["worst"]],
                         [("penetration", 5, 6, 5), ("gap", 2, 4, 3)])
        for row in bad["worst"]:
            f = row["frame"]
            np.testing.assert_allclose(row["moveMetres"], [0., -errors[f], 0.])
            point = stage.palms["right"][0][f]+row["moveMetres"]
            np.testing.assert_allclose(row["tryPose"]["rightHand"]["position"], point, atol=1.e-6)
        self.assertTrue(good["passed"] and loose["passed"])
        self.assertNotIn("signedMetres", check.report(stage, rows)["checks"][0])
        self.assertNotIn("toleranceMetres", rows[0])
        np.testing.assert_array_equal(stage.xyz, before)

    def test_skin_of_each_hand_and_foot_scales_about_the_scene_origin(self):
        for size, floor in ((.51, .2), (2.35, -.5)):
            stage = Stage(body(16, yaw=-72.), SK, size=size, ground=floor)
            for part in ("left-foot", "right-foot", "left-hand", "right-hand"):
                with self.subTest(part=part, size=size):
                    stage.xyz[:, :, 1] += (floor-skin(stage, part)[:, :, 1].min(axis=1))[:, None]
                    stage.xyz[13, :, 1] += .006
                    got = check.report(stage, [window(part, 1, 14)])["checks"][0]
                    self.assertEqual(got["withinToleranceFrames"], 12)
                    self.assertEqual(got["maxGapMetres"], .006)
                    self.assertEqual(got["worst"][0]["frame"], 13)

    def test_either_knee_can_change_sides_but_cannot_hide_penetration(self):
        n = 9
        tracks = body(n)
        local = tracks["local_rot_mats"]
        local[:, 0] = Rotation.from_euler("z", [[18]]*4+[[-18]]*5, degrees=True).as_matrix() @ local[:, 0]
        for size in (.57, 1.65):
            stage = Stage(pose_tracks(local, tracks["root_positions"], SK, 30), SK, size=size, ground=.21)
            left, right = (knee(stage, side) for side in ("left", "right"))
            low = np.minimum(left, right)
            low[-1] = max(left[-1], right[-1])  # one touches while the other goes through the floor
            stage.xyz[:, :, 1] += (stage.ground-low)[:, None]
            rows = [window(part, 0, n-1) for part in ("either-knee", "right-knee", "left-knee")]
            both, r, l, through = check.report(stage, rows+[window("either-knee", 0, n)])["checks"]
            self.assertTrue(both["passed"])
            self.assertFalse(r["passed"] or l["passed"] or through["passed"])
            self.assertEqual(both["sideSwitches"], 1)
            self.assertEqual(both["bothWithinToleranceFrames"], 0)
            self.assertEqual(both["sides"]["left-knee"]["withinToleranceFrames"], l["withinToleranceFrames"])
            self.assertEqual(through["worst"][0]["kind"], "penetration")
            self.assertEqual(through["worst"][0]["frame"], n-1)
            self.assertIn("pelvis", through["worst"][0]["tryPose"])

    def test_finite_face_on_a_turning_box_and_a_scaled_hand(self):
        n, size, home = 21, 1.34, np.array([.4, .7, -.08])
        tracks, tilt = body(n), [21., -13., 17.]
        points = skin(Stage(tracks, SK, size=size), "left-hand")[0]
        normal = turned(tilt)[:, 1]
        centre = points.mean(axis=0)
        middle = centre+normal*(((points-centre) @ normal).min()-.07)
        half = np.array([.4, .07, .4])
        slab = box("pad", middle-half, middle+half, turn=tilt, object="carrier", ghost=True)
        spin = Rotation.from_euler("XZ", np.arange(2*n).reshape(n, 2)*8., degrees=True).as_matrix()
        at = np.linspace([.4, .7, .8], [-.2, 1.4, -.6], n)
        errors = np.zeros(n)
        errors[[0, 4, 18, 20]] = [.3, -.012, .022, -.3]
        local = tracks["local_rot_mats"]
        local[:, 0] = spin @ local[:, 0]
        root = spin @ (tracks["root_positions"][0]*size-home)+at+(spin @ normal)*errors[:, None]
        stage = Stage(pose_tracks(local, root/size, SK, 30), SK, size=size, obstacles=[slab],
                      moving={"carrier": (spin, at)}, homes={"carrier": home})
        row = window("left-hand", 1, n-1, "pad")
        for spec in (row, dict(row, face="top")):
            got = check.report(stage, [spec], every=True)["checks"][0]
            self.assertTrue(got["ghost"])
            np.testing.assert_allclose(got["signedMetres"], errors[1:-1], atol=1e-8)
            for problem in got["worst"]:
                f = problem["frame"]
                np.testing.assert_allclose(problem["moveMetres"], -errors[f]*(spin[f] @ normal), atol=1e-8)

    def test_a_side_touch_and_a_distant_coplanar_face_do_not_count_as_the_top(self):
        tracks = body(4)
        hand = skin(Stage(tracks, SK), "right-hand")[0]
        x, y = hand[:, 0].max()+.0001, hand[:, 1].min()
        side = box("side", [x, y-.5, -3], [x+.01, y+1., 3])
        far = box("far", [x+.3, y-.1, -3], [x+1., y, 3])
        stage = Stage(tracks, SK, obstacles=[side, far])
        row = window("right-hand", 1, 3, "side")
        nearest, top, remote = check.report(stage, [row, dict(row, face="top"), dict(row, surface="far", face="top")])["checks"]
        self.assertTrue(nearest["passed"])
        self.assertGreater(top["maxGapMetres"], .5)
        self.assertGreater(remote["maxGapMetres"], .29)

    def test_solid_bottom_follows_the_carrier_and_uses_the_actual_radius(self):
        n = 7
        spin = Rotation.from_euler("z", np.array([0, 10, -25, 40, 95, -112, 170])[:, None], degrees=True).as_matrix()
        at = np.linspace([.3, .1, .9], [0., .2, -.4], n)
        axis = {"from": [-.3, 0., 0.], "to": [.3, 0., 0.]}
        shapes = [box("board", [-.3, -.1, -.2], [.3, .1, .2], ghost=True),
                  dict(name="pill", shape="capsule", radius=.1, **axis), dict(name="bar", shape="cylinder", radius=.1, **axis),
                  dict(name="rim", shape="ring", center=[0., 0., 0.], axis=[1., 0., 0.], radius=.1, thickness=.04),
                  dict(name="tip", shape="convex", points=[[-.3, 0., 0.], [.3, 0., 0.], [0., .2, 0.], [0., 0., .2]])]
        stage = Stage(body(n), SK, size=2., ground=.08, obstacles=[dict(s, object="carrier") for s in shapes],
                      moving={"carrier": (spin, at)}, homes={"carrier": np.zeros(3)})
        a, b = abs(spin[:, 1, 0]), abs(spin[:, 1, 1])
        reach = [.3*a+.1*b, .3*a+.1, .3*a+.1*b, .1*b+.02, np.maximum(.3*a, -.2*spin[:, 1, 1])]
        rows = check.report(stage, [bottom(s["name"], 1, n) for s in shapes], every=True)["checks"]
        for row, down in zip(rows, reach):
            np.testing.assert_allclose(row["signedMetres"], (at[:, 1]-.08-down)[1:], atol=1e-8)

    def test_exact_hull_distance_near_and_far_from_its_corners(self):
        solid = Solid(dict(name="wedge", shape="convex", points=[[0., 0., 0.], [0., 0., 1.], [.4, 0., 0.], [0., .1, .7]]))
        random = np.random.default_rng(612)
        points = random.normal(size=(18, 35, 3))
        points[0, 0] = [.05, .02, .3]
        points[1] += 3.
        near = random.random(points.shape[:2]) < .6
        near[0, 0] = True
        for mask in (None, near):
            gap, move = check._nearest(solid, points, False, mask)
            full = solid.distance(points, within=np.inf)
            if mask is not None:
                full[~mask] = np.inf
            np.testing.assert_allclose(gap, full.min(axis=1), atol=1.e-10)
            np.testing.assert_allclose(abs(gap), np.linalg.norm(move, axis=1), atol=1.e-10)

    def test_exact_tolerance_survives_roundoff_after_world_scaling(self):
        stage = Stage(body(3, yaw=121.), SK, size=1.7, ground=.441)
        values = np.array([.005, -.005, .005001])
        stage.xyz[:, :, 1] += (values+stage.ground-skin(stage, "right-hand")[:, :, 1].min(axis=1))[:, None]
        row = check.report(stage, [window("right-hand", 0, 3)])["checks"][0]
        self.assertEqual(row["withinToleranceFrames"], 2)
        self.assertEqual(row["worst"][0]["frame"], 2)

    def test_missing_is_neither_static_nor_contact(self):
        slab = box("pad", [-1, 0, -1], [1, .04, 1], object="carrier")
        stage = Stage(body(6), SK, obstacles=[slab])
        got = check.report(stage, [window("right-hand", 0, 6, "pad"), bottom("pad", 1, 5), bottom("absent", 1, 5)])
        self.assertFalse(got["passed"])
        for row in got["checks"]:
            self.assertEqual(row["measuredFrames"], 0)
            self.assertTrue(row["unmeasured"])
            self.assertNotIn("maxGapMetres", row)
        stage.xyz[2, :, 1] = np.nan
        stage.xyz[3, :, 0] = np.nan
        row = check.report(stage, [window("left-foot", 1, 6)], every=True)["checks"][0]
        self.assertFalse(row["passed"])
        self.assertEqual(row["measuredFrames"], 3)
        self.assertEqual(row["missing"], [dict(startFrame=2, endFrame=4)])
        self.assertIsNone(row["signedMetres"][1])
        json.dumps(row, allow_nan=False)


class SurfaceReceipts(KeyTests):
    def test_no_change_to_geometry_scores_or_motion(self):
        args = dict(poses=[dict(frame=0)], frames=12, characterScale=.72, groundMetres=.25)
        with patch.object(check, "report", side_effect=AssertionError):
            plain, before, _ = self.author(**args)
        self.assertNotIn("surfaceChecks", plain["keys"])
        asked = dict(args, surfaceChecks=[window("right-hand", 2, 11), window("left-foot", 0, 12, toleranceMetres=.03)])
        result, data, tracks = self.author(**asked)
        for name in ("local_rot_mats", "root_positions", "posed_joints", "foot_contacts"):
            np.testing.assert_array_equal(before[name], data[name])
        for name in ("passed", "interaction", "warnings"):
            self.assertEqual(plain["keys"][name], result["keys"][name])
        self.assertTrue(result["keys"]["passed"])
        receipt = result["keys"]["surfaceChecks"]
        self.assertFalse(receipt["passed"])
        self.assertTrue(receipt["checks"][1]["passed"])
        stage = Stage(tracks, SK, size=.72, ground=.25)
        self.assertEqual(receipt, check.report(stage, asked["surfaceChecks"]))
        self.assertTrue(motion_keys.verify(data, asked, result, new=True)["passed"])

    def test_read_back_the_receipt_from_rotations_even_after_tampering(self):
        args = dict(poses=[dict(frame=0)], frames=9, surfaceChecks=[window("right-hand", 1, 7)])
        result, data, _ = self.author(**args)
        stale = dict(data, posed_joints=np.zeros_like(data["posed_joints"]))
        motion_keys.verify(stale, args, result, new=True)
        for name, value in (("maxGapMetres", 0.), ("withinToleranceFrames", 6), ("worst", []), ("passed", True), ("endFrame", 8)):
            fake = deepcopy(result)
            fake["keys"]["surfaceChecks"]["checks"][0][name] = value
            with self.subTest(key=name), self.assertRaisesRegex(ValueError, "[Ss]urface"):
                motion_keys.verify(data, args, fake, new=True)
        fake = deepcopy(result)
        del fake["keys"]["surfaceChecks"]
        with self.assertRaisesRegex(ValueError, "[Ss]urface"):
            motion_keys.verify(data, args, fake, new=True)
        fake["keys"]["rules"] = 9
        with self.assertRaisesRegex(ValueError, "older engine"):
            motion_keys.verify(data, args, fake, new=True)
        with self.assertRaisesRegex(ValueError, "rules 10"):
            motion_keys.verify(data, args, fake)

    def test_legacy_and_draft_jobs_do_not_claim_measurements(self):
        args = dict(poses=[dict(frame=0)], frames=7)
        draft = dict(args, draft=True, surfaceChecks=[window("left-hand", 1, 7)])
        with patch.object(check, "report", side_effect=AssertionError):
            with motion_rules.by(9):
                old, saved, _ = self.author(**args)
            self.assertNotIn("surfaceChecks", old["keys"])
            self.assertTrue(motion_keys.verify(saved, args, old)["passed"])
            result, data, _ = self.author(**draft)
            self.assertNotIn("surfaceChecks", result["keys"])
            self.assertFalse(motion_keys.verify(data, draft, result, new=True)["passed"])
        result["keys"]["surfaceChecks"] = dict(passed=True, checks=[])
        with self.assertRaisesRegex(ValueError, "Draft"):
            motion_keys.verify(data, draft, result, new=True)


if __name__ == "__main__":
    unittest.main()
