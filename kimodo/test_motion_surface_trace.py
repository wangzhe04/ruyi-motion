"""Optional surface observations. Test geometry, interrupted paths and receipts separately."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_keys
import motion_rules
import motion_skin
import motion_surface_check as check
import motion_surface_trace as trace
from motion_around import Stage
from motion_quality import pose_tracks
from motion_solids import turned
from test_motion_keys import KeyTests
from test_motion_readback import SK, body, box
from test_motion_surface_check import bottom, skin, window


def hand_at_floor(side, angle, size=1., floor=0., n=12):
    """Rotate the whole figure so its reference hand points in a known direction."""
    tracks = body(n)
    wrist = Stage(tracks, SK).turn(side.capitalize()+"Hand")[0]
    local = tracks["local_rot_mats"]
    turn = Rotation.from_euler("z", angle if side == "right" else -angle, degrees=True).as_matrix()
    local[:, 0] = turn @ wrist.T @ local[:, 0]
    stage = Stage(pose_tracks(local, tracks["root_positions"], SK, 30), SK, size=size, ground=floor)
    stage.xyz[:, :, 1] += (floor-skin(stage, side+"-hand")[:, :, 1].min(axis=1))[:, None]
    return stage


def evidence(stage, row, every=False):
    with motion_rules.by(13):
        got = check.report(stage, [row], every=every)
    json.dumps(got, allow_nan=False)
    return got["checks"][0]


class SurfaceTrace(unittest.TestCase):
    def test_real_skin_distinguishes_a_fingertip_from_a_low_palm(self):
        for side, size in (("left", .65), ("right", 1.7)):
            for angle in (45., -25.):
                stage = hand_at_floor(side, angle, size=size, floor=.22)
                row = window(side+"-hand", 2, 10)
                got = evidence(stage, row, True)
                self.assertTrue(got["passed"])
                info = got["trace"]
                self.assertEqual(info["withinReferenceFrames"], 8)
                self.assertEqual(info["tip"]["withHandAndHighPalmFrames"], 8 if angle > 0 else 0)
                self.assertEqual(info["palm"]["withHandFrames"], 8 if angle < 0 else 0)
                self.assertEqual(info["path"]["movingFrames"], 0)
                points = skin(stage, row["part"])[2:10, :, 1]-stage.ground
                for region, ids in zip(("palm", "finger", "tip"), trace.regions(side)):
                    np.testing.assert_allclose(info[region]["signedMetres"], points[:, ids].min(axis=1), atol=1.e-8)

    def test_reference_is_independent_of_tolerance_and_never_bridges_a_jump(self):
        stage = hand_at_floor("right", 45.)
        stage.xyz[4:6, :, 1] += .009
        stage.xyz[6:, :, 0] += 10.
        stage.xyz[8, :, 1] += .005
        row = window("right-hand", 1, 11, toleranceMetres=.01)
        loose = evidence(stage, row)
        strict = evidence(stage, dict(row, toleranceMetres=.002))
        self.assertTrue(loose["passed"])
        self.assertFalse(strict["passed"])
        self.assertEqual(loose["trace"], strict["trace"])
        info = loose["trace"]
        self.assertEqual(info["longest"], [dict(startFrame=6, endFrame=11), dict(startFrame=1, endFrame=4)])
        self.assertEqual(info["withinReferenceFrames"], 8)
        self.assertEqual(info["longestWithinReferenceFrames"], 5)
        self.assertEqual(info["path"]["travelMetres"], 0.)
        self.assertNotIn("xzMetres", info["path"])
        self.assertNotIn("signedMetres", info["palm"])

    def test_missing_and_single_frames(self):
        stage = hand_at_floor("left", -10.)
        stage.xyz[4, :, 1] = np.nan
        stage.xyz[5, :, 0] = np.nan
        info = evidence(stage, window("left-hand", 3, 8), True)["trace"]
        self.assertEqual(info["withinReferenceFrames"], 3)
        self.assertEqual(info["intervals"], 2)
        self.assertEqual(info["palm"]["signedMetres"][1:3], [None, None])
        self.assertEqual(info["path"]["measuredFrames"], 0)
        self.assertEqual(evidence(stage, window("left-hand", 6, 7))["trace"]["longestWithinReferenceFrames"], 1)

    def test_whole_body_travel_and_active_sweeps(self):
        n = 240
        wave = .15*np.cos(np.arange(n)*np.pi/20.)
        for rigid in (True, False):
            stage = hand_at_floor("right", -10., n=n)
            stage.xyz[:, :, 0] += wave[:, None]
            if not rigid:
                stage.root[:, 0] -= wave
            path = evidence(stage, window("right-hand", 0, n))["trace"]["path"]
            self.assertGreater(path["travelMetres"], 3.3)
            self.assertGreater(path["movingFrames"], 215)
            self.assertEqual(path["alsoMovingRelativeToRootFrames"], 0 if rigid else path["movingFrames"])
            self.assertEqual(path["reversals"], 11)

    def test_motion_relative_to_the_rotated_work_face(self):
        n, size = 81, 1.23
        tracks = body(n)
        home = np.array([-.1, .7, .9])
        vertices = skin(Stage(tracks, SK, size=size), "left-hand")[0]
        tilt = [15., 72., -27.]
        axes = turned(tilt)
        centre = vertices.mean(axis=0)
        half = np.array([.4, .015, .35])
        middle = centre+axes[:, 1]*(((vertices-centre) @ axes[:, 1]).min()-half[1])
        slab = box("pad", middle-half, middle+half, turn=tilt, object="carrier")
        spin = Rotation.from_euler("xz", np.arange(n*2).reshape(n, 2)*6., degrees=True).as_matrix()
        at = np.linspace([-1., .3, .2], [.7, .7, -.1], n)
        local = tracks["local_rot_mats"]
        local[:, 0] = spin @ local[:, 0]
        for shift in (0., .10):
            wave = shift*np.cos(np.arange(n)*np.pi/20.)
            root = spin @ (tracks["root_positions"][0]*size-home)+at+(spin @ axes[:, 0])*wave[:, None]
            stage = Stage(pose_tracks(local, root/size, SK, 30), SK, size=size, obstacles=[slab],
                          moving={"carrier": (spin, at)}, homes={"carrier": home})
            row = window("left-hand", 3, n-3, "pad", face="top")
            got = evidence(stage, row, True)
            self.assertTrue(got["passed"])
            info = got["trace"]
            self.assertEqual(info["path"]["space"], "boxLocalXZ")
            x, z = np.array(info["path"]["xzMetres"]).T
            np.testing.assert_allclose(x-x[0], wave[3:-3]-wave[3], atol=2.e-8)
            np.testing.assert_allclose(z, z[0], atol=2.e-8)
            self.assertEqual(info["path"]["movingFrames"] > 0, shift > 0)
            for region in ("palm", "finger", "tip"):
                self.assertLess(np.ptp(info[region]["signedMetres"]), 1.e-7)
        nearest = evidence(stage, window("left-hand", 3, n-3, "pad"))["trace"]
        self.assertNotIn("path", nearest)
        self.assertIn("face top", nearest["unmeasured"])

    def test_moving_box_bottom(self):
        n = 50
        slab = box("pad", [-.2, .18, -.18], [.2, .22, .18], object="carrier")
        shift = np.linspace([1., .2, .4], [2., .2, .4], n)
        yaw = Rotation.from_euler("y", np.arange(n)[:, None]*5., degrees=True).as_matrix()
        stage = Stage(body(n), SK, obstacles=[slab], moving={"carrier": (yaw, shift)}, ground=.18,
                      homes={"carrier": [0., .2, 0.]})
        got = evidence(stage, bottom("pad", 0, n), True)
        self.assertTrue(got["passed"])
        info = got["trace"]["path"]
        self.assertEqual(info["point"], "boxCentre")
        self.assertEqual(info["movingFrames"], n)
        np.testing.assert_allclose(info["xzMetres"], shift[:, [0, 2]], atol=1.e-8)

    def test_older_receipts_are_unchanged(self):
        stage = hand_at_floor("left", 45.)
        rows = [window("left-hand", 0, 12), window("either-knee", 1, 8)]
        with motion_rules.by(12):
            old = check.report(stage, rows)
        with motion_rules.by(13):
            now = check.report(stage, rows)
        del now["traceMethod"]
        for row in now["checks"]:
            del row["trace"]
        self.assertEqual(old, now)

    def test_missing_skin_unsupported_tracks_and_frame_rate(self):
        slab = box("pad", [-.2, .0, -.18], [.2, .04, .18])
        stage = Stage(body(6), SK, obstacles=[slab])
        hand = window("right-hand", 0, 6)
        solid = bottom("pad", 0, 6)
        with patch.object(motion_skin, "body", side_effect=FileNotFoundError("No reference skin")):
            self.assertIn("unmeasured", evidence(stage, hand))
            row = evidence(stage, solid)
            self.assertTrue(row["passed"])
            self.assertIn("unmeasured", row["trace"])
        stage.fps = 24
        self.assertNotIn("path", evidence(stage, hand)["trace"])
        stage.fps = 30
        with patch.object(stage, "sk", SimpleNamespace(name="other")):
            self.assertIn("unmeasured", evidence(stage, hand))
            self.assertTrue(evidence(stage, solid)["passed"])
        with patch.object(stage, "turned", stage.turned[:, :34]):
            self.assertIn("unmeasured", evidence(stage, hand))
        with patch.object(stage, "size", 0.):
            self.assertIn("unmeasured", evidence(stage, hand))
            self.assertIn("unmeasured", evidence(stage, solid)["trace"])


class TraceReceipt(KeyTests):
    def test_rebuild_trace_under_the_rule_that_wrote_it(self):
        args = dict(poses=[dict(frame=0)], frames=12, surfaceChecks=[window("right-hand", 2, 9)])
        with motion_rules.by(13):
            result, data, _ = self.author(**args)
            motion_keys.verify(data, args, result)
            stale = deepcopy(result)
            stale["keys"]["surfaceChecks"]["checks"][0]["trace"]["palm"]["withinReferenceFrames"] = 7
            with self.assertRaisesRegex(ValueError, "[Ss]urface"):
                motion_keys.verify(data, args, stale)


if __name__ == "__main__":
    unittest.main()
