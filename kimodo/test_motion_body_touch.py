"""On-body contact must survive both membership in the target patch and a full crossing test."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from jsonschema import validate
import numpy as np

import motion_body_touch as touch
import motion_fit
import motion_fit_solve
import motion_fixes
import motion_keys
import motion_keys_solve
import motion_rules
import motion_task
import plugin
from motion_around import of_request
from motion_kneeling import DOWN, kneel_slide
from test_motion_readback import SK


def request(**changes):
    return dict(dict(joint="left-hand", part="left-knee", startFrame=DOWN, endFrame=DOWN+24), **changes)


def goals(*rows):
    return dict(taskChecks=dict(bodyTouches=list(rows)))


class BodyTouch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with motion_rules.by(24):
            a = motion_keys.prepared(kneel_slide(frames=24, period=24, brace=True))
            f = motion_fixes.evidence(a, None, a["frames"], SK, {}, False)
            cls.stage = of_request(f[0], motion_keys_solve.replay(f[3], SK), SK)

    def test_window_target_and_surface_are_all_required(self):
        with motion_rules.by(24):
            answer = {}
            ask = goals(request(evidence="palm"), request(evidence="thumbAndFinger"),
                        request(part="left-ankle"), request(part="right-leg"))
            motion_task.independently(self.stage, ask, answer, DOWN, DOWN+24)
            result = answer["task"]
            self.assertFalse(result["declaredPassed"])
            palm, digits, ankle, opposite = result["checks"]["bodyTouches"]
            self.assertTrue(palm["passed"])
            self.assertEqual((palm["withinFrames"], palm["handCrossFrames"], palm["forearmCrossFrames"]), (24, 0, 0))
            self.assertGreater(palm["medianPalmShare"], .02)
            self.assertEqual(digits["skinNearFrames"], 24)
            for row in (digits, ankle, opposite):
                self.assertFalse(row["passed"])
                self.assertEqual((row["missingFrame"], row["missingEndFrame"]), (DOWN, DOWN+24))
                self.assertIn(str(DOWN), row["fix"])
            self.assertRaisesRegex(ValueError, "absolute", motion_task.independently, self.stage, ask, {}, DOWN+1, DOWN+24)
            json.dumps(answer, allow_nan=False)

    def test_nearby_vertices_cannot_excuse_a_crossing(self):
        stage = deepcopy(self.stage)
        joints = [j for j, name in enumerate(stage.names) if name.startswith("LeftHand")]
        stage.xyz[DOWN+4:DOWN+7, joints, 0] -= .016
        row, = touch.checks(stage, [request()])
        self.assertFalse(row["passed"])
        self.assertEqual(row["skinNearFrames"], 24)
        self.assertEqual(row["handCrossFrames"], 3)
        self.assertEqual(row["withinFrames"], 21)
        self.assertEqual((row["frame"], row["missingEndFrame"]), (DOWN+4, DOWN+7))
        self.assertTrue(np.isfinite(row["at"]).all())
        self.assertIn("swivelDegrees", row["fix"])

    def test_unavailable_or_invalid_skin_is_not_a_pass(self):
        without = SimpleNamespace(sk=object(), tracks={})
        point = deepcopy(self.stage)
        point.xyz[DOWN+3, point.names.index("LeftShin"), 1] = np.nan
        for stage in (without, point):
            row, = touch.checks(stage, [request()])
            self.assertIsNone(row["passed"])
            self.assertNotIn("withinFrames", row)

    def test_outer_band_and_proper_surface_crossings(self):
        tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
        pts = np.array([[.4, .4, .005], [.4, .4, .00501], [.4, .4, -.002], [-.003, 0., .003], [.51, .51, 0.]])
        lo, hi = tri.min(axis=1), tri.max(axis=1)
        near = touch._near(pts, tri, lo, hi)
        self.assertEqual(near.tolist(), [True, False, False, True, False])
        cross = np.array([[[.1, .2, -.5], [.1, .2, .5], [.4, .1, .2]]])
        np.testing.assert_allclose(touch._pierces(cross, tri), [.1, .2, 0.])
        self.assertIsNone(touch._pierces(tri, tri))
        self.assertIsNone(touch._pierces(cross+[0., 0., .5], tri))

    def test_mirror_and_rescale_window(self):
        with motion_rules.by(24):
            req = dict(poses=[dict(frame=0)], **goals(request(part="right-ankle")))
            mirrored = motion_fit.mirror(req)
            row = mirrored["taskChecks"]["bodyTouches"][0]
            self.assertEqual((row["joint"], row["part"]), ("right-hand", "left-ankle"))
            self.assertEqual(motion_fit.mirror(mirrored), req)
            self.assertTrue(motion_fit_solve._checks(mirrored, req, lambda f: f+7, 130))
            self.assertEqual((row["startFrame"], row["endFrame"]), (DOWN+7, DOWN+31))
            self.assertEqual(req["taskChecks"]["bodyTouches"][0]["startFrame"], DOWN)

    def test_schema_version_and_field_names(self):
        req = goals(request())
        for name, args in (("motion_keyframe", dict(poses=[dict(frame=0)], **req)),
                           ("motion_analyze", dict(source="inbox/body.npz", interaction=req))):
            validate(args, plugin.TOOLS[name]["inputSchema"])
        with motion_rules.by(23):
            self.assertRaisesRegex(ValueError, "24", motion_task.validate, req)
        with motion_rules.by(24):
            motion_task.validate(req, DOWN+24)
            for changes in (dict(joint="head"), dict(part="knee"), dict(evidence="grip"), dict(toleranceMetres=.02),
                            dict(startFrame=True), dict(startFrame=DOWN+24), dict(endFrame=DOWN+25)):
                self.assertRaises(ValueError, motion_task.validate, goals(request(**changes)), DOWN+24)
            self.assertRaises(ValueError, motion_task.validate, goals(*[request()]*5))


if __name__ == "__main__":
    unittest.main()
