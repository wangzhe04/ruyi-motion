"""Geometric observations from declared support, including disagreement and missing data."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

import motion_grasp
import motion_keys
import motion_rules
import motion_surface_check as check
import motion_surface_support as support
import motion_surface_trace as trace
from motion_around import Stage
from test_motion_keys import KeyTests
from test_motion_readback import body, SK
from test_motion_surface_check import bottom, skin, window
from test_motion_surface_trace import hand_at_floor


def claim(part="right-knee", a=0, b=20):
    return window(part, a, b, support=True)


def get(stage, *checks, every=False, version=20):
    with motion_rules.by(version):
        got = check.report(stage, list(checks), every=every)
    json.dumps(got, allow_nan=False)
    return got


def planted(yaw=0., at=(0., 1., 0.), size=1., ground=0.):
    stage = Stage(body(20, yaw=yaw, at=at), SK, size=size, ground=ground)
    lowest = min(skin(stage, side+"-foot")[:, :, 1].min() for side in ("left", "right"))
    stage.xyz[:, :, 1] += ground-lowest
    return stage


class GroundSupport(unittest.TestCase):
    def test_only_explicit_ground_parts_under_new_rules(self):
        with motion_rules.by(20):
            for row in (claim("either-knee"), dict(claim(), surface="bed"), dict(bottom("plate", 0, 1), support=True),
                        dict(claim(), support=False), dict(claim(), support=1)):
                with self.assertRaisesRegex(ValueError, "support"):
                    check.validate(dict(surfaceChecks=[row]), 20)
            check.validate(dict(surfaceChecks=[claim()]), 20)
        with motion_rules.by(19):
            with self.assertRaisesRegex(ValueError, "rule 20"):
                check.validate(dict(surfaceChecks=[claim()]), 20)
        s = planted()
        rows = [window("left-knee", 0, 20), window("left-foot", 0, 20)]
        self.assertEqual(get(s, *rows), get(s, *rows, version=19))

    def test_patch_counts_only_when_whole_hand_is_in_the_band(self):
        for side in ("right", "left"):
            stage = hand_at_floor(side, -25., size=.91, floor=.42, n=14)
            part = side+"-hand"
            row = window(part, 0, 14, toleranceMetres=.03)
            prior = get(stage, row, version=19)
            self.assertNotIn("patch", prior["checks"][0]["trace"]["palm"])
            stage.xyz[:2, :, 1] -= .012
            stage.xyz[-2:, :, 1] += .012
            report = get(stage, row)
            self.assertTrue(report["passed"])
            self.assertNotIn("support", report)
            patch = report["checks"][0]["trace"]["palm"]["patch"]
            ids = trace.regions(side)[0]
            near = abs(skin(stage, part)[5, ids, 1]-stage.ground) <= .005
            weight = motion_grasp._weights(part)[ids]
            self.assertEqual(patch["vertices"], len(ids))
            self.assertEqual(patch["measuredFrames"], 14)
            self.assertEqual(patch["minNearVertices"], 0)
            self.assertEqual(patch["medianNearVertices"], near.sum())
            self.assertGreater(patch["medianNearVertices"], 0)
            self.assertAlmostEqual(patch["medianNearAreaShare"], weight[near].sum()/weight.sum())
        tip = get(hand_at_floor("right", 45.), window("right-hand", 0, 12))
        self.assertEqual(tip["checks"][0]["trace"]["palm"]["patch"]["maxNearVertices"], 0)

    def test_windows_use_only_the_current_declarations_and_bound_output(self):
        stage = planted()
        rows = [claim(a=2, b=8), claim(a=7, b=10), claim("left-hand", 4, 12)]
        windows = get(stage, *rows)["support"]["windows"]
        self.assertEqual([(r["startFrame"], r["endFrame"]) for r in windows], [(2, 4), (4, 10), (10, 12)])
        self.assertIn("feetWithKnees", windows[0])
        self.assertNotIn("withHands", windows[0])
        self.assertIn("withHands", windows[1])
        self.assertNotIn("feetWithKnees", windows[2])
        rows = [claim(a=i, b=i+1) for i in range(0, 20, 2)]
        self.assertEqual(get(stage, *rows)["support"]["omitted"], 2)
        self.assertEqual(len(get(stage, *rows, every=True)["support"]["windows"]), 10)

    def test_body_projection_is_invariant_to_pose_heading_and_translation(self):
        for size in (.8, 1.24):
            rows = []
            for stage in (planted(size=size), planted(-127., (4., 1., -7.), size=size, ground=.17)):
                report = get(stage, claim(), claim("right-foot"))
                self.assertFalse(report["passed"])
                row = report["support"]["windows"][0]
                rows.append(row)
                self.assertEqual(row["feetWithKnees"], row["feet"])
                self.assertEqual(row["parts"][-1]["eligibleFrames"], 0)
                self.assertNotIn("excursionMetres", row["parts"][-1])
                self.assertEqual(row["feet"]["vertical"]["measuredFrames"], 20)
                self.assertEqual(row["feet"]["dynamicEstimate"]["measuredFrames"], 12)
                self.assertEqual(row["feet"]["dynamicEstimate"]["unmeasuredFrames"], 8)
            for method in ("vertical", "dynamicEstimate"):
                a, b = [r["feet"][method]["minimumMarginMetres"] for r in rows]
                self.assertAlmostEqual(a, b, places=5)

    def test_unknown_is_distinct_from_outside_and_from_a_missed_contact(self):
        stage = planted()
        stage.xyz[6:9, :, 1] += .05
        stage.xyz[10, :, 1] -= .02
        row = get(stage, claim("left-foot"))["support"]["windows"][0]
        self.assertEqual(row["parts"][0]["eligibleFrames"], 16)
        self.assertEqual(row["feet"]["vertical"]["measuredFrames"], 16)
        stage.xyz[:, :, 1] += .4
        row = get(stage, claim())["support"]["windows"][0]
        self.assertEqual(row["feet"]["vertical"], dict(measuredFrames=0, unmeasuredFrames=20))
        for key, val in (("local", None), ("fps", 60), ("size", 0.)):
            with patch.object(stage, key, val, create=True):
                self.assertIn("unmeasured", get(stage, claim())["support"])

    def test_dynamic_estimate_on_a_constant_acceleration_with_missing_edges(self):
        t = np.arange(21)/30.
        com = np.stack([t**2, np.full_like(t, 3.), t], axis=1)
        projected = support._projection(com, 2.)
        np.testing.assert_allclose(projected[4:-4, 1, 0], t[4:-4]**2-2./9.81)
        np.testing.assert_allclose(projected[4:-4, 1, 1], t[4:-4])
        self.assertTrue(np.isnan(projected[:4, 1]).all())
        com[:, 1] -= 4.*t**2
        self.assertTrue(np.isnan(support._projection(com, 0.)[:, 1]).all())
        line = np.array([[0., 0.], [1., 1.], [2., 2.]])
        self.assertTrue(np.isnan(support._margin([line], projected[5])))


class SupportReceipt(KeyTests):
    def test_reverify_palm_and_hull_evidence(self):
        args = dict(poses=[dict(frame=0)], frames=12, surfaceChecks=[claim("left-hand", 1, 10)])
        with patch.object(motion_rules, "NOW", max(20, motion_rules.NOW)), motion_rules.by(20):
            result, data, _ = self.author(**args)
            motion_keys.verify(data, args, result)
            for field in ("patch", "support"):
                stale = deepcopy(result)
                report = stale["keys"]["surfaceChecks"]
                if field == "patch":
                    report["checks"][0]["trace"]["palm"]["patch"]["maxNearVertices"] = 8888
                else:
                    report["support"]["windows"][0]["parts"][0]["eligibleFrames"] = 8888
                with self.assertRaisesRegex(ValueError, "[Ss]urface"):
                    motion_keys.verify(data, args, stale)


if __name__ == "__main__":
    unittest.main()
