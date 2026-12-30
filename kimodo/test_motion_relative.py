"""The initial location of a target is distinct from the direction of a later reach."""
from copy import deepcopy
from types import SimpleNamespace
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from jsonschema import validate

import motion_fit
import motion_fit_solve
import motion_mirror
import motion_relative
import motion_rules
import motion_task
from test_motion_keys import KeyTests


def goal(**more):
    return dict(joint="right-hand", space="pelvis", direction="behind", minMetres=.05, startFrame=0, endFrame=4) | more


def stage(yaw=(0., 70., 155., 180.)):
    turns = Rotation.from_euler("y", np.array(yaw)[:, None], degrees=True).as_matrix()
    n = len(turns)
    hand = np.tile([.15, .8, -.40], (n, 1))
    pos = {name: np.tile([0., y, 0.], (n, 1)) for name, y in [("Hips", 1.), ("Head", 1.6), ("Chest", 1.3)]}
    return SimpleNamespace(names=list(pos), joint=pos.__getitem__, turn=lambda name: turns, n=n,
                           sk=SimpleNamespace(name="somaskel77"), palms={"right": (hand, None)}, moving={"solid": (turns, hand)})


class Direction(unittest.TestCase):
    def test_fixed_target_turning_actor_and_local_repair_bound(self):
        s = stage()
        self.assertTrue(motion_relative.measure(s, goal(space="start"))["passed"])
        check = motion_relative.measure(s, goal())
        self.assertEqual((check["measuredFrames"], check["withinFrames"], check["frame"]), (4, 1, 2))
        self.assertIs(check["passed"], False)
        depth = -.15*np.sin(np.radians(155.))+.4*np.cos(np.radians(155.))
        self.assertAlmostEqual(check["signedMetres"], depth, places=6)
        self.assertAlmostEqual(check["errorMetres"], .05-depth, places=6)
        corrected = stage([155.+check["yawChangeDegrees"]]*4)
        self.assertAlmostEqual(motion_relative.measure(corrected, goal())["lowMetres"], .05, places=5)
        self.assertTrue(motion_relative.measure(s, goal(endFrame=1))["passed"])
        json.dumps(check, allow_nan=False)

    def test_an_unknown_frame_cannot_pass_or_hide_a_definite_miss(self):
        s = stage()
        s.turn("Chest")[0] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        short = motion_relative.measure(s, goal(space="chest", endFrame=1))
        self.assertIsNone(short["passed"])
        self.assertEqual(short["measuredFrames"], 0)
        full = motion_relative.measure(s, goal(space="chest"))
        self.assertIs(full["passed"], False)
        self.assertEqual(full["measuredFrames"], 3)
        self.assertTrue(motion_relative.measure(s, goal(space="head", direction="below", minMetres=.8))["passed"])
        self.assertTrue(motion_relative.measure(s, goal(space="head", direction="distance", maxMetres=.95))["passed"])
        self.assertIsNone(motion_relative.measure(s, goal(space="start"))["passed"])
        obj = goal(object="missing")
        del obj["joint"]
        self.assertIsNone(motion_relative.measure(s, obj)["passed"])

    def test_mirror_rigid_move_and_window_remapping(self):
        item = goal(direction="left", startFrame=6, endFrame=7)
        prop = dict(item, object="left-container")
        del prop["joint"]
        request = dict(poses=[dict(frame=0), dict(frame=20)], taskChecks=dict(relative=[item, prop]))
        snapshot = deepcopy(request)
        mirrored = motion_mirror.request(request)
        one, other = mirrored["taskChecks"]["relative"]
        self.assertEqual(one, dict(item, joint="left-hand", direction="right"))
        self.assertEqual(other, dict(prop, direction="right"))
        self.assertEqual(motion_mirror.request(mirrored)["taskChecks"], request["taskChecks"])
        self.assertEqual(motion_fit.moved(request, [.2, .1, .7], 120.)["taskChecks"], request["taskChecks"])
        edited = deepcopy(request)
        self.assertTrue(motion_fit_solve._checks(edited, request, lambda f: 2*f, 42))
        self.assertEqual(edited["taskChecks"]["relative"][0], dict(item, startFrame=12, endFrame=13))
        self.assertEqual(request, snapshot)

    def test_invalid_and_legacy_requests_are_refused(self):
        for row in (goal(direction="rear"), goal(minMetres=.5, maxMetres=.1), goal(maxMetres=True),
                    goal(space="chest", joint="chest"), goal(endFrame=7), goal(object="also"), goal(minMetres=float("nan")),
                    goal(direction="distance", minMetres=0.)):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "relative"):
                motion_task.validate(dict(taskChecks=dict(relative=[row])), 4)
        with motion_rules.by(44), self.assertRaisesRegex(ValueError, "45"):
            motion_task.validate(dict(taskChecks=dict(relative=[goal()])), 4)
        validate(dict(relative=[goal()]), motion_task.SCHEMA)

    def test_unambiguous_side_with_no_preferred_turn_direction(self):
        s = stage()
        s.palms["right"][0][:] = [0., .9, .3]
        result = motion_relative.measure(s, goal(endFrame=1))
        self.assertGreater(result["eitherYawDegrees"], 90.)
        self.assertNotIn("yawChangeDegrees", result)
        self.assertFalse(motion_relative.measure(s, goal(space="start", direction="front", maxMetres=.28))["passed"])


class Receipt(KeyTests):
    def test_distinct_placement_and_approach_without_pose_changes(self):
        request = dict(poses=[dict(frame=0)], frames=8)
        _, before, _ = self.author(**request)
        request["taskChecks"] = dict(relative=[goal(space="head", direction="below", minMetres=.1),
                                              goal(space="head", direction="above", minMetres=.1)])
        report, data, _ = self.author(**request)
        result = report["keys"]["task"]
        self.assertTrue(result["geometryPassed"])
        self.assertFalse(result["declaredPassed"])
        self.assertEqual([x["passed"] for x in result["checks"]["relative"]], [True, False])
        np.testing.assert_array_equal(data["local_rot_mats"], before["local_rot_mats"])
        np.testing.assert_array_equal(data["root_positions"], before["root_positions"])
        self.assertTrue(motion_verify(data, request, report)["passed"])
        wrong = deepcopy(report)
        wrong["keys"]["task"]["checks"]["relative"][0]["withinFrames"] = 0
        with self.assertRaises(ValueError):
            motion_verify(data, request, wrong)


def motion_verify(data, request, report):
    import motion_keys
    return motion_keys.verify(data, request, report, new=True)
