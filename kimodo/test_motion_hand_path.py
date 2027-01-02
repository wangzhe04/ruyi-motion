"""Suggestions must match the measured part, active contact and authored targets."""
from copy import deepcopy
import unittest

import numpy as np

from motion_hand_path import diagnose
import motion_keys
import motion_keys_solve as solver
import motion_rules
from test_motion_keys import KeyTests


def hit(**changes):
    return dict(dict(part="left-hand", obstacle="shade", startFrame=12, endFrame=15, peakFrame=13, where="left hand"), **changes)


def grip():
    target = dict(position=[0., .5, .25], space="slat", palm=[0., 0., 1.])
    args = dict(poses=[dict(frame=8, leftHand=dict(target, fingers="grip")), dict(frame=13, leftHand=dict(target, fingers="open"))],
                obstacles=[dict(name="shade", object="slat")], contacts=[dict(joint="left-hand", startFrame=8, endFrame=14, object="slat")])
    keys = dict(clearance=[hit(where="left fingers")], targets=[dict(joint="left-hand", frame=f, passed=True) for f in (8, 13)])
    return args, keys


class LocalAdvice(unittest.TestCase):
    def test_same_grip_can_refer_to_an_earlier_shape_without_editing_either_pose(self):
        args, keys = grip()
        original = deepcopy((args, keys))
        row, = diagnose(args, keys)
        self.assertEqual((row["focus"], row["keyFrame"], row["tryFingersFrom"]), ("fingers", 13, 8))
        self.assertEqual(row["contactFrames"], [8, 14])
        self.assertIn("Try", row["fix"])
        self.assertEqual((args, keys), original)

    def test_different_space_angle_or_position_and_prior_clipping_do_not_warrant_copying_a_grip(self):
        for change in (dict(space="world"), dict(wristDegrees=8), dict(position=[0., .4, .25]), dict(fingers="open")):
            args, keys = grip()
            args["poses"][0]["leftHand"].update(change)
            self.assertNotIn("tryFingersFrom", diagnose(args, keys)[0])
        args, keys = grip()
        keys["clearance"].append(hit(startFrame=7, endFrame=9, peakFrame=8, obstacle="post"))
        self.assertNotIn("tryFingersFrom", diagnose(args, keys)[0])
        args, keys = grip()
        keys["targets"][0]["passed"] = False
        self.assertNotIn("tryFingersFrom", diagnose(args, keys)[0])

    def test_reach_advice_distinguishes_a_current_shortfall_from_an_earlier_one(self):
        args, keys = grip()
        keys["reach"] = [dict(joint="left-hand", startFrame=10, endFrame=14, peakFrame=12, maxShortfallMetres=.13)]
        row, = diagnose(args, keys)
        self.assertEqual((row["focus"], row["reachFrames"], row["shortfallMetres"]), ("reach", [10, 14], .13))
        self.assertNotIn("tryFingersFrom", row)
        keys["reach"][0]["endFrame"] = 13
        self.assertEqual(diagnose(args, keys)[0]["focus"], "fingers")

    def test_a_clear_open_hand_at_pickup_is_not_a_recommended_grip(self):
        args, keys = grip()
        args["poses"][0]["leftHand"]["fingers"] = "open"
        args["poses"][1]["leftHand"]["fingers"] = "grip"
        self.assertNotIn("tryFingersFrom", diagnose(args, keys)[0])
        args, keys = grip()
        args["objects"] = [dict(name="tray", held=[dict(joint="left-hand", startFrame=8, endFrame=14)])]
        args.pop("contacts")
        self.assertNotIn("tryFingersFrom", diagnose(args, keys)[0])

    def test_no_detour_during_a_hold_or_contact(self):
        args, keys = grip()
        keys["clearance"] = [hit(through=True)]
        args["poses"][-1]["frame"] = keys["targets"][-1]["frame"] = 19
        self.assertEqual(diagnose(args, keys)[0]["focus"], "contact")
        args["objects"] = [dict(name="load", held=args.pop("contacts"))]
        self.assertEqual(diagnose(args, keys)[0]["focus"], "contact")
        args["objects"][0]["held"][0]["endFrame"] = 10
        row, = diagnose(args, keys)
        self.assertEqual((row["focus"], row["targetFrames"], row["keyFrame"]), ("path", [8, 19], 13))
        args["poses"].insert(1, dict(frame=13, leftHand=dict(relax=True)))
        self.assertEqual(diagnose(args, keys)[0]["focus"], "pose")
        args["poses"].pop(1)
        keys["targets"][0]["passed"] = False
        self.assertEqual(diagnose(args, keys)[0]["focus"], "pose")

    def test_nonhand_clearance_and_no_clearance_produce_no_advice(self):
        self.assertEqual(diagnose({}, dict(clearance=[hit(part="left-leg")])), [])
        self.assertEqual(diagnose({}, {}), [])


def transfer(axis=None, aperture=False):
    def target(frame, z):
        return dict(frame=frame, rightHand=dict(position=[-.28, 1.20, z], fingers="grip"))
    args = dict(poses=[target(0, .14), target(20, .52)], frames=21)
    def bar(name, x, y, w, h):
        return dict(name=name, boxMin=[x-w, y-h, .31], boxMax=[x+w, y+h, .35])
    pieces = [bar("screen", -.28, 1.2, .24, .24)]
    if aperture:
        pieces = [bar("post", -.67, 1.2, .03, .48), bar("rail", .11, 1.2, .03, .48),
                  bar("upper", -.28, 1.68, .42, .03), bar("lower", -.28, .72, .42, .03)]
    if axis:
        args["objects"] = [dict(name="panel", origin=[-.28, 1.2, .33], axis=axis,
                                keys=[dict(frame=0, degrees=-15.), dict(frame=20, degrees=15.)])]
        for piece in pieces:
            piece["object"] = "panel"
    return dict(args, obstacles=pieces)


class Panels(KeyTests):
    def test_a_turning_panel_has_two_distinct_hits_and_replayable_advice(self):
        args = transfer([1., 2., 3.])
        with motion_rules.by(12):
            prior, first, _ = self.author(**args)
        self.assertNotIn("handPath", prior["keys"])
        motion_keys.verify(first, args, prior)
        args["layers"] = dict(alive=0, upright=False)                  # The body of those rules, which stood a little lower.
        result, data, _ = self.author(**args)
        keys = result["keys"]
        legs = [j for side in solver.SIDES.values() for j in side["leg"]]                      # People stand straighter since rules 64.
        for name in ("root_positions", "local_rot_mats"):
            one, other = (np.delete(row[name], legs, axis=1) if name == "local_rot_mats" else row[name] for row in (first, data))
            np.testing.assert_array_equal(one, other)
        self.assertEqual(keys["clearance"], prior["keys"]["clearance"])
        self.assertEqual(keys["passed"], prior["keys"]["passed"])
        hand, arm = keys["handPath"]
        self.assertEqual((hand["focus"], hand["targetFrames"], hand["object"]), ("path", [0, 20], "panel"))
        self.assertIn("arm also hits", hand["fix"])
        self.assertEqual(arm["focus"], "arm")
        self.assertIn("rightHand.swivelDegrees", arm["fix"])
        motion_keys.verify(data, args, result, new=True)
        for field in ("remove", "edit"):
            wrong = deepcopy(result)
            if field == "remove":
                wrong["keys"].pop("handPath")
            else:
                wrong["keys"]["handPath"][0]["keyFrame"] = 0
            with self.assertRaises(ValueError):
                motion_keys.verify(data, args, wrong, new=True)

    def test_the_same_path_through_an_opening_needs_no_detour(self):
        for axis in (None, [1., 0., 0.], [0., 1., 0.]):
            with self.subTest(axis=axis):
                result, _, _ = self.author(**transfer(axis, aperture=True))
                self.assertTrue(result["keys"]["passed"])
                self.assertFalse(result["keys"]["clearance"])
                self.assertNotIn("handPath", result["keys"])


if __name__ == "__main__":
    unittest.main()
