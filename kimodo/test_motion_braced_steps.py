"""Opt-in whole-take validation of a braced step. The initial walk and body timing stay fixed."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_braced_steps as steps
import motion_fixes
import motion_keys
import motion_keys_solve as solver
import motion_rules
import test_motion_keys as examples
from test_motion_treads import stair


def braced(mode="down", **options):
    args = stair(mode, **options)
    args["layers"]["bracedSteps"] = True
    spin = Rotation.from_euler("y", options.get("yaw", 0.), degrees=True).as_matrix()
    for row in args["poses"]:
        for side, x in (("left", .35), ("right", -.35)):
            point = (spin @ [x, 1.34, .35])*args["characterScale"]+options.get("shift", (0., 0., 0.))
            row[side+"Hand"] = dict(position=point.tolist())
    args["contacts"] = [dict(joint=side+"-hand", startFrame=0, endFrame=args["frames"]) for side in ("left", "right")]
    return args


def measured(args):
    trial = motion_fixes.evidence(deepcopy(args), None, args["frames"], examples.SK, None, False)
    return motion_keys.assess(*trial), trial[3]


class Braced(unittest.TestCase):
    def setUp(self):
        self.enterContext(motion_rules.by(21))

    def test_opt_in_alone_keeps_default_life_and_older_versions_reject_it(self):
        request = dict(braced(), layers=dict(bracedSteps=True))
        prepared = motion_keys.prepared(request)
        self.assertEqual(prepared["layers"], dict(alive=.6, bracedSteps=True))
        self.assertTrue(prepared["face"])
        self.assertEqual(request["layers"], dict(bracedSteps=True))
        with motion_rules.by(20), self.assertRaisesRegex(ValueError, "21"):
            motion_keys.validate(prepared)

    def test_opt_in_reduces_clipping_or_sliding_without_changing_the_other_channels(self):
        for args in (braced(), braced("up", yaw=93., side="right", shift=(.8, .7, -.5), size=.7), braced("flat")):
            kept = deepcopy(args)
            plain = dict(args, layers=dict(alive=0.))
            with motion_rules.by(20):
                before, old = measured(plain)
            after, new = measured(args)
            self.assertEqual(kept, args)
            self.assertNotIn("bracedSteps", before)
            self.assertTrue(after["bracedSteps"]["kept"], after["bracedSteps"])
            self.assertEqual(before["contacts"], after["contacts"])
            self.assertEqual(before["targets"], after["targets"])
            self.assertFalse(after.get("soleMotion"))
            self.assertFalse(after.get("clearance"))
            self.assertTrue(before.get("clearance") or before.get("soleMotion"))
            part = after["bracedSteps"]["changes"][0]["joint"].split("-")[0]
            ids = solver.SIDES[part]
            other = sorted(set(range(77))-{*ids["leg"], ids["toe"]})
            np.testing.assert_array_equal(old["local_rot_mats"][:, other], new["local_rot_mats"][:, other])
            np.testing.assert_array_equal(old["root_positions"], new["root_positions"])

    def test_no_trial_for_unrelated_motion_or_a_written_heel(self):
        single, flat, heel, no_overlap = braced(), braced(), braced(pitch=3.), braced()
        single["contacts"].pop()
        flat.pop("obstacles")
        no_overlap["contacts"][0]["endFrame"] = no_overlap["contacts"][1]["startFrame"] = 10
        original = object()
        with patch.object(solver, "solve", side_effect=AssertionError("unnecessary solve")):
            for args in (single, flat, heel, no_overlap):
                found, result = steps.select(args, args, None, args["frames"], {}, examples.SK, original)
                self.assertIs(result, original)
                self.assertFalse(found["bracedStepsReport"]["kept"])
            plain = dict(single, layers=dict(alive=0.))
            self.assertIs(steps.select(plain, plain, None, plain["frames"], {}, examples.SK, original)[0], plain)

    def test_a_turning_panel_in_the_way_of_the_knee_keeps_the_original_take(self):
        args = braced()
        args["obstacles"].append(dict(name="panel", kind="frame", object="hinge", boxMin=[.03, .82, .545], boxMax=[.19, .92, .615]))
        args["objects"] = [dict(name="hinge", origin=[.11, .87, .58], axis=[0., 1., 0.],
                                keys=[dict(frame=0, degrees=15.), dict(frame=20, degrees=-25.)])]
        before, old = measured(dict(args, layers=dict(alive=0.)))
        after, new = measured(args)
        self.assertFalse(after["bracedSteps"]["kept"])
        self.assertIn("knee", after["bracedSteps"]["reason"])
        self.assertEqual(before["clearance"], after["clearance"])
        for field in old:
            np.testing.assert_array_equal(old[field], new[field])

    def test_reject_a_body_change_or_a_failed_whole_take_comparison(self):
        args = braced()
        plain = dict(args, layers=dict(alive=0.))
        _, original = measured(plain)
        with patch.object(motion_fixes, "safer", return_value=False) as compare:
            report, retained = measured(args)
        compare.assert_called_once()
        self.assertFalse(report["bracedSteps"]["kept"])
        for field in original:
            np.testing.assert_array_equal(retained[field], original[field])
        trial = (original["local_rot_mats"], original["root_positions"])
        self.assertIsNone(steps._changes(trial, (trial[0], trial[1]+.001)))
        turned = trial[0].copy()
        turned[1, 1] = Rotation.from_euler("x", 1., degrees=True).as_matrix() @ turned[1, 1]
        self.assertIsNone(steps._changes(trial, (turned, trial[1])))


class Delivery(unittest.TestCase):
    setUp = examples.KeyTests.setUp
    author = examples.KeyTests.author

    def test_saved_motion_and_step_decision_are_checked_together(self):
        args = braced()
        with motion_rules.by(21), patch.object(motion_rules, "NOW", max(21, motion_rules.NOW)):
            result, data, _ = self.author(**args)
            motion_keys.verify(data, args, result)
            self.assertTrue(result["keys"]["bracedSteps"]["kept"])
            bad = deepcopy(result)
            bad["keys"]["bracedSteps"]["kept"] = False
            with self.assertRaises(ValueError):
                motion_keys.verify(data, args, bad)
            del bad["keys"]["bracedSteps"]
            with self.assertRaises(ValueError):
                motion_keys.verify(data, args, bad)


if __name__ == "__main__":
    unittest.main()
