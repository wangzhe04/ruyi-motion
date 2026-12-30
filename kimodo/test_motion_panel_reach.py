"""Hand approach and withdrawal around an articulated panel edge."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import motion_fit
import motion_fixes
import motion_keys
import motion_keys_solve as solver
import motion_panel_reach as panels
import motion_rules
import test_motion_keys as examples


def room(*, opening=False, scale=1., reach=.052):
    panel = dict(name="oak", object="unit", kind="panel", boxMin=[.005, .015, -.0225], boxMax=[1., 2.04, .0225])
    start, finish = (0., 14.) if opening else (14., 0.)
    door = dict(name="unit", origin=[0., 0., 0.], axis=[0., 1., 0.], keys=[
        dict(frame=t, degrees=start if t <= 17 else finish) for t in (0, 17, 33, 48)])
    poses = []
    for t in (0, 16, 34, 48):
        hand = (dict(space="unit", position=[1.+reach, 1.34, 0.], fingers="grip") if 16 <= t <= 34 else
                dict(position=[.87, 1.07, -.43], fingers="relaxed"))
        poses.append(dict(frame=t, pelvis=dict(position=[.70, .925, -.565], yawDegrees=6.), leftHand=hand))
    poses[0].update(leftFoot=dict(position=[.815, 0., -.565], yawDegrees=10.),
                    rightFoot=dict(position=[.585, 0., -.565], yawDegrees=2.),
                    support=["left-foot", "right-foot"], rightHand=dict(relax=True))
    contacts = [dict(joint=side+"-foot", startFrame=0, endFrame=49) for side in solver.SIDES]
    contacts.append(dict(joint="left-hand", object="unit", startFrame=16, endFrame=35, toleranceMetres=.02))
    for row in [panel, *(p[key] for p in poses for key in ("pelvis", "leftHand", "leftFoot", "rightFoot") if key in p)]:
        for key in ("position", "boxMin", "boxMax"):
            if key in row:
                row[key] = [x*scale for x in row[key]]
    return dict(frames=49, characterScale=scale, objects=[door], obstacles=[panel], contacts=contacts,
                poses=poses, layers=dict(alive=0., panelReach=True))


def measured(args):
    candidate = motion_fixes.evidence(deepcopy(args), None, args["frames"], examples.SK, None, False)
    return motion_keys.assess(*candidate), candidate[3]


class Arc(unittest.TestCase):
    def setUp(self):
        self.enterContext(motion_rules.by(24))

    def test_opens_closes_mirrors_and_preserves_other_movement(self):
        other = motion_fit.moved(motion_fit.mirror(room(scale=.85)), [.2, .4, .8], -41.)
        for args in (room(), room(opening=True), other):
            plain = dict(args, layers=dict(alive=0.))
            before, old = measured(plain)
            after, new = measured(args)
            self.assertTrue(after["panelReach"]["kept"], after["panelReach"])
            self.assertNotIn("panelReach", before)
            self.assertEqual(before["contacts"], after["contacts"])
            self.assertEqual(before["targets"], after["targets"])
            self.assertTrue(before.get("clearance"))
            self.assertFalse(after.get("clearance"))
            for row in after["panelReach"]["changes"]:
                self.assertGreater(row["afterMetres"], row["beforeMetres"]+.005)
            hand = args["contacts"][-1]["joint"].split("-")[0]
            keep = sorted(set(range(77))-set(solver.SIDES[hand]["arm"]))
            np.testing.assert_array_equal(old["root_positions"], new["root_positions"])
            np.testing.assert_array_equal(old["local_rot_mats"][:, keep], new["local_rot_mats"][:, keep])
            np.testing.assert_array_equal(old["local_rot_mats"][16:35], new["local_rot_mats"][16:35])

    def test_no_search_when_locked_or_missing_a_panel(self):
        absent, ghost, locked, other = room(), room(), room(), room()
        absent.pop("obstacles")
        ghost["obstacles"][0]["ghost"] = True
        locked["contacts"] += [dict(joint="left-hand", startFrame=a, endFrame=b) for a, b in ((0, 16), (35, 49))]
        other["objects"][0]["axis"] = [1., 0., 0.]
        with patch.object(solver, "solve", side_effect=AssertionError("unnecessary solve")):
            for args in (absent, ghost, locked, other):
                original = object()
                request, kept = panels.select(args, args, None, args["frames"], {}, examples.SK, original)
                self.assertIs(kept, original)
                self.assertFalse(request["panelReachReport"]["kept"])

    def test_an_intersection_at_the_contact_and_an_unsafe_trial_stay_unchanged(self):
        for args in (room(reach=.015), room()):
            before, old = measured(dict(args, layers=dict(alive=0.)))
            with patch.object(motion_fixes, "safer", return_value=False) as check:
                after, new = measured(args)
            self.assertEqual(check.call_count, int(args == room()))
            self.assertFalse(after["panelReach"]["kept"])
            self.assertEqual(before.get("clearance"), after.get("clearance"))
            for field in old:
                np.testing.assert_array_equal(old[field], new[field])

    def test_version_and_defaults(self):
        args = dict(room(), layers=dict(panelReach=True))
        request = motion_keys.prepared(args)
        self.assertEqual(request["layers"], dict(alive=.6, panelReach=True))
        self.assertEqual(args["layers"], dict(panelReach=True))
        with motion_rules.by(23), self.assertRaisesRegex(ValueError, "24"):
            motion_keys.validate(request)
        with self.assertRaisesRegex(ValueError, "draft"):
            motion_keys.validate(dict(request, draft=True))


class Delivery(unittest.TestCase):
    setUp = examples.KeyTests.setUp
    author = examples.KeyTests.author

    def test_report_and_motion_are_replayed_together(self):
        args = room()
        with motion_rules.by(24), patch.object(motion_rules, "NOW", max(24, motion_rules.NOW)):
            result, data, _ = self.author(**args)
            motion_keys.verify(data, args, result)
            self.assertTrue(result["keys"]["panelReach"]["kept"])
            bad = deepcopy(result)
            bad["keys"]["panelReach"]["changes"][0]["afterMetres"] += .012
            with self.assertRaises(ValueError):
                motion_keys.verify(data, args, bad)
            altered = deepcopy(data)
            altered["local_rot_mats"][10, 13] = altered["local_rot_mats"][9, 13]
            with self.assertRaises(ValueError):
                motion_keys.verify(altered, args, result)


if __name__ == "__main__":
    unittest.main()
