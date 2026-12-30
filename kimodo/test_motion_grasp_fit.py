"""Finger-only suggestions and their independent replay on complete takes."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate

import motion_grasp_fit as fit
import motion_keys
import motion_rules
import plugin
from test_motion_keys import KeyTests, SK


def scene(transfer=False, cup=False, x=.08):
    n = 18
    left = dict(position=[x, 1.12, .37], palm="inward", fingers="grip", thumb=[0, 1, 0])
    right = dict(left, position=[-x, 1.12, .37])
    poses = [dict(frame=f, leftHand=deepcopy(left), **({"rightHand": deepcopy(right)} if transfer else {}))
             for f in (0, n//2, n-1)]
    held = [dict(joint="left-hand", startFrame=0, endFrame=n//2 if transfer else n)]
    if transfer:
        held.append(dict(joint="right-hand", startFrame=n//2, endFrame=n))
    solids = [dict(name="shell", object="load", boxMin=[-.07, 1.06, .32], boxMax=[.07, 1.18, .42])]
    if cup:
        held[0]["hangs"] = True
        solids = [dict(name="shell", object="load", shape="cylinder", radius=.045,
                       to=[.005, 1.18, .37], **{"from": [.005, 1.04, .37]}),
                  dict(name="loop", object="load", shape="capsule", radius=.011, kind="handle",
                       to=[.08, 1.16, .37], **{"from": [.08, 1.08, .37]})]
    return dict(frames=n, poses=poses, obstacles=solids, objects=[dict(name="load", origin=[0, 1.12, .37], held=held)])


class Proposed(unittest.TestCase):
    def setUp(self):
        self.enterContext(motion_rules.by(16))

    def test_both_hands_remain_on_the_load_through_release(self):
        request = scene(transfer=True)
        old = deepcopy(request)
        receipt = fit.propose(request)
        self.assertEqual(old, request)
        self.assertTrue(receipt["recommended"], receipt["why"])
        self.assertTrue(receipt["tracksPreserved"])
        self.assertEqual({e["field"] for e in receipt["edits"]}, {"leftHand", "rightHand"})
        self.assertEqual(receipt["remainingDeepFrames"], 0)
        exchange = receipt["after"]["transfers"][0]
        self.assertGreater(exchange["simultaneousFrames"], 0)
        self.assertEqual(exchange["bothAwayFrames"], 0)
        for name in ("beforeReleaseMetres", "givingMetres", "receivingMetres"):
            self.assertLessEqual(abs(exchange[name]), .005)
        updated = fit.apply(request, json.loads(json.dumps(receipt["edits"], allow_nan=False)))
        validate(updated, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        first, trial = (fit._Take(row, SK) for row in (request, updated))
        self.assertEqual(receipt["after"], fit._summary(trial))
        self.assertTrue(fit._kept_tracks(first.stage, trial.stage))
        trial.stage.moving["load"][0][-1, 0, 1] += .0001
        self.assertFalse(fit._kept_tracks(first.stage, trial.stage))
        self.assertEqual(old, request)
        request["poses"][0]["leftHand"]["position"][1] += .002
        with self.assertRaisesRegex(ValueError, "changed"):
            fit.apply(request, receipt["edits"])

    def test_handle_remains_in_contact_even_when_some_depth_remains(self):
        request = scene(cup=True)
        request["taskChecks"] = dict(touches=[dict(joint="left-hand", object="load", startFrame=0, endFrame=18)])
        receipt = fit.propose(request)
        self.assertTrue(receipt["recommended"], receipt["why"])
        self.assertGreater(receipt["remainingDeepFrames"], 0)
        old, new = (receipt[k]["holds"][0] for k in ("before", "after"))
        self.assertLess(old["closestMetres"], new["closestMetres"])
        self.assertLess(new["maxDeepShare"], old["maxDeepShare"])
        take = fit._Take(fit.apply(request, receipt["edits"]), SK)
        series = take.study.measure("load", "left-hand")
        regions, handle = fit._touch(take.stage, series, "left-hand", 0, 18)
        self.assertTrue(handle.all())
        self.assertGreaterEqual(regions.min(), 2)

    def test_missing_geometry_and_custom_shapes_do_not_invite_replacement(self):
        ghost, manual = scene(), scene()
        ghost["obstacles"][0]["ghost"] = True
        for row in manual["poses"]:
            row["leftHand"]["fingers"] = dict(shape="grip", thumb=.6)
        for request in (ghost, manual, dict(scene(), draft=True), dict(scene(), partners=[])):
            original = deepcopy(request)
            receipt = fit.propose(request)
            self.assertEqual(request, original)
            self.assertFalse(receipt["tested"])
            self.assertFalse(receipt["edits"])
            self.assertFalse(receipt["recommended"])

    def test_a_whole_take_regression_withholds_edits(self):
        with patch.object(fit.motion_fixes, "safer", return_value=False) as checked:
            out = fit.propose(scene())
            checked.assert_called_once()
        self.assertTrue(out["tested"])
        self.assertFalse(out["recommended"])
        self.assertEqual(out["edits"], [])
        self.assertIn("whole-take", out["why"])

    def test_declared_skin_goal_cannot_lose_a_frame(self):
        def goal(n, d):
            return dict(task=dict(checks=dict(touches=[dict(passed=False, withinFrames=n, signedMetres=d)])))
        self.assertTrue(fit._goals(goal(5, -.019), goal(4, -.012)))
        self.assertTrue(fit._goals(goal(5, -.019), goal(6, -.020)))
        self.assertFalse(fit._goals(goal(5, -.019), goal(6, -.012)))

    def test_pinned_version_and_full_take_only(self):
        request = dict(scene(), graspFit="suggest")
        with motion_rules.by(15):
            self.assertFalse(fit.propose(request)["tested"])
            with self.assertRaisesRegex(ValueError, "16"):
                motion_keys.validate(request)
        with self.assertRaisesRegex(ValueError, "graspFit"):
            motion_keys.validate(dict(request, draft=True))


class Delivery(KeyTests):
    def test_receipt_replays_without_editing_the_saved_take(self):
        plain = scene()
        with patch.object(fit, "propose", side_effect=AssertionError("unexpected trial")):
            base, source, _ = self.author(**plain)
            self.assertNotIn("graspFit", base["keys"])
        request = dict(plain, graspFit="suggest")
        result, saved, _ = self.author(**request)
        receipt = result["keys"]["graspFit"]
        self.assertTrue(receipt["recommended"], receipt["why"])
        for field in ("local_rot_mats", "root_positions"):
            np.testing.assert_array_equal(saved[field], source[field])
        motion_keys.verify(saved, request, result, new=True)
        receipt["after"]["holds"][0]["withinFrames"] -= 1
        with self.assertRaises(ValueError):
            motion_keys.verify(saved, request, result, new=True)


if __name__ == "__main__":
    unittest.main()
