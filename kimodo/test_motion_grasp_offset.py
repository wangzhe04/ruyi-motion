"""Grip positions are in the object's axes, in metres, and may not pull the object along."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from jsonschema import validate
import numpy as np

import motion_grasp_fit as fingers
import motion_grasp_offset as offset
import motion_keys
import motion_rules
import motion_solids
import plugin
from test_motion_grasp_fit import scene
from test_motion_keys import KeyTests, SK


def rotated():
    request = scene(transfer=True)
    request.update(frames=32, characterScale=1.09, groundMetres=.08)
    obj = request["objects"][0]
    obj.update(axis=[0., 1., 0.], keys=[dict(frame=0, degrees=90.)])
    obj["held"][0].update(startFrame=7, endFrame=16)
    obj["held"][1].update(startFrame=16, endFrame=24)
    for pose, frame, x in zip(request["poses"], [0, 16, 31], [0., .04, -.04]):
        pose["frame"] = frame
        for sign, side in ((1., "leftHand"), (-1., "rightHand")):
            pose[side]["position"] = [x+sign*.10, 1.30, .36]
    return request


def shifted(request, delta, i=0):
    trial = deepcopy(request)
    trial["objects"][0]["held"][i]["gripOffsetMetres"] = list(delta)
    return trial


class Offset(unittest.TestCase):
    def setUp(self):
        self.enterContext(motion_rules.by(17))

    def test_position_scale_rotation_release_and_no_cache_leak(self):
        request = rotated()
        delta = [.007, -.002, 0.]
        trial = shifted(request, delta)
        validate(trial, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        before, after, again = [fingers._Take(deepcopy(x), SK).stage for x in (request, trial, request)]
        offset._drift(before, after)
        np.testing.assert_array_equal(again.local, before.local)
        np.testing.assert_array_equal(before.root, after.root)
        np.testing.assert_array_equal(before.palms["right"][0], after.palms["right"][0])
        diff = after.palms["left"][0]-before.palms["left"][0]
        spin = before.moving["load"][0]
        np.testing.assert_allclose(diff[7:17], spin[7:17] @ delta, atol=1.e-6)
        self.assertLess(diff[7, 2], -.006)
        np.testing.assert_array_equal(diff[:2], 0.)
        np.testing.assert_array_equal(diff[22:], 0.)
        length = np.linalg.norm(diff, axis=1)
        self.assertTrue(np.all(np.diff(length[1:8]) > 0.))
        self.assertTrue(np.all(np.diff(length[16:23]) < 0.))
        self.assertLess(np.abs(np.diff(length)).max(), .002)

    def test_reject_snap_support_and_overlapping_claims(self):
        request = shifted(rotated(), [.01, 0., 0.])
        snap = deepcopy(request)
        snap["objects"][0].update(points=[0., 1., 0.])
        snap["objects"][0]["held"][0]["snap"] = True
        with self.assertRaisesRegex(ValueError, "snap"):
            motion_keys.validate(snap)
        locked = dict(request, contacts=[dict(joint="left-hand", startFrame=4, endFrame=6)])
        with self.assertRaisesRegex(ValueError, "locks"):
            motion_keys.validate(locked)
        with self.assertRaisesRegex(ValueError, "just one"):
            motion_keys.validate(shifted(request, [.007, 0., 0.], 1))
        with self.assertRaisesRegex(ValueError, "0.02"):
            motion_keys.validate(shifted(request, [.02, .02, 0.]))

    def test_version_pinning(self):
        with motion_rules.by(16):
            for request in (dict(rotated(), graspFit="offset"), shifted(rotated(), [.01, 0., 0.])):
                with self.assertRaisesRegex(ValueError, "17"):
                    motion_keys.validate(request)
                self.assertFalse(offset.propose(request)["tested"])

    def test_wrist_limits_and_object_orientation_are_independent(self):
        stage = fingers._Take(rotated(), SK).stage
        angles = offset.motion_interaction.angles(stage)
        forced = deepcopy(angles)
        forced["wristSide", "left"][6] = 44.
        with patch.object(offset.motion_interaction, "angles", return_value=forced):
            self.assertFalse(offset._arm(angles, stage, "left"))
        original = stage.moving["load"][0].copy()
        stage.moving["load"][0][5, 1, 1] += .0002
        other = unittest.mock.Mock(moving={"load": (original, stage.moving["load"][1])})
        with self.assertRaisesRegex(ValueError, "moves a prop"):
            offset._drift(other, stage)

    def test_proposal_and_stale_hold(self):
        request = dict(scene(x=.064), graspFit="offset")
        before = deepcopy(request)
        receipt = offset.propose(request)
        self.assertTrue(receipt["recommended"], receipt["why"])
        self.assertTrue(receipt["tracksPreserved"])
        self.assertEqual(receipt["remainingDeepFrames"], 0)
        self.assertEqual(receipt["after"]["holds"][0]["withinFrames"], request["frames"])
        trial = offset.apply(request, receipt["edits"])
        self.assertEqual(before, request)
        self.assertIn("gripOffsetMetres", trial["objects"][0]["held"][0])
        self.assertEqual(fingers._summary(fingers._Take(trial, SK)), receipt["after"])
        request["objects"][0]["held"][0]["startFrame"] += 1
        with self.assertRaisesRegex(ValueError, "hold changed"):
            offset.apply(request, receipt["edits"])

    def test_a_good_giver_alone_cannot_certify_an_exchange(self):
        result = offset.propose(scene(transfer=True, x=.064))
        self.assertTrue(result["tested"])
        self.assertFalse(result["recommended"])
        self.assertFalse(result["edits"])
        self.assertEqual(result["after"]["transfers"][0]["simultaneousFrames"], 0)
        self.assertIn("handoff", result["why"])

    def test_solid_on_the_outside_of_the_hand_blocks_an_offset(self):
        source = scene()
        first, trial = [fingers._Take(a, SK).stage for a in (source, shifted(source, [.011, 0., 0.]))]
        outer = offset.grasp._points(first, "left-hand", slice(None))[:, :, 0].max()
        box = dict(name="rail", boxMin=[outer+.002, .9, .2], boxMax=[outer+.1, 1.35, .6])
        for stage in (first, trial):
            stage.obstacles.append(box)
            stage.placed.solids.insert(1, motion_solids.Solid(box))
        self.assertFalse(offset._clear(first, trial, {"left-hand"}))

    def test_clearance_rejection_does_not_leak_a_trial(self):
        args = scene(x=.064)
        before = deepcopy(args)
        with patch.object(offset, "_clear", return_value=False):
            result = offset.propose(args)
        self.assertFalse(result["recommended"])
        self.assertFalse(result["edits"])
        self.assertIn("scenery", result["why"])
        self.assertEqual(before, args)


class Delivery(KeyTests):
    def test_offset_on_the_exported_channels_repeats(self):
        request = shifted(rotated(), [.007, -.002, 0.])
        result, saved, _ = self.author(**request)
        motion_keys.verify(saved, request, result, new=True)
        repeated, again, _ = self.author(**request)
        np.testing.assert_array_equal(saved["local_rot_mats"], again["local_rot_mats"])
        self.assertEqual(repeated["keys"]["grasp"], result["keys"]["grasp"])
        with self.assertRaises(ValueError):
            motion_keys.verify(saved, rotated(), result, new=True)
        changed = shifted(request, [.003, -.004, .001])
        forged = deepcopy(result)
        forged["keys"]["gripOffsets"][0]["gripOffsetMetres"] = [.003, -.004, .001]
        with self.assertRaisesRegex(ValueError, "Grip offset"):
            motion_keys.verify(saved, changed, forged, new=True)

    def test_suggestions_are_remeasured_when_read_back(self):
        request = dict(scene(x=.064), graspFit="offset")
        result, saved, _ = self.author(**request)
        receipt = result["keys"]["graspFit"]
        self.assertTrue(receipt["recommended"], receipt["why"])
        motion_keys.verify(saved, request, result, new=True)
        receipt["edits"][-1]["gripOffsetMetres"][0] += .001
        with self.assertRaises(ValueError):
            motion_keys.verify(saved, request, result, new=True)


if __name__ == "__main__":
    unittest.main()
