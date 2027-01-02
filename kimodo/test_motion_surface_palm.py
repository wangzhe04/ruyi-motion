"""Open palm proposals: distinct from preserving a fingertip contact or pinning a hand."""
from copy import deepcopy
import json
import unittest

import numpy as np

import motion_fit
import motion_keys
import motion_rules
import motion_surface_fit as fit
from motion_solids import turned
from test_motion_keys import KeyTests, SK
from test_motion_surface_fit import low
from test_motion_surface_check import window


def sweep(n=41, distance=.42):
    poses = []
    for i, f in enumerate(np.linspace(0, n-1, 5, dtype=int)):
        hand = dict(position=[-.31 if i % 2 else -.11, .04, distance], swivelDegrees=18, fingers="open", palm=[0, -1, 0])
        poses.append(dict(frame=int(f), pelvis=dict(position=[0., .49, -.04], pitchDegrees=30.), spine=dict(leanDegrees=65.),
                          leftFoot=dict(position=[.19, 0., .23]), rightFoot=dict(position=[-.14, .07, -.4], pitchDegrees=70), rightHand=hand))
    return dict(frames=n, poses=poses, surfaceChecks=[window("right-hand", 0, n)])


def wipe(angle=(8., 15., 10.), rotate=0., distance=.36):
    centre = np.array([-.21, 1.37 if abs(angle[0]) >= 65 else .89, distance])
    half, axes = np.array([.45, .015, .33]), turned(angle)
    pad = dict(name="plane", boxMin=(centre-half).tolist(), boxMax=(centre+half).tolist(), turn=list(angle), ghost=True)
    args = dict(frames=37, poses=[], obstacles=[pad], surfaceChecks=[window("right-hand", 0, 37, "plane", face="top")])
    if rotate:
        pad["object"] = "carrier"
        args["objects"] = [dict(name="carrier", origin=centre.tolist(), axis=[0., 0., 1.],
                                keys=[dict(frame=0, degrees=-rotate), dict(frame=36, degrees=rotate)])]
    for i, f in enumerate((0, 12, 24, 36)):
        pos = axes[:, 0]*(.08 if i % 2 else -.08)+axes[:, 1]*.055
        hand = dict(position=(pos if rotate else centre+pos).tolist(), palm=(-axes[:, 1]).tolist(), swivelDegrees=18, fingers="open")
        if rotate:
            hand["space"] = "carrier"
        args["poses"].append(dict(frame=f, rightHand=hand))
    return args


class OpenPalm(KeyTests):
    def test_ground_replay_keeps_timing_arm_controls_and_sweep(self):
        args = sweep()
        original = deepcopy(args)
        result = fit.propose(args, palm=True)
        self.assertTrue(result["recommended"], result)
        self.assertEqual(args, original)
        self.assertEqual(result["palmRemainingFrames"], 0)
        self.assertEqual(result["before"]["checks"][0]["trace"]["palm"]["withHandFrames"], 0)
        after = result["after"]["checks"][0]["trace"]
        self.assertEqual((after["palm"]["withHandFrames"], after["path"]["reversals"]), (41, 3))
        edits = json.loads(json.dumps(result["edits"], allow_nan=False))
        trial = fit.apply(args, edits)
        self.assertEqual(len(trial["poses"]), len(args["poses"]))
        for old, new in zip(args["poses"], trial["poses"]):
            observed = deepcopy(new)
            observed["rightHand"]["position"][1] = old["rightHand"]["position"][1]
            observed["rightHand"]["fingers"] = old["rightHand"]["fingers"]
            self.assertEqual(old, observed)
        saved, data, _ = self.author(**trial)
        self.assertEqual(fit._outcome(saved["keys"]), result["after"])
        motion_keys.verify(data, trial, saved, new=True)
        stale = deepcopy(args)
        stale["poses"][0]["rightHand"]["fingers"] = "point"
        with self.assertRaisesRegex(ValueError, "changed"):
            fit.apply(stale, edits)

    def test_tilted_top_moving_desk_and_wall_use_their_own_normal(self):
        for args in (wipe(), wipe(rotate=8.), wipe((-90., 0., 0.), distance=.45)):
            with self.subTest(angle=args["obstacles"][0]["turn"], moving=bool(args.get("objects"))):
                result = fit.propose(args, palm=True)
                self.assertTrue(result["recommended"], result)
                self.assertEqual(result["palmReferenceFrames"], 37)
                self.assertEqual(result["after"]["checks"][0]["trace"]["path"]["reversals"], 2)
                normal = turned(args["obstacles"][0]["turn"])[:, 1]
                for edit in result["edits"]:
                    np.testing.assert_allclose(np.cross(edit["byMetres"], normal), 0., atol=1.e-7)
                trial = fit.apply(args, result["edits"])
                self.assertEqual(args.get("objects"), trial.get("objects"))
                self.assertEqual(args["obstacles"], trial["obstacles"])
                self.assertEqual(fit._summary(fit._Take(trial, SK).rows), result["after"]["checks"])

    def test_reaching_a_wall_must_not_spin_the_hand_over(self):
        # This wall is reachable, but unconstrained IK changed the hand by 26.8 degrees.
        wall = wipe((-90., 0., 0.), distance=.52)
        wall["layers"] = dict(wall.get("layers", {}), upright=False)               # From a stand 2 cm higher the hand comes to it without that.
        trial = fit.propose(wall, palm=True, rounds=1)
        self.assertTrue(trial["tested"])
        self.assertFalse(trial["recommended"] or trial["edits"])
        self.assertIn("turn the hand", trial["why"])

    def test_scale_elevation_and_left_hand(self):
        for size, floor, yaw, left in ((.73, .25, 38., False), (1.55, -.14, 78., False), (.93, .1, 22., True)):
            args = sweep()
            if left:
                args = motion_fit.mirror(args)
                args["surfaceChecks"][0]["part"] = "left-hand"
            for pose in args["poses"]:
                for key in (*motion_keys.LIMBS, "pelvis"):
                    if "position" in pose.get(key, {}):
                        pose[key]["position"] = [v*size for v in pose[key]["position"]]
            args = dict(motion_fit.moved(args, [1.13, floor, -.231], yaw), characterScale=size, groundMetres=floor)
            got = fit.propose(args, palm=True)
            self.assertTrue(got["recommended"], got)
            self.assertEqual(got["palmReferenceFrames"], 41)
            self.assertEqual({e["field"] for e in got["edits"]}, {"leftHand" if left else "rightHand"})

    def test_never_override_a_pin_grip_individual_finger_angles_or_uncertain_face(self):
        locked = sweep()
        locked["contacts"] = [dict(joint="right-hand", startFrame=0, endFrame=41)]
        grip = sweep()
        grip["poses"][0]["rightHand"]["fingers"] = "grip"
        custom = sweep()
        custom["poses"][0]["rightHand"]["fingers"] = dict(index=[.1, .2, .3])
        nearest = wipe()
        del nearest["surfaceChecks"][0]["face"]
        far = wipe()
        far["obstacles"][0]["boxMin"][0] += 2.
        far["obstacles"][0]["boxMax"][0] += 2.
        for args in (locked, grip, custom, nearest, far):
            result = fit.propose(args, palm=True)
            self.assertFalse(result["recommended"] or result["edits"])
            self.assertTrue(result["why"])

    def test_deep_fingertip_or_broken_target_is_not_a_good_edit(self):
        args = low(knee=False)
        got = fit.propose(args, palm=True)
        self.assertFalse(got["recommended"] or got["edits"])
        request = sweep()
        at = fit._Take(request, SK).stage.palms["right"][0][0]
        request["taskChecks"] = dict(places=[dict(frame=0, joint="right-hand", position=at.tolist(), toleranceMetres=.05)])
        got = fit.propose(request, palm=True)
        self.assertFalse(got["recommended"] or got["edits"])
        self.assertIn("taskChecks.", got["why"])

    def test_version_and_insertion(self):
        args = sweep()
        for insert, rule in ((True, 14), (False, 13)):
            with motion_rules.by(rule):
                got = fit.propose(args, palm=True, insert=insert)
                self.assertFalse(got["tested"] or got["edits"])

    def test_requested_advice_and_receipt_are_independent_of_applied_edits(self):
        args = dict(wipe(), surfaceFit="palm")
        original = deepcopy(args)
        with motion_rules.by(13), self.assertRaises(ValueError):
            motion_keys.validate(args)
        saved, data, _ = self.author(**args)
        self.assertEqual(args, original)
        note = saved["keys"]["surfaceFit"]
        self.assertTrue(note["recommended"])
        here = saved["keys"]["surfaceChecks"]["checks"][0]["trace"]
        self.assertEqual(here["palm"]["withHandFrames"], 0)
        self.assertEqual(note["after"]["checks"][0]["trace"]["palm"]["withHandFrames"], 37)
        self.assertTrue(motion_keys.verify(data, args, saved, new=True))
        edit = next(e for e in note["edits"] if "fingers" in e)
        edit["fingers"]["thumb"] = .3
        with self.assertRaisesRegex(ValueError, "surfaceFit edits do not match the verified proposal"):
            motion_keys.verify(data, args, saved, new=True)


if __name__ == "__main__":
    unittest.main()
