"""Optional surface fitting must improve measured contact without overriding authored constraints."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import motion_fit
import motion_fixes
import motion_keys
import motion_rules
import motion_surface_fit as fit
from test_motion_keys import KeyTests, SK


def low(n=14, *, hand=True, knee=True):
    """A moving hand above the ground, with explicit feet and a low pelvis."""
    pose = dict(pelvis=dict(position=[.03, .54, -.05], pitchDegrees=28), spine=dict(leanDegrees=58),
                leftFoot=dict(position=[.19, 0, .26]), rightFoot=dict(position=[-.13, .08, -.36], pitchDegrees=70),
                rightHand=dict(position=[-.2, .067, .42], wristDegrees=-48, swivelDegrees=18, palm="down", fingers="open"))
    poses = [dict(deepcopy(pose), frame=f) for f in (0, n-1)]
    poses[-1]["rightHand"]["position"][0] = -.27
    parts = (["right-hand"] if hand else [])+(["either-knee"] if knee else [])
    return dict(frames=n, poses=poses, surfaceChecks=[dict(part=p, surface="ground", startFrame=0, endFrame=n) for p in parts])


def carried():
    args = low(knee=False)
    args["surfaceChecks"][0].update(surface="sponge", face="top")
    args["surfaceChecks"].append(dict(solid="sponge", surface="ground", startFrame=0, endFrame=14))
    args["objects"] = [dict(name="pad", origin=[-.2, .005, .42], held=[dict(joint="right-hand", startFrame=0, endFrame=14, hangs=True)])]
    args["obstacles"] = [dict(name="sponge", object="pad", boxMin=[-.36, 0., .31], boxMax=[-.14, .01, .58], ghost=True)]
    return args


class SurfaceFit(KeyTests):
    def test_reproduce_the_proposal_as_an_independently_verified_keyframe_job(self):
        args = low()
        original = deepcopy(args)
        result = fit.propose(args)
        self.assertTrue(result["tested"] and result["recommended"] and result["surfacesPassed"], result)
        self.assertFalse(result["before"]["declaredPassed"])
        self.assertTrue(result["after"]["declaredPassed"])
        answer = fit.apply(args, json.loads(json.dumps(result["edits"], allow_nan=False)))
        self.assertEqual(args, original)
        for request, phase in ((args, "before"), (answer, "after")):
            summary = result[phase]["checks"]
            self.assertEqual(fit._summary(fit._Take(request, SK).rows), summary)
            self.assertNotIn("signedMetres", summary[0]["trace"]["palm"])
            self.assertNotIn("xzMetres", summary[0]["trace"]["path"])
        self.assertEqual(result["after"]["checks"][0]["trace"]["withinReferenceFrames"], 14)
        for before, after in zip(args["poses"], answer["poses"]):
            for field in ("rightHand", "pelvis"):
                before[field]["position"][1] = after[field]["position"][1]
            self.assertEqual(before, after)  # angles, fingers, feet and horizontal path remain authored
        saved, data, _ = self.author(**answer)
        motion_keys.verify(data, answer, saved, new=True)
        self.assertEqual(fit._outcome(saved["keys"]), result["after"])

    def test_explicit_positions_only_no_implicit_pose_or_contact_workarounds(self):
        with patch.object(motion_fixes, "evidence", side_effect=AssertionError):
            for request in (dict(low(), surfaceChecks=[]), dict(low(), draft=True), dict(low(), base=dict(source="old.npz")),
                            dict(low(), poses=[dict(frame=0, way="auto")])):
                result = fit.propose(request)
                self.assertFalse(result["tested"] or result["recommended"])
                self.assertFalse(result["edits"])
            with motion_rules.by(9):
                self.assertFalse(fit.propose(low())["tested"])
        for implied in (True, False):
            args = low()
            if implied:
                for p in args["poses"]:
                    p["support"] = ["right-hand@ground"]
            else:
                args["contacts"] = [dict(joint="right-hand", startFrame=0, endFrame=14)]
            result = fit.propose(args)
            self.assertFalse(result["recommended"])
            self.assertIn("locked", result["why"])

    def test_a_fitted_hand_does_not_write_the_pelvis_or_vice_versa(self):
        for hand in (True, False):
            args = low(hand=hand, knee=not hand)
            got = fit.propose(args)
            self.assertTrue(got["recommended"], got)
            self.assertEqual({e["field"] for e in got["edits"]}, {"rightHand" if hand else "pelvis"})
            fixed = fit.apply(args, got["edits"])
            settled = fit.propose(fixed)
            self.assertFalse(settled["tested"] or settled["edits"])
            self.assertIn("already", settled["why"])

    def test_world_metres_for_mirrored_people_on_different_floors(self):
        for size, floor, yaw, other in ((.68, .33, -27., False), (1.55, -.23, 114., False), (.93, .11, 35., True)):
            with self.subTest(size=size, yaw=yaw, other=other):
                args = low(17)
                if other:
                    args = motion_fit.mirror(args)
                    args["surfaceChecks"][0]["part"] = "left-hand"
                for pose in args["poses"]:
                    for key in (*motion_keys.LIMBS, "pelvis"):
                        if "position" in pose.get(key, {}):
                            pose[key]["position"] = [v*size for v in pose[key]["position"]]
                args = dict(motion_fit.moved(args, [1.133, floor, -.303], yaw), characterScale=size, groundMetres=floor)
                got = fit.propose(args)
                self.assertTrue(got["recommended"], got)
                self.assertEqual([r["withinToleranceFrames"] for r in got["after"]["checks"]], [17, 17])
                for edit in got["edits"]:
                    self.assertEqual(edit["byMetres"][::2], [0., 0.])
                    self.assertIn(edit["field"], ("pelvis", "leftHand" if other else "rightHand"))

    def test_independent_pad_and_held_pad_are_different(self):
        args = low(knee=False)
        args["poses"] = [dict(frame=p["frame"], rightHand=dict(p["rightHand"], position=[p["rightHand"]["position"][0], .98, .42]))
                         for p in args["poses"]]
        args["obstacles"] = [dict(name="shelf", boxMin=[-.6, .872, .28], boxMax=[0., .92, .68], ghost=True)]
        args["surfaceChecks"][0].update(surface="shelf", face="top")
        for request in (args, carried()):
            got = fit.propose(request)
            self.assertTrue(got["recommended"] and got["surfacesPassed"], got)
            trial = fit.apply(request, got["edits"])
            self.assertEqual(request.get("objects"), trial.get("objects"))
            self.assertEqual(request["obstacles"], trial["obstacles"])
        missing = carried()
        missing["surfaceChecks"].pop()
        self.assertIn("bottom", fit.propose(missing)["why"])

    def test_write_local_positions_on_a_tilting_moving_object(self):
        args = low(knee=False)
        args["poses"] = [dict(frame=p["frame"], rightHand=dict(p["rightHand"], position=[x, .06, 0.], space="carrier"))
                         for p, x in zip(args["poses"], (.03, -.04))]
        args["objects"] = [dict(name="carrier", origin=[-.23, .92, .42], axis=[0., 0., 1.],
                                keys=[dict(frame=0, degrees=-25), dict(frame=13, degrees=25)])]
        args["obstacles"] = [dict(name="shelf", object="carrier", boxMin=[-.6, .872, .28], boxMax=[0., .92, .68], ghost=True)]
        args["surfaceChecks"][0].update(surface="shelf", face="top")
        args["layers"] = dict(args.get("layers", {}), upright=False)               # The carrier tilts so far that the wrist just does it from here.
        got = fit.propose(args)
        self.assertTrue(got["recommended"] and got["surfacesPassed"], got)
        for edit in got["edits"]:
            self.assertEqual(edit["byMetres"][::2], [0., 0.])
            self.assertEqual(edit["was"]["space"], "carrier")
        saved, _, _ = self.author(**fit.apply(args, got["edits"]))
        self.assertEqual(fit._outcome(saved["keys"]), got["after"])

    def test_end_is_exclusive_and_only_the_level_closing_key_can_join_an_edit(self):
        args = low()
        for row in args["surfaceChecks"]:
            row["endFrame"] = 13
        args["surfaceChecks"].append(dict(part="left-foot", surface="ground", startFrame=0, endFrame=14, toleranceMetres=.03))
        got = fit.propose(args)
        self.assertTrue(got["recommended"] and got["surfacesPassed"])
        self.assertEqual([r["withinToleranceFrames"] for r in got["after"]["checks"]], [13, 13, 14])
        self.assertEqual([e["frame"] for e in got["edits"] if e.get("atEndFrame")], [13, 13])
        self.assertNotIn("leftFoot", [e["field"] for e in got["edits"]])
        # A later release is never a closing key, even with unchanged height.
        for row in args["surfaceChecks"][:2]:
            row["endFrame"] = 12
        partial = fit.propose(args)
        self.assertTrue(partial["recommended"])
        self.assertFalse(partial["surfacesPassed"])
        self.assertEqual({e["frame"] for e in partial["edits"]}, {0})
        # Even right at the boundary, preserve a hand authored at a different height.
        args["poses"][-1]["rightHand"]["position"][1] = .14
        take = fit._Take(args, SK)
        self.assertEqual(fit._anchors(take, take, "rightHand", 0, 13), [0])

    def test_guard_palm_pelvis_and_object_origin_even_inside_the_allowance(self):
        for subject in ("right-hand", "pelvis", "pad"):
            args = carried() if subject == "pad" else low()
            if subject == "pad":
                stage = fit._Take(args, SK).stage
                place = dict(object="pad", frame=13, position=stage.moving["pad"][1][13].tolist())
            else:
                place = dict(joint=subject, frame=0, position=args["poses"][0]["rightHand" if subject == "right-hand" else subject]["position"])
            args["taskChecks"] = dict(places=[dict(place, toleranceMetres=.1)])
            with self.subTest(subject=subject):
                got = fit.propose(args)
                self.assertTrue(got["tested"])
                self.assertFalse(got["recommended"] or got["edits"])
                self.assertIn("taskChecks.places[0]", got["why"])

    def test_no_task_check_can_be_lost(self):
        for field, measured, worse in (
                ("steps", dict(count=3, steps=2, passed=False), dict(count=3, steps=1, passed=False)),
                ("holds", dict(passed=True), dict(passed=False)), ("solids", dict(passed=True), dict(passed=None)),
                ("facing", dict(turnDegrees=-1., passed=True), dict(turnDegrees=1.5, passed=True))):
            with self.subTest(field=field):
                self.assertIn(field, fit._regression({field: [measured]}, {field: [worse]}))
                self.assertIsNone(fit._regression({field: [measured]}, {field: [measured]}))

    def test_partial_success_does_not_claim_contact_and_inserting_a_peak_is_optional(self):
        args = low(26, knee=False)
        for p, x in zip(args["poses"], (-.37, -.08)):
            p["rightHand"]["position"][0] = x
        simple = fit.propose(args)
        self.assertTrue(simple["recommended"])
        self.assertFalse(simple["surfacesPassed"])
        self.assertFalse(any("insert" in e for e in simple["edits"]))
        fitted = fit.propose(args, rounds=4, insert=True)
        self.assertTrue(fitted["recommended"])
        self.assertTrue(any("insert" in e for e in fitted["edits"]))
        old, new = (r["after"]["checks"][0] for r in (simple, fitted))
        self.assertLess(new["remainingFrames"], old["remainingFrames"])
        self.assertEqual(new["remainingFrames"], 26-new["withinToleranceFrames"])
        actual = fit.apply(args, fitted["edits"])
        self.assertEqual(fit._summary(fit._Take(actual, SK).rows), fitted["after"]["checks"])

    def test_do_not_reuse_a_stale_key_or_publish_an_unsafe_trial(self):
        args = low()
        with patch.object(motion_fixes, "safer", return_value=False):
            result = fit.propose(args)
        self.assertTrue(result["tested"] and result["after"]["declaredPassed"])
        self.assertFalse(result["recommended"] or result["edits"])
        stale = deepcopy(args)
        stale["poses"][0]["rightHand"]["wristDegrees"] += 1
        edits = fit.propose(args)["edits"]
        with self.assertRaisesRegex(ValueError, "changed"):
            fit.apply(stale, edits)

    def test_settle_only_the_nearest_keys_of_an_isolated_dip_without_moving_pickup(self):
        row = dict(startFrame=20, endFrame=60, toleranceMetres=.005, worst=[dict(frame=33)], signedMetres=[0.]*40)
        row["signedMetres"][13] = -.0052
        moves = fit._settle(row, [20, 30, 40, 50, 60])
        self.assertEqual([k+20 for k, vec in enumerate(moves) if vec.any()], [30, 40])
        self.assertAlmostEqual(moves[10, 1], .0006)


if __name__ == "__main__":
    unittest.main()
