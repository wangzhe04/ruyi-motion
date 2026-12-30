"""A raised foot can turn over, and a purposeful reach can still fail its contact check."""
from copy import deepcopy
import unittest

import numpy as np

import motion_fixes
import motion_interaction as interaction
import motion_keys
import motion_keys_solve as solver
import motion_rules
from motion_around import of_request
from test_motion_readback import SK


def stretch():
    """A bent leg and a reach behind toward the left ankle."""
    pose = dict(support=["right-foot@ground"], pelvis=dict(position=[.026, .997, .032], pitchDegrees=1.),
                spine=dict(leanDegrees=3., sideDegrees=-1., twistDegrees=17.),
                shoulders=dict(left=dict(forwardDegrees=-10., raiseDegrees=-5.)),
                rightFoot=dict(position=[.035, .00045, -.012], yawDegrees=-3.),
                leftFoot=dict(space="pelvis", position=[.128, -.13, -.304], pitchDegrees=143.),
                rightHand=dict(position=[-.525, 1.084, .333], palm="down", swivelDegrees=17.),
                leftHand=dict(position=[.20978, .89347, -.24029], palm="inward", swivelDegrees=36.72,
                              wristDegrees=-38.38, wristSideDegrees=-11.84,
                              fingers=dict(shape="open", thumb=[.43564, .49817, .06729], spread=.2,
                                           index=[.125, .717, .463], middle=[.129, .74, .478],
                                           ring=[.133, .763, .493], pinky=[.137, .787, .508])))
    return dict(frames=60, poses=[dict(deepcopy(pose), frame=f) for f in (0, 59)], layers=dict(alive=0.))


def contact(**changes):
    return dict(bodyTouches=[dict(dict(joint="left-hand", part="left-ankle", startFrame=0, endFrame=60,
                                       evidence="thumbAndFinger"), **changes)])


class BodyGuidance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with motion_rules.by(26):
            cls.facts = motion_fixes.evidence(stretch(), None, 60, SK, {}, False)
            cls.tracks = solver.replay(cls.facts[3], SK)

    def test_foot_in_the_air_is_not_a_twisted_stance(self):
        def twist(rule, **options):
            with motion_rules.by(rule):
                args = dict(stretch(), **options)
                trace = dict(moved=np.ones(60, bool), contacts=args.get("contacts", []), base=None)
                return [f for _, f, text in solver.suspicious(args, self.tracks, SK, trace) if "left foot stays planted" in text]
        self.assertTrue(twist(25))
        self.assertEqual(twist(26), [])
        self.assertEqual(twist(26, contacts=[dict(joint="left-foot", startFrame=12, endFrame=13)]), [12])
        self.assertTrue(twist(26, groundMetres=.8))

    def test_solid_platform_in_scene_metres(self):
        tracks = self.tracks
        sole = solver.points(tracks, SK, "left-foot")[0]
        size = 1.5
        box = dict(name="shelf", boxMin=(size*(sole-[.4, .27, .4])).tolist(), boxMax=(size*(sole+[.4, .01, .4])).tolist())
        args = dict(stretch(), characterScale=size, obstacles=[box])
        self.assertTrue(solver._foot_support(args, tracks, SK, dict(contacts=[]), "left").all())
        box["object"] = "step"
        args["objects"] = [dict(name="step", keys=[dict(frame=0, position=sole.tolist()), dict(frame=59, position=(sole+[1., 0., 0.]).tolist())])]
        on = solver._foot_support(args, tracks, SK, dict(contacts=[]), "left")
        self.assertTrue(on[0])
        self.assertFalse(on[-1])

    def test_task_failure_is_not_an_instruction_to_drop_the_hand(self):
        details = []
        asked, *rest = self.facts
        with motion_rules.by(26):
            judged = motion_keys.assess(dict(asked, taskChecks=contact(part="right-ankle")), *rest, details=details)
        self.assertFalse(judged["task"]["declaredPassed"])
        row, = judged["task"]["checks"]["bodyTouches"]
        self.assertFalse(row["passed"])
        self.assertEqual((row["withinFrames"], row["missingFrame"], row["missingEndFrame"]), (0, 0, 60))
        self.assertIn("leftHand", row["fix"])
        self.assertNotIn("arm_behind", {r["kind"] for r in details})
        self.assertFalse(any("stays planted" in text for text in judged["warnings"]))
        with motion_rules.by(26):
            hit = motion_keys.assess(dict(asked, taskChecks=contact()), *rest)
        self.assertTrue(hit["task"]["declaredPassed"])
        self.assertEqual(hit["task"]["checks"]["bodyTouches"][0]["withinFrames"], 60)

    def test_cache_and_legacy_score_keep_their_own_meaning(self):
        def read(rule, checks):
            with motion_rules.by(rule):
                stage = of_request(dict(stretch(), taskChecks=checks), self.tracks, SK)
                report = interaction.report(stage, every=True)
                behind = [r["frames"] for r in report["findings"] if r["kind"] == "arm_behind"]
                return report["scores"], behind
        legacy, behind = read(25, contact())
        self.assertTrue(behind)
        self.assertEqual(read(26, {}), (legacy, behind))
        self.assertEqual(read(26, contact()), (legacy, []))
        self.assertEqual(read(26, contact(joint="right-hand")), (legacy, behind))
        self.assertEqual(read(26, contact(endFrame=26)), (legacy, [[26, 60]]))

    def test_still_arm_during_head_motion(self):
        tracks = deepcopy(self.tracks)
        k = SK.bone_order_names.index("Head")
        tracks["local_rot_mats"][:, k] = [solver.turn("y", 24.*np.sin(f*.18)) for f in range(60)]
        def frozen(rule, checks):
            with motion_rules.by(rule):
                stage = of_request(dict(stretch(), taskChecks=checks), tracks, SK)
                return {r["part"] for r in interaction._frozen(interaction.Scene(stage), None)}
        self.assertIn("left-arm", frozen(25, contact()))
        self.assertIn("left-arm", frozen(26, contact(joint="right-hand")))
        self.assertNotIn("left-arm", frozen(26, contact()))
