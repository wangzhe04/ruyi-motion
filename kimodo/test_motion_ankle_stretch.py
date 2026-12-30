"""A reusable, two-sided stretch with independent contact checks on the delivered rotations."""
from copy import deepcopy
import unittest

from jsonschema import validate
import numpy as np

import motion_keys
import motion_keys_solve as solver
import motion_recipes
import motion_rules
import motion_sequence
import plugin
import test_motion_keys as examples


def request(**settings):
    return dict(sequence=dict(example="ankle-stretch", **settings), poses=[dict(frame=0)])


class Stretch(unittest.TestCase):
    def test_clearance_is_retained_when_the_foot_is_not_freely_raised(self):
        from types import SimpleNamespace
        settings = dict(ground=.25, based=False, args={}, gaits=[], flights=[])
        a, b = solver.State(), solver.State()
        a.placed = b.placed = True
        a.space, b.space = "world", "pelvis"
        def raised(path=(.38, .45, .51), **updates):
            return solver.Solver.raised_path(SimpleNamespace(**dict(settings, **updates)), a, b, path)
        with motion_rules.by(35):
            self.assertFalse(raised())
        self.assertTrue(raised())
        self.assertFalse(raised((.38, .29, .51)))
        for options in [dict(based=True), dict(gaits=[{}]), dict(flights=[(0, 9)]), dict(args=dict(obstacles=[{}]))]:
            self.assertFalse(raised(**options))
        b.space = "world"
        self.assertFalse(raised())
        a.space = "pelvis"
        self.assertTrue(raised())
        b.space = "platform"
        self.assertFalse(raised())
        b.space = "pelvis"
        self.assertTrue(raised())
        a.fixed = "step"
        self.assertFalse(raised())
        a.fixed, b.placed = "", False
        self.assertFalse(raised())

    def test_knee_follows_the_raised_keys_without_reversing(self):
        from test_motion_readback import SK
        args = motion_keys.prepared(request(side="right", holdFrames=60, yawDegrees=40.))
        def sample(rule):
            with motion_rules.by(rule):
                walked, _, sourced = motion_keys.walked(deepcopy(args), None, args["frames"])
                r, p = solver.solve(walked, None, args["frames"], sourced)[:2]
                return solver.pose_tracks(r, p, SK, 30)["posed_joints"]
        def backtrack(xyz):
            hip, knee, ankle = xyz[:, solver.SIDES["right"]["leg"]].transpose(1, 0, 2)
            a, b = knee-hip, ankle-knee
            angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a*b).sum(1)))
            return [np.maximum(-np.diff(angle[14:53]), 0).sum(), np.maximum(np.diff(angle[-56:-15]), 0).sum()]
        old, new = sample(35), sample(36)
        self.assertTrue(all(v > 5 for v in backtrack(old)))
        self.assertTrue(all(v < .05 for v in backtrack(new)))
        np.testing.assert_array_equal(old[62:122], new[62:122])
        np.testing.assert_array_equal(old[:, solver.SIDES["left"]["leg"]], new[:, solver.SIDES["left"]["leg"]])
        np.testing.assert_array_equal(old, sample(35))

    def test_alternate_grip_is_an_editable_example_and_only_changes_the_working_hand(self):
        alt = motion_recipes.example("ankle-wrap")
        self.assertEqual(motion_recipes.find("四指环握脚踝"), [alt])
        self.assertEqual(motion_sequence.expand(alt["shortRequest"]), alt["request"])
        self.assertTrue(plugin.call("motion_plan", alt["shortRequest"])["ready"])
        for side in ("left", "right"):
            for span in (1, 6, 29, 90, 255, 1371):
                with self.subTest(side=side, span=span):
                    original = request(side=side, holdFrames=span, yawDegrees=19., origin=[.4, .2, -.1])
                    variant = dict(original, sequence=dict(original["sequence"], example=alt["id"]))
                    a, b = motion_sequence.expand(original), motion_sequence.expand(variant)
                    motion_keys.validate(b)
                    self.assertNotEqual(a, b)
                    for action in (a, b):
                        for row in action["poses"]:
                            row.pop(side+"Hand", None)
                    self.assertEqual(a, b)

    def test_guide_and_short_form_agree(self):
        example = motion_recipes.example("ankle-stretch")
        self.assertEqual(motion_recipes.find("standing quad stretch"), [example])
        guide = plugin.call("motion_guide", dict(actions=["抓脚踝"]))
        short = (guide["shortRequests"]["ankle-stretch"] if "shortRequests" in guide
                 else guide["examples"]["ankle-stretch"]["shortRequest"])
        self.assertEqual(short, example["shortRequest"])
        whole = example["request"]
        self.assertEqual(motion_sequence.expand(short), whole)
        self.assertEqual(motion_sequence.expand(request()), whole)
        plan = plugin.call("motion_plan", short)
        self.assertTrue(plan["ready"], plan["gaps"])
        self.assertEqual(plan, plugin.call("motion_plan", whole))

    def test_hold_changes_neither_entry_nor_return(self):
        whole = motion_sequence.expand(request())
        poses = whole["poses"]
        for span in (1, 2, 3, 12, 30, 89, 90, 176, 1371):
            with self.subTest(span=span):
                args = motion_sequence.expand(request(holdFrames=span))
                motion_keys.validate(args)
                at = [p["frame"] for p in args["poses"]]
                self.assertEqual(at, sorted(set(at)))
                self.assertIn(62, at)
                self.assertIn(61+span, at)
                self.assertEqual((at[-1], args["frames"]), (128+span, 129+span))
                self.assertEqual(args["poses"][:8], poses[:8])
                for i in range(1, 8):
                    old, new = poses[-i], args["poses"][-i]
                    self.assertEqual(new["frame"]-old["frame"], span-90)
                    self.assertEqual(dict(new, frame=old["frame"], name=old["name"]), old)
                rows = args["taskChecks"]["bodyTouches"]
                self.assertEqual([r["evidence"] for r in rows], ["palm", "thumbAndFinger"])
                self.assertEqual([(r["startFrame"], r["endFrame"]) for r in rows], [(62, 62+span)]*2)
                self.assertEqual(args["surfaceChecks"][0]["endFrame"], args["frames"])

    def test_placement_turns_world_targets_and_keeps_pelvis_offsets_local(self):
        q = dict(request(side="right", origin=[.8, -.3, .6], yawDegrees=90.), characterScale=1.25)
        original = deepcopy(q)
        args = motion_sequence.expand(q)
        self.assertEqual(q, original)
        reference = motion_sequence.expand(request())
        self.assertEqual(args["groundMetres"], -.3)
        self.assertEqual(args["surfaceChecks"][0]["part"], "left-foot")
        for r in args["taskChecks"]["bodyTouches"]:
            self.assertEqual((r["joint"], r["part"]), ("right-hand", "right-ankle"))
        p = args["poses"][0]["pelvis"]["position"]
        np.testing.assert_allclose(p, [.8, -.3+reference["poses"][0]["pelvis"]["position"][1]*1.25, .6])
        before, after = reference["poses"][7], args["poses"][7]
        self.assertEqual(after["rightFoot"]["space"], "pelvis")
        x, y, z = before["leftFoot"]["position"]
        np.testing.assert_allclose(after["rightFoot"]["position"], np.array([-x, y, z])*1.25)
        x, y, z = before["leftHand"]["position"]
        np.testing.assert_allclose(after["rightHand"]["position"], [.8+z*1.25, -.3+y*1.25, .6+x*1.25], atol=1.e-6)
        for yaw in (-720, 719.6, 720):
            validate(motion_sequence.expand(request(yawDegrees=yaw)), plugin.TOOLS["motion_keyframe"]["inputSchema"])

    def test_edits_use_the_new_frames_and_reject_conflicts(self):
        args = request(holdFrames=11)
        args["poses"] = [dict(frame=72, head=dict(yawDegrees=3.))]
        poses = motion_sequence.expand(args)["poses"]
        self.assertEqual(next(p["head"] for p in poses if p["frame"] == 72), dict(yawDegrees=3.))
        with motion_rules.by(31), self.assertRaisesRegex(ValueError, "32"):
            motion_sequence.expand(request())
        for bad in ([request(holdFrames=x) for x in (0, -1, 1372, 5.5, True)] +
                    [request(side="both"), request(tool="pad"), request(period=36), request(brace=True),
                     dict(args, groundMetres=.1), dict(args, frames=219), dict(args, characterScale=.35),
                     dict(args, poses=[dict(frame=151)]),
                     *[dict(args, sequence=dict(example=x, holdFrames=90)) for x in ("grip-lift", "ground-slide")]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                motion_sequence.expand(bad)


class Delivery(unittest.TestCase):
    setUp = examples.KeyTests.setUp
    author = examples.KeyTests.author

    def test_rotations_on_both_sides_keep_the_ankle_and_the_supporting_foot(self):
        for name, side, scale, yaw, span in (("ankle-stretch", "left", 1., 0., 90), ("ankle-stretch", "right", 1.24, -128., 34),
                                              ("ankle-wrap", "left", 1., 0., 90), ("ankle-wrap", "right", .79, 53., 45)):
            with self.subTest(side=side, example=name):
                raw = dict(request(side=side, holdFrames=span, yawDegrees=yaw, origin=[.72, .16, -.3]), characterScale=scale)
                raw["sequence"]["example"] = name
                args = motion_keys.prepared(raw)
                result, data, _ = self.author(**args)
                motion_keys.verify(data, args, result, new=True)
                keys = result["keys"]
                self.assertTrue(keys["task"]["declaredPassed"])
                for r in keys["task"]["checks"]["bodyTouches"]:
                    self.assertEqual((r["withinFrames"], r["handCrossFrames"], r["forearmCrossFrames"]), (span, 0, 0))
                surface = keys["surfaceChecks"]
                self.assertEqual(surface["checks"][0]["withinToleranceFrames"], span+129)
                support = surface["support"]["windows"][0]["feet"]
                self.assertEqual(support["vertical"]["insideFrames"], span+129)


if __name__ == "__main__":
    unittest.main()
