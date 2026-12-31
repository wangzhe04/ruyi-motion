"""Two hands that are measured at one thing explain arms that do not swing and an open palm that looks away. Feet on each other's side are named."""
import unittest
from unittest import mock

import numpy as np

import motion_around
import motion_findings
import motion_grasp
import motion_interaction as interaction
import motion_keys
import motion_readback as back
import motion_rules as rules
from test_motion_grasp import scene
from test_motion_interaction import stage, standing
from test_motion_keys import KeyTests, SK

HANDS = "Both arms hang still"


def carry(gap=0., hold="under", ghost=False):
    """A box that goes along with the hips, in seven slow steps placed by hand. gap lifts or widens it away from both palms."""
    poses, at = [], dict(left=0., right=0.)
    grip = {}
    for side, sign in (("left", 1), ("right", -1)):
        place = [sign*.2, 0., .3] if hold == "under" else [sign*.232, .05, .3]
        grip[side+"Hand"] = dict(space="pelvis", position=place, fingers="open", palm="up" if hold == "under" else "inward")
    for k in range(5):
        side = "left" if k % 2 == 0 else "right"
        poses.append(dict(frame=16*k, pelvis=dict(position=[0, .97, .21*k]), **{s+"Foot": dict(position=[x, 0, at[s]]) for s, x in (("left", .1), ("right", -.1))}, **grip))
        if k < 4:
            to = .21*(k+1)+.1
            poses.append(dict(frame=16*k+8, **{side+"Foot": dict(position=[.1 if side == "left" else -.1, .06, (at[side]+to)/2])}))
            at[side] = to
    low, high = (.97+.05+gap, .97+.23+gap) if hold == "under" else (.97-.08, .97+.18)
    wide = .3 if hold == "under" else .2-gap
    return dict(frames=65, poses=poses, objects=[dict(name="box", origin=[0, .97, .3], held=[dict(joint="pelvis", startFrame=0, endFrame=65)])],
                obstacles=[dict(name="crate", object="box", boxMin=[-wide, low, .18], boxMax=[wide, high, .42], **({"ghost": True} if ghost else {}))])


def riding(dy, *, along=1., ahead=.4, **more):
    """The scene of the grasp tests on its way: the person travels 2 cm a frame and the prop with them, or a part of it. The hands reach ahead of the hips."""
    st = scene(dy, held=False, **more)
    n = len(dy)
    turned, at = standing(n)
    at = at+np.arange(n)[:, None]*[0., 0., .02]
    spin, pos = st.moving["prop"]
    st = stage(turned, at, moving={"prop": (spin, pos+along*np.arange(n)[:, None]*[0., 0., .02])}, homes=st.homes, objects=st.objects, obstacles=st.obstacles)
    # Only the place of the hips is asked for beside the hands, so the arms may stay as they are.
    hips = st.joint("Hips").copy()
    st.joint = lambda name: hips-[0., 0., ahead] if name == "Hips" else type(st).joint(st, name)
    return st


class Evidence(unittest.TestCase):
    def test_both_hands_have_to_be_at_the_same_visible_thing(self):
        moving = riding([0.]*20)
        self.assertEqual(motion_grasp.both_hands(moving, 2, 18), "prop")
        self.assertIsNone(motion_grasp.both_hands(moving, 2, 18, name="other"))
        self.assertIsNone(motion_grasp.both_hands(riding([0.]*20, ghost=True), 2, 18))
        # A single frame away is a sample. A quarter of the time away is no hold.
        self.assertEqual(motion_grasp.both_hands(riding([0.]*9+[-.05]+[0.]*10), 0, 20), "prop")
        self.assertIsNone(motion_grasp.both_hands(riding([0.]*10+[-.05]*5+[0.]*5), 0, 20))
        self.assertEqual(motion_grasp.both_hands(moving, 10, 200), "prop")         # Never past the end of the take.
        self.assertIsNone(motion_grasp.both_hands(moving, 18, 18))

    def test_the_thing_has_to_go_along_and_may_not_be_worn(self):
        self.assertIsNone(motion_grasp.both_hands(scene([0.]*20, held=False), 2, 18))       # Nothing moves at all.
        self.assertIsNone(motion_grasp.both_hands(riding([0.]*20, along=0.), 2, 18))        # The hands slide along a rail.
        self.assertIsNone(motion_grasp.both_hands(riding([0.]*20, along=.5), 2, 18))
        self.assertIsNone(motion_grasp.both_hands(riding([0.]*20, ahead=0.), 2, 18))        # A skirt beside the hanging hands.

    def test_a_question_about_a_few_frames_measures_no_more(self):
        st, asked, whole = riding([0.]*60), [], motion_grasp._series
        st.objects = [dict(name="prop", held=[dict(joint="left-hand", startFrame=0, endFrame=60)])]

        def spy(s, name, hand, a, b, *rest, **more):
            asked.append((a, b))
            return whole(s, name, hand, a, b, *rest, **more)
        with mock.patch.object(motion_grasp, "_series", spy):
            self.assertEqual(motion_grasp.both_hands(st, 20, 30), "prop")
        self.assertEqual(asked, [(20, 30)]*2)

    def test_exchanged_feet_are_named_only_in_a_long_crossing(self):
        names = ["LeftLeg", "RightLeg", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"]
        xyz = np.zeros((60, 6, 3))
        xyz[:, 0, 2], xyz[:, 1, 2] = -.1, .1                                       # Facing +X, so the own left is -Z.
        xyz[:, 2, 2], xyz[:, 3, 2] = .2, -.2
        xyz[:, 4:, 0] = .1                                                         # The toes point the way of the hips.
        text = back.feet_exchanged(xyz, names, 5, 55, 30)
        self.assertIn("own left is [0.0, 0, -1.0]", text)
        self.assertIn("leftFoot and rightFoot", text)
        self.assertIsNone(back.feet_exchanged(xyz, names, 5, 30, 20))              # A step across, not a stance.
        xyz[:30, 2:, 2] *= -1
        self.assertIsNone(back.feet_exchanged(xyz, names, 5, 55, 40))
        self.assertIsNone(back.feet_exchanged(xyz, names, 5, 55, 10))
        xyz[:30, 2:, 2] *= -1
        self.assertTrue(back.feet_exchanged(xyz, names, 5, 55, 40))
        xyz[:, 4:, 0] = -.1                                                        # The hips turned round and the feet stayed.
        self.assertIsNone(back.feet_exchanged(xyz, names, 5, 55, 40))
        xyz[:, 4:, 0] = .1
        self.assertTrue(back.feet_exchanged(xyz, names, 5, 55, 40))
        xyz[:, 0, 1] = .5                                                          # On the side: one hip above the other.
        self.assertIsNone(back.feet_exchanged(xyz, names, 5, 55, 40))


class Carried(KeyTests):
    def test_hips_that_turn_without_the_feet_are_told_to_step(self):
        feet = {side+"Foot": dict(position=[x, 0, 0]) for side, x in (("left", .1), ("right", -.1))}
        result, _, _ = self.author(frames=90, poses=[dict(frame=0, pelvis=dict(position=[0, .98, 0]), **feet), dict(frame=40, pelvis=dict(position=[0, .95, 0], yawDegrees=178), **feet),
                                                     dict(frame=89, pelvis=dict(position=[0, .95, 0], yawDegrees=178), **feet)])
        words = " ".join(result["keys"]["warnings"])
        self.assertIn("write move=turn on the pose before", words)
        # The left foot stands where the right one belongs now, so both may be the cause.
        self.assertIn("own left is [-1.0, 0, ", words)
        # The short list for an agent cuts long advice. Both causes have to be in what is left.
        left = motion_findings.Left()
        rows = motion_findings.poses(result["keys"], left)
        told = [row["fix"] for row in rows if row["code"] in ("self_clipping", "legs_through") and "own left is" in row.get("fix", "")]
        self.assertTrue(told, rows)
        self.assertTrue(all("move=turn" in fix and "exchanged" in fix for fix in told), told)

    def told(self, args):
        result, data, _ = self.author(**args)
        motion_keys.verify(data, args, result, new=True)
        keys = result["keys"]
        return " ".join(keys["warnings"]), {row["kind"] for row in keys["interaction"]["worst"]}, result, data

    def test_a_box_on_two_palms_needs_no_arm_swing(self):
        args = carry()
        words, _, result, data = self.told(args)
        self.assertNotIn(HANDS, words)
        with rules.by(62):
            old, saved, _ = self.author(**args)
            self.assertIn(HANDS, " ".join(old["keys"]["warnings"]))
        # The report of the older engine is still checked by its own rules.
        motion_keys.verify(saved, args, old)
        self.assertNotIn("open_hand_pulls", {row["kind"] for row in result["keys"]["interaction"]["worst"]})

    def judged(self, args):
        """What rules 62 and 63 say about the grips of the same take, and both of their scores."""
        _, data, _ = self.author(**args)
        st, out = motion_around.of_request(args, data, SK), []
        for rule in (62, 63):
            with rules.by(rule):
                interaction.KNOWN.clear()
                rows = []
                report = interaction.report(st, details=rows)
                out.append((report["score"], report["scoreV2"], sum(row["kind"] == "open_hand_pulls" for row in rows)))
        return out

    def test_the_original_score_does_not_move(self):
        """The box is wide and the hands are flat on its sides, so rules 62 miss a grip in both."""
        old, new = self.judged(carry(hold="between"))
        self.assertEqual((old[2], new[2]), (2, 0))
        self.assertEqual(old[0], new[0])
        self.assertGreater(new[1], old[1])

    def test_the_back_of_a_hand_carries_nothing(self):
        args = carry()
        for pose in args["poses"]:
            for side in ("leftHand", "rightHand"):
                if side in pose:
                    pose[side]["palm"] = [0, 1, 0]
        args["obstacles"][0].update(boxMin=[-.4, .9, .22], boxMax=[.4, .942, .5])
        old, new = self.judged(args)
        self.assertEqual(old, new)
        self.assertEqual(new[2], 2)

    def test_a_box_that_the_hands_do_not_reach_proves_nothing(self):
        self.assertIn(HANDS, self.told(carry(gap=.08))[0])
        self.assertIn(HANDS, self.told(carry(ghost=True))[0])

    def test_fists_at_the_handles_of_a_barrow_need_no_swing(self):
        args = carry()
        for pose in args["poses"]:
            for side, sign in (("leftHand", 1), ("rightHand", -1)):
                if side in pose:
                    pose[side] = dict(space="pelvis", position=[sign*.28, -.17, .08], thumb=[0, 0, 1], palm="inward", fingers="grip")
        args["obstacles"] = [{"name": name, "object": "box", "shape": "capsule", "radius": .015, "kind": "handle", "from": [x, .8, 0], "to": [x, .8, 1.2]}
                             for name, x in (("left bar", .28), ("right bar", -.28))]
        self.assertNotIn(HANDS, self.told(args)[0])

    def test_a_box_between_two_palms_is_held_and_one_beside_them_is_not(self):
        words, kinds, result, _ = self.told(carry(hold="between"))
        self.assertNotIn(HANDS, words)
        self.assertNotIn("open_hand_pulls", kinds)


class Pulled(unittest.TestCase):
    def test_two_palms_flat_on_one_face_hold_nothing(self):
        """Normals alone decide here: beside each other on a door, facing each other across a box, both turned up."""
        st = riding([0.]*20)
        solid = next(row for row in st.placed.solids if row.name == "base")
        fast = np.arange(3, 17)
        real = interaction.Scene(st)

        def by(left, right):
            hands = {}
            for side, way in (("left", left), ("right", right)):
                way = np.asarray(way, float)
                # Put each palm at the face of the prop that it looks at.
                hands[side] = dict(normal=np.tile(way, (20, 1)), palm=st.moving["prop"][1]+solid.middle-(solid.half+.001)*np.sign(way))
            return interaction._between_hands(type("Scene", (), dict(stage=st, hands=hands, local=real.local)), solid, 0, 20, fast)
        self.assertFalse(by([0, 0, 1], [0, 0, 1]))
        self.assertTrue(by([-1, 0, 0], [1, 0, 0]))
        self.assertTrue(by([0, 1, 0], [0, .8, .6]))
        self.assertFalse(by([0, 1, 0], [0, 0, 1]))


if __name__ == "__main__":
    unittest.main()
