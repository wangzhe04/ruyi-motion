"""Left and right change places, in one place of the code: poses, things in the air, chains, kits, and what cannot be mirrored."""
import copy
import unittest

import motion_keys
import motion_mirror as mirror
import motion_timeline

FLOOR = ["left-foot@ground", "right-foot@ground"]


def again(pose, **more):
    """The same pose with like and mirror, written out as admission does it."""
    return motion_timeline.expand(dict(poses=[dict(pose, frame=0, name="one"), dict(frame=20, like="one", mirror=True, **more)]))["poses"][1]


class MirrorTests(unittest.TestCase):
    def test_a_blow_is_struck_by_the_other_hand(self):
        row = again(dict(rightHand=dict(position=[-.2, 1.4, .6], thumb=[.1, 1, 0], swivelDegrees=20, wristSideDegrees=5), hit=dict(kind="stop", part="right-hand"), support=FLOOR))
        self.assertEqual(row["hit"], dict(kind="stop", part="left-hand"))
        self.assertEqual(row["leftHand"], dict(position=[.2, 1.4, .6], thumb=[-.1, 1, 0], swivelDegrees=20, wristSideDegrees=5))
        self.assertNotIn("rightHand", row)
        # A blade and a word have no side.
        self.assertEqual(again(dict(hit=dict(kind="through", part="sword")))["hit"]["part"], "sword")
        self.assertEqual(again(dict(hit="stop"))["hit"], "stop")

    def test_what_a_body_part_and_the_shoulders_do(self):
        row = again(dict(pose=dict(preset="relaxed", bodyPart="left-arm"), shoulders=dict(left=dict(up=.5)), pelvis=dict(position=[.1, 1, 0], yawDegrees=30, rollDegrees=-4, pitchDegrees=3),
                         spine=dict(leanDegrees=5, sideDegrees=6, twistDegrees=-7), leftFoot=dict(position=[.2, 0, .1], yawDegrees=12), support=["left-foot@left-step"]))
        self.assertEqual(row["pose"], dict(preset="relaxed", bodyPart="right-arm"))
        self.assertEqual(row["shoulders"], dict(right=dict(up=.5)))
        self.assertEqual(row["pelvis"], dict(position=[-.1, 1, 0], yawDegrees=-30, rollDegrees=4, pitchDegrees=3))
        self.assertEqual(row["spine"], dict(leanDegrees=5, sideDegrees=-6, twistDegrees=7))
        self.assertEqual((row["rightFoot"], row["support"]), (dict(position=[-.2, 0, .1], yawDegrees=-12), ["right-foot@left-step"]))

    def test_places_beside_a_body_or_a_thing_do_not_know_the_plane(self):
        """mirrorX says where a body has gone. A hand beside the own pelvis or on a ball is mirrored about that."""
        row = again(dict(pelvis=dict(position=[1.1, 1, 0]), leftHand=dict(space="pelvis", position=[.2, 0, .3]), rightHand=dict(space="ball", position=[-.1, 0, 0])), mirrorX=1.)
        self.assertAlmostEqual(row["pelvis"]["position"][0], .9)
        self.assertEqual((row["rightHand"]["position"][0], row["leftHand"]["position"][0]), (-.2, .1))

    def test_a_place_of_a_kit_needs_another_side(self):
        row = again(dict(leftHand=dict(anchor="wheel-left"), rightHand=dict(anchor="wheel-top-right", hover=.03)))
        self.assertEqual((row["rightHand"], row["leftHand"]), (dict(anchor="wheel-right"), dict(anchor="wheel-top-left", hover=.03)))
        for pose, text in ((dict(leftHand=dict(anchor="pull")), "leftHand.anchor 'pull' is a place of a kit that has no other side"), (dict(pelvis=dict(anchor="seat")), "pelvis.anchor 'seat'"),
                           (dict(leftFoot=dict(position=["sill", "ground", 0])), "names places of a kit"), (dict(pose=dict(source="inbox/a.npz")), "those have no other side")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                again(pose)

    def test_twice_is_as_before(self):
        whole = dict(
            poses=[dict(frame=0, support=FLOOR, pelvis=dict(position=[.1, 1, 0], yawDegrees=20), leftHand=dict(position=[.3, 1, .2], palm=[1, 0, 0]), hit=dict(kind="stop", part="left-hand"))],
            contacts=[dict(joint="left-hand", startFrame=0, endFrame=9)], offsets=[dict(part="left-arm", frames=3), dict(part="head", frames=1)],
            objects=[dict(name="ball", origin=[.4, 1, 0], held=[dict(joint="left-hand", startFrame=0, endFrame=5)], flights=[dict(startFrame=5, endFrame=20, to=[1, 1, 2], spinDegreesPerSecond=300, spinAxis=[0, 1, 0]),
                                                                                                                         dict(startFrame=20, velocity=[1, 2, 0])]),
                     dict(name="gate", origin=[1, 0, 0], axis=[0, 1, 0], keys=[dict(frame=0, degrees=0), dict(frame=9, degrees=40)]),
                     dict(name="crate", held=[dict(joint="a.left-hand+b.right-hand", startFrame=0, endFrame=5)])],
            obstacles=[dict(name="wall", boxMin=[1, 0, 0], boxMax=[2, 1, 1], turn=[0, 30, 5]), {"name": "rail", "shape": "capsule", "from": [0, 1, 0], "to": [1, 1, 0], "radius": .02}],
            chains=[dict(name="strap", kind="strap", joint="left-upper-arm", at=[.1, 0, 0], end=dict(joint="right-hand", at=[0, .1, 0]), direction=[1, 0, 0], wind=[2, 0, 1])])
        kept, once = copy.deepcopy(whole), mirror.request(whole)
        self.assertEqual(whole, kept)
        ball, gate, crate = once["objects"]
        self.assertEqual((ball["held"][0]["joint"], ball["flights"][0]["to"], ball["flights"][0]["spinAxis"], ball["flights"][1]["velocity"]), ("right-hand", [-1, 1, 2], [0, -1, 0], [-1, 2, 0]))
        self.assertEqual((gate["origin"], gate["axis"], crate["held"][0]["joint"]), ([-1, 0, 0], [0, -1, 0], "a.right-hand+b.left-hand"))
        self.assertEqual((once["chains"][0]["joint"], once["chains"][0]["end"]["joint"], once["chains"][0]["wind"]), ("right-upper-arm", "left-hand", [-2, 0, 1]))
        self.assertEqual((once["obstacles"][0]["boxMin"], once["obstacles"][0]["turn"], once["poses"][0]["hit"]["part"]), ([-2, 0, 0], [0, -30, -5], "right-hand"))
        self.assertEqual(mirror.request(once), kept)
        self.assertEqual(mirror.request(whole, own={"gate"})["objects"][1], whole["objects"][1])

    def test_every_field_of_a_pose_has_been_thought_of(self):
        """A new field of a pose either has no side, or motion_mirror knows it."""
        plain = {"frame", "name", "beat", "count", "word", "like", "mirror", "mirrorX", "holdFrames", "accent", "role", "purpose", "move", "steps", "ease", "way"}
        known = {"support", "pose", "pelvis", "spine", "head", "shoulders", "hit", *mirror.LIMBS}
        self.assertEqual(set(motion_keys.POSE["properties"])-plain, known)


if __name__ == "__main__":
    unittest.main()
