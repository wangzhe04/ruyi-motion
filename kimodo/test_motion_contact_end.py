"""A foot contact includes the key at which it ends (rules 64). It used to end one frame earlier, and what that key says of the leg came about in this one frame."""
import re
import unittest

import numpy as np

import motion_keys
import motion_rules
from test_motion_keys import SK, KeyTests


def foot(x, knee, heel=0, z=0.):
    return dict(position=[x, 0, z], swivelDegrees=knee, **({"pitchDegrees": heel} if heel else {}))


def request(contacts, heel=0, away=0.):
    """A squat, and at frame 60 the left knee has turned out by 35 degrees."""
    rows = [(0, .93, 0, 0, 0.), (30, .62, 0, 0, 0.), (60, .7, 35, heel, away)]
    return dict(frames=75, layers=dict(alive=0), contacts=contacts, poses=[
        *(dict(frame=f, pelvis=dict(position=[0, y, 0]), leftFoot=foot(.12, knee, up, z), rightFoot=foot(-.12, 0)) for f, y, knee, up, z in rows),
        dict(frame=74, pelvis=dict(position=[0, .9, 0]))])


def contact(side, start, end):
    return dict(joint=side+"-foot", startFrame=start, endFrame=end)


def shake(tracks, name):
    """The largest change of speed of a joint from one frame to the next, in centimetres, and where."""
    xyz = tracks["posed_joints"][:, SK.bone_order_names.index(name)]
    size = 100*np.linalg.norm(xyz[2:]-2*xyz[1:-1]+xyz[:-2], axis=1)
    return float(size.max()), int(size.argmax())+1


BOTH = [contact("left", 0, 60), contact("right", 0, 60)]


class ContactEnd(KeyTests):
    def test_the_knee_turns_over_the_whole_stretch(self):
        args = request(BOTH)
        with motion_rules.by(63):
            old, _, before = self.author(**args)
        size, frame = shake(before, "LeftShin")
        self.assertIn(frame, (59, 60))
        self.assertGreater(size, 3.)
        result, data, tracks = self.author(**args)
        self.assertLess(shake(tracks, "LeftShin")[0], size/4)
        self.assertEqual([(row["startFrame"], row["endFrame"]) for row in result["keys"]["contacts"]], [(0, 61)]*2)
        self.assertEqual([(row["startFrame"], row["endFrame"]) for row in old["keys"]["contacts"]], [(0, 60)]*2)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        motion_keys.verify(data, args, result, new=True)

    def test_a_heel_that_comes_up_with_that_key(self):
        args = request(BOTH, heel=25)
        with motion_rules.by(63):
            size = shake(self.author(**args)[2], "LeftFoot")[0]
        result, _, tracks = self.author(**args)
        self.assertLess(shake(tracks, "LeftFoot")[0], .5*size)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])

    def test_two_contacts_that_follow_each_other(self):
        rows = [*BOTH, contact("left", 60, 74), contact("right", 60, 74)]
        with motion_rules.by(63):
            size = shake(self.author(**request(rows))[2], "LeftShin")[0]
        result, _, tracks = self.author(**request(rows))
        self.assertLess(shake(tracks, "LeftShin")[0], size/4)
        self.assertEqual(sorted((row["startFrame"], row["endFrame"]) for row in result["keys"]["contacts"]), [(0, 60)]*2+[(60, 74)]*2)

    def test_a_foot_that_turns_on_where_one_window_ends_and_the_next_begins(self):
        """Each window had an anchor of its own. The first one turned about the ball of the foot, the second one began under the ankle: 6.8 cm in one frame."""
        for name, more in dict(contacts=dict(contacts=[contact("left", 0, 20), contact("left", 20, 41)]),
                               support=dict(contacts=[contact("left", 0, 20)])).items():
            for turn in (dict(yawDegrees=-30), dict(pitchDegrees=45)):
                with self.subTest(name=name, turn=turn):
                    spot = dict(position=[.12, 0, 0])
                    args = dict(more, frames=41, layers=dict(alive=0), poses=[dict(frame=0, leftFoot=dict(spot, **{key: 0 for key in turn})), dict(frame=20, leftFoot=dict(spot, **turn)),
                                                                             dict(frame=40, leftFoot=dict(spot, **turn))])
                    if name == "support":
                        for pose in args["poses"][1:]:
                            pose["support"] = ["left-foot@ground"]
                    result, data, tracks = self.author(**args)
                    ankle = tracks["posed_joints"][:, SK.bone_order_names.index("LeftFoot")]
                    self.assertLess(100*np.linalg.norm(np.diff(ankle, axis=0), axis=1).max(), 2.)
                    rows = [row for row in result["keys"]["contacts"] if row["joint"] == "left-foot"]
                    self.assertEqual([(row["startFrame"], row["endFrame"], row["declared"]) for row in rows], [(0, 20, "contact"), (20, 41, "contact" if name == "contacts" else "support")])
                    self.assertTrue(all(row["passed"] for row in rows), rows)
                    motion_keys.verify(data, args, result, new=True)

    def test_the_place_that_the_note_names_after_a_turn_on_the_ball(self):
        """Who wrote it into the poses got a foot that stood at one place up to the last frame, and at the other from then on: 10 cm at once, and it passed."""
        def args(spot):
            return dict(frames=61, layers=dict(alive=0), contacts=[contact("left", 0, 30), contact("left", 30, 61)],
                        poses=[dict(frame=0, leftFoot=dict(position=[.12, 0, 0], yawDegrees=0)), *(dict(frame=f, leftFoot=dict(position=spot, yawDegrees=45)) for f in (30, 60))])
        first, _, _ = self.author(**args([.12, 0, 0]))
        note, = [text for text in first["keys"]["warnings"] if "turns on its ball" in text]
        spot = [float(v) for v in re.search(r"at \[([^]]*)\]", note)[1].split(",")]
        result, _, tracks = self.author(**args(spot))
        ankle = tracks["posed_joints"][:, SK.bone_order_names.index("LeftFoot")]
        self.assertLess(100*np.linalg.norm(np.diff(ankle, axis=0), axis=1).max(), 2.)
        self.assertFalse([text for text in result["keys"]["warnings"] if "turns on its ball" in text])

    def test_a_step_after_it_whose_poses_name_their_support(self):
        """The support from there on ends in another place, so it is none. It kept the contact from getting its last pose."""
        args = request(BOTH, heel=25)
        args["poses"].append(dict(frame=90, leftFoot=foot(.12, 0, z=.3)))
        args.update(frames=100)
        for pose in args["poses"]:
            if "leftFoot" in pose:
                pose["support"] = ["left-foot@ground", "right-foot@ground"]
        result, _, tracks = self.author(**args)
        self.assertLess(shake(dict(posed_joints=tracks["posed_joints"][:63]), "LeftShin")[0], 2.)
        self.assertIn((0, 61), [(row["startFrame"], row["endFrame"]) for row in result["keys"]["contacts"] if row["joint"] == "left-foot"])

    def test_what_the_key_puts_elsewhere_is_a_step_as_before(self):
        import motion_keys_solve as solver

        def ends(args):
            return [row["endFrame"] for row in solver.Solver(args, None, args["frames"], {}).holds]

        def standing(*z, end=20, **more):
            return dict(dict(frames=60, contacts=[contact("left", 0, end)], poses=[dict(frame=f, leftFoot=dict(position=[.12, 0, v])) for f, v in z]), **more)
        for args, expected in ((request(BOTH, away=.1), [60, 61]), (request([dict(BOTH[0], endFrame=59), BOTH[1]]), [59, 61]), (request(BOTH[:1], away=.004), [61]),
                               # The place that counts is the one where the foot stands, which is that of the first pose.
                               (standing((0, 0), (10, .015), (20, .015)), [20]), (standing((0, 0), (10, .015), (20, 0)), [21]),
                               # It came down before the window begins.
                               (dict(standing((0, 0), (20, 0)), contacts=[contact("left", 8, 20)]), [21]), (dict(standing((0, .1), (20, 0)), contacts=[contact("left", 8, 20)]), [20]),
                               # In the air nothing stands. The frame of the leap itself is on the ground.
                               (standing((0, 0), (21, 0), end=21, ballistic=[dict(startFrame=20, endFrame=34)]), [21]),
                               (standing((0, 0), (20, 0), end=20, ballistic=[dict(startFrame=20, endFrame=34)]), [21])):
            with self.subTest(expected=expected, contacts=args["contacts"]):
                self.assertEqual(ends(args), expected)
                with motion_rules.by(63):
                    self.assertEqual(ends(args), [row["endFrame"] for row in args["contacts"]])
        # Hands keep the frame that they are given.
        args = dict(request([dict(joint="left-hand", startFrame=0, endFrame=60)]))
        for pose in args["poses"][:3]:
            pose["leftHand"] = dict(position=[.3, 1., .3])
        self.assertEqual(ends(args), [60])


if __name__ == "__main__":
    unittest.main()
