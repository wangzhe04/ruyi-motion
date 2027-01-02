"""A look at something low: the eyes and the chest help, and the neck does not fold alone."""
import json
import unittest
from unittest import mock

import numpy as np

import motion_face
import motion_keys
import motion_keys_solve as solver
import motion_rules as rules
from test_motion_keys import KeyTests

STAND = ["left-foot@ground", "right-foot@ground"]


def looking(at, **more):
    """Stands, and looks at this place from frame 30 on."""
    still = dict(support=STAND, pelvis=dict(position=[0, 1., 0]), **more)
    return dict(frames=75, poses=[dict(still, frame=0, head=dict(lookAt=[0, 1.6, 4.])), dict(still, frame=30, head=dict(lookAt=at)), dict(still, frame=60, head=dict(lookAt=at))], layers=dict(alive=0))


def down(turned, j):
    return float(-np.degrees(np.arcsin(turned[j, 1, 2])))


class GazeTests(KeyTests):
    FLOOR = [.1, 0, 1.2]

    def split(self, args):
        """Degrees below the level of chest, head and eyes at frame 60, and how far the eyes miss the place."""
        result, data, tracks = self.author(**args)
        turned, xyz = tracks["global_rot_mats"][60], tracks["posed_joints"][60]
        eye = motion_face.EYES[0]
        ray = np.array(args["poses"][-1]["head"]["lookAt"], float)-xyz[list(motion_face.EYES)].mean(axis=0)
        miss = float(np.degrees(np.arccos(turned[eye, :, 2] @ ray/np.linalg.norm(ray))))
        return [down(turned, j) for j in (motion_face.CHEST, motion_face.HEAD, eye)], miss, (result, data, tracks)

    def test_the_eyes_take_a_part_of_a_look_at_the_floor(self):
        """The author wrote how far the trunk leans, so that stays. Before, the head went 50 degrees down against it."""
        args = looking(self.FLOOR, spine=dict(leanDegrees=5))
        with rules.by(63):
            old, _, _ = self.split(args)
        new, miss, (result, data, _) = self.split(args)
        self.assertGreater(old[1]-old[0], 42.)
        self.assertLess(new[1]-new[0], 39.)
        self.assertAlmostEqual(new[0], old[0], delta=.6)
        self.assertLess(miss, 3.)
        self.assertLessEqual(new[2]-new[1], motion_face.DOWN+.1)
        self.assertFalse([text for text in result["keys"]["warnings"] if "lookAt" in text])
        motion_keys.verify(data, args, json.loads(json.dumps(result)), new=True)

    def test_the_chest_helps_where_nobody_wrote_it(self):
        wrote, _, _ = self.split(looking(self.FLOOR, spine=dict(leanDegrees=0)))
        free, miss, (_, _, tracks) = self.split(looking(self.FLOOR))
        self.assertGreater(free[0]-wrote[0], 6.)
        self.assertLess(free[1]-free[0], wrote[1]-wrote[0])
        self.assertLess(miss, 3.)
        # Before the look goes down it stands as ever, and the hips and the feet do not move for it.
        self.assertLess(abs(down(tracks["global_rot_mats"][0], motion_face.CHEST)-wrote[0]), 1.)

    def test_a_lean_that_is_written_before_a_look_stays(self):
        """It used to grow from 10 to 20 degrees for a look that came a second later."""
        args = dict(poses=[dict(frame=0), dict(frame=20, spine=dict(leanDegrees=10)), dict(frame=40, head=dict(lookAt=[0, .15, .45]))], layers=dict(alive=0))
        _, new, _ = self.author(**args)
        with mock.patch.object(solver.Solver, "bowed", lambda self: None):
            _, old, _ = self.author(**args)
        np.testing.assert_array_equal(new["local_rot_mats"], old["local_rot_mats"])

    def test_eyes_that_are_switched_off_leave_the_look_to_the_neck(self):
        args = looking(self.FLOOR, spine=dict(leanDegrees=5))
        for face in (False, dict(eyes=False)):
            new, _, _ = self.split(dict(args, face=face))
            self.assertAlmostEqual(new[2], new[1], delta=.1)
            self.assertGreater(new[1]-new[0], 42.)

    def test_nobody_hears_of_a_look_that_the_eyes_bring_there(self):
        """The neck stops 25 degrees above a place on the floor and the eyes do the rest. It was said that the head misses it."""
        for down in (.3, .45, .7):
            result, _, _ = self.author(**looking([0, 0, down+.25], spine=dict(leanDegrees=12)))
            self.assertFalse([text for text in result["keys"]["warnings"] if "short of lookAt" in text])
        result, _, _ = self.author(**looking([0, 0, -1.5], spine=dict(leanDegrees=12)))
        self.assertTrue([text for text in result["keys"]["warnings"] if "short of lookAt" in text])

    def test_the_neck_stops_where_people_stop(self):
        """Something before the own feet, with the trunk written upright: the neck went 46 degrees down for it."""
        result, _, tracks = self.author(**looking([.3, .05, .36], spine=dict(leanDegrees=0)))
        turned = tracks["global_rot_mats"][60]
        self.assertLess(down(turned, motion_face.HEAD)-down(turned, motion_face.CHEST), 39.5)
        self.assertFalse([text for text in result["keys"]["warnings"] if "short of lookAt" in text])

    def test_a_thing_is_looked_at_like_a_place(self):
        """A look at a thing by its name went 15 degrees less far down than one at the same place."""
        args = looking([0, .1, .5], spine=dict(leanDegrees=8))
        place, miss, _ = self.split(args)
        for pose in args["poses"][1:]:
            pose["head"] = dict(lookAt="box")
        _, _, tracks = self.author(**args, objects=[dict(name="box", keys=[dict(frame=0, position=[0, .1, .5])])])
        turned = tracks["global_rot_mats"][60]
        self.assertLess(miss, 9.)
        np.testing.assert_allclose([down(turned, j) for j in (motion_face.CHEST, motion_face.HEAD, motion_face.EYES[0])], place, atol=1.)

    def test_the_eyes_stay_low_as_long_as_the_neck_does(self):
        args = dict(poses=[dict(frame=0, head=dict(lookAt=[0, .15, .45])), dict(frame=20), dict(frame=40)], layers=dict(alive=0))
        for face in ({}, dict(face=True)):
            _, _, tracks = self.author(**args, **face)
            eyes = [down(turned, motion_face.EYES[0])-down(turned, motion_face.HEAD) for turned in tracks["global_rot_mats"][[10, 39]]]
            self.assertAlmostEqual(*eyes, delta=5.)
            self.assertGreater(min(eyes), 17.)

    def test_the_chest_stays_out_of_the_way_to_a_written_lean(self):
        """Somebody squats for a cup, and looks at it all the way down. A chest that helped before sent the hand through the cup."""
        args = looking(self.FLOOR)
        args["poses"][2]["spine"] = dict(leanDegrees=12)
        _, new, _ = self.author(**args)
        with mock.patch.object(solver.Solver, "bowed", lambda self: None):
            _, old, _ = self.author(**args)
        np.testing.assert_array_equal(new["local_rot_mats"], old["local_rot_mats"])

    def test_a_level_look_stays_as_it_was(self):
        args = looking([.5, 1.3, 2.])
        _, new, _ = self.author(**args)
        with mock.patch.object(solver, "folded", lambda down: down), mock.patch.object(solver.Solver, "bowed", lambda self: None):
            _, old, _ = self.author(**args)
        np.testing.assert_array_equal(new["local_rot_mats"], old["local_rot_mats"])

    def test_a_hand_keeps_its_place_when_the_chest_goes_down(self):
        args = looking([.1, .4, .6])
        for pose in args["poses"][1:]:
            pose["rightHand"] = dict(position=[-.2, 1.05, .4])
        result, _, tracks = self.author(**args)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertGreater(down(tracks["global_rot_mats"][60], motion_face.CHEST), 10.)

    def test_the_neck_gives_way_bit_by_bit(self):
        at = np.arange(-60., 120., .5)
        neck = solver.folded(at)
        np.testing.assert_array_equal(neck[at <= 20.], at[at <= 20.])
        self.assertTrue((np.diff(neck) >= 0).all() and (np.diff(neck) <= .5+1e-9).all())
        self.assertTrue((np.diff(neck[neck < solver.GAZE["stops"]]) > 0).all())
        self.assertLessEqual((at-neck).max(), solver.GAZE["eyes"]+solver.GAZE["near"]+1e-9)
        with rules.by(63):
            np.testing.assert_array_equal(solver.folded(at), at)

    def test_a_face_moves_the_eyes_by_itself(self):
        """Blinks and small darts come with the face. The part of a look down is in there once, not twice."""
        args = dict(looking(self.FLOOR, spine=dict(leanDegrees=5)), face=True)
        new, miss, _ = self.split(args)
        self.assertLess(new[2]-new[1], motion_face.DOWN+4.5)
        self.assertLess(miss, 6.)

    def test_an_edit_shares_the_look_too(self):
        source, _, _ = self.author(frames=60, poses=[dict(frame=0, support=STAND, pelvis=dict(position=[0, 1., 0]))])
        base = dict(source=f"jobs/{self.count:032x}/motion.npz")
        args = dict(base=base, poses=[dict(frame=30, head=dict(lookAt=self.FLOOR))], layers=dict(alive=0))
        _, data, tracks = self.author(**args)
        turned = tracks["global_rot_mats"][30]
        neck, eyes = (down(turned, a)-down(turned, b) for a, b in ((motion_face.HEAD, motion_face.CHEST), (motion_face.EYES[0], motion_face.HEAD)))
        self.assertLess(neck, 39.)
        self.assertGreater(eyes, 10.)
        np.testing.assert_allclose(data["local_rot_mats"][0, motion_face.EYES[0]], np.eye(3), atol=1e-6)


del KeyTests

if __name__ == "__main__":
    unittest.main()
