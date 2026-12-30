"""World-space treads, including elevated same-level steps and descending or rising past an edge."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import motion_around
import motion_interaction
import motion_keys
import motion_keys_solve as solver
import motion_landings as land
import motion_rules
import motion_skin
from test_motion_keys import SK


def stair(mode="down", *, size=1., height=.34, yaw=0., side="left", duration=20, edge=.33,
          shift=(0., 0., 0.), pitch=None, blocker=False, double=False):
    rotation = Rotation.from_euler("y", yaw, degrees=True).as_matrix()

    def world(p):
        return (rotation @ np.asarray(p)*size+shift).tolist()

    def box(name, kind, center, half):
        at, extent = np.array(world(center)), np.array(half)*size
        return dict(name=name, kind=kind, boxMin=(at-extent).tolist(), boxMax=(at+extent).tolist(), turn=[0., yaw, 0.])

    flat = mode == "flat"
    crowd = [box("platform", "floor", [0., height-.08, 0. if flat else edge-.55], [1., .08, 1.5 if flat else .55])]
    if blocker:
        crowd.append(box("seat", "frame", [0., height+.10, .17], [.28, .04, .12]))
    x, other = (.12, "right") if side == "left" else (-.12, "left")
    if flat:
        marks = [([0., .91+height, z*.36], [x, height, z]) for z in (-.35, -.12, .16, .34)]
    else:
        marks = [([0., .70+height, .05], [x, height, 0.]), ([0., .79, .20], [x, 0., .47])]
        if mode == "up":
            marks.reverse()
    poses = []
    for j, (pelvis, foot) in enumerate(marks):
        row = dict(frame=duration*j, pelvis=dict(position=world(pelvis), yawDegrees=yaw))
        row[side+"Foot"] = dict(position=world(foot), yawDegrees=yaw)
        if pitch is not None:
            row[side+"Foot"]["pitchDegrees"] = pitch
        fixed = [-x, foot[1], foot[2]] if double else [-x, height, -.05]
        row[other+"Foot"] = dict(position=world(fixed), yawDegrees=yaw)
        poses.append(row)
    return dict(poses=poses, frames=poses[-1]["frame"]+1, characterScale=size, obstacles=crowd, layers=dict(alive=0), groundMetres=float(shift[1]))


def take(args, rule):
    with motion_rules.by(rule):
        n = args["frames"]
        stepped, _, sourced = motion_keys.walked(args, None, n)
        rot, root = solver.solve(stepped, None, n, sourced)[:2]
        return motion_around.of_request(args, dict(local_rot_mats=rot, root_positions=root), SK)


def depth(stage, side):
    points = motion_skin.all_of(side+"-foot", stage.turned, stage.xyz, stage.size)
    return -float(stage.placed.solids[0].distance(points).min())/stage.size


class Treads(unittest.TestCase):
    cases = (dict(), dict(yaw=93., size=.7, side="right", shift=(.8, .7, -.5)), dict(yaw=-38., size=1.2))

    def test_repeated_footprints_above_ground_release_between_the_poses(self):
        for options in self.cases:
            args = stair("flat", **options)
            old, new = take(args, 18), take(args, 19)
            self.assertTrue(land.drags(old))
            self.assertFalse(land.drags(new))
            frames = [row["frame"] for row in args["poses"]]
            np.testing.assert_allclose(old.xyz[frames], new.xyz[frames], atol=1.e-6)
            np.testing.assert_allclose(old.root, new.root, atol=1.e-6)

    def test_both_ways_clear_the_lip_even_after_rotation(self):
        for mode in ("down", "up"):
            for options in self.cases:
                with self.subTest(mode=mode, options=options):
                    args = stair(mode, **options)
                    before, after = take(args, 18), take(args, 19)
                    side = options.get("side", "left")
                    self.assertGreater(depth(before, side), .012)
                    self.assertLess(depth(after, side), .006)
                    np.testing.assert_allclose(before.xyz[[0, -1]], after.xyz[[0, -1]], atol=1.e-6)

    def test_backwards_descent_rolls_the_heel_without_overflexing_the_ankle(self):
        args = stair(side="right", duration=15)
        args["obstacles"] = [dict(name="shelf", kind="floor", boxMin=[-.02, .31, -.15], boxMax=[.18, .36, .42]),
                             dict(name="sill", kind="frame", boxMin=[-.20, .85, -.41], boxMax=[-.02, 1.08, .74])]
        for pose, pelvis, foot in zip(args["poses"], ([.40, .88, .04], [.44, .90, .04]), ([.12, .36, .24], [.40, 0., .18])):
            pose["pelvis"] = dict(position=pelvis, yawDegrees=-90.)
            pose["leftFoot"] = dict(position=[.36, 0., -.08], yawDegrees=-90.)
            pose["rightFoot"] = dict(position=foot, yawDegrees=-90.)
        before, after = take(args, 18), take(args, 19)
        self.assertGreater(depth(before, "right"), .012)
        self.assertLess(depth(after, "right"), .006)
        joints = motion_interaction.angles(after)
        self.assertLessEqual(joints["ankle", "right"].max(), 45.1)
        self.assertLessEqual(joints["knee", "right"].max(), 145.)
        skin = motion_skin.spots("right-leg", after.turned, after.xyz, after.size)
        self.assertGreater(after.placed.solids[1].distance(skin).min(), -.02)
        np.testing.assert_allclose(before.root, after.root, atol=1.e-6)

    def test_knee_blocker_keeps_the_previous_path_even_when_the_shoe_has_room(self):
        args = stair()
        open_path = take(args, 19)
        args["obstacles"].append(dict(name="shield", kind="frame", boxMin=[.03, .82, .545], boxMax=[.19, .92, .615]))
        before, after = take(args, 18), take(args, 19)
        shield = after.placed.solids[1]
        shoe = motion_skin.all_of("left-foot", open_path.turned, open_path.xyz, open_path.size)
        self.assertGreater(shield.distance(shoe).min(), .3)
        for stage, blocked in ((before, False), (open_path, True)):
            leg = motion_skin.spots("left-leg", stage.turned, stage.xyz, stage.size)
            self.assertEqual(shield.distance(leg).min() < -.02, blocked)
        np.testing.assert_array_equal(before.xyz, after.xyz)
        np.testing.assert_array_equal(before.turned, after.turned)

    def test_skip_obstructions_explicit_roll_unbraced_feet_and_a_clear_lip(self):
        def unchanged(args):
            before, after = take(args, 18), take(args, 19)
            np.testing.assert_array_equal(before.xyz, after.xyz)
            np.testing.assert_array_equal(before.turned, after.turned)

        for mode in ("flat", "down", "up"):
            for options in (dict(blocker=True), dict(pitch=2.), dict(double=True)):
                with self.subTest(mode=mode, options=options):
                    unchanged(stair(mode, **options))
        for mode in ("down", "up"):
            unchanged(stair(mode, edge=.08))
        for field, value in (("ghost", True), ("kind", "panel")):
            args = stair("flat")
            args["obstacles"][0][field] = value
            unchanged(args)
        args = stair()
        args["poses"].insert(1, dict(frame=10, support=["left-foot@platform"], spine=dict(leanDegrees=5.)))
        unchanged(args)
        args = stair()
        args["poses"][0]["leftFoot"]["pivot"] = "heel"
        unchanged(args)

    def test_two_bracing_hands_keep_the_whole_take_including_arm_positions(self):
        args = stair()
        for pose in args["poses"]:
            pose["leftHand"] = dict(position=[.35, 1.30, .35])
            pose["rightHand"] = dict(position=[-.35, 1.30, .35])
        args["contacts"] = [dict(joint="left-hand", startFrame=0, endFrame=14),
                            dict(joint="right-hand", startFrame=8, endFrame=21)]
        before, after = take(args, 18), take(args, 19)
        np.testing.assert_array_equal(before.xyz, after.xyz)
        np.testing.assert_array_equal(before.turned, after.turned)
        # Adjacent half-open windows never fix both hands in the same frame.
        args["contacts"][0]["endFrame"] = 8
        self.assertLess(depth(take(args, 19), "left"), .006)

    def test_a_held_foot_stays_fixed(self):
        args = stair("flat")
        args["contacts"] = [dict(joint="left-foot", startFrame=0, endFrame=args["frames"])]
        before, after = take(args, 18), take(args, 19)
        np.testing.assert_array_equal(before.xyz, after.xyz)


if __name__ == "__main__":
    unittest.main()
