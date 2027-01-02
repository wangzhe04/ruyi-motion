"""Walking as a person does it, measured on the delivered file: planted feet, rolling heels, swinging arms, real metres."""
import copy
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import motion_keys
import motion_keys_solve as solver
import motion_steps
from test_motion_keys import LEG, SK, KeyTests, rotation_steps

BOTH = ["left-foot@ground", "right-foot@ground"]
ENDS = dict(both=BOTH, left=BOTH[:1], right=BOTH[1:])


def pose(frame, x=0., z=0., yaw=0., end="both", **more):
    place = dict(position=[x, 1., z]) if yaw is None else dict(position=[x, 1., z], yawDegrees=yaw)
    return dict(dict(frame=frame, pelvis=place, support=ENDS[end]), **more)


def slip(tracks, side):
    """Furthest way in metres that the best holding point of a standing foot travels within one frame."""
    ankle, toe = LEG[side][2], solver.SIDES[side]["toe"]
    x, r = tracks["posed_joints"], tracks["global_rot_mats"]
    marks = np.stack([x[:, ankle]+solver.apply(r[:, ankle], mark) for mark in solver.SOLE]
                     + [x[:, toe]+solver.apply(r[:, toe], solver.TOE)], axis=1)
    down = marks[..., 1] < .004
    way = np.where(down[1:] & down[:-1], np.linalg.norm(np.diff(marks[..., [0, 2]], axis=0), axis=-1), 9.).min(axis=1)
    return float(way[way < 9.].max())


def spread(tracks, side, frame):
    """How far the knee stands outside the straight line from hip to ankle, in metres."""
    hip, mid, ankle = (tracks["posed_joints"][frame, j, 0] for j in LEG[side])
    return float(solver.SIDES[side]["sign"]*(mid-(hip+ankle)/2))


def heading(tracks, joint):
    """Degrees from +Z to +X, counted on through full turns."""
    ahead = tracks["global_rot_mats"][:, joint, :, 2]
    return np.degrees(np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 2])))


def knee(tracks, side):
    """Degrees this knee is bent."""
    hip, mid, ankle = (tracks["posed_joints"][:, j] for j in LEG[side])
    a, b = mid-hip, ankle-mid
    return np.degrees(np.arccos(np.clip((a*b).sum(axis=1)/np.linalg.norm(a, axis=1)/np.linalg.norm(b, axis=1), -1., 1.)))


def tilt(tracks, side):
    """Degrees the sole of this foot is tipped. + has the heel up."""
    return np.degrees(np.arcsin(-tracks["global_rot_mats"][:, LEG[side][2], 1, 2]))


class WalkTests(KeyTests):
    def clean(self, result, tracks, timing=None):
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        expected = []
        if timing:
            seconds, start, end = timing
            expected.append(f"People usually take {seconds:.1f} seconds to walk from rest to rest between frames {start} and {end}.")
        self.assertEqual(keys["warnings"], expected)
        self.assertEqual({row["toleranceMetres"] for row in keys["contacts"]}, {motion_keys.PIN})
        for side in LEG:
            self.assertLess(slip(tracks, side), .001)

    def test_feet_are_those_of_the_skeleton(self):
        rest = np.asarray(SK.neutral_joints.tolist(), float)
        for side, ids in LEG.items():
            toe = rest[solver.SIDES[side]["toe"]]-rest[ids[2]]
            self.assertAlmostEqual(toe[2], motion_steps.TOE_AHEAD, delta=.001)
            self.assertAlmostEqual(toe[1]+solver.ANKLE, motion_steps.TOE_UP, delta=.001)
        self.assertEqual((motion_steps.ANKLE, motion_steps.HEEL), (solver.ANKLE, -solver.SOLE[0][2]))

    def test_ordinary_walks_pass_and_stand_still_where_they_stand(self):
        for end in ENDS:
            for far, speed in ((1., .7), (1.5, 1.), (2., 1.), (2.5, .7), (4., 1.2)):
                with self.subTest(end=end, metres=far, speed=speed):
                    frames = round(far/speed*30)
                    result, _, tracks = self.author(poses=[pose(0, move="walk"), pose(frames, z=far, end=end)])
                    # Of the two-foot arrivals only 2.5 m in 107 frames is above
                    # the fifth percentile of recorded rest-to-rest times (75.955%).
                    timing = (1.15+1.25*far, 0, frames) if end == "both" and far != 2.5 else None
                    self.clean(result, tracks, timing)
                    height = tracks["root_positions"][:, 1]
                    self.assertTrue(.009 < height[0]-height.min() < .05, height[0]-height.min())
                    # It walks upright: recorded people bend the straighter knee by 6 to 22 degrees in the middle.
                    self.assertLess(np.median(np.minimum(*(knee(tracks, side) for side in LEG))), 24.)
                    if end != "both":
                        free = solver.points(tracks, SK, motion_steps.OTHER[end]+"-foot")[-1]
                        # The free foot has not arrived. It waits behind on its toes.
                        self.assertLess(free[2], far-.15)
                        self.assertGreater(tilt(tracks, motion_steps.OTHER[end])[-1], 10.)

    def test_curves_and_turns_that_walk_on_pass(self):
        a = math.radians(90)
        for name, poses in (("into the way", [pose(0, move="walk"), pose(80, 1.6, 1.6, 90.)]),
                            ("turn, then walk", [pose(0, move="turn"), pose(39, yaw=90., move="walk"), pose(110, 2.2, yaw=90.)]),
                            ("three poses", [pose(0, move="walk"), dict(frame=40, move="walk", pelvis=dict(
                                position=[1.6*(1-math.cos(a/2)), 1., 1.6*math.sin(a/2)], yawDegrees=45.)),
                                pose(80, 1.6, 1.6, 90.)])):
            with self.subTest(name):
                result, _, tracks = self.author(poses=poses)
                self.clean(result, tracks, (3.9, 39, 110) if name == "turn, then walk" else None)
                for side in LEG:
                    self.assertLess(rotation_steps(tracks["global_rot_mats"][:, [LEG[side][2]]]).max(), 22.)

    def test_a_walk_reads_like_a_person(self):
        result, _, tracks = self.author(poses=[pose(0, move="walk"), pose(110, z=4.)])
        self.clean(result, tracks, (6.15, 0, 110))
        steps = [(row["foot"], row["frame"]) for row in result["keys"]["steps"]]
        self.assertEqual(len({side for side, _ in steps[::2]} | {side for side, _ in steps[1::2]}), 2)
        self.assertTrue(all(a[0] != b[0] for a, b in zip(steps, steps[1:])))
        foot = {side: solver.points(tracks, SK, side+"-foot") for side in LEG}
        hand = {side: solver.points(tracks, SK, side+"-hand")-tracks["root_positions"] for side in LEG}
        # At speed: 100 to 125 steps a minute, 0.5 to 0.78 m each.
        for (side, a), (other, b) in list(zip(steps, steps[1:]))[1:-1]:
            self.assertTrue(14 <= b-a <= 18, b-a)
            self.assertTrue(.5 < foot[other][b, 2]-foot[side][a, 2] < .78)
        for side, land in steps[1:-1]:
            other, pitch, trail = motion_steps.OTHER[side], tilt(tracks, side), tilt(tracks, motion_steps.OTHER[side])
            # The heel strikes first. The foot behind is on its toes by then, and leaves the floor soon after.
            self.assertLess(pitch[land], -10.)
            self.assertLess(abs(pitch[land+3]), 2.)
            self.assertGreater(trail[land], 12.)
            self.assertGreater(trail[land:land+6].max(), 40.)
            self.assertLess(np.flatnonzero(foot[other][land:, 2] > foot[other][land, 2]+.12)[0], 11)
            # Arms go against the legs.
            self.assertGreater(hand[other][land, 2]-hand[side][land, 2], .25)
        pelvis = tracks["root_positions"]
        self.assertLess(np.abs(np.diff(pelvis[:, 1], 2)).max(), .004)
        for (_, a), (_, b) in list(zip(steps, steps[1:]))[1:-2]:
            # Lowest just after a landing, highest over the standing leg.
            self.assertGreater(pelvis[a+5:b-2, 1].max()-pelvis[a:a+4, 1].min(), .015)
        self.assertTrue((np.diff(pelvis[:, 2]) > -1e-4).all())

    def test_backwards_the_toes_land_first_and_the_front_foot_leaves_by_its_heel(self):
        result, _, tracks = self.author(poses=[pose(0, move="walk"), pose(50, z=-1.)])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        steps = result["keys"]["steps"]
        self.assertGreaterEqual(len(steps), 3)
        for row in steps[:-1]:
            self.assertGreater(tilt(tracks, row["foot"])[row["frame"]], 4.)
        for row in steps[1:]:
            # While its foot goes back, it was the front one until then.
            start = max(r["frame"] for r in steps if r["frame"] < row["frame"])
            self.assertLess(tilt(tracks, row["foot"])[start:row["frame"]-4].min(), -4.)
            foot = solver.points(tracks, SK, row["foot"]+"-foot")
            self.assertLess(foot[row["frame"], 2], foot[start, 2])
        for side in LEG:
            self.assertLess(slip(tracks, side), .006)

    def test_feet_turn_as_far_as_the_body(self):
        for start, end, frames in ((0., 270., 90), (0., 200., 70), (0., -270., 90), (350., 10., 20)):
            with self.subTest(start=start, end=end):
                result, _, tracks = self.author(poses=[pose(0, yaw=start, move="turn"), pose(frames, yaw=end)])
                self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
                body = heading(tracks, 0)
                turned = body[-1]-body[0]
                self.assertAlmostEqual(turned, 20. if start else end, delta=.1)
                for side in LEG:
                    foot = heading(tracks, LEG[side][2])
                    self.assertLess(abs(foot[-1]-foot[0]-turned), 11.)
                    self.assertLess(np.abs(heading(tracks, 0)-foot).max(), 95.)

    def test_a_heading_that_is_left_out_stays_as_it_was(self):
        result, _, tracks = self.author(poses=[pose(0, yaw=90., move="walk"), pose(75, x=2., yaw=None)])
        self.clean(result, tracks, (3.65, 0, 75))
        for joint in (0, LEG["left"][2], LEG["right"][2]):
            self.assertAlmostEqual(heading(tracks, joint)[-1], 90., delta=6.)

    def test_feet_stay_where_they_were_put_until_they_step(self):
        result, _, tracks = self.author(poses=[
            pose(0, leftFoot=dict(position=[.12, 0., .08], yawDegrees=12.),
                 rightFoot=dict(position=[-.1, 0., -.08], yawDegrees=-8.)),
            pose(20, z=.02, move="walk"), pose(85, z=2.)])
        self.clean(result, tracks, (3.625, 20, 85))
        first = {side: min(row["frame"] for row in result["keys"]["steps"] if row["foot"] == side) for side in LEG}
        self.assertGreater(abs(first["left"]-first["right"]), 7)
        for side in LEG:
            foot = solver.points(tracks, SK, side+"-foot")
            self.assertLess(np.linalg.norm(foot[:21]-foot[0], axis=1).max(), .001)
        # Nothing before the walk names a foot that only the first pose placed. It still starts from there.
        example = json.loads(Path(__file__).with_name("guide").joinpath("examples/exit-driver-seat-car.json").read_text("utf8"))
        import motion_kit
        request = motion_kit.expand(copy.deepcopy(example["request"]))
        # Only the steps are looked at here.
        request.pop("obstacles")
        _, _, before = self.author(**copy.deepcopy(request))
        # The example walks off at its end. Another walk takes over where that one starts.
        leaves = next(i for i, row in enumerate(request["poses"]) if row.get("move") == "walk")
        del request["poses"][leaves+1:]
        end = request["poses"][-1]
        request.pop("frames", None)
        end["move"], a = "walk", math.radians(end["pelvis"]["yawDegrees"])
        x, _, z = end["pelvis"]["position"]
        request["poses"].append(pose(end["frame"]+70, x+2*math.sin(a), z+2*math.cos(a), end["pelvis"]["yawDegrees"]))
        result, _, after = self.author(**request)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertGreater(min(row["frame"] for row in result["keys"]["steps"] if row["frame"] > end["frame"]), end["frame"]+8)
        for side in LEG:
            old, new = (solver.points(t, SK, side+"-foot")[end["frame"]] for t in (before, after))
            self.assertLess(np.linalg.norm(old-new), .002)

    def test_knees_open_after_a_walk_while_the_feet_stay(self):
        stance = lambda out: {side+"Foot": dict(position=[sign*.36, 0., 1.], swivelDegrees=out)  # noqa: E731
                              for side, sign in (("left", 1), ("right", -1))}
        squat = dict(pelvis=dict(position=[0., .5, 1.], yawDegrees=0.), support=BOTH)
        result, _, tracks = self.author(poses=[
            pose(0, move="walk"), pose(45, z=1., **stance(0)), dict(frame=70, **squat, **stance(40)), dict(frame=90, **squat, **stance(40))])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        for side in LEG:
            self.assertLess(abs(spread(tracks, side, 45)), .04)
            self.assertGreater(spread(tracks, side, 80), .12)
            standing = solver.points(tracks, SK, side+"-foot")[50:]
            self.assertLess(np.ptp(standing, axis=0).max(), .003)

    def test_a_move_on_the_pose_of_arrival_is_explained(self):
        result, _, _ = self.author(poses=[pose(0), pose(90, z=3., move="walk"), pose(110, z=3.)])
        self.assertTrue(any("Put move=walk on frame 0" in note for note in result["keys"]["warnings"]), result["keys"]["warnings"])
        result, _, _ = self.author(poses=[pose(0, move="walk"), pose(90, z=3., move="turn"), pose(140, z=3., yaw=90.)])
        self.assertFalse(any("Put move=" in note for note in result["keys"]["warnings"]), result["keys"]["warnings"])

    def test_a_journey_without_time_is_told_so_and_still_arrives(self):
        for frames, far in ((1, .4), (2, .4), (4, 1.2), (6, .3), (9, 2.)):
            for end in ENDS:
                with self.subTest(frames=frames, metres=far, end=end):
                    result, data, tracks = self.author(poses=[pose(0, move="walk"), pose(frames, z=far, end=end)])
                    self.assertRegex(" ".join(result["keys"]["warnings"]), r"steps do not fit .* Give it about \d+ frames")
                    self.assertAlmostEqual(tracks["root_positions"][-1, 2], far, places=3)
                    if end != "both":
                        self.assertLess(abs(solver.points(tracks, SK, end+"-foot")[-1, 2]-far), .1)

    def test_walking_is_not_called_monotonous(self):
        result, _, _ = self.author(poses=[pose(0, move="walk"), pose(150, z=4.6)])
        self.assertFalse([text for text in result["keys"]["warnings"] if "rhythm" in text])


def seen(tracks, args, air=()):
    """What a viewer notices: how far the pelvis sinks below its poses, the fastest joint and the fastest foot."""
    height, frames = tracks["root_positions"][:, 1], [row["frame"] for row in args["poses"]]
    sunk = np.interp(np.arange(len(height)), frames, [row["pelvis"]["position"][1] for row in args["poses"]])-height
    for a, b in air:
        sunk[a:b+1] = 0.
    return dict(sunk=float(sunk.max()), joint=float(rotation_steps(tracks["local_rot_mats"][:, solver.BODY]).max()),
                foot=max(float(np.linalg.norm(np.diff(solver.points(tracks, SK, side+"-foot"), axis=0), axis=1).max()) for side in LEG))


class ReviewTests(KeyTests):
    """Findings of the independent review of the planned steps. Each is judged by what is seen, not by `passed` alone."""

    def walked(self, *poses, upright=.06, joint=40., foot=.25, **more):
        args = dict(poses=list(poses), **more)
        result, data, tracks = self.author(**copy.deepcopy(args))
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertTrue(motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])
        look = seen(tracks, args, [(row["startFrame"], row["endFrame"]) for row in more.get("ballistic", ())])
        self.assertLess(look["sunk"], upright)
        self.assertLess(look["joint"], joint)
        self.assertLess(look["foot"], foot)
        for row in args["poses"]:
            self.assertAlmostEqual(tracks["root_positions"][row["frame"], 1], row["pelvis"]["position"][1], delta=.04)
        return result["keys"], tracks

    def test_there_and_back_stops_and_stays_upright(self):
        for name, poses in (("a little back", (pose(0, move="walk"), pose(50, z=1.5, move="walk"), pose(80, z=1.1))),
                            ("further back", (pose(0, move="walk"), pose(60, z=2., move="walk"), pose(95, z=1.4))),
                            ("turned home", (pose(0, move="walk"), pose(60, z=2., move="walk"), pose(150, z=0., yaw=180.))),
                            ("drifts at the turn", (pose(0, move="walk"), pose(60, z=2., move="walk"), pose(90, z=2.05, move="walk"),
                                                    pose(135, z=1.2))),
                            ("drifts back", (pose(0, move="walk"), pose(50, z=1.5, move="walk"), pose(58, z=1.45, move="walk"),
                                             pose(66, z=1.4, move="walk"), pose(90, z=1.)))):
            with self.subTest(name):
                keys, tracks = self.walked(*poses)
                turn = poses[1]["frame"]
                # Both feet stand where the way turns, and nobody walks on past it.
                for side in LEG:
                    foot = solver.points(tracks, SK, side+"-foot")
                    self.assertLess(np.linalg.norm(foot[turn+1]-foot[turn]), .002)
                    self.assertAlmostEqual(foot[turn, 2], poses[1]["pelvis"]["position"][2], delta=.02)
                self.assertFalse([text for text in keys["warnings"] if "in one step" in text or "m/s" in text], keys["warnings"])

    def test_walking_on_sideways_stops_between(self):
        _, tracks = self.walked(pose(0, move="walk"), pose(50, z=1.5, move="walk"), pose(120, x=1., z=1.5))
        for side in LEG:
            foot = solver.points(tracks, SK, side+"-foot")
            self.assertLess(np.linalg.norm(foot[51]-foot[50]), .002)

    def test_a_foot_on_its_toes_goes_back_without_scraping(self):
        _, tracks = self.walked(pose(0, move="walk"), pose(50, z=1.5, end="left", move="walk"), pose(90, z=.8))
        for side in LEG:
            self.assertLess(slip(tracks, side), .003)

    def test_turning_round_at_the_end_whips_no_leg(self):
        for frames, far in ((80, 2.), (66, 2.), (118, 4.)):
            with self.subTest(frames=frames, metres=far):
                self.walked(pose(0, move="walk"), pose(frames, z=far, yaw=180.), joint=32., upright=solver.MAX_DROP)

    def test_a_turn_at_either_end_of_a_walk_takes_no_leg_through_the_other(self):
        import motion_readback
        for name, a, b, frames in (("a quarter at the end", (0., 0.), (4., 90.), 118), ("the other way", (0., 0.), (4., -90.), 118), ("half round first", (0., 180.), (4., 0.), 118),
                                   ("a third", (0., 0.), (3., 120.), 100)):
            with self.subTest(name):
                poses = [pose(0, z=a[0], yaw=a[1], move="walk"), pose(frames, z=b[0], yaw=b[1])]
                keys, tracks = self.walked(*poses, joint=45., upright=solver.MAX_DROP)
                self.assertEqual(motion_readback.legs_through(tracks, SK), [])
                self.assertFalse([w for w in keys["warnings"] if "sideways" in w or "passes through" in w], keys["warnings"])

    def test_a_turn_without_the_time_for_it_says_how_long_it_takes(self):
        result = self.author(poses=[pose(0, move="walk"), pose(56, z=2., yaw=180.)])[0]
        self.assertFalse(result["keys"]["passed"])
        told = " ".join(result["keys"]["warnings"])
        self.assertRegex(told, r"One knee passes through the other between frames 0 and 56, .* Give both about 7\d frames\.")

    def legs(self, tracks):
        """Least distance between the middle lines of the two lower legs with their feet."""
        u, lines = np.linspace(0, 1, 15)[:, None], []
        for side in LEG:
            x = tracks["posed_joints"]
            mid, ankle, toe = x[:, LEG[side][1]], x[:, LEG[side][2]], x[:, solver.SIDES[side]["toe"]]
            tip = toe+.5*(toe-ankle)
            lines.append(np.concatenate([mid[:, None]+(ankle-mid)[:, None]*u, ankle[:, None]+(tip-ankle)[:, None]*u], axis=1))
        return float(np.linalg.norm(lines[0][:, :, None]-lines[1][:, None], axis=-1).min())

    def test_turning_feet_do_not_pass_through_each_other(self):
        for yaw, frames in ((90, 30), (120, 45), (135, 45), (180, 60), (270, 90)):
            for way in (1, -1):
                for end in ENDS:
                    with self.subTest(yaw=way*yaw, end=end):
                        _, tracks = self.walked(pose(0, move="turn"), pose(frames, yaw=way*yaw, end=end))
                        self.assertGreater(self.legs(tracks), .075)

    def test_walks_that_turn_keep_their_legs_apart(self):
        for name, poses in (("away to the side", (pose(0, move="walk"), pose(80, x=1.5, yaw=90.))),
                            ("round at the end", (pose(0, move="walk"), pose(90, z=2., yaw=180.))),
                            ("a corner", (pose(0, move="walk"), pose(50, z=1.5, move="walk"), pose(100, 1.5, 1.5, 90.))),
                            ("turn, then walk", (pose(0, move="turn"), pose(60, yaw=180., move="walk"), pose(115, z=-1.5, yaw=180.)))):
            with self.subTest(name):
                keys, tracks = self.walked(*poses, upright=solver.MAX_DROP)
                self.assertGreater(self.legs(tracks), .06)
                self.assertFalse([text for text in keys["warnings"] if "passes through" in text])

    def test_legs_that_have_to_cross_are_told(self):
        crossing = lambda result: [text for text in result["keys"]["warnings"] if "passes through the other" in text]  # noqa: E731
        result, _, tracks = self.author(poses=[pose(0, move="walk"), pose(50, 1.06, -1.06, 135.)])
        self.assertLess(self.legs(tracks), .04)
        self.assertTrue(crossing(result))
        # With the time for it the body turns first and then walks, and nothing crosses.
        result, _, tracks = self.author(poses=[pose(0, move="walk"), pose(85, 1.06, -1.06, 135.)])
        self.assertGreater(self.legs(tracks), .04)
        self.assertEqual(crossing(result), [])

    def test_a_turn_back_on_the_spot_stops_between(self):
        _, tracks = self.walked(pose(0, move="turn"), pose(40, yaw=90., move="turn"), pose(80, yaw=0.))
        for side in LEG:
            self.assertAlmostEqual(heading(tracks, LEG[side][2])[40], 90., delta=8.)

    def test_uneven_stretches_get_even_steps(self):
        for poses in ((pose(0, move="walk"), pose(70, z=1.2, move="walk"), pose(110, z=3.2)),
                      (pose(0, move="walk"), pose(45, z=1.6, move="walk"), pose(120, z=2.8))):
            with self.subTest(frames=poses[1]["frame"]):
                keys, tracks = self.walked(*poses)
                falls = [solver.points(tracks, SK, row["foot"]+"-foot")[row["frame"], 2] for row in keys["steps"]]
                self.assertLess(np.diff([0., *falls]).max(), motion_steps.STRIDE)
        # Around a corner the curve and its progress differ most. No step takes more than its share of the way.
        keys, tracks = self.walked(pose(0, move="walk"), pose(50, z=1.5, move="walk"), pose(100, 1.5, 1.5, 90.))
        way = np.r_[0., np.cumsum(np.linalg.norm(np.diff(tracks["root_positions"][:, [0, 2]], axis=0), axis=1))]
        self.assertLess(np.diff(way[[0, *(row["frame"] for row in keys["steps"])]]).max(), .6)

    def test_feet_that_stand_too_far_away_are_no_pass(self):
        place = lambda x, z: dict(position=[x, 0., z])  # noqa: E731
        for name, left, right in (("both ahead", 2.5, 2.5), ("wide stride", 2.45, 1.55)):
            with self.subTest(name):
                args = dict(poses=[pose(0, move="walk"), pose(60, z=2., leftFoot=place(.1, left), rightFoot=place(-.1, right))])
                result, data, tracks = self.author(**args)
                keys = result["keys"]
                self.assertFalse(keys["passed"])
                self.assertFalse(motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])
                self.assertLess(seen(tracks, args)["sunk"], solver.MAX_DROP+.005)
                self.assertGreater(keys["pelvisLoweredMetres"], .07)
                self.assertTrue(any("sinks" in text for text in keys["warnings"]), keys["warnings"])

    def test_what_the_walk_takes_still_counts_after_it(self):
        place = lambda x, z: dict(position=[x, 0., z])  # noqa: E731
        args = dict(poses=[pose(0, move="walk"), pose(60, z=2., leftFoot=place(.1, 2.3), rightFoot=place(-.1, 1.7)), pose(76, z=2.)])
        result, _, tracks = self.author(**args)
        sunk = 1.-tracks["root_positions"][:, 1]
        self.assertLess(sunk.max(), solver.MAX_DROP+.002)
        self.assertGreater(sunk[61:70].min(), .02)
        self.assertAlmostEqual(result["keys"]["pelvisLoweredMetres"], sunk.max(), delta=.004)

    def test_the_report_counts_what_the_steps_take(self):
        keys, tracks = self.walked(pose(0, move="walk"), pose(60, z=2.))
        self.assertAlmostEqual(keys["pelvisLoweredMetres"], 1.008-tracks["root_positions"][:, 1].min(), delta=.004)

    def test_a_walk_after_a_flight_starts_where_it_landed(self):
        air = [dict(startFrame=10, endFrame=22)]
        low = lambda frame, **more: dict(pose(frame, **more), pelvis=dict(position=[0., .85, more.get("z", 0.)], yawDegrees=more.get("yaw", 0.)))  # noqa: E731
        for name, poses, flights in (
                ("stand between", (pose(0), low(10), low(22, z=.8), pose(34, z=.8, move="walk"), pose(94, z=2.8)), air),
                ("straight on", (pose(0), low(10), low(22, z=.8, move="walk"), pose(84, z=2.8)), air),
                ("twice", (pose(0), low(10), low(22, z=.8), low(30, z=.8), low(42, z=1.6), pose(54, z=1.6, move="walk"),
                           pose(114, z=3.6)), [*air, dict(startFrame=30, endFrame=42)])):
            with self.subTest(name):
                # The take-off and the landing are quicker than any step.
                keys, tracks = self.walked(*poses, ballistic=flights, joint=45., foot=.32, upright=.09)
                start = next(row for row in poses if "move" in row)
                for side in LEG:
                    foot = solver.points(tracks, SK, side+"-foot")[start["frame"]]
                    self.assertAlmostEqual(foot[2], start["pelvis"]["position"][2], delta=.06)
                    self.assertAlmostEqual(foot[1], 0., delta=.005)

    def test_feet_turn_with_the_body_in_the_air(self):
        low = lambda frame, z, yaw, **more: dict(pose(frame, **more), pelvis=dict(position=[0., .85, z], yawDegrees=yaw))  # noqa: E731
        poses = (pose(0, leftFoot=dict(position=[.1, 0., .2]), rightFoot=dict(position=[-.1, 0., -.2])), low(10, 0., 0.),
                 low(24, .5, 180.), pose(36, z=.5, yaw=180., move="walk"), pose(96, z=-1.5, yaw=180.))
        _, tracks = self.walked(*poses, ballistic=[dict(startFrame=10, endFrame=24)], joint=90., foot=.4, upright=.09)
        left, right = (solver.points(tracks, SK, side+"-foot")[36] for side in LEG)
        # The left foot stood ahead. Half a turn later ahead is the other way.
        self.assertLess(left[2], right[2]-.3)
        self.assertLess(left[0], right[0])

    def test_a_walk_after_any_other_way_to_travel_starts_under_the_body(self):
        for move in ("run", "slide", "ride", "jump", "fall"):
            with self.subTest(move):
                args = dict(poses=[pose(0, move=move), pose(30, z=1.5, move="walk"), pose(90, z=3.5)])
                result, _, tracks = self.author(**args)
                after = {k: v[30:] for k, v in tracks.items()}
                self.assertLess(1.-after["root_positions"][:, 1].min(), .06)
                self.assertLess(rotation_steps(after["local_rot_mats"][:, solver.BODY]).max(), 40.)
                for side in LEG:
                    self.assertAlmostEqual(solver.points(after, SK, side+"-foot")[0, 2], 1.5, delta=.06)

    def test_a_contact_inside_the_steps_never_tears_the_foot_away(self):
        walk = [pose(0, move="walk"), pose(60, z=2.), pose(90, z=2.1)]
        for joint, start, end in (("left", 50, 91), ("left", 55, 91), ("left", 40, 91), ("right", 20, 40), ("right", 0, 30), ("left", 0, 91)):
            with self.subTest(joint=joint, start=start, end=end):
                # Fix the first support so the two late contacts cannot be met by starting on the other foot.
                poses = [pose(0, move="walk", end="left"), *walk[1:]] if start in (50, 55) else walk
                args = dict(poses=poses, contacts=[dict(joint=joint+"-foot", startFrame=start, endFrame=end)])
                result, data, tracks = self.author(**copy.deepcopy(args))
                look = seen(tracks, args)
                self.assertLess(look["foot"], .25)
                self.assertLess(look["joint"], 40.)
                self.assertFalse(result["keys"]["passed"])
                self.assertFalse(motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])
                note = " ".join(result["keys"]["warnings"])
                if start and end > 60:
                    self.assertIn(f"Start the {joint}-foot contact at frame 60", note)
                elif not start:
                    self.assertRegex(note, rf"End the {joint}-foot contact by frame \d+")
                if start == 40:
                    row = next(row for row in result["keys"]["contacts"] if row["declared"] == "contact")
                    self.assertAlmostEqual(row["anchor"][2], 2., delta=.01)
        # Over two walks the foot stands still before, between and after them.
        args = dict(poses=[pose(0), pose(10, move="walk"), pose(50, z=1.), pose(80, z=1., move="walk"), pose(120, z=2.), pose(140, z=2.)],
                    contacts=[dict(joint="left-foot", startFrame=0, endFrame=141)])
        result, _, tracks = self.author(**copy.deepcopy(args))
        self.assertFalse(result["keys"]["passed"])
        self.assertLess(seen(tracks, args)["foot"], .25)
        foot = solver.points(tracks, SK, "left-foot")
        for a, b in ((0, 10), (50, 80), (120, 140)):
            self.assertLess(np.ptp(foot[a:b+1], axis=0).max(), .003)
        # Nobody is told to start a contact that would be over at once.
        for end, told in ((61, "Leave the contact out"), (64, "Start the left-foot contact at frame 60")):
            result, _, _ = self.author(poses=walk, contacts=[dict(joint="left-foot", startFrame=30, endFrame=end)])
            self.assertIn(told, " ".join(result["keys"]["warnings"]))
        # The tolerance is in metres of the scene, the steps are in those of the reference.
        rise = dict(feet=dict(left=[[0., 0., .15*t/40, 0., 0.] for t in range(41)]))
        held = dict(contacts=[dict(joint="left-foot", startFrame=0, endFrame=41, toleranceMetres=.1)])
        self.assertEqual(len(motion_steps._held(held, rise, "left", 0, 40)), 1)
        self.assertEqual(motion_steps._held(dict(held, characterScale=.4), rise, "left", 0, 40), [])
        # A contact that fits the steps says nothing: up to the first lift, and from the arrival on.
        args = dict(poses=[pose(0), pose(20, move="walk"), pose(80, z=2.), pose(110, z=2.1)], contacts=[
            dict(joint="left-foot", startFrame=0, endFrame=21), dict(joint="right-foot", startFrame=0, endFrame=21),
            dict(joint="left-foot", startFrame=80, endFrame=111), dict(joint="right-foot", startFrame=80, endFrame=111)])
        result, _, _ = self.author(**args)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertFalse([text for text in result["keys"]["warnings"] if "contact" in text])

    def test_a_foot_rides_on_what_it_stepped_on(self):
        belt = dict(name="belt", origin=[0., 0., 2.], keys=[dict(frame=f, position=[0., 0., z]) for f, z in ((0, 2.), (60, 2.), (90, 2.6))])
        on = lambda side, start: dict(joint=side+"-foot", object="belt", startFrame=start, endFrame=91)  # noqa: E731
        _, tracks = self.walked(pose(0, move="walk"), pose(60, z=2.), pose(90, z=2.6), objects=[belt], contacts=[on("left", 58), on("right", 60)])
        for side in LEG:
            self.assertAlmostEqual(solver.points(tracks, SK, side+"-foot")[90, 2], 2.6, delta=.01)

    def test_move_is_only_asked_for_where_it_helps(self):
        def asked(poses, **more):
            return [text for text in self.author(poses=poses, **more)[0]["keys"]["warnings"] if "Put move=" in text]
        low = lambda frame, z, **more: dict(pose(frame, **more), pelvis=dict(position=[0., .85, z], yawDegrees=0.))  # noqa: E731
        self.assertFalse(asked([pose(0), low(10, 0.), low(22, .8, move="walk"), pose(84, z=2.8)], ballistic=[dict(startFrame=10, endFrame=22)]))
        name, _, p = self.walk(120)
        at = lambda f, **more: dict(frame=f, pelvis=dict(position=[float(v) for v in p[f]]), **more)  # noqa: E731
        self.assertFalse(asked([at(20), at(70, move="turn"), dict(at(100), pelvis=dict(position=[float(v) for v in p[100]], yawDegrees=40.))], base=dict(source=name)))
        # A short hop on a long way does not replace the steps.
        self.assertTrue(asked([pose(0), pose(90, z=3., move="walk"), pose(150, z=5.)], ballistic=[dict(startFrame=60, endFrame=70)]))
        # The second stretch needs its own move. It is asked for as well, not to be moved.
        self.assertIn("frame 60 keeps its own", asked([pose(0), pose(60, z=2., move="walk"), pose(120, z=4.)])[0])
        self.assertNotIn("keeps", asked([pose(0), pose(90, z=3., move="walk"), pose(110, z=3.)])[0])

    def test_a_pose_in_between_chooses_the_standing_foot(self):
        for side in LEG:
            with self.subTest(side):
                keys, tracks = self.walked(pose(0, move="walk"), pose(45, z=1.4, end=side, move="walk"), pose(90, z=2.8))
                landed = [row["foot"] for row in keys["steps"] if row["frame"] <= 45]
                self.assertEqual(landed[-1], side)
                foot = solver.points(tracks, SK, side+"-foot")
                self.assertLess(np.linalg.norm(foot[46]-foot[45]), .012)
                self.assertEqual(keys["poses"][1]["support"], ENDS[side])

    def test_a_side_step_never_lifts_the_only_standing_foot(self):
        for start in LEG:
            for way in (1.2, -1.2):
                with self.subTest(start=start, way=way):
                    keys, _ = self.walked(pose(0, end=start, move="walk"), pose(80, x=way))
                    self.assertEqual(keys["steps"][0]["foot"], motion_steps.OTHER[start])

    def test_the_engine_does_not_complain_about_its_own_steps(self):
        for size in (1., 2.5):
            place = lambda z: dict(position=[0., size, z*size], yawDegrees=0.)  # noqa: E731
            for far, frames in ((4., 80), (6., 120), (3., 66)):
                result, _, _ = self.author(characterScale=size, poses=[
                    dict(pose(0, move="walk"), pelvis=place(0.)), dict(pose(frames), pelvis=place(far))])
                self.assertFalse([text for text in result["keys"]["warnings"] if "in one step" in text], (size, far))

    def test_a_first_pose_without_legs_still_stands_on_the_floor(self):
        self.author(poses=[pose(0), pose(40, leftHand=dict(position=[.3, 1.2, .4]))])
        (self.home/"inbox"/"arm.npz").write_bytes((self.home/"jobs"/f"{1:032x}"/"motion.npz").read_bytes())
        arm = dict(source="inbox/arm.npz", frame=40, bodyPart="left-arm")
        for poses in ([pose(0, pose=arm, move="walk"), pose(60, z=2.)], [pose(0, x=1., z=1., yaw=90., pose=arm), pose(30, x=1., z=1., yaw=90.)]):
            result, _, tracks = self.author(poses=poses)
            self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
            self.assertGreater(result["keys"]["minFootHeightMetres"], -.002)
            for side in LEG:
                foot = solver.points(tracks, SK, side+"-foot")[0]
                self.assertLess(np.hypot(*(foot-poses[0]["pelvis"]["position"])[[0, 2]]), .13)

    def test_a_real_detour_excuses_no_other_way(self):
        """The frames are right, but the delivered arm does something else in them."""
        import torch
        from compose import derive
        args = dict(poses=[dict(frame=0), dict(frame=46, rightHand=dict(position=[-.156, .741, 1.81])),
                           dict(frame=57, pose=dict(preset="seated"))])
        result, data, _ = self.author(**args)
        row = result["keys"]["detours"][0]
        a, b = row["startFrame"], row["endFrame"]
        base, _ = solver.read_base(args)
        stepped, notes, sourced = motion_keys.walked(args, base, 58)
        for degrees in (0., 12.):
            r = data["local_rot_mats"].astype(float)
            bump = degrees*np.sin(np.pi*(np.arange(a, b)-a+1)/(b-a+1))
            r[a:b, 40] = r[a:b, 40] @ solver.matrix(np.outer(np.radians(bump), [0., 0., 1.]))
            file = {k: v.numpy() for k, v in derive(r, data["root_positions"].astype(float), SK, 0., torch.float32).items()}
            file["foot_contacts"] = data["foot_contacts"]
            keys = motion_keys.assess(args, stepped, notes, file, SK, base, sourced, [row])
            self.assertEqual("detours" in keys, not degrees)

    def test_a_detour_nobody_needs_is_not_believed(self):
        """The file takes the arm away and back on one smooth curve. Both hand places are met, the way between is made up."""
        import torch
        from compose import derive
        spot = dict(leftHand=dict(position=[.25, 1.1, .45]))
        args = dict(poses=[pose(0, **spot), pose(60, **spot)])
        result, data, _ = self.author(**args)
        u = np.arange(61)/60.
        swing = solver.matrix(np.outer(60*(u*(1-u)**2+u*u*(1-u))*np.radians(8.), [0., 0., 1.]))
        r = data["local_rot_mats"].astype(float)
        r[:, 12] = r[0, 12] @ swing
        file = {k: v.numpy() for k, v in derive(r, data["root_positions"].astype(float), SK, 0., torch.float32).items()}
        file["foot_contacts"] = data["foot_contacts"]
        away = np.linalg.norm(solver.points(solver.replay(file, SK), SK, "left-hand")-[.25, 1.1, .45], axis=1)
        self.assertGreater(away.max(), .5)
        base, _ = solver.read_base(args)
        stepped, notes, sourced = motion_keys.walked(args, base, 61)
        claim = [dict(joint="left-hand", startFrame=1, endFrame=60)]
        keys = motion_keys.assess(args, stepped, notes, file, SK, base, sourced, claim)
        self.assertFalse(keys["passed"])
        self.assertNotIn("detours", keys)
        keys.update(pins=result["keys"]["pins"], segments=result["keys"]["segments"], detours=claim, reach=[], passed=True)
        with self.assertRaises(ValueError):
            motion_keys.verify(file, args, dict(keys=keys))


class RealMetreTests(KeyTests):
    def test_misses_are_told_in_metres_of_the_scene(self):
        for size in (1., 2.5, .4):
            seen = set()
            for far in (.6, .66, .69, .7, .71, .74):
                # Further and further from the shoulder, until the arm of this character is too short.
                goal = [.17*size, 1.43*size, far*size]
                start = dict(frame=0, pelvis=dict(position=[0., size, 0.]))
                args = dict(characterScale=size, layers=dict(reachLean=False), poses=[start, dict(start, frame=40, leftHand=dict(position=goal))])
                with self.subTest(size=size, far=far):
                    result, data, tracks = self.author(**args)
                    keys, row = result["keys"], result["keys"]["targets"][0]
                    miss = float(np.linalg.norm(solver.points(tracks, SK, "left-hand")[-1]*size-goal))
                    self.assertAlmostEqual(row["errorMetres"], miss, places=4)
                    self.assertEqual((row["passed"], keys["passed"]), (miss <= .02, miss <= .02), miss)
                    if miss > .005:
                        self.assertAlmostEqual(keys["reach"][0]["maxShortfallMetres"], miss, delta=.002)
                    self.assertEqual(f"{miss:.2f} m out of reach" in " ".join(keys["warnings"]), miss > .02)
                    self.assertEqual(motion_keys.verify(data, args, result)["passed"], row["passed"])
                    seen.add(row["passed"])
            self.assertEqual(seen, {True, False}, size)

    def test_contacts_and_anchors_are_in_metres_of_the_scene(self):
        for size in (1., 2.5):
            with self.subTest(size=size):
                place = [.2*size, 1.2*size, .45*size]
                poses = [dict(frame=0, pelvis=dict(position=[0., size, 0.]), leftHand=dict(position=place)),
                         dict(frame=40, pelvis=dict(position=[0., size, -.35*size]))]
                held = dict(joint="left-hand", startFrame=0, endFrame=41, toleranceMetres=.1)
                keys = self.author(characterScale=size, poses=poses, contacts=[held], layers=dict(reachLean=False))[0]["keys"]
                row = next(row for row in keys["contacts"] if row["joint"] == "left-hand")
                np.testing.assert_allclose(row["anchor"], place, atol=1e-6)
                error = row["maxDriftMetres"]
                self.assertGreater(error, .05*size)
                tight = dict(held, toleranceMetres=min(.1, round(error*.9, 4)))
                keys = self.author(characterScale=size, poses=poses, contacts=[tight], layers=dict(reachLean=False))[0]["keys"]
                self.assertFalse(next(row for row in keys["contacts"] if row["joint"] == "left-hand")["passed"])

    def test_a_bigger_character_falls_like_everything_else(self):
        poses = [dict(frame=0), dict(frame=30)]
        rows = [self.author(poses=[dict(p, pelvis=dict(position=[0., size, 0.])) for p in poses], characterScale=size,
                            ballistic=[dict(startFrame=8, endFrame=20)]) for size in (1., 2.)]
        for size, (result, _, tracks) in zip((1., 2.), rows):
            height = tracks["root_positions"][:, 1]*size
            self.assertAlmostEqual(height[8:21].max()-height[8], 9.81*(12/30)**2/8, places=2)
            self.assertAlmostEqual(result["keys"]["ballistic"][0]["riseMetres"], 9.81*(12/30)**2/8, places=2)

    def test_walks_fit_every_character(self):
        for size in (.6, 2.5):
            with self.subTest(size=size):
                result, data, _ = self.author(characterScale=size, poses=[
                    dict(pose(0, move="walk"), pelvis=dict(position=[0., size, 0.])),
                    dict(pose(70), pelvis=dict(position=[0., size, 2.2*size]))])
                self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])


class ReceiptTests(KeyTests):
    def test_fifteen_frames_worth_a_look_leave_room_for_one_more(self):
        rows = [dict(frame=10*i, pelvis=dict(position=[0., 1., 0.]),
                     leftHand=dict(position=[.17, 1.43, .8 if i % 2 else .4])) for i in range(31)]
        with patch.object(solver, "suspicious", lambda *a: []):
            keys = self.author(poses=rows, layers=dict(reachLean=False))[0]["keys"]
        self.assertEqual(sum(row["maxShortfallMetres"] > motion_keys.TARGET for row in keys["reach"]), 15)
        self.assertEqual(len(keys["reviewFrames"]), 16)

    def test_a_report_is_rebuilt_from_the_file(self):
        # The right foot cannot stay and the left hand cannot get there, so this is an honest failure.
        args = dict(poses=[pose(0, leftHand=dict(position=[.2, 1.3, .9])), pose(40, z=1.4), pose(110, z=1.4)],
                    obstacles=[dict(name="post", boxMin=[-1., 0., 3.], boxMax=[1., 2., 3.2])])
        failed, data, _ = self.author(**args)
        self.assertFalse(failed["keys"]["passed"])
        self.assertEqual(motion_keys.verify(data, args, json.loads(json.dumps(failed)))["passed"], False)
        walk = dict(poses=[pose(0, x=.4, move="walk"), pose(100, x=.4, z=3.)])
        walked, steps, _ = self.author(**walk)
        self.assertTrue(motion_keys.verify(steps, walk, json.loads(json.dumps(walked)))["passed"])

        def whitewash(keys):
            keys.update(reach=[], passed=True, contacts=[row for row in keys["contacts"] if row["declared"] != "support"])
        for case, file, result, changes in (
                (args, data, failed, (
                    whitewash, lambda k: k.update(reach=[]), lambda k: k.update(warnings=[]), lambda k: k.update(passed=True),
                    lambda k: k.pop("clearance"), lambda k: k["contacts"].pop(), lambda k: k["reach"][0].update(maxShortfallMetres=.01))),
                (walk, steps, walked, (
                    lambda k: k["body"][1].update(body="sits"), lambda k: k["steps"].pop(), lambda k: k.update(steps=[]),
                    lambda k: k["placement"].update(xMetres=0.), lambda k: k.pop("placement"),
                    lambda k: k.update(warnings=["All fine"]), lambda k: k.update(pelvisLoweredMetres=.2),
                    lambda k: k.update(reviewFrames=[1]), lambda k: k.update(poses=[]), lambda k: k.update(contacts=[]),
                    lambda k: k["pins"][0].update(frames=[0]), lambda k: k["pins"][0].update(source="inbox/other.npz"),
                    lambda k: k.update(extra=1), lambda k: k.update(rhythm=dict(spread=.9)),
                    lambda k: k.update(detours=[dict(joint="left-hand", startFrame=2, endFrame=90)])))):
            for i, change in enumerate(changes):
                forged = copy.deepcopy(result)
                change(forged["keys"])
                with self.subTest(i=i, case="walk" if case is walk else "failed"), self.assertRaises((ValueError, KeyError)):
                    motion_keys.verify(file, case, forged)

    def test_a_detour_is_only_believed_where_the_arm_takes_it(self):
        args = dict(poses=[pose(0, leftHand=dict(position=[.2, 1.3, .9])), pose(60, leftHand=dict(position=[.2, 1.3, .9]))])
        result, data, _ = self.author(**args)
        self.assertGreater(result["keys"]["reach"][0]["endFrame"], 30)
        forged = copy.deepcopy(result)
        forged["keys"].update(detours=[dict(joint="left-hand", startFrame=1, endFrame=60)], reach=[])
        with self.assertRaises(ValueError):
            motion_keys.verify(data, args, forged)
        # Several that overlap do not excuse each other either.
        forged["keys"]["detours"] = [dict(joint="left-hand", startFrame=a, endFrame=a+20) for a in range(1, 41, 5)]
        with self.assertRaises(ValueError):
            motion_keys.verify(data, args, forged)

        # Nor does anyone believe one of a hand that only hangs there.
        still = dict(poses=[pose(0), pose(40, x=.05)])
        result, data, _ = self.author(**still)
        result["keys"]["detours"] = [dict(joint="left-hand", startFrame=3, endFrame=9)]
        with self.assertRaisesRegex(ValueError, "Detours"):
            motion_keys.verify(data, still, result)

    def test_real_detours_are_confirmed(self):
        """The hand passes the body on its way, so the arm swings over directly instead of whirling around."""
        args = dict(poses=[dict(frame=0), dict(frame=46, rightHand=dict(position=[-.156, .741, 1.81])),
                           dict(frame=57, pose=dict(preset="seated"))])
        result, data, _ = self.author(**args)
        self.assertEqual([row["joint"] for row in result["keys"]["detours"]], ["right-hand"])
        self.assertFalse(motion_keys.verify(data, args, json.loads(json.dumps(result)))["passed"])
        for change in (lambda k: k["detours"][0].update(startFrame=49), lambda k: k.pop("detours"),
                       lambda k: k["detours"].append(dict(k["detours"][0]))):
            forged = copy.deepcopy(result)
            change(forged["keys"])
            with self.assertRaises(ValueError):
                motion_keys.verify(data, args, forged)

    def test_rounding_is_not_a_difference(self):
        near = motion_keys.alike
        self.assertTrue(near(dict(a=[1, .12345], b="0.06 m at frame 12"), dict(a=[1, .12344], b="0.07 m at frame 12")))
        for a, b in ((dict(a=1), dict(a=1, b=2)), ([1], [1, 2]), (.1, .2), (1, True), (3, 4), ("0.06 m", "0.09 m"),
                     ("frame 12", "frame 13"), (None, 0.), ("0.06 m", "0.06 cm")):
            self.assertFalse(near(a, b), (a, b))


if __name__ == "__main__":
    unittest.main()
