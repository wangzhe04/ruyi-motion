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
    def clean(self, result, tracks):
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertEqual(keys["warnings"], [])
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
                    result, _, tracks = self.author(poses=[pose(0, move="walk"), pose(round(far/speed*30), z=far, end=end)])
                    self.clean(result, tracks)
                    height = tracks["root_positions"][:, 1]
                    self.assertTrue(.01 < height[0]-height.min() < .05, height[0]-height.min())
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
                self.clean(result, tracks)
                for side in LEG:
                    self.assertLess(rotation_steps(tracks["global_rot_mats"][:, [LEG[side][2]]]).max(), 22.)

    def test_a_walk_reads_like_a_person(self):
        result, _, tracks = self.author(poses=[pose(0, move="walk"), pose(110, z=4.)])
        self.clean(result, tracks)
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
        self.clean(result, tracks)
        for joint in (0, LEG["left"][2], LEG["right"][2]):
            self.assertAlmostEqual(heading(tracks, joint)[-1], 90., delta=6.)

    def test_feet_stay_where_they_were_put_until_they_step(self):
        result, _, tracks = self.author(poses=[
            pose(0, leftFoot=dict(position=[.12, 0., .08], yawDegrees=12.),
                 rightFoot=dict(position=[-.1, 0., -.08], yawDegrees=-8.)),
            pose(20, z=.02, move="walk"), pose(85, z=2.)])
        self.clean(result, tracks)
        first = {side: min(row["frame"] for row in result["keys"]["steps"] if row["foot"] == side) for side in LEG}
        self.assertGreater(abs(first["left"]-first["right"]), 7)
        for side in LEG:
            foot = solver.points(tracks, SK, side+"-foot")
            self.assertLess(np.linalg.norm(foot[:21]-foot[0], axis=1).max(), .001)
        # Nothing before the walk names a foot that only the first pose placed. It still starts from there.
        example = json.loads(Path(__file__).with_name("guide").joinpath("examples/exit-driver-seat-car.json").read_text("utf8"))
        request = copy.deepcopy(example["request"])
        out, _, before = self.author(**copy.deepcopy(request))
        end = request["poses"][-1]
        request.pop("frames", None), request.pop("obstacles")
        end["move"], a = "walk", math.radians(end["pelvis"]["yawDegrees"])
        x, _, z = end["pelvis"]["position"]
        request["poses"].append(pose(end["frame"]+70, x+2*math.sin(a), z+2*math.cos(a), end["pelvis"]["yawDegrees"]))
        result, _, after = self.author(**request)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertGreater(min(row["frame"] for row in result["keys"]["steps"]), end["frame"]+8)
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


class RealMetreTests(KeyTests):
    def test_misses_are_told_in_metres_of_the_scene(self):
        for size in (1., 2.5, .4):
            seen = set()
            for far in (.6, .66, .69, .7, .71, .74):
                # Further and further from the shoulder, until the arm of this character is too short.
                goal = [.17*size, 1.43*size, far*size]
                start = dict(frame=0, pelvis=dict(position=[0., size, 0.]))
                args = dict(characterScale=size, poses=[start, dict(start, frame=40, leftHand=dict(position=goal))])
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
                keys = self.author(characterScale=size, poses=poses, contacts=[held])[0]["keys"]
                row = next(row for row in keys["contacts"] if row["joint"] == "left-hand")
                np.testing.assert_allclose(row["anchor"], place, atol=1e-6)
                error = row["maxDriftMetres"]
                self.assertGreater(error, .05*size)
                tight = dict(held, toleranceMetres=min(.1, round(error*.9, 4)))
                keys = self.author(characterScale=size, poses=poses, contacts=[tight])[0]["keys"]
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
            keys = self.author(poses=rows)[0]["keys"]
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
