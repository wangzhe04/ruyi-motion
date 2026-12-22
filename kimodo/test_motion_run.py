"""Running steps that the engine places between two poses."""
import unittest

import numpy as np

import motion_keys_solve as solver
from test_motion_keys import KeyTests

LEFT, RIGHT = ["left-foot@ground"], ["right-foot@ground"]


def at(frame, z, x=0., **more):
    return dict(frame=frame, pelvis=dict(position=[x, 1., z], **{k: more.pop(k) for k in ("yawDegrees",) if k in more}), **more)


class RunTests(KeyTests):
    def run_(self, *poses, **more):
        result, data, tracks = self.author(poses=list(poses), **more)
        sk = solver.skeleton(77)
        self.sole = {side: solver.points(tracks, sk, side+"-foot") for side in ("left", "right")}
        self.speed = np.r_[np.linalg.norm(np.diff(tracks["root_positions"][:, [0, 2]], axis=0), axis=1), 0.]*30
        return result, tracks

    def down(self, side):
        """Frames in which this foot stands: near the floor and still."""
        way = self.sole[side]
        return (way[:, 1] < .06) & (np.linalg.norm(np.gradient(way, axis=0)[:, [0, 2]], axis=1)*30 < .8)

    def test_a_run_has_flights_and_no_double_support(self):
        result, tracks = self.run_(at(0, 0., move="run"), at(110, 11.5), frames=120)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        steps = result["keys"]["steps"]
        self.assertTrue(8 <= len(steps) <= 12)
        self.assertTrue(all(a["foot"] != b["foot"] for a, b in zip(steps, steps[1:])))
        both, none = (self.down("left") & self.down("right"))[25:85], (~self.down("left") & ~self.down("right"))[25:85]
        self.assertLess(both.mean(), .03)
        self.assertGreater(none.mean(), .2)
        # The hips are lowest while a foot stands, never while the body flies.
        y = tracks["root_positions"][30:80, 1]
        self.assertGreater(np.ptp(y), .03)
        self.assertLess(np.ptp(y), .12)
        self.assertTrue((~none)[30-25+int(y.argmin())])

    def test_it_starts_from_a_stand_and_stops_in_one(self):
        result, tracks = self.run_(at(0, 0., move="run"), at(110, 11.5), frames=120)
        self.assertLess(self.speed[0], .4)
        self.assertLess(self.speed[111:].max(), .1)
        self.assertGreater(self.speed[40:70].min(), 4.)
        self.assertLess(np.abs(np.gradient(self.speed)*30).max(), 8.)
        up = lambda t: tracks["global_rot_mats"][t, 3, 2, 1]  # noqa: E731
        self.assertGreater(up(16), up(60)+.05)                 # Leans into the start and back to stop.
        self.assertLess(up(100), up(60)-.05)
        for side in self.sole:
            self.assertLess(np.ptp(self.sole[side][112:], axis=0).max(), .005)

    def test_steps_come_down_where_the_poses_ask(self):
        result, _ = self.run_(at(0, 0., move="run"), at(40, 3., move="run", support=LEFT), at(70, 7., move="run", support=RIGHT), at(120, 11.5), frames=125)
        falls = {row["frame"]: row["foot"] for row in result["keys"]["steps"]}
        self.assertEqual((falls.get(40), falls.get(70)), ("left", "right"))
        for side, frame in (("left", 41), ("right", 71)):
            self.assertLess(self.sole[side][frame, 1], .05)

    def test_a_run_may_be_under_way_and_may_be_a_sprint(self):
        for far, frames in ((5., 60), (14., 60)):
            result, tracks = self.run_(at(0, 0., move="run", support=LEFT), at(frames, far, support=RIGHT))
            self.assertLess(np.ptp(self.speed[:frames-1]), .25*self.speed.max())
            self.assertEqual(result["keys"]["steps"][-1], dict(foot="right", frame=frames))
            self.assertFalse([w for w in result["keys"]["warnings"] if "out of reach" in w or "too close" in w])

    def test_it_faces_its_way_and_leans_into_a_corner(self):
        _, tracks = self.run_(at(0, 0., move="run"), at(45, 5., move="run"), at(105, 8., 5., yawDegrees=90), frames=110)
        way = np.gradient(tracks["root_positions"][:, [0, 2]], axis=0)[15:95]
        ahead = tracks["global_rot_mats"][15:95, 0][:, [0, 2], 2]
        off = np.degrees(np.arccos(np.clip(np.sum(way*ahead, axis=1)/np.linalg.norm(way, axis=1)/np.linalg.norm(ahead, axis=1), -1, 1)))
        self.assertLess(np.median(off), 12)
        side = tracks["global_rot_mats"][:, 0, :, 1]                      # Up of the pelvis: it leans to its left, which is +X here.
        self.assertGreater(side[45:60, 0].max(), .12)

    def test_the_arms_go_against_the_legs(self):
        _, tracks = self.run_(at(0, 0., move="run", support=LEFT), at(60, 7., support=RIGHT))
        x = np.einsum("nji,nkj->nki", tracks["global_rot_mats"][:, 0], tracks["posed_joints"]-tracks["root_positions"][:, None])
        ids = {k: solver.SIDES[s][limb][3 if limb == "arm" else 2] for k, s, limb in (("lh", "left", "arm"), ("rh", "right", "arm"), ("lf", "left", "leg"), ("rf", "right", "leg"))}
        hands, feet = x[5:55, ids["lh"], 2]-x[5:55, ids["rh"], 2], x[5:55, ids["lf"], 2]-x[5:55, ids["rf"], 2]
        self.assertLess(np.corrcoef(hands, feet)[0, 1], -.6)

    def test_every_way_to_begin_and_end_keeps_the_feet_on_the_legs(self):
        import motion_keys
        for name, poses, more in (
                ("under way without a foot", [at(0, 0., move="run"), at(60, 6.)], dict(flow=dict(start=True, end=True))),
                ("hardly a step", [at(0, 0., move="run"), at(9, .9)], dict(flow=dict(start=True, end=True))),
                ("as fast as people get", [at(0, 0., move="run"), at(90, 18.)], {}),
                ("a corner under way", [at(0, 0., move="run"), at(36, 4.2, move="run", support=LEFT), at(90, 5., 8., support=LEFT)], dict(flow=dict(start=True)))):
            with self.subTest(name):
                args = dict(poses=poses, **more)
                gait = motion_keys.walked(args, None, motion_keys.length(args))[0]["gait"][0]
                pelvis, feet = np.array(gait["pelvis"]), {s: np.array(v) for s, v in gait["feet"].items()}
                for side, track in feet.items():
                    self.assertLess(np.linalg.norm(track[:, :3]-pelvis, axis=1).max(), 1.12, side)
                    self.assertLess(np.linalg.norm(np.diff(track[:, :3], axis=0), axis=1).max(), 1.35, side)

    def test_a_run_too_short_for_a_step_is_a_note_and_never_a_crash(self):
        jump = dict(move="jump")
        for name, poses, more in (
                ("between two jumps", [at(0, 0., **jump), at(14, 2., move="run"), at(20, 2.9, **jump), at(34, 4.5)], {}),
                ("four frames", [at(0, 0., move="run"), at(4, .7)], dict(flow=dict(start=True, end=True))),
                ("six frames", [at(0, 0., move="run"), at(6, 1.)], dict(flow=dict(start=True, end=True))),
                ("after a flight", [at(0, 0.), at(10, 1.2, move="run"), at(15, 2.), at(30, 2.4)], dict(ballistic=[dict(startFrame=0, endFrame=10)]))):
            with self.subTest(name):
                result, _ = self.run_(*poses, **more)
                told = any("too short for a step" in w for w in result["keys"]["warnings"])
                self.assertEqual((len(result["keys"]["steps"]), told), (1, False) if name == "after a flight" else (0, True))

    def test_no_plan_of_a_short_run_crashes(self):
        import motion_keys
        for frames in range(7, 14):
            for free in (None, "left", "right"):
                for last in (None, "left", "right"):
                    args = dict(poses=[at(0, 0., move="run", **({"support": [free+"-foot@ground"]} if free else {})), at(frames, .12*frames, **({"support": [last+"-foot@ground"]} if last else {}))],
                                flow=dict(start=True, end=True), groundMetres=0.)
                    for journey in motion_keys.walked(args, None, frames+1)[0].get("gait", ()):
                        self.assertTrue(all(np.isfinite(np.array(v)).all() for v in (journey["pelvis"], *journey["feet"].values())), (frames, free, last))

    def test_with_feet_of_the_caller_run_stays_a_note(self):
        step = lambda f, z, **feet: at(f, z, move="run", support=LEFT if "leftFoot" in feet else RIGHT, **feet)  # noqa: E731
        poses = [step(0, 0., leftFoot=dict(position=[.05, 0, .2])), step(10, 1.2, rightFoot=dict(position=[-.05, 0, 1.4])), step(20, 2.4, leftFoot=dict(position=[.05, 0, 2.6]))]
        result, _ = self.run_(*poses, ballistic=[dict(startFrame=5, endFrame=10), dict(startFrame=15, endFrame=20)])
        self.assertEqual(result["keys"]["steps"], [])

    def test_what_legs_cannot_do_is_told(self):
        result, _ = self.run_(at(0, 0., move="run"), at(40, 12.))
        self.assertTrue(any("m/s" in w and "run between" in w for w in result["keys"]["warnings"]))



class OnTheWayTests(KeyTests):
    """A pose on the way that says nothing about where the body goes changes what it says, and no step."""
    run_ = RunTests.run_

    def way(self, move, far, frames, *between, **more):
        return self.run_(at(0, 0., move=move), *between, at(frames, far), frames=frames+10, **more)

    def test_a_look_on_the_way_costs_no_step(self):
        both = ["left-foot@ground", "right-foot@ground"]
        for move, far, frames in (("walk", 4., 120), ("run", 9., 100)):
            with self.subTest(move):
                look = dict(frame=frames//2, name="looks aside", support=both, head=dict(yawDegrees=50), spine=dict(leanDegrees=18))
                plain, tracks = self.way(move, far, frames)
                result, turned = self.way(move, far, frames, look)
                self.assertEqual(result["keys"]["steps"], plain["keys"]["steps"])
                self.assertGreater(len(result["keys"]["steps"]), 4)
                self.assertFalse([w for w in result["keys"]["warnings"] if "No steps" in w])
                np.testing.assert_allclose(turned["root_positions"], tracks["root_positions"], atol=.02)
                # And it does what it says: head and trunk.
                ahead = lambda t, j: t["global_rot_mats"][frames//2, j, :, 2]  # noqa: E731
                self.assertGreater(ahead(turned, 6)[0], ahead(tracks, 6)[0]+.4)
                self.assertLess(ahead(turned, 3)[1], ahead(tracks, 3)[1]-.08)

    def test_several_of_them_and_a_hand(self):
        rows = [dict(frame=30, rightHand=dict(space="chest", position=[-.1, .25, .3])), dict(frame=60, head=dict(pitchDegrees=20)), dict(frame=80, move="walk", leftHand=dict(space="chest", position=[.15, .1, .4]))]
        result, tracks = self.way("walk", 4., 120, *rows)
        self.assertEqual(result["keys"]["steps"], self.way("walk", 4., 120)[0]["keys"]["steps"])
        self.assertTrue(all(row["passed"] for row in result["keys"]["targets"]))
        self.assertTrue({30, 80} <= {row["frame"] for row in result["keys"]["targets"]})

    def test_a_pose_that_places_something_still_ends_the_way(self):
        import motion_keys
        for more in (dict(leftFoot=dict(position=[.1, 0, 2.])), dict(pelvis=dict(yawDegrees=40)), dict(ease="hold")):
            args = dict(poses=[at(0, 0., move="walk"), dict(frame=60, **more), at(120, 4.)])
            _, notes, _ = motion_keys.walked(args, None, 121)
            self.assertTrue(any("needs pelvis.position" in note for note in notes), (more, notes))
        # Nothing to walk to.
        args = dict(poses=[at(0, 0., move="walk"), dict(frame=60, head=dict(yawDegrees=20))])
        self.assertTrue(any("needs pelvis.position" in note for note in motion_keys.walked(args, None, 61)[1]))


class StrideTests(KeyTests):
    run_ = RunTests.run_

    def long(self, result):
        return [w for w in result["keys"]["warnings"] if "in one step" in w]

    def leap(self, far, frames, **more):
        step = lambda f, z, foot, **k: at(f, z, support=[foot+"-foot@ground"], **k)  # noqa: E731
        feet = lambda l, r: dict(leftFoot=dict(position=[.08, 0, l]), rightFoot=dict(position=[-.08, 0, r]))  # noqa: E731
        return self.run_(step(0, 0., "left", **feet(0., -.1), **more), step(frames, far, "right", **feet(0., far+.1)), step(frames+12, far+.2, "right", **feet(far+.2, far+.1)))[0]

    def test_a_running_jump_is_no_step_that_is_too_long(self):
        self.assertEqual(self.long(self.leap(.95, 9, move="jump")), [])
        self.assertEqual(self.long(self.leap(.95, 9)), [])                     # 3 m/s: who is that fast steps that far.
        self.assertTrue(self.long(self.leap(1.0, 30)))                         # At 1 m/s nobody does.


if __name__ == "__main__":
    unittest.main()
