"""Who stands is upright, also where the request writes 1.0 for it."""
import json
import unittest

import numpy as np

import motion_findings
import motion_keys
import motion_keys_solve as solver
import motion_rules as rules
from test_motion_keys import KeyTests

BOTH = ["left-foot@ground", "right-foot@ground"]


def stand(height=1., frames=(0, 20), **more):
    return dict(frames=frames[-1]+10, poses=[dict(frame=f, support=BOTH, pelvis=dict(position=[0, height, 0])) for f in frames], **{"layers": dict(alive=0), **more})


def high(args, number=64):
    with rules.by(number):
        return [round(p["pelvis"]["position"][1], 4) for p in motion_keys.upright(args)["poses"]]


class UprightTests(KeyTests):
    def test_what_is_written_for_standing(self):
        for height, used in ((.984, .984), (.985, 1.008), (.99, 1.008), (1., 1.008), (1.0075, 1.008), (1.008, 1.008), (1.02, 1.02), (.55, .55)):
            with self.subTest(height=height):
                self.assertEqual(high(stand(height)), [used]*2)
                self.assertEqual(high(stand(height), 63), [height]*2)

    def test_who_does_not_stand_keeps_the_height(self):
        kept = dict(tilted=dict(pitchDegrees=90), rolled=dict(rollDegrees=-30))
        for name, more in kept.items():
            with self.subTest(name=name):
                args = stand()
                args["poses"][0]["pelvis"].update(more)
                self.assertEqual(high(args), [1., 1.])          # The second pose stays tilted, for it says nothing else.
        seat = stand()
        seat["poses"][1]["support"] = ["pelvis@stool"]
        self.assertEqual(high(seat), [1.008, 1.])
        self.assertEqual(high(stand(frames=(0, 10, 20), ballistic=[dict(startFrame=5, endFrame=15)])), [1.008, 1., 1.008])
        self.assertEqual(high(stand(layers=dict(upright=False))), [1., 1.])
        self.assertEqual(high(stand(base=dict(source="motions/a.npz"))), [1., 1.])

    def test_steps_written_foot_by_foot(self):
        """The foot that stays behind would come off the floor."""
        args = stand(frames=(0, 10, 20))
        args["poses"][0].update(leftFoot=dict(position=[.1, 0, 0]), rightFoot=dict(position=[-.1, 0, 0]))
        args["poses"][1].update(support=["left-foot@ground"])
        args["poses"][2].update(rightFoot=dict(position=[-.1, 0, .5]), support=BOTH)
        self.assertEqual(high(args), [1.008, 1., 1.])
        args["poses"][2].update(rightFoot=dict(position=[-.2, 0, 0]))
        self.assertTrue(1.003 < high(args)[2] < 1.008)

    def test_the_switch_leaves_the_life_of_the_take_alone(self):
        poses = stand()["poses"]
        self.assertEqual(motion_keys.acted(dict(poses=poses, layers=dict(upright=False)))["layers"], dict(alive=.6, upright=False))

    def test_bent_over_or_on_a_box(self):
        for more in (dict(spine=dict(leanDegrees=45)), dict(pose=dict(preset="crouch")), dict(leftFoot=dict(position=[.1, .3, 0]), rightFoot=dict(position=[-.1, .3, 0]))):
            with self.subTest(more=more):
                args = stand()
                args["poses"][0].update(more)
                self.assertEqual(high(args), [1., 1.])

    def test_the_body_does_not_hop_beside_a_pose_that_keeps_its_height(self):
        args = stand(.985, frames=(0, 3, 6, 60))
        args["poses"][1]["support"] = ["left-foot@ground"]
        args["poses"][2]["support"] = BOTH
        self.assertEqual(high(args), [.99, .985, .99, 1.008])

    def test_the_stands_of_the_engine(self):
        """A preset and a first pose without a pelvis. Nobody wrote a height there, so the receipt has nothing to say."""
        for first in (dict(), dict(pose=dict(preset="stand")), dict(pose=dict(preset="relaxed"))):
            with self.subTest(first=first):
                args = dict(frames=30, layers=dict(alive=0), poses=[dict(frame=0, support=BOTH, **first), dict(frame=20, support=BOTH)])
                result, saved, tracks = self.author(**args)
                self.assertNotIn("upright", result["keys"])
                self.assertGreater(tracks["root_positions"][10, 1], 1.0025)
                self.assertTrue(motion_keys.verify(saved, args, result, new=True)["passed"])
                with rules.by(63):
                    self.assertLess(self.author(**args)[2]["root_positions"][10, 1], 1.0001)

    def test_gestures_of_a_speech_keep_their_own_small_movements(self):
        """The engine puts them between the poses, a few millimetres below the height of the stand. They go up with it and are not levelled."""
        args = stand(frames=(0, 100))
        args["poses"][1:1] = [dict(frame=f, auto=True, support=BOTH, pelvis=dict(position=[.02, y, 0])) for f, y in ((30, .996), (60, .97))]
        self.assertEqual(high(args), [1.008, 1.004, .978, 1.008])

    def test_what_was_added_goes_first_where_a_foot_needs_it(self):
        args = stand(.985)
        row = motion_keys.upright(args)["poses"][0]
        self.assertAlmostEqual(row["lifted"], .023)

    def test_a_kick_gets_no_straighter(self):
        """Only a leg that stands does. The one in the air would flick."""
        self.assertEqual([round(float(v), 4) for v in (*solver.straight(0., 0.), *solver.straight(0., 1.))], [.99, .985, .998, .995])

    def test_the_raise_stays_slow_beside_a_height_that_is_kept(self):
        low = stand(.985, frames=(0, 1))
        low["poses"][1]["pelvis"]["position"][1] = .984
        self.assertEqual(high(low), [.9867, .984])
        between = stand(.985, frames=(0, 1, 2))
        between["poses"][1].pop("pelvis")                       # It says nothing of the height, so it is no neighbour.
        between["poses"][2]["spine"] = dict(leanDegrees=45)
        rows = motion_keys.upright(between)["poses"]
        self.assertAlmostEqual(rows[0]["pelvis"]["position"][1], .9883, places=4)
        down = stand(.99, frames=(0, 10))
        down["poses"][1]["pelvis"]["position"][1] = .6
        self.assertEqual(high(down), [1.008, .6])

    def test_a_foot_that_is_placed_from_the_body_does_not_stand(self):
        args = stand(1.)
        for pose in args["poses"]:
            pose.update(leftFoot=dict(space="pelvis", position=[.1, -.6, 0]))
        self.assertEqual(high(args)[0], 1.008)                  # support says that it does
        for pose in args["poses"]:
            pose.pop("support")
        self.assertEqual(high(args)[0], 1.)

    def test_a_planned_step_may_lower_the_hips_by_what_was_added(self):
        args = dict(frames=63, layers=dict(alive=0), poses=[dict(frame=0, support=BOTH, move="walk", steps=2, pelvis=dict(position=[0, .985, 0])),
                                                            dict(frame=60, support=BOTH, pelvis=dict(position=[0, .985, 2]))])
        stepped, _, sourced = motion_keys.walked(args, None, 63)
        found = solver.Solver(stepped, None, 63, sourced)
        found.run()
        self.assertGreater(found.stepped.max(), solver.MAX_DROP+.01)
        self.assertGreaterEqual(found.lowered.min(), 0.)        # It raised them again, because the steps in between do not say how high the pelvis is.

    def test_legs_kept_apart_are_not_lent_to_other_rules(self):
        """The looked-up legs of a take under rules 64 went into the next one under rules 63."""
        args = dict(frames=8, layers=dict(alive=0), poses=[dict(frame=f, support=BOTH, pelvis=dict(position=[0, .956628, 0]), leftFoot=dict(position=[-.154, 0, .122]),
                                                                rightFoot=dict(position=[.154, 0, -.070])) for f in (0, 5)])

        def take(rule):
            with rules.by(rule):
                stepped, _, sourced = motion_keys.walked(args, None, 8)
                return solver.Solver(stepped, None, 8, sourced).run()[0].copy()
        solver.PARTED.clear()
        alone = take(63)
        solver.PARTED.clear()
        take(64)
        np.testing.assert_array_equal(take(63), alone)

    def test_ground_and_size(self):
        small = dict(stand(.3+.7), groundMetres=.3, characterScale=.7)
        low = motion_keys.upright(motion_keys.fit(small))
        self.assertAlmostEqual(low["poses"][0]["pelvis"]["position"][1], .3/.7+1.008, 5)
        self.assertEqual((low["uprightReport"]["writtenMetres"], low["uprightReport"]["usedMetres"]), ([.7, .7], [.7056, .7056]))

    def test_a_turn_on_the_spot_keeps_its_height(self):
        args = stand(frames=(0, 30, 60, 90))
        args["poses"][1]["move"] = "turn"
        self.assertEqual(high(args), [1.008, 1., 1., 1.008])

    def test_the_receipt_says_it_and_old_jobs_stay(self):
        args = stand()
        result, saved, tracks = self.author(**args)
        said = result["keys"]["upright"]
        self.assertEqual((said["frames"], said["writtenMetres"], said["usedMetres"]), ([0, 20], [1., 1.], [1.008, 1.008]))
        self.assertIn("layers.upright false", said["note"])
        rows = [row for row in motion_findings.build(dict(id="a"*32, state="done", files=[], result=json.loads(json.dumps(result)), rlink=dict(
            operation="motion_keyframe", checks=[], artifacts=[], seams=[])))["findings"] if row["code"] == "stands_upright"]
        self.assertEqual([row["text"][:65] for row in rows], ["Who stands has the pelvis at 1.008 m here, not at 1.0 m as written"[:65]])
        self.assertTrue(motion_keys.verify(saved, args, result, new=True)["passed"])
        self.assertGreater(tracks["root_positions"][10, 1], 1.007)
        with rules.by(63):
            old, before, tracks = self.author(**args)
        self.assertNotIn("upright", old["keys"])
        self.assertLess(tracks["root_positions"][10, 1], 1.0011)
        self.assertTrue(motion_keys.verify(before, args, old)["passed"])

    def test_a_stand_in_an_edit_is_one_too(self):
        """Or the body would dip where a clip of today gets the preset in its middle. What an edit writes of the pelvis stays."""
        rows = dict(base=dict(source="jobs/a/motion.npz"), poses=[dict(frame=10, pose=dict(preset="stand")), dict(frame=90, pelvis=dict(position=[0, .99, 0]))])
        with rules.by(64):
            poses = motion_keys.upright(rows)["poses"]
        self.assertEqual((poses[0]["standing"], poses[1]), (1.008, rows["poses"][1]))
        for same in (dict(rows, poses=rows["poses"][1:]), dict(rows, layers=dict(upright=False))):
            self.assertIs(motion_keys.upright(same), same)

    def test_legs_that_cross_stay_bent(self):
        """Straight ones meet in the thighs. The take passed before people stood upright."""
        foot = lambda x, z, yaw: dict(position=[x, 0, z], yawDegrees=yaw)      # noqa: E731
        keys = self.author(poses=[dict(frame=f, leftFoot=foot(-.06, .06, 10), rightFoot=foot(.05, -.07, -5)) for f in (0, 5)])[0]["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])

    def test_the_middle_of_a_walk_is_as_written(self):
        """What the stands have gained goes in the first third of a second and comes back in the last. Also where only one end stands upright."""
        for low in (.985, .96):
            args = dict(frames=101, poses=[dict(frame=0, pelvis=dict(position=[0, .985, 0])), dict(frame=20, move="walk", pelvis=dict(position=[0, .985, 0])),
                                           dict(frame=80, pelvis=dict(position=[0, low, 1.6])), dict(frame=100, pelvis=dict(position=[0, low, 1.6]))])
            result, _, tracks = self.author(**args, layers=dict(alive=0))
            _, _, own = self.author(**args, layers=dict(alive=0, upright=False))
            height, plain = tracks["root_positions"][:, 1], own["root_positions"][:, 1]
            self.assertGreater(height[20], .999)
            self.assertLess(np.abs(height-plain)[32:69].max(), 2e-4)
            self.assertLess(np.abs(np.diff(height, 2)).max(), .004)
            if low == .985:
                # Counted from where it stands.
                self.assertAlmostEqual(result["keys"]["pelvisLoweredMetres"], 1.008-height[20:81].min(), delta=.004)

    def test_a_walk_that_ends_in_a_turn_does_not_bob(self):
        """Where the planner splits the way into a walk and a turn, its pose between them keeps the height that was written."""
        for a, b, heights in ((180, 0, [1., 1., 1.008]), (0, 90, [1.008, 1., 1.])):
            with self.subTest(a=a, b=b):
                frames = 90 if a else 60
                poses = motion_keys.walked(dict(frames=frames+20, poses=[
                    dict(frame=0, support=BOTH, pelvis=dict(position=[0, 1., 0], yawDegrees=a), move="walk"),
                    dict(frame=frames, support=BOTH, pelvis=dict(position=[0, 1., 1.5], yawDegrees=b))]), None, frames+20)[0]["poses"]
                self.assertEqual([round(p["pelvis"]["position"][1], 4) for p in poses if "position" in p.get("pelvis", {})], heights)


if __name__ == "__main__":
    unittest.main()
