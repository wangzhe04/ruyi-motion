"""How far apart the poses are that a model has to keep."""
import unittest
from unittest import mock

import numpy as np

import motion_keys
import motion_pins as pins
import motion_plan
import plugin
from compose import skeleton
from motion_quality import pose_tracks
import motion_keys_solve as solver
from test_motion_plan import GROUND, plan, pose

SK = skeleton(77)


class Spread(unittest.TestCase):
    def test_pins_lie_as_far_apart_as_the_pace_allows(self):
        every = list(range(0, 181, 6))
        self.assertEqual(pins.spread(every), [0, 30, 60, 90, 120, 150, 180])
        quick = pins.spread(every, [(60, 90)])
        self.assertEqual([f for f in quick if 60 <= f <= 90], [60, 66, 72, 78, 84, 90])
        self.assertEqual({b-a for a, b in zip(quick, quick[1:]) if b <= 60 or a >= 90}, {30})
        # An ordinary clip of 4 to 6 seconds has 6 to 12 of them.
        for seconds in (4, 5, 6):
            self.assertTrue(5 <= len(pins.spread(range(0, 30*seconds, 3), keep=range(0, 30*seconds, 18))) <= 12)

    def test_moments_of_contact_come_first_and_the_ends_are_always_there(self):
        self.assertEqual(pins.spread([0, 14, 27, 44, 59], keep=[14, 44]), [0, 14, 44, 59])
        self.assertEqual(pins.spread([0, 14, 27, 44, 59]), [0, 27, 44, 59])
        self.assertEqual(pins.spread([0, 100, 104]), [0, 100, 104])          # What nobody wrote cannot be pinned.
        self.assertEqual(pins.spread([0, 26, 29]), [0, 29])
        self.assertEqual([pins.spread(row) for row in ([5], [0, 9], [9, 0, 9])], [[5], [0, 9], [0, 9]])
        frames = sorted(np.random.default_rng(4).choice(400, 60, replace=False).tolist())
        chosen = pins.spread(frames, [(100, 160)], frames[::7])
        self.assertLessEqual(set(chosen), set(frames))
        for a, b in zip(chosen, chosen[1:]):
            most = 8 if a < 160 and b > 100 else 30
            self.assertTrue(b-a <= most or not [f for f in frames if a < f < b], (a, b))

    def test_a_blow_and_a_somersault_are_fast_and_a_step_is_not(self):
        stand = solver.preset("stand")
        r, p = np.tile(stand["joints"], (60, 1, 1, 1)), np.tile([0., stand["height"], 0.], (60, 1))
        still = pose_tracks(r, p, SK, 30)
        names = list(SK.bone_order_names)
        self.assertEqual(pins.fast_parts(still, names), [])
        arm, turn = r.copy(), r.copy()
        from scipy.spatial.transform import Rotation
        arm[:, names.index("RightArm")] = r[:, names.index("RightArm")] @ Rotation.from_euler("z", np.clip(np.arange(60)-30, 0, 6)[:, None]*20., degrees=True).as_matrix()
        (a, b), = pins.fast_parts(pose_tracks(arm, p, SK, 30), names)
        self.assertTrue(26 <= a <= 31 and 36 <= b <= 41, (a, b))
        turn[:, 0] = Rotation.from_euler("x", np.clip(np.arange(60)-20, 0, 20)[:, None]*18., degrees=True).as_matrix() @ r[:, 0]
        (a, b), = pins.fast_parts(pose_tracks(turn, p, SK, 30), names)
        self.assertTrue(17 <= a <= 21 and 40 <= b <= 45, (a, b))


class Plan(unittest.TestCase):
    def test_the_plan_says_how_many_and_names_the_third_step(self):
        self.enterContext(mock.patch.object(plugin, "ready_models", return_value=["Kimodo-SOMA-RP"]))
        poses = [pose(f, f"at {f}", GROUND, **(dict(contacts=["right-hand@bell"]) if 14 <= f <= 44 else {})) for f in range(0, 121, 4)]
        method = plan(poses)["method"]
        self.assertEqual(method["use"], "hybrid")
        found = method["pins"]
        self.assertEqual((found["of"], found["everyFrames"]), (31, dict(ordinary=[15, 30], fast=[5, 8])))
        self.assertTrue(5 <= len(found["frames"]) <= 8, found)
        self.assertIn(16, found["frames"])
        text = " ".join(method["steps"])
        self.assertRegex(text, "result.keys.fewerPins")
        self.assertRegex(text, "15 to 30 frames, every 5 to 8 where it is fast")
        self.assertRegex(text, "chosen clip as base: key hands, feet and the trunk")
        # Without a model there is nothing to pin for.
        with mock.patch.object(plugin, "ready_models", return_value=[]):
            self.assertNotIn("pins", plugin.call("motion_plan", dict(poses=poses))["method"])

    def test_a_jump_and_a_blow_in_the_plan_get_more_pins(self):
        poses = [pose(f, f"at {f}", [] if 40 < f < 60 else GROUND, move="jump" if f == 40 else None) for f in range(0, 101, 5)]
        poses = [{k: v for k, v in row.items() if v is not None} for row in poses]
        frames = motion_plan.plan(dict(poses=poses))["method"]["pins"]["frames"]
        self.assertLessEqual({40, 45, 50, 55, 60}, set(frames))
        self.assertLess(len([f for f in frames if f < 40]), 4)

    def test_a_run_and_hips_that_turn_quickly_get_more_pins_too(self):
        def frames(change):
            poses = [pose(f, f"at {f}", GROUND, pelvis=dict(position=[0, 1, 0], yawDegrees=0)) for f in range(0, 101, 5)]
            change(poses)
            return motion_plan.plan(dict(poses=poses))["method"]["pins"]["frames"]
        self.assertFalse({45, 55} & set(frames(lambda poses: None)))
        self.assertLessEqual({45, 50, 55}, set(frames(lambda poses: [row.update(move="run") for row in poses if 40 <= row["frame"] < 60])))
        self.assertLessEqual({45, 50, 55}, set(frames(lambda poses: [row["pelvis"].update(yawDegrees=45*min(4, max(0, (row["frame"]-40)//5))) for row in poses])))

    def test_the_pose_that_lets_go_is_preferred(self):
        rows = [dict(source="x", frames=[0, 20, 40, 60, 65, 90])]
        with mock.patch.object(pins, "fast_parts", return_value=[]):
            for args in (dict(contacts=[dict(joint="left-hand", startFrame=40, endFrame=61)]), dict(objects=[dict(name="cup", held=[dict(joint="left-hand", startFrame=40, endFrame=60)]), dict(name="box")])):
                self.assertEqual(motion_keys.fewer(rows, args, {}, SK)[0]["frames"], [0, 20, 40, 60, 90])
            self.assertEqual(motion_keys.fewer(rows, {}, {}, SK)[0]["frames"], [0, 20, 40, 65, 90])


if __name__ == "__main__":
    unittest.main()
