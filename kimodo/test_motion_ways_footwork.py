"""Choosing steps with a floor, a fixed destination or a kit's approach."""
import unittest

import numpy as np

import motion_keys
from test_motion_keys import KeyTests


def chosen(**request):
    args = motion_keys.prepared(request)
    motion_keys.validate(args)
    filled, (row,) = motion_keys.chosen(args)
    return filled["poses"], row


def round_trip(end=120):
    return [dict(frame=0, way="auto", pelvis=[0, 1, 0]), dict(frame=60, rightHand=[-.17, 1.3, 1.6]),
            dict(frame=end, rightHand=dict(relax=True), pelvis=[0, 1, 0])]


class Footwork(KeyTests):
    def test_feet_come_back_with_the_pelvis(self):
        args = dict(poses=round_trip())
        result, data, tracks = self.author(**args)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertTrue(keys["ways"][0]["done"])
        self.assertGreater(data["root_positions"][60, 2], .9)
        np.testing.assert_allclose(tracks["posed_joints"][-1, [69, 74], 2], 0., atol=.01)
        motion_keys.verify(data, args, result)

    def test_a_walk_the_caller_wrote_may_pass_a_hand_gesture(self):
        poses = round_trip(200)
        poses[1]["move"] = "walk"
        poses.insert(2, dict(frame=100, rightHand=poses[-1].pop("rightHand")))
        filled, row = chosen(poses=poses)
        self.assertTrue(row["done"], row["why"])
        self.assertEqual([p["frame"] for p in filled if p.get("move") == "walk"], [0, 60])
        self.assertEqual([p["frame"] for p in row["wrote"] if "move" in p], [0])
        result, data, tracks = self.author(poses=poses)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertGreater(data["root_positions"][60, 2], .9)
        np.testing.assert_allclose(tracks["posed_joints"][-1, [69, 74], 2], 0., atol=.01)

    def test_a_second_reach_before_the_written_destination(self):
        poses = round_trip(200)
        poses[2:] = [dict(frame=100, rightHand=dict(relax=True)), dict(frame=160, leftHand=[.17, 1.3, -.5]),
                     dict(frame=200, leftHand=dict(relax=True), pelvis=[0, 1, 0])]
        filled, rows = motion_keys.chosen(motion_keys.prepared(dict(poses=poses)))
        self.assertEqual([row["done"] for row in rows], [True, True])
        self.assertEqual(filled["poses"][-1]["pelvis"]["position"], [0, 1, 0])
        result, data, _ = self.author(poses=poses)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertGreater(data["root_positions"][60, 2], .9)
        motion_keys.verify(data, dict(poses=poses), result)

    def test_a_short_second_reach_must_not_strand_the_first_walk(self):
        poses = round_trip(200)
        poses[2:] = [dict(frame=100, rightHand=dict(relax=True)), dict(frame=110, leftHand=[.17, 1.3, .35]),
                     dict(frame=200, leftHand=dict(relax=True), pelvis=[0, 1, 0])]
        args = dict(poses=poses)
        filled, rows = motion_keys.chosen(motion_keys.prepared(args))
        self.assertEqual([row["done"] for row in rows], [True, True])
        self.assertEqual([p["frame"] for p in filled["poses"] if p.get("move") == "walk"], [0, 60])
        result, data, tracks = self.author(**args)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertGreater(data["root_positions"][60, 2], .9)
        np.testing.assert_allclose(tracks["posed_joints"][-1, [69, 74], 2], 0., atol=.01)
        motion_keys.verify(data, args, result, new=True)

    def test_no_outward_walk_if_even_an_early_return_is_too_late(self):
        poses = round_trip(200)
        poses[2:] = [dict(frame=65, rightHand=dict(relax=True)), dict(frame=75, leftHand=[.17, 1.3, .35]),
                     dict(frame=200, leftHand=dict(relax=True), pelvis=[0, 1, 0])]
        filled, rows = motion_keys.chosen(motion_keys.prepared(dict(poses=poses)))
        self.assertEqual([row["done"] for row in rows], [False, True])
        self.assertIn("walk back", rows[0]["why"])
        self.assertFalse(any("move" in p for p in filled["poses"]))

    def test_a_stand_preset_ends_the_previous_reach(self):
        poses = [dict(frame=0, way="auto"), dict(frame=45, rightHand=[-.17, 1.3, .4]),
                 dict(frame=60, pose=dict(preset="stand")), dict(frame=100, pelvis=[0, 1, 1])]
        _, row = chosen(poses=poses)
        self.assertTrue(row["done"])
        self.assertNotIn("wrote", row)

    def test_no_outward_walk_if_the_feet_cannot_come_back(self):
        held = [dict(joint="left-foot", startFrame=61, endFrame=121)]
        for args in (dict(poses=round_trip(65)), dict(poses=round_trip(), contacts=held)):
            with self.subTest(request=args):
                poses, row = chosen(**args)
                self.assertFalse(row["done"])
                self.assertNotIn("wrote", row)
                self.assertFalse(any("move" in pose for pose in poses))

    def test_the_floor_and_the_hand_rise_together(self):
        def reach(ground):
            poses = [dict(frame=0, way="auto"), dict(frame=45, rightHand=[-.17, .2+ground, .1])]
            filled, row = chosen(poses=poses, groundMetres=ground)
            return (row["way"], row.get("steps"), row["price"]), filled[-1]["pelvis"]["position"]
        step, place = reach(0)
        self.assertEqual(step[1], 1)
        for floor in (2, -2):
            raised, there = reach(floor)
            self.assertEqual(raised, step)
            np.testing.assert_allclose(np.subtract(there, place), [0, floor, 0], atol=1e-6)

    def test_the_suggested_frame_leaves_time_to_open_the_hand(self):
        def door(first):
            grip = dict(rightHand=dict(anchor="handle-outside"))
            poses = [dict(frame=0, way="auto"), dict(frame=first, **grip), dict(frame=first+15, **grip),
                     dict(frame=first+45, rightHand=dict(relax=True))]
            return chosen(poses=poses, kits=[dict(preset="sedan")])[1]
        late = door(45)
        self.assertFalse(late["done"])
        frame = int(late["why"].split("at frame ")[1].split()[0])
        self.assertTrue(door(frame)["done"], late["why"])
        self.assertFalse(door(frame-1)["done"])
        self.assertGreaterEqual(late["needsSeconds"], frame/30)


if __name__ == "__main__":
    unittest.main()
