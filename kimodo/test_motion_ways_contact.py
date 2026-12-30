"""Automatic reaches while a hand stays put, and as an object starts to follow it."""
import unittest

import numpy as np

import motion_keys
from test_motion_keys import KeyTests, SK, solver

LOW, HIGH = [-.17, .2, .35], [-.17, 1.3, .35]


def reach(hand, final=90, target=HIGH, **more):
    return [dict(frame=0, way="auto"), dict(frame=45, rightHand=hand), dict(frame=final, rightHand=dict(position=target), **more)]


def chosen(poses, **more):
    args = motion_keys.prepared(dict(poses=poses, **more))
    motion_keys.validate(args)
    return motion_keys.chosen(args)


class Contact(KeyTests):
    def test_a_hand_fixed_to_a_moving_object_still_walks_with_it(self):
        box = dict(name="box", keys=[dict(frame=30, position=[-.17, 1.3, .4]), dict(frame=90, position=[-.17, 1.3, 1.6])])
        hand = dict(position=[0, 0, 0], space="box")
        args = dict(poses=[dict(frame=0, way="auto"), dict(frame=30, rightHand=hand), dict(frame=90, rightHand=hand)],
                    objects=[box], contacts=[dict(joint="right-hand", object="box", startFrame=30, endFrame=91)])
        result, data, _ = self.author(**args)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertTrue(any(p.get("move") == "walk" for p in keys["ways"][0]["wrote"]))
        motion_keys.verify(data, args, result, new=True)

    def test_rise_starts_only_after_the_contact(self):
        for named in (dict(way="stand"), {}):
            with self.subTest(named=named):
                args = dict(poses=reach(dict(position=LOW), **named),
                            contacts=[dict(joint="right-hand", startFrame=45, endFrame=75)])
                result, data, tracks = self.author(**args)
                keys = result["keys"]
                self.assertTrue(keys["passed"], keys["warnings"])
                self.assertTrue(all(row["done"] for row in keys["ways"]))
                palm = solver.points(tracks, SK, "right-hand")
                self.assertLess(np.linalg.norm(palm[45:75]-LOW, axis=1).max(), .01)
                self.assertLess(np.linalg.norm(palm[90]-HIGH), .02)
                self.assertLess(np.ptp(tracks["root_positions"][45:75], axis=0).max(), .01)
                motion_keys.verify(data, args, result, new=True)

    def test_there_is_no_time_for_the_step_until_release(self):
        contacts = [dict(joint="right-hand", startFrame=45, endFrame=75)]
        poses = reach(dict(position=LOW), target=[-.17, 1.3, 1.6], way="stand")
        _, (_, row) = chosen(poses, contacts=contacts)
        self.assertFalse(row["done"])
        self.assertIn("needsSeconds", row)
        self.assertIn("there is no time", row["why"])
        poses[-1]["frame"] = 135
        filled, (_, row) = chosen(poses, contacts=contacts)
        self.assertTrue(row["done"])
        moves = [pose["frame"] for pose in filled["poses"] if "move" in pose or pose.get("rightHand", {}).get("space") == "chest"]
        self.assertTrue(moves and min(moves) >= 75)

    def test_a_hand_that_needs_no_body_still_delays_the_next_walk(self):
        contacts = [dict(joint="right-hand", startFrame=45, endFrame=75)]
        for named in (dict(way="stand"), {}):
            with self.subTest(named=named):
                poses = reach(dict(position=HIGH), target=[-.17, 1.3, 1.6], **named)
                filled, rows = chosen(poses, contacts=contacts)
                self.assertFalse(rows[-1]["done"])
                self.assertIn("frame 102 or later", rows[-1]["why"])
                self.assertFalse(any("move" in p for p in filled["poses"]))
                if named:
                    self.assertTrue(rows[0]["done"])
                    self.assertNotIn("wrote", rows[0])
                free, rows = chosen(poses)
                self.assertTrue(rows[-1]["done"])
                self.assertEqual([p["frame"] for p in free["poses"] if p.get("move") == "walk"], [45])
                poses[-1]["frame"] = 102
                later, rows = chosen(poses, contacts=contacts)
                self.assertTrue(rows[-1]["done"])
                self.assertEqual([p["frame"] for p in later["poses"] if p.get("move") == "walk"], [74])
                if named:
                    args = dict(poses=poses, contacts=contacts)
                    result, data, tracks = self.author(**args)
                    self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
                    self.assertLess(np.linalg.norm(solver.points(tracks, SK, "right-hand")[45:75]-HIGH, axis=1).max(), .01)
                    self.assertLess(np.ptp(tracks["root_positions"][45:75], axis=0).max(), .01)
                    motion_keys.verify(data, args, result, new=True)

    def test_the_other_hand_cannot_start_a_walk_during_contact(self):
        poses = [dict(frame=0, way="auto"), dict(frame=45, rightHand=dict(position=HIGH)), dict(frame=56),
                 dict(frame=90, rightHand=dict(relax=True), leftHand=dict(position=[.17, 1.3, 1.6]), way="stand")]
        _, (first, second) = chosen(poses, contacts=[dict(joint="right-hand", startFrame=45, endFrame=75)])
        self.assertEqual((first["done"], second["done"]), (True, False))
        self.assertIn("frame 102 or later", second["why"])

    def test_a_single_frame_is_not_enough_to_stand_after_release(self):
        contacts = [dict(joint="right-hand", startFrame=45, endFrame=90)]
        for named in (dict(way="stand"), {}):
            with self.subTest(named=named):
                poses = reach(dict(position=LOW), **named)
                filled, rows = chosen(poses, contacts=contacts)
                self.assertFalse(rows[-1]["done"])
                self.assertNotIn("pelvis", filled["poses"][-1])
                self.assertIn("frame 104 or later", rows[-1]["why"])
                poses[-1]["frame"] = 104
                _, rows = chosen(poses, contacts=contacts)
                self.assertTrue(all(row["done"] for row in rows))

    def test_touch_begins_on_next_frame_or_continues_without_a_gap(self):
        for spans in ([(46, 75)], [(45, 60), (60, 75)]):
            with self.subTest(spans=spans):
                contacts = [dict(joint="right-hand", startFrame=a, endFrame=b) for a, b in spans]
                args = dict(poses=reach(dict(position=LOW)), contacts=contacts)
                result, data, tracks = self.author(**args)
                self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
                self.assertLess(np.ptp(tracks["root_positions"][45:75], axis=0).max(), .01)
                palm = solver.points(tracks, SK, "right-hand")
                self.assertLess(np.linalg.norm(palm[45:75]-LOW, axis=1).max(), .01)
                motion_keys.verify(data, args, result, new=True)


class Pickup(KeyTests):
    def test_the_pickup_is_known_even_if_the_cup_is_thrown_later(self):
        cup = dict(name="cup", origin=LOW, held=[dict(joint="right-hand", startFrame=45, endFrame=91)],
                   flights=[dict(startFrame=91, radiusMetres=.035, bounce=.6)])
        release = dict(frame=120, rightHand=dict(relax=True))
        _, local = chosen([*reach(dict(space="cup", position=[0, 0, 0])), release], objects=[cup])
        _, world = chosen([*reach(dict(position=LOW)), release], objects=[cup])
        self.assertEqual(local[0]["frame"], 45)
        self.assertEqual(local, world)

    def test_a_hand_reaches_the_cup_as_it_picks_it_up(self):
        cup = dict(name="cup", origin=LOW, held=[dict(joint="right-hand", startFrame=45, endFrame=91)])
        args = dict(poses=reach(dict(space="cup", position=[0, 0, 0])), objects=[cup])
        result, data, tracks = self.author(**args)
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        self.assertLess(np.linalg.norm(solver.points(tracks, SK, "right-hand")[45]-LOW), .02)
        _, world = chosen(reach(dict(position=LOW)), objects=[cup])
        self.assertEqual(result["keys"]["ways"], world)
        motion_keys.verify(data, args, result, new=True)

    def test_moving_cup_uses_the_key_at_pickup_but_not_afterwards(self):
        cup = dict(name="cup", origin=[0, 1, 0], keys=[dict(frame=0, position=[0, 1, 0]), dict(frame=45, position=[-.17, .2, .45], degrees=90)],
                   held=[dict(joint="right-hand", startFrame=45, endFrame=91)])
        poses = reach(dict(space="cup", position=[.1, 0, 0]))
        _, local = chosen(poses, objects=[cup])
        _, world = chosen(reach(dict(position=LOW)), objects=[cup])
        self.assertEqual(local, world)
        # Once carried the cup is wherever the carrier puts it, not back on the floor.
        poses[1] = dict(frame=45)
        poses[-1] = dict(frame=90, leftHand=dict(space="cup", position=[.1, 0, 0]))
        _, (row,) = chosen(poses, objects=[cup])
        self.assertEqual((row["part"], row["done"]), ("body", False))

    def test_a_snapped_object_is_placed_by_the_hand(self):
        cup = dict(name="cup", points=[0, 1, 0], held=[dict(joint="right-hand", startFrame=45, endFrame=91, snap=True)])
        poses = [dict(frame=0, way="auto"), dict(frame=45, rightHand=dict(space="cup", position=[0, 0, 0])), dict(frame=90)]
        _, (row,) = chosen(poses, objects=[cup])
        self.assertEqual((row["part"], row["done"]), ("body", False))


if __name__ == "__main__":
    unittest.main()
