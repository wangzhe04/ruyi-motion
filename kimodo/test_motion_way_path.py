"""A low grip can be reachable while the automatic step on the way out lifts the hand through a board."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import motion_keys
import motion_rules
from motion_solids import Solid, moved, turned
import motion_way_path as path
from test_motion_keys import KeyTests


def pull(*, yaw=0., left=False, height=.7, edge=.36, size=1., floor=0.):
    """Level load under a board. Both the board and the grip rotate with the scene."""
    side = "left" if left else "right"
    spin, base = turned((0, yaw, 0)), np.array([0., floor, 0.])
    sign = 1 if left else -1

    def point(x, y, z):
        return (base+spin @ (np.array([sign*x, y, z])*size)).round(6).tolist()

    def target(f, x, y, z, **more):
        return dict(frame=f, **more, **{side+"Hand": dict(position=point(x, y, z))})

    def box(name, low, high, **more):
        low, high = np.array(low)*size, np.array(high)*size
        if left:
            low[0], high[0] = -high[0], -low[0]
        return moved(dict(name=name, boxMin=low.tolist(), boxMax=high.tolist(), **more), base, yaw)

    poses = [dict(frame=0, way="auto", pelvis=dict(yawDegrees=yaw)), target(36, .16, .5, .27), target(55, .16, .39, .39),
             target(100, .16, .43, .19, ease="linear"), target(150, .18, 1.1, .37), target(180, .18, 1.1, .37)]
    solids = [box("lower", [-.42, .24, edge], [.10, .29, .77]), box("upper", [-.44, height, edge], [.10, height+.045, .78]),
              {"name": "vessel", "shape": "cylinder", "from": point(.16, .29, .555), "to": point(.16, .425, .555), "radius": .1*size, "object": "load"},
              box("grip", [-.18, .375, .355], [-.14, .405, .48], object="load")]
    hold = dict(joint=side+"-hand", startFrame=55, endFrame=181, hangs=True, level=True)
    return dict(poses=poses, obstacles=solids, objects=[dict(name="load", origin=point(.16, .39, .39), held=[hold])],
                frames=181, groundMetres=floor, characterScale=size)


def automatic(side="right"):
    return [dict(part=side+"-hand", done=True, write=[dict(frame=70, move="walk")])]


def unmarked(chosen):
    """Without the note for which hands the body was planned, and the one about a straighter back. Older rules do not write them."""
    filled, rows = chosen
    return {k: v for k, v in filled.items() if k != "_planned"}, [{k: v for k, v in row.items() if k != "straighter"} for row in rows or ()] or rows


class Geometry(unittest.TestCase):
    def test_open_face_is_in_the_boards_axes_and_metres_are_scaled(self):
        for yaw, size in ((0., .85), (-90., 1.2), (135., 1.5)):
            with self.subTest(yaw=yaw):
                args = pull(yaw=yaw, left=True, height=.76, floor=.28, size=size)
                found = path.opening(args, automatic("left")[0])
                self.assertEqual((found.first, found.pull, found.lift), (55, 100, 150))
                np.testing.assert_allclose(found.out, turned((0, yaw, 0)) @ [0., 0., -1.], atol=1e-6)
                self.assertAlmostEqual(found.depth, .265*size, delta=2e-6)

    def test_the_planner_only_reconsiders_a_generated_step(self):
        args, rows = pull(), automatic()
        self.assertTrue(path.eligible(args, rows))
        with motion_rules.by(11), patch.object(path, "trial", side_effect=AssertionError("Unexpected trial")):
            for change in (dict(way="bend"), dict(spine=dict(leanDegrees=0)), dict(rightFoot=dict(position=[-.1, 0, 0])),
                           dict(rightHand=dict(position=[-.16, .43, .19], thumb=[0., 1., 0.])), dict(ease="hold")):
                manual = deepcopy(args)
                manual["poses"][3].update(change)
                self.assertIs(path.guard(manual, rows), rows)
            self.assertIs(path.guard(dict(args, draft=True), rows), rows)
            self.assertIs(path.guard(dict(args, obstacles=args["obstacles"][2:]), rows), rows)
            self.assertIs(path.guard(dict(args, obstacles=args["obstacles"][:2]), rows), rows)
            self.assertIs(path.guard(pull(height=1.25), rows), rows)
            rows[0]["write"][0].pop("move")
            self.assertIs(path.guard(args, rows), rows)

    def test_clear_endpoints_do_not_prove_a_clear_sweep(self):
        block = Solid(dict(name="block", boxMin=[-.1, -.1, -.1], boxMax=[.1, .1, .1]))
        held = Solid({"name": "load", "shape": "cylinder", "from": [0., -.02, 0.], "to": [0., .02, 0.], "radius": .09})
        route = SimpleNamespace(load=[held], fixed=[block])

        def gap(start, end):
            return path.separation(route, np.tile(np.eye(3), (2, 1, 1)), np.array([start, end]), np.zeros(3))["block"]

        self.assertLess(gap([0, 0, -.3], [0, 0, .3]), 0)
        self.assertLess(gap([.16, 0, .16], [.16, 0, .16]), 0)
        self.assertGreater(gap([.17, 0, .17], [.17, 0, .17]), .008)

    def test_a_named_way_among_auto_targets_or_an_author_grip_is_left_alone(self):
        for change in (dict(way="bend"), dict(way="squat"), dict(rightHand=dict(position=[-.16, .43, .19], thumb=[.0, .7, 1.]))):
            with self.subTest(change=change):
                args = pull()
                args["poses"][3].update(change)
                args = motion_keys.prepared(args)
                previous, now = [], []
                with motion_rules.by(10):
                    old = motion_keys.chosen(args, feedback=previous)
                with patch.object(path, "trial", side_effect=AssertionError("Unexpected trial")):
                    current = motion_keys.chosen(args, feedback=now)
                self.assertEqual(unmarked(current), old)
                self.assertEqual(now, previous)
                self.assertEqual([r["way"] for r in now], [p["way"] for p in args["poses"] if "way" in p])

    def test_a_clear_body_is_not_enough_when_the_load_hits_a_side(self):
        scene = path.opening(pull(), automatic()[0])
        keys = dict(passed=True, interaction=dict(scoreV2=100, counts=dict(error=0)))
        before = dict(keys, passed=False), [], {}
        after = keys, [], {"upper": .06, "other": -.02}
        self.assertFalse(path.accepted(scene, before, after))

    def test_a_valid_original_path_gets_no_rewrite(self):
        rows, feedback = automatic(), [dict(frame=0, way="auto")]
        with motion_rules.by(11), patch.object(path, "trial", return_value=(dict(passed=True), [], {})) as solve:
            self.assertIs(path.guard(pull(), rows, feedback), rows)
            solve.assert_called_once()
        self.assertNotIn("path", feedback[0])


class Route(KeyTests):
    def test_the_verified_route_leaves_all_targets_and_moves_the_step_out_of_the_pull(self):
        args = pull(left=True, yaw=45., height=.8)
        before = deepcopy(args)
        with motion_rules.by(10):
            old, old_data, _ = self.author(**args)
        self.assertTrue(any(r["obstacle"] == "upper" for r in old["keys"]["clearance"]))
        self.assertNotIn("path", old["keys"]["wayRequests"][0])
        motion_keys.verify(old_data, args, old)
        result, data, _ = self.author(**args)
        self.assertEqual(args, before)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertFalse(keys["clearance"])
        report = keys["wayRequests"][0]["path"]
        self.assertTrue(report["done"])
        self.assertGreater(report["clearanceMetres"], .005)
        added = keys["ways"][0]["wrote"]
        self.assertFalse(any("move" in p and 55 < p["frame"] < 100 for p in added))
        self.assertTrue(any("position" in p.get("leftHand", {}) and 100 < p["frame"] < 115 for p in added))
        for p in args["poses"]:
            self.assertFalse(any("position" in q.get("leftHand", {}) for q in added if q["frame"] == p["frame"]))
        motion_keys.verify(data, args, result, new=True)

    def test_a_new_self_collision_leaves_the_original_poses_in_place(self):
        args, feedback = motion_keys.prepared(pull(edge=.30)), []
        with motion_rules.by(10):
            original = motion_keys.chosen(args)
        current = motion_keys.chosen(args, feedback=feedback)
        self.assertEqual(unmarked(current), original)
        note = feedback[0]["path"]
        self.assertFalse(note["done"])
        self.assertIn("upper", note["fix"])


if __name__ == "__main__":
    unittest.main()
