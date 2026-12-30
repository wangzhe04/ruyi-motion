"""Read back the moving load itself. A clear hand does not imply a clear object."""
from copy import deepcopy
import unittest

import numpy as np

import motion_keys
from motion_load_clearance import collisions
import motion_rules
from motion_solids import turned
from test_motion_keys import KeyTests
from test_motion_way_path import pull


def box(name, center=(0., 0., 0.), half=.05, **options):
    return dict(name=name, boxMin=(np.array(center)-half).tolist(), boxMax=(np.array(center)+half).tolist(), **options)


def motion(x=(0., 0.), yaw=None):
    angles = [0.]*len(x) if yaw is None else yaw
    return np.array([turned((0., y, 0.)) for y in angles]), np.array([[t, 0., 0.] for t in x])


def scene(*obstacles):
    hold = dict(joint="left-hand", startFrame=0, endFrame=2)
    return dict(objects=[dict(name="load", held=[hold])], obstacles=list(obstacles))


class Sweep(unittest.TestCase):
    def test_a_single_frame_window_keeps_the_absolute_frame_and_no_neighbours(self):
        args = scene(box("case", object="load"), box("rail"))
        args["objects"][0]["held"][0].update(startFrame=1, endFrame=6)
        moving = {"load": motion([0., -.3, 0., 0., .3, -.3])}
        row, = collisions(args, moving, 6, window=[3, 4])
        self.assertEqual((row["startFrame"], row["peakFrame"], row["endFrame"]), (3, 3, 4))
        self.assertNotIn("betweenFrames", row)
        self.assertFalse(collisions(args, moving, 6, window=[4, 5]))
        self.assertFalse(collisions(args, moving, 6, window=[3, 3]))

    def test_a_window_never_checks_the_intervals_outside_its_endpoints(self):
        args = scene(box("case", object="load", half=.02), box("rail", half=.02))
        args["objects"][0]["held"][0].update(endFrame=5)
        moving = {"load": motion([-.2, .2, .2, -.2, -.2])}
        self.assertFalse(collisions(args, moving, 5, window=(1, 3)))
        row, = collisions(args, moving, 5, window=(2, 4))
        self.assertEqual((row["startFrame"], row["endFrame"], row["betweenFrames"]), (2, 4, [2, 3]))
        self.assertEqual(row["fraction"], .5)

    def test_translation_across_two_obstacles_between_clear_frames(self):
        args = scene(box("case", object="load", half=.035), box("post", [-.08, 0, 0], .01), box("rail", [.08, 0, 0], .01))
        rows = collisions(args, {"load": motion([-.24, .24])}, 2)
        self.assertEqual([r["obstacle"] for r in rows], ["post", "rail"])
        self.assertEqual([r["fraction"] for r in rows], [.3333, .6667])
        for row in rows:
            self.assertEqual((row["startFrame"], row["endFrame"], row["peakFrame"]), (0, 2, 0))
            self.assertEqual(row["betweenFrames"], [0, 1])
            self.assertEqual(row["depthMetres"], .045)
            self.assertIn(row["obstacle"], row["fix"])

    def test_rotating_tip_at_a_stationary_grip_and_nonzero_origin(self):
        blade = box("blade", [3.2, 0, 0], [.20, .015, .014], object="load")
        args = scene(blade, box("post", [.35, 0., 0.], .02))
        args["objects"][0]["origin"] = [3., 0., 0.]
        self.assertFalse(collisions(args, {"load": motion(yaw=[-55., -55.])}, 2))
        row, = collisions(args, {"load": motion(yaw=[-55., 55.])}, 2)
        self.assertEqual(row["fraction"], .5)
        self.assertGreater(row["depthMetres"], .03)

    def test_moving_solid_uses_its_own_track_and_two_holds_only_count_once(self):
        args = scene(box("tray", object="load"), box("lid", object="other"))
        args["objects"].append(dict(name="other"))
        moving = {"load": motion([-.2, .2]), "other": motion([.2, -.2])}
        original, = collisions(args, moving, 2)
        self.assertEqual((original["otherObject"], original["fraction"]), ("other", .5))
        args["objects"][1]["held"] = [dict(joint="right-hand", startFrame=0, endFrame=2)]
        self.assertEqual(collisions(args, moving, 2), [original])
        args["objects"][1]["held"][0].update(startFrame=1, snap=True)
        self.assertFalse(collisions(args, moving, 2))

    def test_opposite_motion_can_double_the_closing_speed(self):
        args = scene(box("tip", object="load", half=.01), box("tab", object="other", half=.01))
        args["objects"].append(dict(name="other"))
        moving = {"load": motion([-.05, .05]), "other": motion([.05, -.05])}
        row, = collisions(args, moving, 2)
        self.assertEqual((row["fraction"], row["depthMetres"]), (.5, .02))

    def test_limit_keeps_the_deepest_crossings_even_if_late_in_the_scene(self):
        args = scene(box("tray", object="load"), *(box(str(i), [.08-i*.001, 0., 0.]) for i in range(60)))
        rows = collisions(args, {"load": motion()}, 2)
        self.assertEqual([int(r["obstacle"]) for r in rows], list(range(59, 35, -1)))

    def test_a_hold_ends_exclusively_and_an_unheld_path_is_ignored(self):
        args = scene(box("load", object="load"), box("shelf"))
        args["objects"][0]["held"][0].update(startFrame=1, endFrame=3)
        self.assertFalse(collisions(args, {"load": motion([0., .2, .2, 0.])}, 4))
        row, = collisions(args, {"load": motion([0., 0., 0., 0.])}, 4)
        self.assertEqual((row["startFrame"], row["endFrame"]), (1, 3))
        self.assertIn("pickup", row["fix"])

    def test_softness_ghosts_same_object_and_contact_are_not_crossings(self):
        args = scene(box("load", object="load"), box("handle", object="load"), box("guide", ghost=True),
                     box("floor", [0., -.1, 0.]), box("touch", [.095, 0., 0.]), box("pad", [0., 0., .08], soft=.016))
        moving = {"load": motion()}
        self.assertFalse(collisions(args, moving, 2))
        args["obstacles"][-1]["soft"] = .01
        args["obstacles"].pop(1)
        row, = collisions(args, moving, 2)
        self.assertEqual((row["obstacle"], row["depthMetres"], row["toleranceMetres"]), ("pad", .02, .015))

    def test_round_material_can_clear_a_corner_inside_its_bounding_box(self):
        cylinder = {"shape": "cylinder", "name": "drum", "from": [0., -.2, 0.], "to": [0., .2, 0.], "radius": .1}
        for piece, post in ((cylinder, box("post")), (box("post"), cylinder)):
            with self.subTest(load=piece["name"]):
                def test(offset):
                    args = scene(dict(piece, object="load"), post)
                    turn, pos = motion()
                    return collisions(args, {"load": (turn, pos+[offset, 0., offset])}, 2)
                self.assertFalse(test(.13))
                row, = test(.11)
                self.assertAlmostEqual(row["depthMetres"], .1-.06*np.sqrt(2), places=5)

    def test_ring_has_a_hole_and_a_material_rim(self):
        ring = dict(shape="ring", name="rim", object="load", radius=.2, axis=[0., 1., 0.], center=[0., 0., 0.], thickness=.04)
        bar = {"shape": "capsule", "name": "bar", "from": [0., -.2, 0.], "to": [0., .2, 0.], "radius": .02}
        args = scene(ring, bar)
        self.assertFalse(collisions(args, {"load": motion()}, 2))
        row, = collisions(args, {"load": motion([.18, .18])}, 2)
        self.assertAlmostEqual(row["depthMetres"], .02)

    def test_turning_boxes_can_have_overlapping_bounds_without_touching(self):
        piece = box("blade", half=[.24, .03, .03], object="load")
        args = scene(piece, box("other", [.07, 0., .07], [.24, .03, .03], turn=[0., 45., 0.]))
        self.assertFalse(collisions(args, {"load": motion(yaw=[45., 45.])}, 2))
        row, = collisions(args, {"load": motion(yaw=[-45., -45.])}, 2)
        self.assertAlmostEqual(row["depthMetres"], .06)


class Feedback(KeyTests):
    @staticmethod
    def request():
        # A shorter first pull leaves the pot below the board even though the grip has already cleared its lip.
        args = pull()
        args["poses"][3]["rightHand"]["position"][2] = .27
        return args

    def test_a_clear_hand_and_a_buried_load_trigger_a_verified_second_route(self):
        args = self.request()
        original = deepcopy(args)
        with motion_rules.by(11):
            old, first, _ = self.author(**args)
        self.assertTrue(old["keys"]["passed"])
        self.assertNotIn("loadClearance", old["keys"])
        self.assertNotIn("path", old["keys"]["wayRequests"][0])
        motion_keys.verify(first, args, old)
        result, data, _ = self.author(**args)
        self.assertEqual(args, original)
        keys = result["keys"]
        self.assertTrue(keys["passed"])
        self.assertFalse(keys.get("loadClearance"))
        report = keys["wayRequests"][0]["path"]
        self.assertTrue(report["done"])
        self.assertIn("hand cleared", report["why"])
        self.assertGreater(report["clearanceMetres"], .005)
        self.assertGreaterEqual(keys["interaction"]["scoreV2"], old["keys"]["interaction"]["scoreV2"])
        self.assertFalse(np.array_equal(first["local_rot_mats"], data["local_rot_mats"]))
        motion_keys.verify(data, args, result, new=True)

    def test_a_named_action_keeps_its_motion_but_the_load_is_still_checked(self):
        args = self.request()
        args["poses"][3]["way"] = "bend"
        with motion_rules.by(11):
            old, first, _ = self.author(**args)
        result, data, _ = self.author(**args)
        keys = result["keys"]
        for name in ("local_rot_mats", "root_positions"):
            np.testing.assert_array_equal(first[name], data[name])
        self.assertEqual(keys["wayRequests"], old["keys"]["wayRequests"])
        self.assertEqual(keys["passed"], old["keys"]["passed"])
        row = keys["loadClearance"][0]
        self.assertEqual((row["solid"], row["obstacle"], row["joint"]), ("vessel", "upper", "right-hand"))
        self.assertGreater(row["depthMetres"], .04)
        self.assertIn("upper", row["fix"])
        motion_keys.verify(data, args, result, new=True)
        for change in ("remove", "alter"):
            wrong = deepcopy(result)
            if change == "remove":
                wrong["keys"].pop("loadClearance")
            else:
                wrong["keys"]["loadClearance"][0]["depthMetres"] = 0.
            with self.assertRaises(ValueError):
                motion_keys.verify(data, args, wrong, new=True)


if __name__ == "__main__":
    unittest.main()
