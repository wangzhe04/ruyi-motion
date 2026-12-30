"""Editable walk, turn and descent at a chair. Warnings never change the chosen pose."""
import copy
import unittest

import numpy as np

import motion_keys
import motion_kit
import motion_plan
import motion_rules
import motion_seat_approach
import motion_steps
from test_motion_keys import KeyTests


def example(preset="chair", **placement):
    req = motion_plan.guide(dict(kit=preset))["seatApproach"]["request"]
    req["kits"][0].update(placement)
    return req


def plan(args):
    return motion_keys.walked(args, None, motion_keys.length(args))[:2]


class SeatApproach(KeyTests):
    def test_guided_request_reaches_the_seat_with_planted_feet(self):
        with motion_rules.by(11):
            for preset, side, yaw in (("chair", "right", 37.), ("stool", "left", -179.9)):
                with self.subTest(preset=preset):
                    req = example(preset, side=side, yawDegrees=yaw, position=[.38, 0., -.7])
                    expanded = motion_kit.expand(req)
                    stepped, notes = plan(expanded)
                    self.assertEqual(notes, [])
                    self.assertEqual([len(g["falls"]) for g in stepped["gait"]], [4, 5])
                    result, data, tracks = self.author(**req)
                    keys = result["keys"]
                    self.assertTrue(keys["passed"], keys["warnings"])
                    self.assertEqual(keys["clearance"], [])
                    self.assertEqual(keys["warnings"], [])
                    target = expanded["poses"][-1]["pelvis"]["position"]
                    np.testing.assert_allclose(tracks["posed_joints"][-1, 0], target, atol=.002)
                    foot = tracks["posed_joints"][138:, [69, 74]]
                    self.assertLess(np.linalg.norm(foot-foot[-1], axis=2).max(), .003)
                    front = np.array([np.sin(np.radians(yaw)), 0., np.cos(np.radians(yaw))])
                    forward = tracks["global_rot_mats"][:, 0, :, 2] @ front
                    self.assertLess(forward[72], -.99)
                    self.assertGreater(forward[138:].min(), .98)
                    if motion_rules.NOW >= 11:
                        self.assertTrue(motion_keys.verify(data, req, result)["passed"])

    def test_joining_a_world_heading_and_respecting_the_chosen_turn(self):
        with motion_rules.by(11):
            for yaw, side in ((179.999, "left"), (-179.999, "right")):
                req = example(yawDegrees=yaw, side=side)
                req["poses"][0]["pelvis"] = dict(position=[0., .99, -1.645], yawDegrees=0.)
                poses = motion_kit.expand(req)["poses"]
                self.assertLess(abs(poses[1]["pelvis"]["yawDegrees"]), .002)
                self.assertEqual(poses[2]["pelvis"]["yawDegrees"], yaw)
                req["poses"][1]["pelvis"]["yawDegrees"] = 360.
                self.assertEqual(motion_kit.expand(req)["poses"][1]["pelvis"]["yawDegrees"], 360.)
            req = example(yawDegrees=180., anchors={"seat-approach": dict(yawDegrees=180.)})
            req["poses"][0]["pelvis"]["yawDegrees"] = 0.
            self.assertEqual(motion_kit.expand(req)["poses"][1]["pelvis"]["yawDegrees"], 360.)

    def test_high_deep_seat_at_a_different_ground_level(self):
        with motion_rules.by(11):
            scale = 1.25
            measures = dict(seatWidth=.44*scale, seatDepth=.44*scale, seatHeight=.62*scale, thick=.05*scale, backHeight=.88*scale)
            req = example(side="right", yawDegrees=179.99, position=[.35, -.1, -.63], measures=measures)
            req.update(characterScale=scale, groundMetres=-.1)
            req["poses"][0]["pelvis"]["offset"][2] *= scale
            result, _, _ = self.author(**req)
            self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
            self.assertEqual(result["keys"]["clearance"], [])

    def test_the_final_seat_and_an_authored_approach_stay_as_written(self):
        original = dict(kits=[dict(preset="chair", side="right", measures=dict(seatDepth=.5),
                                   anchors={"seat": dict(position=[.04, .6, .03]),
                                            "seat-stand": dict(position=[.03, .91, .47], yawDegrees=5.)})],
                        poses=[dict(frame=0, pelvis=dict(anchor="seat-stand")),
                               dict(frame=36, pelvis=dict(anchor="seat"))])
        with motion_rules.by(10):
            old = motion_kit.expand(original)
            guide = motion_kit.guide("chair")
            self.assertNotIn("seatApproach", guide)
            self.assertNotIn("seat-lower", guide["places"])
        with motion_rules.by(11):
            self.assertEqual(old, motion_kit.expand(original))
            kit = motion_kit.Kit(original["kits"][0], .8)
            self.assertEqual(kit.anchors["seat-approach"]["position"], [.04, .792, .438])
            self.assertEqual(kit.anchors["seat-lower"]["position"][0], .04)
            self.assertNotIn("seatApproach", motion_kit.guide("pickup"))

    def test_walk_straight_to_seat_gets_advice_not_an_edit(self):
        with motion_rules.by(11):
            req = example()
            req["poses"] = [req["poses"][0], *req["poses"][-2:]]
            expanded = motion_kit.expand(req)
            saved = copy.deepcopy(expanded)
            _, notes = plan(expanded)
            self.assertEqual(expanded, saved)
            self.assertTrue(any("end in a seated pose" in n and "175" in n for n in notes))
            self.assertFalse(any(motion_keys.decisive(n) for n in notes))
        with motion_rules.by(10):
            self.assertFalse(any("end in a seated pose" in n for n in plan(expanded)[1]))

    def test_back_direction_is_advisory_only_and_requires_a_unique_back(self):
        import motion_keys_solve as solver
        with motion_rules.by(11):
            req = example(yawDegrees=39., position=[.6, .7, -1.3], side="right", name="blue")
            req.update(characterScale=.8, groundMetres=.7)
            for pose in req["poses"]:
                pose["pelvis"]["anchor"] = "blue-"+pose["pelvis"]["anchor"]
                if pose["frame"] >= 175:
                    pose["pelvis"]["yawDegrees"] = -141.
                    pose["support"][-1] = "pelvis@blue-seat"
            args = motion_kit.expand(req)
            notes = plan(args)[1]
            match = [s for s in notes if "faces the back" in s]
            self.assertEqual(len(match), 1)
            self.assertIn("blue-seat", match[0])
            self.assertIn("39.0", match[0])
            self.assertFalse(motion_keys.decisive(match[0]))
            fit = motion_keys.fit(args)
            scene = solver.scene(fit)
            seat, back = fit["obstacles"]
            for obstacles in ([seat], [seat, back, back], [seat, dict(back, object="carriage")],
                              [seat, dict(back, turn=[10., 39., 0.])], [seat, dict(back, ghost=True)]):
                self.assertEqual(motion_seat_approach.advice(dict(fit, obstacles=obstacles), scene), [])
            for poses in (fit["poses"][-2:], [dict(p, support=list(motion_steps.BOTH)) for p in fit["poses"]]):
                self.assertEqual(motion_seat_approach.advice(dict(fit, poses=poses), scene), [])


if __name__ == "__main__":
    unittest.main()
