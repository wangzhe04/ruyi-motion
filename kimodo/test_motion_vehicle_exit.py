"""An exit to the rear of the pickup must turn the feet before counting the walk."""
import numpy as np

import motion_plan
import motion_recipes
from test_motion_keys import KeyTests, LEG


REAR = "exit-high-car-to-rear"


class VehicleExitTests(KeyTests):
    def test_rear_exit_is_listed_and_keeps_the_original_climb_and_door(self):
        self.assertIn(REAR, motion_plan.guide(dict(example="list"))["examples"])
        self.assertIn(REAR, " ".join(motion_recipes.index()))
        front = motion_recipes.example("exit-high-car-climb-down")["request"]
        rear = motion_plan.guide(dict(example=REAR))["example"]["request"]
        self.assertEqual(rear["objects"], front["objects"])
        self.assertEqual(rear["kits"], front["kits"])
        closed = front["objects"][0]["drive"]["strokes"][-1]["endFrame"]
        self.assertEqual([p for p in front["poses"] if p["frame"] <= closed],
                         [p for p in rear["poses"] if p["frame"] <= closed])
        self.assertGreater(front["poses"][-1]["pelvis"]["position"][2], 0)
        self.assertFalse([gap for gap in motion_plan.plan(rear)["gaps"] if gap["must"]])

    def test_feet_change_sides_in_the_turn_then_step_twice_toward_negative_z(self):
        request = motion_recipes.example(REAR)["request"]
        turn, walk, stop = request["poses"][-3:]
        self.assertEqual((turn["move"], walk["move"], walk["steps"]), ("turn", "walk", 2))
        self.assertFalse(any({"leftFoot", "rightFoot"} & p.keys() for p in (turn, walk, stop)))
        result, data, _ = self.author(**request)
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        a, b = turn["frame"], walk["frame"]
        self.assertEqual({s["foot"] for s in keys["steps"] if a < s["frame"] <= b}, {"left", "right"})
        self.assertEqual(sorted(s["foot"] for s in keys["steps"] if s["frame"] > b), ["left", "right"])
        xyz = data["posed_joints"]
        x = xyz[:, LEG["left"][-1], 0] - xyz[:, LEG["right"][-1], 0]
        self.assertGreater(x[a], .1)
        self.assertLess(x[b:].max(), -.1)
        # The stance changes world sides, but the knees stay apart relative to the hips.
        knees = xyz[a:, LEG["left"][1]] - xyz[a:, LEG["right"][1]]
        left = data["global_rot_mats"][a:, 0, :, 0]
        self.assertGreater(np.sum(knees*left, axis=1).min(), .05)
        self.assertLess(data["global_rot_mats"][b:, 0, 2, 2].max(), -.95)
        self.assertLess(xyz[-1, 0, 2] - xyz[b, 0, 2], -.5)
