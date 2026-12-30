"""Support advice should follow the actor's proportions and the scene's actual floor."""
import unittest

import plugin


def plan(scale, ground, path, hold="left-foot@ground"):
    support = [hold, "right-foot@ground"]
    poses = [dict(frame=40*i, name=f"Stand {i}", support=support,
                  pelvis=dict(position=[.25, ground+scale*y, -.18+scale*z])) for i, (y, z) in enumerate(path)]
    return plugin.call("motion_plan", dict(poses=poses, groundMetres=ground, characterScale=scale))


def gaps(result, kind):
    return [row for row in result["gaps"] if row["kind"] == kind]


class PlanningGround(unittest.TestCase):
    def test_rise_relative_to_floor_does_not_abandon_a_foot(self):
        for scale, ground in ((.4, 2.), (.77, -.8), (1., 2.), (1.27, -.6), (2.5, 1.4)):
            with self.subTest(scale=scale, ground=ground):
                first = [(.12, 0.), (.5, .175)]
                for height, travel, missed in ((1., .35, False), (1., .9, False), (1., .91, True), (1.6, .35, True)):
                    report = plan(scale, ground, first+[(height, travel)])
                    self.assertEqual(bool(gaps(report, "limb_left_behind")), missed)
                held = plan(scale, ground, first+[(1., .35)], "left-hand@wall")
                problem, = gaps(held, "limb_left_behind")
                self.assertIn("left-hand", problem["why"])

    def test_standing_height_uses_ground_relative_metres(self):
        for scale, ground in ((.4, -.2), (.71, 1.1), (1., -.34), (1.23, .18), (2.5, -.42)):
            for height in (.89999, .9, .95, .96499, .965, .99):
                with self.subTest(height=height, scale=scale):
                    result = plan(scale, ground, [(height, 0.)]*3)
                    seen = gaps(result, "half_squat")
                    self.assertEqual(bool(seen), .9 <= height < .965)
                    if seen:
                        self.assertIn(f"{scale*height:.2f} m above ground", seen[0]["why"])
                    self.assertAlmostEqual(result["poses"][0]["pelvis"]["position"][1], ground+scale*height)

    def test_large_authored_kneel_and_invalid_dimensions(self):
        result = plugin.call("motion_plan", dict(sequence=dict(example="ground-slide", brace=True, tool="pad",
                               side="left", yawDegrees=179, origin=[.8, .4, .2], period=48, strokeFrames=48),
                               characterScale=2.5, poses=[dict(frame=0)]))
        self.assertFalse(gaps(result, "limb_left_behind"))
        for scale, ground in ((0., 0.), (True, 0.), ("large", .2), (1., None), (1., "floor")):
            with self.assertRaises(ValueError):
                plugin.call("motion_plan", dict(characterScale=scale, groundMetres=ground,
                            poses=[dict(frame=0, name="start", support=["left-foot@ground"], pelvis=[0., .9, 0.])]))


if __name__ == "__main__":
    unittest.main()
