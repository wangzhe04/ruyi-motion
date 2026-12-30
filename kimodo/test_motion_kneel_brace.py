"""A knee brace, an actual pad and their composition on either side."""
import unittest

import numpy as np

import motion_fixes
import motion_keys
import motion_keys_solve
import motion_rules
import motion_sequence
import motion_surface_check
import motion_task
import plugin
from motion_around import of_request
from motion_kneeling import DOWN, UP, kneel_slide
from test_motion_readback import SK


def sample(**settings):
    return dict(sequence=dict(example="ground-slide", **settings), poses=[dict(frame=0)])


class KneeBrace(unittest.TestCase):
    def test_opt_in_earlier_recipes_keep_their_pose_fields(self):
        with motion_rules.by(22):
            plain = kneel_slide()
            for option in (dict(brace=True), dict(tool="pad"), dict(brace=False)):
                with self.assertRaisesRegex(ValueError, "23"):
                    motion_sequence.expand(sample(**option))
        with motion_rules.by(23):
            self.assertEqual(kneel_slide(brace=False, tool=None), plain)
            self.assertNotIn("objects", kneel_slide(brace=True))
            for option in (dict(brace=1), dict(brace="yes"), dict(tool=True), dict(tool="plane")):
                self.assertRaises(ValueError, kneel_slide, **option)
            for spec in (dict(example="grip-lift", brace=True), dict(example="pick-up-cup", tool="pad")):
                self.assertRaises(ValueError, motion_sequence.expand, dict(sequence=spec, poses=[dict(frame=0)]))

    def test_hold_persists_through_the_stop_and_keeps_the_total_length(self):
        with motion_rules.by(23):
            for side in ("left", "right"):
                for duration, period in ((24, 24), (93, 37), (1152, 48), (1325, 90)):
                    a = kneel_slide(side, frames=duration, period=period, yaw=-112., origin=(.75, -.25, .92),
                                    scale=1.07, brace=True, tool="pad")
                    motion_keys.validate(a)
                    times = [row["frame"] for row in a["poses"]]
                    self.assertLessEqual(len(times), 160)
                    self.assertEqual(times, sorted(set(times)))
                    self.assertEqual((times[0], times[-1], a["frames"]), (0, DOWN+duration+UP, DOWN+duration+UP+1))
                    stop = DOWN+duration
                    grip, = a["objects"][0]["held"]
                    self.assertEqual((grip["joint"], grip["startFrame"], grip["endFrame"]), (side+"-hand", DOWN, stop+5))
                    at = {row["frame"]: row for row in a["poses"]}
                    self.assertEqual(at[stop][side+"Hand"], at[stop+5][side+"Hand"])
                    palm, knee, bottom = a["surfaceChecks"]
                    self.assertEqual((palm["surface"], palm["face"], palm["part"]), ("padSurface", "top", side+"-hand"))
                    self.assertEqual((knee["surface"], knee["part"]), ("ground", side+"-knee"))
                    self.assertEqual(bottom["endFrame"], a["frames"])
                    self.assertEqual(a["taskChecks"]["touches"][0]["joint"], side+"-hand")
                    self.assertEqual(a["taskChecks"]["supports"][0]["startFrame"], 0)

    def test_opposite_palm_has_its_own_measurement(self):
        with motion_rules.by(23):
            self.assertNotIn("taskChecks", kneel_slide(brace=True))
        with motion_rules.by(24):
            for side, opposite in (("left", "right"), ("right", "left")):
                for tool in (None, "pad"):
                    take = kneel_slide(side, yaw=29., brace=True, tool=tool)
                    row, = take["taskChecks"]["bodyTouches"]
                    self.assertEqual(row, dict(joint=opposite+"-hand", part=opposite+"-knee", evidence="palm",
                                               startFrame=DOWN, endFrame=DOWN+240))
                    motion_keys.validate(take)
            self.assertNotIn("bodyTouches", kneel_slide(tool="pad")["taskChecks"])

    def test_sliding_and_rest_are_measured_on_the_replayed_body_and_prop(self):
        with motion_rules.by(23):
            req = dict(sample(side="left", brace=True, tool="pad", strokeFrames=93, period=33,
                              origin=[.9, .18, .7], yawDegrees=48.), characterScale=.77)
            self.assertTrue(plugin.call("motion_plan", req)["ready"])
            args = motion_keys.prepared(req)
            solved = motion_fixes.evidence(args, None, args["frames"], SK, {}, False)
            stage = of_request(solved[0], motion_keys_solve.replay(solved[3], SK), SK)
            seen = motion_surface_check.report(stage, args["surfaceChecks"])
            self.assertTrue(seen["passed"])
            hand, knee, bottom = seen["checks"]
            self.assertEqual([p["withinToleranceFrames"] for p in (hand, knee, bottom)], [93, 93, 268])
            self.assertGreater(hand["trace"]["palm"]["patch"]["medianNearAreaShare"], .1)
            result = motion_task.report(stage, {"surfaceChecks": seen}, args["taskChecks"], {})
            self.assertTrue(result["declaredPassed"], result)
            self.assertEqual(result["checks"]["touches"][0]["withinFrames"], 98)
            self.assertEqual(result["checks"]["supports"][0]["links"][0]["nearFrames"], 268)
            rotation, origin = stage.moving["pad"]
            self.assertLess(np.max(np.abs(rotation[:, 1, 1]-1.)), 1.e-6)
            self.assertGreater(np.linalg.norm(np.diff(origin[DOWN:DOWN+93], axis=0), axis=1).sum(), 1.)
            self.assertLess(np.ptp(origin[DOWN+98:], axis=0).max(), 1.e-5)


if __name__ == "__main__":
    unittest.main()
