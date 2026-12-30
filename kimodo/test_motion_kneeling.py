"""An editable low sweep, checked on actual forward kinematics and skin rather than on the keys."""
import json
import unittest

import numpy as np

import motion_fixes
import motion_keys
import motion_keys_solve
import motion_rules
import motion_surface_check
from motion_around import of_request
from motion_interaction import angles
from motion_kneeling import DOWN, UP, kneel_slide
from test_motion_readback import SK


class KneelSlide(unittest.TestCase):
    def test_span_is_exclusive_and_independent_of_entrance_and_recovery(self):
        with motion_rules.by(20):
            for period, frames in ((24, 24), (37, 93), (48, 24*48), (90, motion_keys.MAX_FRAMES-DOWN-UP-1)):
                a = kneel_slide("left", yaw=-123., origin=(-.4, .24, .15), period=period, frames=frames, scale=.81)
                json.dumps(a, allow_nan=False)
                motion_keys.validate(a, a["frames"])
                self.assertEqual(a["frames"], DOWN+frames+UP+1)
                self.assertLessEqual(len(a["poses"]), 160)
                times = [p["frame"] for p in a["poses"]]
                self.assertEqual(times, sorted(set(times)))
                self.assertEqual(times[0], 0)
                self.assertEqual(times[-1], a["frames"]-1)
                self.assertEqual(a["groundMetres"], .24)
                np.testing.assert_allclose(a["poses"][0]["pelvis"]["position"][::2], [-.4, .15])
                self.assertEqual({r["part"] for r in a["surfaceChecks"]}, {"left-hand", "left-knee"})
                for row in a["surfaceChecks"]:
                    self.assertEqual((row["startFrame"], row["endFrame"]), (DOWN, DOWN+frames))
                    self.assertTrue(row["support"])
        with motion_rules.by(19):
            self.assertFalse(any("support" in row for row in kneel_slide()["surfaceChecks"]))

    def test_invalid_timing_side_scale_and_width(self):
        for changes in (dict(period=0), dict(frames=True), dict(period=90, frames=24*90), dict(frames=999999), dict(side="both"),
                        dict(scale=0.), dict(amplitude=-.01), dict(amplitude=.21), dict(origin=(0., float("nan"), 0.))):
            with self.assertRaises(ValueError):
                kneel_slide(**changes)

    def test_actual_sliding_palm_and_single_knee_at_different_headings(self):
        with motion_rules.by(20):
            sequence = dict(sequence=dict(example="ground-slide", side="right", strokeFrames=240, period=30),
                            poses=[dict(frame=0, name="ready")])
            self.assertEqual(motion_keys.prepared(dict(sequence, layers=dict(alive=.1)))["layers"]["alive"], .1)
            other_side = kneel_slide("left", yaw=68., scale=.83, origin=(.5, -.15, -1.), amplitude=.092, period=33, frames=86)
            for side, args in (("right", sequence), ("left", other_side)):
                args = motion_keys.prepared(args)
                self.assertEqual(args["layers"]["alive"], 0.)
                solved = motion_fixes.evidence(args, None, args["frames"], SK, {}, False)
                stage = of_request(solved[0], motion_keys_solve.replay(solved[3], SK), SK)
                rows = args["surfaceChecks"]
                n = rows[0]["endFrame"]-DOWN
                other = "right" if side == "left" else "left"
                opposite = dict(rows[1], part=other+"-knee")
                del opposite["support"]
                report = motion_surface_check.report(stage, rows+[opposite])
                hand, knee, high = report["checks"]
                self.assertTrue(hand["passed"] and knee["passed"])
                self.assertEqual(high["withinToleranceFrames"], 0)
                self.assertEqual(hand["trace"]["palm"]["withHandFrames"], n)
                self.assertGreater(hand["trace"]["palm"]["patch"]["medianNearAreaShare"], .09)
                self.assertGreater(hand["trace"]["path"]["alsoMovingRelativeToRootFrames"], .8*n)
                self.assertGreaterEqual(hand["trace"]["path"]["reversals"], 3)
                supports = report["support"]["windows"][0]
                self.assertEqual(supports["withHands"]["vertical"]["insideFrames"], n)
                for part in supports["parts"]:
                    self.assertEqual(part["eligibleFrames"], n)
                    if part["part"].endswith("-foot"):
                        self.assertLess(part["excursionMetres"], .001)
                span = slice(DOWN, DOWN+n)
                self.assertGreater(np.ptp(stage.joint("Chest")[span, 0])+np.ptp(stage.joint("Chest")[span, 2]), .01)
                self.assertGreater(stage.root[0, 1]-stage.root[DOWN, 1], .37*stage.size)
                self.assertGreater(stage.root[-1, 1]-stage.root[DOWN, 1], .37*stage.size)
                joints = angles(stage)
                self.assertGreater(joints["wrist", side][span].min(), -56.)
                self.assertLess(joints["ankle", side][span].max(), 34.)


if __name__ == "__main__":
    unittest.main()
