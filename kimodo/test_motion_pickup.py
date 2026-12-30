"""The first moving sample and a declared later hold are independent."""
import json
import unittest

import numpy as np

import motion_picture_issues as issues
import motion_pickup as pickup
import motion_prop_support as support
import motion_rules
import test_motion_prop_support as fixtures


class Pickup(unittest.TestCase):
    def setUp(self):
        self.block = np.zeros((12, 3))
        self.block[5:, 2] = [.002, .008, .018, .032, .048, .060, .066]
        self.span = (0, 4, 11)
        self.gaps = np.array([[.2]*4+[.12, .09, .05, .03, .018, .009, .004, -.001], [.3]*12])
        self.moving = np.zeros(12, bool)

    def check(self):
        return pickup.assess(self.block, self.span, self.gaps, 1.)

    def test_trace_two_bands_with_edges_in_both(self):
        self.assertEqual(pickup.interval(self.block, 11, (0,12), self.moving, 1.), self.span)
        result = self.check()
        self.assertEqual(result["firstReachFrame"], 10)
        self.assertEqual(result["firstReviewFrame"], 9)
        self.assertEqual(result["gapAtStartMetres"], .12)
        self.assertEqual(result["travelBeforeReachMetres"], .048)
        self.assertEqual(result["travelBeforeReviewMetres"], .032)
        self.assertEqual((result["offsetMetres"], result["reviewFrame"], result["leastGapMetres"]), (.032,8,.018))
        self.assertIn("F4", result["fix"])

    def test_short_uncertainty_or_prior_push_by_either_hand(self):
        for frame in (1,3,4,5):
            self.gaps[1, frame] = -.003
            result = self.check()
            self.assertNotIn("fix", result)
            self.assertEqual((result["firstReachFrame"],result["travelBeforeReachMetres"]),(frame,0.))
            self.assertEqual(result["reachingHand"], "right-hand")
            self.gaps[1,frame] = .3
        self.gaps[0,4:7] = [.0117,.0076,.0003]
        self.assertNotIn("fix", self.check())
        self.assertEqual(self.check()["travelBeforeReachMetres"],.002)

    def test_jitter_does_not_accumulate_as_displacement(self):
        self.block[5:, 2] = np.arange(7)%2*.009
        self.assertNotIn("fix", self.check())
        self.gaps[:,10:] = .05
        self.assertNotIn("firstReachFrame",self.check())
        self.assertAlmostEqual(self.check()["travelBeforeReachMetres"],.054)

    def test_require_complete_window_and_stationary_start(self):
        interval = lambda: pickup.interval(self.block, 11, (0,12), self.moving, 1.)
        for window in [(1,12),(0,11),(8,11)]:
            self.assertIsNone(pickup.interval(self.block, 11, window, self.moving, 1.))
        self.moving[2] = True
        self.assertIsNone(interval())
        self.moving[:] = False
        self.block[0,2] = .08
        self.assertIsNone(interval())
        self.block[:] = 0.
        self.assertIsNone(interval())
        self.block[11,1] = .01
        self.assertEqual(interval(),(6,10,11))

    def test_real_skin_pair_and_no_change_to_older_receipt(self):
        scene = fixtures.Props()
        stage = scene.take(keys=[dict(frame=3,position=[.4,1.,.5]),dict(frame=7, position=[.6,1.,.5])])
        scene.touch(stage, .20)
        with motion_rules.by(52):
            old = support.report(stage)
        now = support.report(stage)
        event = now["objects"][0]["pickup"]
        self.assertEqual(event["startFrame"],3)
        self.assertGreater(event["gapAtStartMetres"],.19)
        self.assertAlmostEqual(event["offsetMetres"],.20)
        pair = issues.pickup_frames(stage,now)
        self.assertEqual([p["frame"] for p in pair],[3,15])
        self.assertEqual([p["cameraFrame"] for p in pair],[3,3])
        self.assertEqual(now["findings"],old["findings"])
        json.dumps(now,allow_nan=False)
        del now["objects"][0]["pickup"]
        self.assertEqual(now,old)
        for key, value in (("drive",True), ("flights",[{"startFrame":1,"endFrame":12}])):
            stage.objects[0][key] = value
            self.assertNotIn("pickup",support.report(stage)["objects"][0])
            del stage.objects[0][key]
        del stage.objects[0]["keys"]
        self.assertNotIn("pickup",support.report(stage)["objects"][0])
