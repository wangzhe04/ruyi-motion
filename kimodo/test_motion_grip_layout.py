"""Rotated, scaled or ambiguous objects get only supportable geometric advice."""
from copy import deepcopy
import unittest

import motion_grip_layout as layout
import motion_sequence
import motion_task
import plugin


def args(**opts):
    size = opts.pop("scale", 1.)
    return motion_sequence.expand(dict(sequence=dict(example="grip-lift", **opts), poses=[dict(frame=0)], characterScale=size))


class Advice(unittest.TestCase):
    def test_geometry_is_not_an_assertion_of_contact(self):
        req = args()
        orig = deepcopy(req)
        plan = plugin.call("motion_plan", req)
        self.assertEqual(req, orig)
        tip, = plan["gripAdvice"]
        self.assertEqual(tip["diameterMetres"], .022)
        self.assertEqual(tip["radialGapMetres"], .019)
        self.assertEqual(tip["awayFromBody"], [-1., 0., 0.])
        self.assertNotIn("warning", tip)
        self.assertEqual(tip["touch"], req["taskChecks"]["touches"][0])
        self.assertNotIn("passed", tip)

    def test_move_mirror_scale_and_center_warning(self):
        req = args(side="left", yawDegrees=90, scale=.8, origin=[1., .2, -.1])
        tip, = layout.advice(req, req["poses"])["gripAdvice"]
        self.assertAlmostEqual(tip["radialGapMetres"], .019*.8)
        self.assertEqual(tip["awayFromBody"], [0., 0., -1.])
        key = next(row for row in req["poses"] if row["frame"]==tip["frame"])
        key["leftHand"]["position"] = tip["center"]
        revised, = layout.advice(req, req["poses"])["gripAdvice"]
        self.assertIn("leftHand", revised["warning"])
        self.assertEqual(revised["palmAxisDistanceMetres"], 0.)
        motion_task.validate(dict(taskChecks=dict(touches=[revised["touch"]])),req["frames"])

    def test_skip_unresolved_poses_and_unsupported_targets(self):
        for extra in (dict(keys=[]),dict(drive={}),dict(held=[dict(snap=True)]),dict(held=7)):
            req = args()
            req["objects"][0].update(extra)
            self.assertEqual(layout.advice(req, req["poses"]), {})
        for extra in (dict(ghost=True),dict(to=[]),dict(radius=-1),dict(to=["x",0.,1.])):
            req = args()
            next(x for x in req["obstacles"] if x["name"]=="grip").update(extra)
            self.assertEqual(layout.advice(req, req["poses"]), {})
