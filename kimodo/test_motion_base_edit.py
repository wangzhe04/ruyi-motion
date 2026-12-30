"""A shorter timeline or a shifted neighbour must remain visible even on a clean take."""
from copy import deepcopy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import motion_base_edit
import motion_focus
import motion_keys_solve as solver
from test_motion_keys import SK
from test_motion_focus import job


class Edit(unittest.TestCase):
    def setUp(self):
        self.original = dict(root_positions=np.zeros((20, 3)), local_rot_mats=np.tile(np.eye(3), (20, 77, 1, 1)))
        self.source = solver.replay(self.original, SK)
        self.request = dict(poses=[dict(frame=0, rightHand=dict(by=[0., 0., 0.]))])

    def compare(self, data, **kwargs):
        prepared = solver.replay(data, SK)
        selection = dict(sourceFrames=23, sourceFps=30, startFrame=1, endFrame=21)
        return motion_base_edit.compare(dict(self.request, **kwargs), prepared, self.source, SK, selection)

    def test_source_selection_and_fps_are_separate_from_shorter_output(self):
        shortened = {key: value[:11] for key, value in self.original.items()}
        result = self.compare(shortened)
        cut = result["window"]
        self.assertEqual((cut["cutHeadSourceFrames"], cut["cutTailSourceFrames"], cut["truncatedOutputFrames"]), (1, 2, 9))
        self.assertIn("omit", cut["fix"])
        self.assertEqual(result["effectors"][0]["finalBy"], [0., 0., 0.])
        self.assertEqual(result["allJoints"]["peakLocalDegrees"]["value"], 0.)

    def test_one_arm_and_neighbour(self):
        after = deepcopy(self.original)
        after["local_rot_mats"][6, 41] = Rotation.from_euler("x", 20., degrees=True).as_matrix()
        result = self.compare(after)
        self.assertEqual(result["outsideArm"]["excluded"], "right")
        self.assertEqual(result["outsideArm"]["peakMetres"]["value"], 0.)
        self.assertEqual(result["allJoints"]["peakLocalDegrees"]["frame"], 6)
        self.assertEqual(result["allJoints"]["peakLocalDegrees"]["value"], 20.)
        after["root_positions"][-1, 1] += .025
        both = self.compare(after, characterScale=2.)
        self.assertEqual(both["outsideArm"]["peakMetres"]["value"], .05)
        self.assertEqual(both["effectors"][0]["finalBy"], [0., .05, 0.])
        self.request["poses"][0]["leftHand"] = dict(by=[0., .1, 0.])
        self.assertNotIn("outsideArm", self.compare(after))

    def test_focus_separates_track_and_contact_and_keeps_legacy_unknown(self):
        s = job()
        s["result"].update(clips=[dict(startFrame=1, endFrame=21)], objects=[dict(name="prop", fromName="prop", clip=1, frames=[0, 20])])
        old = motion_focus.show(s, "focus")
        self.assertNotIn("sourceFrames", old["selection"][0])
        s["result"]["keys"]["baseEdit"] = self.compare(self.original)
        a = motion_focus.show(s, "focus")
        self.assertEqual(a["selection"][0]["sourceFrames"], 23)
        self.assertEqual(a["inheritedObjects"][0]["name"], "prop")
        self.assertIsNone(a["task"]["declaredPassed"])
        self.assertLessEqual(motion_focus.size(a), motion_focus.LIMIT)
