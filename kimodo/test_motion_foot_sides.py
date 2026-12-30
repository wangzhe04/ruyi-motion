"""When a take fails because both legs cross, tell a caller which side each foot is on."""
import unittest

import motion_keys
import motion_rules as rules
from test_motion_keys import KeyTests


class FootSides(KeyTests):
    def test_widening_a_reversed_stance_makes_it_worse(self):
        args = dict(frames=10, poses=[dict(frame=0, pelvis=[0, .94, 0], leftFoot=[-.19, 0, 0], rightFoot=[.19, 0, 0])])
        with rules.by(8):
            old, saved, _ = self.author(**args)
        self.assertFalse(old["keys"]["passed"])
        self.assertNotIn("leftFoot", " ".join(old["keys"]["warnings"]))
        self.assertFalse(motion_keys.verify(saved, args, old)["passed"])
        result, data, _ = self.author(**args)
        self.assertFalse(result["keys"]["passed"])
        self.assertIn("leftFoot", result["keys"]["warnings"][0])
        self.assertNotIn("farther apart", result["keys"]["warnings"][0])
        motion_keys.verify(data, args, result, new=True)
        for yaw, sign in [(0, 1), (180, -1)]:
            pose = dict(frame=0, pelvis=dict(position=[0, .94, 0], yawDegrees=yaw),
                        leftFoot=[sign*.19, 0, 0], rightFoot=[-sign*.19, 0, 0])
            answer, _, _ = self.author(poses=[pose], frames=10)
            self.assertNotIn("leftFoot and rightFoot", " ".join(answer["keys"]["warnings"]))
