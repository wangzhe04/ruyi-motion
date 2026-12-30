"""An open hand on a sliding slab requires declarations and measured geometry."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import motion_fixes
import motion_interaction as interaction
import motion_keys
import motion_rules
import motion_slide
from motion_around import of_request
from motion_kneeling import DOWN, kneel_slide
from test_motion_readback import SK


def plate():
    a = kneel_slide(frames=30)
    hand = a["surfaceChecks"][0]
    start, end = hand["startFrame"], hand["endFrame"]
    keys = []
    for p in a["poses"]:
        pose = p["rightHand"]
        x, y, z = pose["position"]
        if start-10 <= p["frame"] <= end+10:
            pose["position"][1] += .012
        if start <= p["frame"] <= end:
            keys.append(dict(frame=p["frame"], position=[x, .012, z]))
            pose.update(position=[0., y, 0.], space="carrier")
    x, _, z = keys[0]["position"]
    a["objects"] = [dict(name="carrier", origin=[x, .012, z], keys=keys)]
    a["obstacles"] = [dict(name="slab", object="carrier", boxMin=[x-.087, 0., z-.09], boxMax=[x+.087, .012, z+.138])]
    a["taskChecks"] = dict(supports=[dict(object="carrier", surface="ground", startFrame=start, endFrame=end)])
    hand.pop("support", None)
    hand.update(surface="slab", face="top")
    return motion_keys.prepared(a)


class SupportedSlide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with motion_rules.by(20):
            cls.args = plate()
            cls.data = motion_fixes.evidence(cls.args, None, cls.args["frames"], SK, {}, False)[3]

    def test_only_the_new_grip_reading_changes(self):
        reports, other = [], []
        for version in (20, 21):
            with motion_rules.by(version):
                stage = of_request(self.args, self.data, SK)
                details = []
                reports.append(interaction.report(stage, details=details))
                expected = "open_hand_pulls" if version == 20 else "slide_friction"
                matched = [r for r in details if r["kind"] == expected]
                self.assertEqual(len(matched), 1)
                self.assertEqual(matched[0]["severity"], "warning" if version == 20 else "note")
                other.append([(r["kind"], r["severity"], r["frames"]) for r in details if r["kind"] != expected])
        self.assertEqual(other[0], other[1])
        for key in ("score", "scores"):
            self.assertEqual(reports[0][key], reports[1][key])

    def check_warning(self, args, data):
        scene = interaction.Scene(of_request(args, data, SK))
        touch = next(r for r in scene.touches if r["thing"] == "carrier" and r["side"] == "right")
        rows = []
        for rule in (20, 21):
            with motion_rules.by(rule):
                rows.append(interaction._press(scene, None, touch))
        self.assertEqual(rows[0][0]["kind"], "open_hand_pulls")
        self.assertEqual(rows[0], rows[1])

    def test_missing_or_partial_intent_does_not_explain_a_pull(self):
        for omit in ("surfaceChecks", "taskChecks"):
            a = deepcopy(self.args)
            a.pop(omit)
            self.check_warning(a, self.data)
        a = deepcopy(self.args)
        a["surfaceChecks"][0]["endFrame"] -= 10
        self.check_warning(a, self.data)
        a = deepcopy(self.args)
        for p in a["poses"]:
            p["rightHand"].pop("space", None)
        self.check_warning(a, self.data)

    def test_missed_lifted_or_slipping_contact_keeps_the_warning(self):
        a = deepcopy(self.args)
        a["taskChecks"]["supports"][0]["toleranceMetres"] = .02
        a["surfaceChecks"][0]["toleranceMetres"] = .02
        for dy in (-.009, .009):
            d = deepcopy(self.data)
            d["root_positions"][DOWN:DOWN+30, 1] += dy
            self.check_warning(a, d)
        d = deepcopy(self.data)
        d["root_positions"][DOWN:DOWN+30, 0] += np.linspace(0., .021, 30)
        self.check_warning(a, d)
        # A hand still aligned with a raised object does not make ground support true.
        d = deepcopy(self.data)
        d["root_positions"][:, 1] += .009
        for k in a["objects"][0]["keys"]:
            k["position"][1] += .009
        self.check_warning(a, d)

    def test_unavailable_skin_and_a_contact_patch_too_small_to_identify(self):
        with patch.object(motion_slide.motion_skin, "can", return_value=False):
            self.check_warning(self.args, self.data)
        original = motion_slide._points

        def one_vertex(stage, part, frames):
            points = original(stage, part, frames)
            points[:, :, 1] += .04
            points[:, motion_slide.regions("right")[0][0], 1] = .012
            return points

        with patch.object(motion_slide, "_points", side_effect=one_vertex) as samples:
            self.check_warning(self.args, self.data)
            self.assertTrue(samples.called)

    def test_bounded_support_and_multiple_parts_need_independent_review(self):
        a = deepcopy(self.args)
        a["obstacles"].append(dict(name="platform", boxMin=[-1., -.04, -1.], boxMax=[1., 0., 1.]))
        a["taskChecks"]["supports"][0]["surface"] = "platform"
        self.check_warning(a, self.data)
        a = deepcopy(self.args)
        a["obstacles"].append(dict(name="rim", object="carrier",
                                   boxMin=[-.177, .012, .34], boxMax=[-.171, .025, .45]))
        self.check_warning(a, self.data)


if __name__ == "__main__":
    unittest.main()
