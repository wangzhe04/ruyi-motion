"""A prop binding, proximity, and opposition are independent tests."""
from unittest.mock import patch
import unittest

import motion_grasp
import motion_rules
import motion_task
from test_motion_grasp_contact import rod


def touch(**kw):
    return dict(object="load", joint="right-hand", startFrame=2, endFrame=11, **kw)


class Evidence(unittest.TestCase):
    def decision(self, row, take=None):
        motion_task.validate(dict(taskChecks=dict(touches=[row])), 12)
        return motion_grasp.Study(take or rod(), [row], (2,11), collect=True).test(row)

    def test_grasp_on_one_rotating_part_and_distinct_palm_goal(self):
        for mode in ("handle","opposed120","opposed150",None):
            row=touch(onSolid="rod")
            if mode:
                row["evidence"]=mode
            answer=self.decision(row)
            self.assertTrue(answer["passed"],answer)
            self.assertEqual((answer["withinFrames"],answer["distanceFrames"],answer["evidenceFrames"]),(9,9,9))
        answer=self.decision(touch(evidence="palmBelow"))
        self.assertFalse(answer["passed"])
        self.assertEqual((answer["missingFrame"],answer["missingEndFrame"]),(2,11))
        self.assertEqual(answer["distanceFrames"],9)
        self.assertIn("palm",answer["fix"])

    def test_missing_shape_and_ghost(self):
        missing=self.decision(touch(evidence="opposed120",onSolid="other"))
        self.assertFalse(missing["passed"])
        self.assertEqual(missing["evidenceFrames"],0)
        ghost=self.decision(touch(evidence="opposed120",onSolid="rod"),rod(ghost=True))
        self.assertIsNone(ghost["passed"])

    def test_tolerance_cannot_broaden_the_patch_band(self):
        answer=self.decision(touch(onSolid="rod",toleranceMetres=.10,evidence="opposed120"))
        self.assertEqual(answer["evidenceBandMetres"],.005)
        answer=self.decision(touch(onSolid="rod",toleranceMetres=.001,evidence="opposed120"))
        self.assertFalse(answer["passed"])
        self.assertEqual(answer["evidenceBandMetres"],.001)
        self.assertEqual(answer["withinFrames"],0)

    def test_first_missing_range_and_whole_prop_depth(self):
        row=touch(evidence="opposed120")
        study=motion_grasp.Study(rod(),[row],(2,11),collect=True)
        trace=study.measure("load","right-hand")
        trace["gap"][6-trace["first"]]=-.011
        trace["contact"][4-trace["first"]:6-trace["first"],2]=0
        trace["contact"][8-trace["first"],2]=0
        result=study.test(row)
        self.assertEqual((result["withinFrames"],result["distanceFrames"],result["evidenceFrames"]),(5,8,6))
        self.assertEqual((result["missingFrame"],result["missingEndFrame"]),(4,6))
        self.assertEqual(result["frame"],6)
        self.assertFalse(result["passed"])

    def test_unavailable_normals_are_not_a_pass(self):
        with patch("motion_grasp_contact.collect",side_effect=ValueError("no patch")):
            self.assertIsNone(self.decision(touch(evidence="opposed120"))["passed"])
            self.assertTrue(self.decision(touch())["passed"])

    def test_shared_distances_for_name_and_narrower_bands(self):
        goals = [touch(onSolid="rod", evidence="opposed120"), touch(onSolid="rod", evidence="palmBelow"),
                 touch(onSolid="rod", toleranceMetres=.002), touch(evidence="opposed150", toleranceMetres=.003),
                 touch(onSolid="rod", toleranceMetres=.10), touch(onSolid="missing")]
        s = rod()
        with patch.object(motion_grasp, "_distances", wraps=motion_grasp._distances) as calls:
            study = motion_grasp.Study(s, goals, collect=True)
            report = study.report()
            answers = [study.test(row) for row in goals]
            self.assertEqual(calls.call_count, 1)
        self.assertEqual(len(study.patches), 3)
        self.assertLessEqual(sum(v.nbytes for v in study.patches.values()), 3*6*s.n)
        # An unannounced patch takes the original independent measurement path.
        plain = [touch() for _ in goals]
        independent = motion_grasp.Study(s, plain, collect=True)
        self.assertEqual(independent.report(), report)
        self.assertEqual([independent.test(row) for row in goals], answers)

    def test_a_patch_failure_is_isolated_and_unspecified_goals_use_no_extra_arrays(self):
        import motion_grasp_contact
        collect = motion_grasp_contact.collect
        def fail_named(*args, **kw):
            if kw.get("on") is not None:
                raise ValueError("no named patch")
            return collect(*args, **kw)
        named, broad = touch(onSolid="rod"), touch(evidence="opposed120")
        with patch.object(motion_grasp_contact, "collect", side_effect=fail_named):
            study = motion_grasp.Study(rod(), [named, broad], collect=True)
            self.assertTrue(study.test(broad)["passed"])
            self.assertIsNone(study.test(named)["passed"])
        ordinary = motion_grasp.Study(rod(), [broad, touch()], collect=True)
        ordinary.report()
        self.assertFalse(ordinary.patches)

    def test_shifted_subwindow_and_tied_parts_keep_first_ownership(self):
        import motion_solids
        s = rod()
        s.obstacles.append(dict(s.obstacles[0], name="hidden"))
        s.placed = motion_solids.Placed(s.obstacles, s.moving, s.homes)
        goals = [dict(touch(onSolid=name), startFrame=4, endFrame=9) for name in ("rod", "hidden")]
        study = motion_grasp.Study(s, goals, window=(3, 10), collect=True)
        visible, hidden = [study.test(g) for g in goals]
        self.assertTrue(visible["passed"])
        self.assertFalse(hidden["passed"])
        self.assertEqual((hidden["missingFrame"], hidden["missingEndFrame"]), (4, 9))
        self.assertEqual(hidden["distanceFrames"], 5)

    def test_reject_malformed_and_earlier_rules(self):
        for row in (touch(onSolid=" "),touch(evidence="touch"),touch(evidence=False)):
            self.assertRaises(ValueError,self.decision,row)
        old=self.decision(touch())
        with motion_rules.by(21):
            self.assertRaises(ValueError,self.decision,touch(onSolid="rod"))
            self.assertRaises(ValueError,self.decision,touch(evidence="opposed120"))
            self.assertEqual(self.decision(touch()),old)
