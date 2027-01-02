"""An underhand carry gives measured observations even without a manually authored touch goal."""
from copy import deepcopy
import json

import numpy as np

import motion_around
import motion_focus
import motion_keys
import motion_mirror
import motion_picture_issues as issues
import motion_rules
import motion_task
import motion_underhand
from test_motion_focus import job
from test_motion_keys import KeyTests, SK, older_legs
from test_motion_palm_pose import tray


def automatic(lift=0.):
    row = tray()
    del row["taskChecks"]["touches"]
    for key in ("boxMin", "boxMax"):
        row["obstacles"][0][key][1] += lift
    return row


class Underhand(KeyTests):
    @older_legs()
    def test_observation_does_not_change_motion_or_declared_checks(self):
        args = automatic()
        with motion_rules.by(47):
            old, before, _ = self.author(**deepcopy(args))
        report, data, _ = self.author(**deepcopy(args))
        self.assertNotIn("underhand", old["keys"]["grasp"])
        for name in ("root_positions", "local_rot_mats"):
            np.testing.assert_array_equal(before[name], data[name])
        self.assertEqual(report["keys"]["task"], old["keys"]["task"])
        obs, = report["keys"]["grasp"]["underhand"]
        self.assertEqual((obs["passed"], obs["distanceFrames"], obs["withinFrames"]), (True, 46, 46))
        self.assertEqual(obs["palmProjection"]["measuredFrames"], 46)
        motion_keys.verify(before, args, old)
        motion_keys.verify(data, args, report, new=True)
        forged = deepcopy(report)
        forged["keys"]["grasp"]["underhand"][0]["withinFrames"] = 0
        with self.assertRaisesRegex(ValueError, "Grasp"):
            motion_keys.verify(data, args, forged)
        stage = motion_around.of_request(args, data, SK)
        result = {}
        motion_task.physical(stage, result, {}, window=(21, 41))
        sample, = result["grasp"]["underhand"]
        self.assertEqual((sample["startFrame"], sample["endFrame"], sample["withinFrames"]), (26, 41, 15))
        self.assertFalse(motion_underhand.requests(stage, (0, 26)))
        self.assertFalse(motion_underhand.requests(stage, (72, 72)))
        self.assertFalse(motion_underhand.requests(stage, declared=tray()["taskChecks"]["touches"]))

    def test_missing_patch_reports_finite_face_on_both_sides(self):
        for args in (automatic(.016), motion_mirror.request(automatic(.016))):
            report, data, _ = self.author(**deepcopy(args))
            keys = report["keys"]
            self.assertTrue(keys["task"]["declaredPassed"])
            self.assertIn("holds", keys["task"]["checks"])
            self.assertNotIn("touches", keys["task"]["checks"])
            obs, = keys["grasp"]["underhand"]
            self.assertIs(obs["passed"], False)
            self.assertEqual(obs["palmProjection"]["measuredFrames"], 0)
            info = obs["palmSection"]
            self.assertEqual(info["frame"], obs["missingFrame"])
            self.assertGreater(info["thirdGapMetres"], .005)
            self.assertGreaterEqual(info["underFacePoints"], 3)
            gap = np.subtract(info["point"], info["onBottom"])
            np.testing.assert_allclose(gap, np.array(info["bottomNormal"])*info["thirdGapMetres"], atol=1.e-6)
            self.assertAlmostEqual(info["thirdGapMetres"]-.005, info["liftOnlyMetres"], places=6)
            summary = motion_focus.show(dict(job(), result=report), "focus")
            self.assertLessEqual(motion_focus.size(summary), motion_focus.LIMIT)
            item, = summary["underhand"]
            self.assertFalse(item["palmBelow"])
            self.assertEqual(item["section"]["thirdGapMetres"], info["thirdGapMetres"])
            marks = issues.palm_projections(motion_around.of_request(args, data, SK))
            self.assertEqual(marks[0]["frame"], info["frame"])
            self.assertIn("palmFace", marks[0])
            self.assertNotIn("palmHull", marks[0])
            json.dumps(report["keys"]["grasp"], allow_nan=False)

    def test_no_projection_for_ambiguous_or_missing_parts(self):
        for shapes in ([], [dict(automatic()["obstacles"][0], name="other"), automatic()["obstacles"][0]]):
            args = automatic()
            if shapes:
                args["obstacles"] = shapes
            else:
                del args["obstacles"]
            report, data, _ = self.author(**args)
            obs, = report["keys"]["grasp"]["underhand"]
            self.assertNotIn("palmSection", obs)
            if not shapes:
                self.assertIsNone(obs["passed"])
                self.assertNotIn("palmProjection", obs)
            else:
                self.assertEqual(obs["palmProjection"]["measuredFrames"], 0)
                self.assertIn("unmeasured", obs["palmProjection"])

    def test_explicit_goal_not_duplicated_and_plain_carry_untouched(self):
        row = tray()
        report, _, _ = self.author(**deepcopy(row))
        self.assertIn("palmProjection", report["keys"]["task"]["checks"]["touches"][0])
        self.assertNotIn("underhand", report["keys"]["grasp"])
        del row["objects"][0]["held"][0]["palmPose"]
        del row["taskChecks"]
        report, _, _ = self.author(**row)
        self.assertNotIn("underhand", report["keys"]["grasp"])
        self.assertNotIn("contacts", report["keys"]["grasp"])
