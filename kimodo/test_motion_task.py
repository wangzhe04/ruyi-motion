"""Task declarations are separately measured on the delivered clip. They are not semantic judgements."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate as schema_check

import motion_findings
import motion_interaction
import motion_keys
import motion_rules
import motion_task
import plugin
from test_motion_keys import KeyTests
from test_motion_interaction import standing, stage


class Declared(KeyTests):
    def test_no_goals_does_not_mean_done(self):
        request = dict(poses=[dict(frame=0)], frames=10)
        result, data, _ = self.author(**request)
        keys = result["keys"]
        self.assertTrue(keys["passed"])
        self.assertIsNone(keys["task"]["declaredPassed"])
        self.assertEqual(keys["task"]["checked"], 0)
        self.assertTrue(motion_keys.verify(data, request, result, new=True)["passed"])
        with motion_rules.by(9):
            legacy, data, _ = self.author(**request)
        self.assertNotIn("task", legacy["keys"])
        self.assertTrue(motion_keys.verify(data, request, legacy)["passed"])
        with self.assertRaisesRegex(ValueError, "10"):
            motion_keys.verify(data, dict(request, taskChecks=dict(solids=["table"])), legacy)

    def test_do_not_move_a_hand_to_pass_a_check(self):
        args = dict(poses=[dict(frame=0)], frames=12)
        _, original, _ = self.author(**args)
        checks = dict(solids=["table"], holds=[dict(object="phone", joint="right-hand", startFrame=3, endFrame=7)],
                      places=[dict(joint="left-hand", position=[3, 1, .4], frame=6)],
                      facing=[dict(yawDegrees=360, frame=0)], steps=[dict(count=0, startFrame=0, endFrame=12)])
        args["taskChecks"] = checks
        result, data, _ = self.author(**args)
        task = result["keys"]["task"]
        self.assertTrue(task["geometryPassed"])
        self.assertFalse(task["declaredPassed"])
        self.assertEqual((task["checked"], task["unmeasured"]), (5, 0))
        for name in ("solids", "holds", "places"):
            self.assertFalse(task["checks"][name][0]["passed"])
        for name in ("steps", "facing"):
            self.assertTrue(task["checks"][name][0]["passed"])
        for k in ("local_rot_mats", "root_positions"):
            np.testing.assert_array_equal(original[k], data[k])
        result["keys"]["task"]["declaredPassed"] = True
        with self.assertRaisesRegex(ValueError, "Task"):
            motion_keys.verify(data, args, result, new=True)

    def test_unmeasured_and_surface_evidence(self):
        request = dict(poses=[dict(frame=0)], frames=8,
                       taskChecks=dict(steps=[dict(startFrame=0, endFrame=3, count=0)]))
        result = self.author(**request)[0]
        self.assertIsNone(result["keys"]["task"]["declaredPassed"])
        self.assertEqual(result["keys"]["task"]["unmeasured"], 1)
        request["surfaceChecks"] = [dict(part="left-hand", surface="ground", startFrame=0, endFrame=8)]
        keys = self.author(**request)[0]["keys"]
        self.assertFalse(keys["task"]["declaredPassed"])
        left = motion_findings.Left()
        rows = motion_findings.poses(keys, left)
        self.assertIn("surface_gap", {r["code"] for r in rows})
        self.assertIn("task_steps", {r["code"] for r in rows})
        self.assertNotIn("keys.task", left.missing)

    def test_contract_and_range(self):
        for goals in (dict(holds=[dict(startFrame=6, endFrame=10, joint="right-hand", object="mug")]),
                      dict(solids=["box", "box"]), dict(places=[dict(object="a", joint="right-hand", position=[0, 1, 0], frame=0)]),
                      dict(steps=[dict(startFrame=3, endFrame=3, count=1)]), dict(facing=[dict(yawDegrees=30, frame=9)])):
            with self.subTest(goals=goals), self.assertRaisesRegex(ValueError, "taskChecks"):
                motion_task.validate(dict(taskChecks=goals), 9)

    def test_travel_checks_are_explicit_and_versioned(self):
        import motion_landings
        row = dict(startFrame=0, endFrame=24, count=0)
        req = dict(poses=[dict(frame=0)], frames=24,
                   taskChecks=dict(steps=[row, dict(row, evidence="travel"), dict(row, evidence="travel", startFrame=2)]))
        schema_check(req, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        with motion_rules.by(13), self.assertRaisesRegex(ValueError, "14"):
            motion_task.validate(req)
        for bad in (dict(evidence="turn"), dict(evidence=None), dict(count=True)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                motion_task.validate(dict(taskChecks=dict(steps=[dict(row, **bad)])))
        result, data, _ = self.author(**req)
        steps = result["keys"]["task"]["checks"]["steps"]
        self.assertNotIn("evidence", steps[0])
        self.assertEqual([e["steps"] for e in steps], [0, 0, 0])
        self.assertTrue(all(e["passed"] for e in steps))
        with patch.object(motion_landings, "measure", wraps=motion_landings.measure) as measure:
            self.assertTrue(motion_keys.verify(data, req, result, new=True)["passed"])
            self.assertEqual(measure.call_count, 1)

    def test_independent_analysis_does_not_borrow_creator_targets(self):
        # A stale pass for the opposite direction is not evidence for a new request.
        body = stage(*standing(12))
        body.args = dict(taskChecks=dict(facing=[dict(frame=4, yawDegrees=0)]))
        wish = dict(taskChecks=dict(facing=[dict(frame=4, yawDegrees=180)]),
                    surfaceChecks=[dict(part="right-hand", surface="ground", startFrame=3, endFrame=6)])
        args = dict(source="inbox/take.npz", interaction=wish, startFrame=3, endFrame=7)
        schema_check(args, plugin.TOOLS["motion_analyze"]["inputSchema"])
        with patch("motion_around.of_source", return_value=body):
            result = motion_interaction.of_file("inbox/take.npz", {}, args)
            self.assertIsNone(result["task"]["geometryPassed"])
            self.assertFalse(result["task"]["declaredPassed"])
            self.assertFalse(result["task"]["checks"]["facing"][0]["passed"])
            self.assertFalse(result["surfaceChecks"]["passed"])
            with self.assertRaisesRegex(ValueError, "absolute"):
                motion_interaction.of_file("inbox/take.npz", {}, dict(args, startFrame=4))
            plain = motion_interaction.of_file("inbox/take.npz", {}, dict(interaction={}))
            self.assertNotIn("task", plain)

    def test_collision_and_hold_are_different(self):
        positions = np.tile([1., 2., 3.], (10, 1))
        things = [dict(name="cup", held=[dict(joint="left-hand", startFrame=1, endFrame=5),
                                          dict(joint="left-hand", startFrame=5, endFrame=8)])]
        shapes = [dict(object="cup", name="cup-base", boxMin=[0, 0, 0], boxMax=[.1, .1, .1], ghost=True)]
        body = stage(*standing(10), objects=things, obstacles=shapes, moving={"cup": (np.tile(np.eye(3), (10, 1, 1)), positions)})
        goal = dict(holds=[dict(object="cup", joint="left-hand", startFrame=2, endFrame=8)],
                    places=[dict(object="cup", position=[1, 2, 3], frame=6)], solids=["cup"])
        task = motion_task.report(body, dict(passed=True), goal, {})
        self.assertTrue(task["checks"]["places"][0]["passed"])
        self.assertTrue(task["checks"]["holds"][0]["passed"])
        self.assertFalse(task["checks"]["solids"][0]["passed"])
        goal["holds"][0]["endFrame"] = 9
        self.assertEqual(motion_task.report(body, {}, goal, {})["checks"]["holds"][0]["frame"], 8)
        shapes[0]["ghost"] = False
        self.assertTrue(motion_task.report(body, {}, goal, {})["checks"]["solids"][0]["passed"])


if __name__ == "__main__":
    unittest.main()
