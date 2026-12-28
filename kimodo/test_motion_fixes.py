"""A fix is a trial on a copy. The take and the request still belong to the caller."""
import copy
import sys
import unittest
from unittest.mock import patch

import numpy as np

import motion_findings
import motion_fixes as fixes
import motion_interaction as judge
import motion_keys
import motion_rules
import test_motion_interaction as examples


def box(z):
    return dict(frames=12, poses=[examples.pose(0, [0, 1, 0], rightHand=dict(position=[-.35, 1.2, .43]))],
                obstacles=[dict(name="box", boxMin=[-.6, .9, z], boxMax=[-.2, 1.4, .75])])


class Trials(unittest.TestCase):
    def take(self, args):
        test = examples.Interaction()
        test.solved = {}
        judge.KNOWN.clear()
        test.take(args)
        return test.solved[repr(args)]

    def test_position_is_measured_and_motion_and_request_stay_identical(self):
        args = box(.48)
        original = copy.deepcopy(args)
        with motion_rules.by(5):
            old, before = self.take(args)
        with patch.object(fixes, "monotonic", lambda: 0):
            report, after = self.take(args)
        self.assertEqual(args, original)
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])
        row, = report["keys"]["interaction"]["worst"]
        self.assertNotIn("tried", old["keys"]["interaction"]["worst"][0])
        self.assertEqual(row["tried"], {"from": .044, "to": 0, "unit": "m"})
        self.assertIn("rightHand.position [-0.35, 1.20, 0.38]", row["fix"])
        motion_keys.verify(after, args, report, new=True)
        forged = copy.deepcopy(report)
        forged["keys"]["interaction"]["worst"][0]["fix"] = "Write rightHand.position [0, 0, 0]."
        with self.assertRaisesRegex(ValueError, "Interaction"):
            motion_keys.verify(after, args, forged)
        status = dict(result=report, rlink=dict(operation="motion_keyframe", artifacts=[], checks=[]))
        item = next(one for one in motion_findings.build(status)["findings"] if one["code"] == "clipping")
        self.assertEqual(item["tried"], row["tried"])

    def test_wrong_direction_is_reversed(self):
        clearance = judge.clearance

        def backwards(scene, request, rows):
            return clearance(scene, request, [dict(row, moveMetres=-np.array(row["moveMetres"])) for row in rows])

        with patch.object(judge, "clearance", backwards), patch.object(fixes, "monotonic", lambda: 0):
            report, _ = self.take(box(.49))
        row, = report["keys"]["interaction"]["worst"]
        self.assertEqual(row["tried"], {"from": .034, "to": 0, "unit": "m"})
        self.assertIn("0.39]", row["fix"])

    def test_analysis_without_request_makes_no_claim(self):
        args = box(.48)
        _, data = self.take(args)
        stage = examples.Stage(examples.solver.replay(data, examples.SK), examples.SK, obstacles=args["obstacles"])
        row = judge.report(stage, every=True)["findings"][0]
        self.assertIn("Move the right hand", row["fix"])
        self.assertIs(row["tried"], False)

    def scenario(self):
        self.args = box(.48)
        self.fault = judge.find("clipping", "error", (0, 12), 0, "Hand in box.", "Write rightHand.position.", value=.06, part="right-hand",
                                edit=(0, "rightHand", "position", np.array([-.35, 1.2, .37])))
        self.row = judge.public(self.fault)
        self.report = dict(passed=False, interaction=dict(counts=dict(error=1), worst=[self.row]))

    def test_new_or_worse_error_even_when_count_stays_the_same(self):
        self.scenario()
        error = dict(self.fault, part="left-hand")
        with patch.object(fixes, "measure", return_value=(self.report, [error])) as run:
            fixes.check(self.args, self.report, [self.fault], None, 12, None, 2.)
        self.assertEqual([call.args[0]["poses"][0]["rightHand"]["position"][2] for call in run.call_args_list], [.37, .40, .31, .49])
        self.assertEqual(self.row["fix"], fixes.WORSE)
        self.assertIs(self.row["tried"], False)
        self.assertEqual(self.args, box(.48))
        self.assertFalse(fixes.safer(self.report, [error], self.report, [dict(error, value=.061)]))

    def test_at_least_one_third_and_original_request_for_each_trial(self):
        self.scenario()
        with patch.object(fixes, "measure", side_effect=[(self.report, [dict(self.fault, value=v)]) for v in (.041, .040)]) as run:
            fixes.check(self.args, self.report, [self.fault], None, 12, None, 2.)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(self.row["tried"], {"from": .06, "to": .04, "unit": "m"})
        self.assertIn("0.40]", self.row["fix"])

    def test_budget_and_ten_second_ceiling(self):
        for budget, elapsed in ((.25, .26), (50, 10)):
            self.scenario()
            with patch.object(fixes, "monotonic", side_effect=[0, elapsed]), patch.object(fixes, "measure") as run:
                fixes.check(self.args, self.report, [self.fault], None, 12, None, budget)
            run.assert_not_called()
            self.assertIs(self.row["tried"], False)
            self.assertEqual(self.row["fix"], self.fault["fix"])

    def test_timeout_inside_a_solve_does_not_publish_or_leak_state(self):
        self.scenario()
        clock, trace = [0.], sys.gettrace()
        known = judge.KNOWN.copy()

        def slow(*args):
            judge.KNOWN.clear()
            clock[0] = 11.
            return self.report, []

        with patch.object(fixes, "measure", slow), patch.object(fixes, "monotonic", lambda: clock[0]):
            fixes.check(self.args, self.report, [self.fault], None, 12, None, 30.)
        self.assertIs(self.row["tried"], False)
        self.assertIs(sys.gettrace(), trace)
        self.assertEqual(judge.KNOWN, known)

    def test_borrowed_pose_is_reused_without_reading_a_file(self):
        args = box(.48)
        args["poses"][0]["pose"] = dict(source="inbox/a.npz")
        loaded = {0: object()}
        with patch.object(examples.solver, "read_poses", side_effect=AssertionError):
            _, _, sourced = motion_keys.walked(args, None, 12, loaded=loaded)
        self.assertEqual(sourced, loaded)

    def test_door_is_not_slowed_when_force_increases(self):
        self.scenario()
        self.args.update(frames=60, objects=[dict(name="door", keys=[dict(frame=0, degrees=0), dict(frame=10, degrees=45)])])
        door = judge.find("part_too_fast", "error", (1, 10), 3, "Door.", "Slower.", part="door", value=5., edit=(3, "door", "frame", 2.))
        force = judge.find("too_heavy", "error", (0, 10), 2, "Force.", "Slower.", part="right-hand", value=400.)
        self.report["interaction"]["worst"] = [judge.public(door), judge.public(force)]
        with patch.object(fixes, "measure", return_value=(self.report, [dict(force, value=410.)])) as run:
            fixes.check(self.args, self.report, [door, force], None, 60, None, 2.)
        self.assertEqual([call.args[0]["objects"][0]["keys"][1]["frame"] for call in run.call_args_list], [20, 15, 30])
        self.assertEqual(self.report["interaction"]["worst"][0]["fix"], fixes.WORSE)


if __name__ == "__main__":
    unittest.main()
