"""A fix is a trial on a copy. The take and the request still belong to the caller."""
import copy
import json
import re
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
from test_motion_keys import older_legs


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

    @older_legs()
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
        self.assertEqual(row["value"], .044)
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
        self.assertEqual(row["value"], .034)
        self.assertEqual(row["tried"], {"from": .034, "to": 0, "unit": "m"})
        self.assertIn("0.39]", row["fix"])

    def test_analysis_without_request_makes_no_claim(self):
        args = box(.48)
        _, data = self.take(args)
        stage = examples.Stage(examples.solver.replay(data, examples.SK), examples.SK, obstacles=args["obstacles"])
        row = judge.report(stage, every=True)["findings"][0]
        self.assertIn("Move the right hand", row["fix"])
        self.assertIs(row["tried"], False)

    def test_bad_interaction_is_a_verification_error(self):
        args = box(.494)
        report, data = self.take(args)
        for bad in (None, {"worst": [None]}, {"worst": 1}):
            with self.subTest(interaction=bad), self.assertRaisesRegex(ValueError, "Interaction"):
                motion_keys.verify(data, args, dict(report, keys=dict(report["keys"], interaction=bad)))

    def test_paste_the_published_fix_and_solve_again(self):
        reach = dict(frames=12, poses=[examples.pose(0, [0, 1, 0], rightHand=dict(position=[-.35, 1.2, .96], space="door", thumb=[0, 1, 0], fingers="grip"))],
                     objects=[dict(name="door", origin=[0, 0, 0], keys=[dict(frame=0, degrees=0), dict(frame=11, degrees=0)])],
                     contacts=[dict(joint="right-hand", object="door", startFrame=0, endFrame=12)],
                     obstacles=[dict(name="handle", shape="capsule", radius=.012, object="door", kind="handle", **{"from": [-.35, 1., .45], "to": [-.35, 1.4, .45]})])
        heel = dict(frames=12, poses=[examples.pose(0, [0, .95, 0], leftFoot=dict(position=[.12, -.04, 0], pitchDegrees=0), support=["right-foot@ground"])],
                    obstacles=[dict(name="floor", kind="floor", boxMin=[0, -.4, -.4], boxMax=[.4, 0, 0])])
        for args, kind, part in ((box(.494), "clipping", "right-hand"), (reach, "grip_beside", "right-hand"), (heel, "clipping", "left-foot")):
            with self.subTest(part=part, kind=kind), patch.object(fixes, "monotonic", lambda: 0):
                before = self.take(args)[0]["keys"]
                row, = [r for r in before["interaction"]["worst"] if r["kind"] == kind and r["part"] == part]
                if args is reach:
                    self.assertGreater(before["reach"][0]["maxShortfallMetres"], motion_keys.TARGET)
                elif args is heel:
                    self.assertLess(before["clearance"][0]["at"][2], 0)  # Behind the ankle.
                else:
                    self.assertEqual(row["value"], .03)
                edit = re.fullmatch(r"Write (\w+)\.position (\[.*\])(?: in space (\w+))? at frame (\d+)\.", row["fix"])
                self.assertIsNotNone(edit, row)
                pose = next(p for p in args["poses"] if p["frame"] == int(edit[4]))
                self.assertEqual(pose[edit[1]].get("space"), edit[3])
                pose[edit[1]]["position"] = json.loads(edit[2])
                after, data = self.take(args)
                if args is reach:
                    self.assertFalse(any(r["maxShortfallMetres"] > motion_keys.TARGET for r in after["keys"]["reach"]))
                stage = examples.of_request(args, data, examples.SK)
                rows = judge.report(stage, every=True)["findings"]
                limit = 0 if kind == "clipping" else row["expected"][1]
                measured = max((max(0, r["value"]-limit) for r in rows if r["kind"] == kind and r["part"] == part), default=0.)
                self.assertEqual(row["tried"]["unit"], "m")
                # The displayed measurement rounds to three places, the trial keeps six.
                self.assertEqual(round(row["tried"]["from"]+limit, 3), row["value"])
                self.assertLess(abs(measured-row["tried"]["to"]), .002)

    def scenario(self):
        self.args = box(.48)
        self.fault = judge.find("clipping", "error", (0, 12), 0, "Hand in box.", "Write rightHand.position.", value=.06, part="right-hand",
                                expected=[0, 0], edit=(0, "rightHand", "position", np.array([-.35, 1.2, .37])))
        self.row = judge.public(self.fault)
        self.report = dict(passed=False, interaction=dict(counts=dict(error=1), worst=[self.row]))

    def test_shallow_clipping_and_rounded_limits(self):
        self.scenario()
        self.fault.update(value=.01, expected=[0, .02], severity="warning")
        self.row.update(judge.public(self.fault))
        with motion_rules.by(5):
            self.assertEqual(fixes.amount(self.fault), 0)
        with patch.object(fixes, "measure", return_value=(self.report, [])) as run:
            fixes.check(self.args, self.report, [self.fault], None, 12, None, 2.)
        run.assert_called_once()
        self.assertEqual(self.row["tried"], {"from": .01, "to": 0., "unit": "m"})
        for depth in (.015, .021):
            self.assertFalse(fixes.safer(self.report, [self.fault], self.report, [dict(self.fault, value=depth)]))
        for kind, values in (("held_tilt", (5.0002, 5.0004)), ("grip_along", (49.9998, 49.9996))):
            small, large = [judge.find(kind, "warning", (0, 3), 1, "Fault.", "Fix.", value=v) for v in values]
            self.assertEqual(small["value"], large["value"])
            self.assertGreater(fixes.amount(small), 0)
            self.assertFalse(fixes._no_worse(large, small))

    def test_a_joint_that_comes_back_from_a_warning_to_a_note_is_no_worse(self):
        """104 degrees are 4 beyond the limit, 88 are 8 beyond what is easy. The smaller turn was taken for the worse one."""
        far, near = (judge.find("joint_forearm", severity, (86, 150), 120, "Turned.", "Turn it back.", part="left-hand", value=value, expected=[-edge, edge], unit="degrees")
                     for severity, value, edge in (("warning", -104., 100), ("note", -88., 80)))
        self.assertGreater(fixes.amount(near), fixes.amount(far))
        self.assertTrue(fixes._no_worse(near, far))
        self.assertFalse(fixes._no_worse(far, near))
        with motion_rules.by(63):
            self.assertFalse(fixes._no_worse(near, far))

    def test_frames_are_not_compared_with_metres(self):
        off, loose = (judge.find("held_hand_off", "warning", frames, 2, "Fault.", "Fix.", part="bag", **more)
                      for frames, more in (((0, 10), dict(value=2., expected=[0, .05])), ((2, 3), {})))
        self.assertFalse(fixes._no_worse(loose, off))
        self.assertFalse(fixes._no_worse(off, loose))
        self.assertEqual(fixes.remaining(off, [off], [loose]), fixes.amount(off))
        with motion_rules.by(5):
            self.assertTrue(fixes._no_worse(loose, off))

    def test_a_warning_that_moves_and_grows_is_worse(self):
        self.scenario()
        old, moved, less = (judge.find("held_tilt", "warning", frames, frames[0], "Fault.", "Fix.", part="bag", value=v)
                            for frames, v in (((0, 10), 20.), ((30, 40), 40.), ((30, 40), 12.)))
        good = dict(self.report, interaction=dict(self.report["interaction"], counts=dict(error=0)))
        self.assertFalse(fixes.safer(self.report, [self.fault, old], good, [moved]))
        self.assertTrue(fixes.safer(self.report, [self.fault, old], good, [less]))

    def test_emitted_findings_keep_their_size(self):
        for kind, values in (("clipping", (0., .0002, .0004, .001, .0101, .0104)), ("held_tilt", (5., 5.0001, 5.0004, 5.0011, 5.0014)),
                             ("grip_beside", (.02, .025, .031)), ("held_no_shape", (None, None, None))):
            with self.subTest(kind=kind):
                rows = [judge.find(kind, "warning", (0, i+1), 0, "Fault.", "Fix.", value=v) for i, v in enumerate(values)]
                amounts = [fixes.amount(row) for row in rows]
                self.assertTrue(all(a < b for a, b in zip([0, *amounts], amounts)), amounts)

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

    def test_moved_warning_counts_but_an_old_one_elsewhere_does_not(self):
        for moved, expected in ((.07, False), (.03, .03), (.01, .02)):
            with self.subTest(moved=moved):
                self.scenario()
                self.fault.update(frames=[0, 3], severity="warning")
                self.row.update(judge.public(self.fault))
                self.report["interaction"]["counts"]["error"] = 0
                other = dict(self.fault, frames=[8, 12], frame=8, value=.08)
                new = [dict(self.fault, value=.02), dict(self.fault, frames=[4, 6], frame=4, value=moved), other.copy()]
                with patch.object(fixes, "measure", return_value=(self.report, new)):
                    fixes.check(self.args, self.report, [self.fault, other], None, 12, None, 2.)
                if expected is False:
                    self.assertIs(self.row["tried"], False)
                else:
                    self.assertEqual(self.row["tried"]["to"], expected)

    def test_shift_into_neighbour_counts(self):
        self.scenario()
        self.fault.update(frames=[0, 3], severity="warning")
        self.row.update(judge.public(self.fault))
        other = dict(self.fault, frames=[4, 12], frame=4, value=.08)
        old = [self.fault, other]
        new = [dict(other, frames=[3, 10], value=.05)]
        with motion_rules.by(5):
            self.assertEqual(fixes.remaining(self.fault, old, new), 0)
        self.assertEqual(fixes.remaining(self.fault, old, [dict(other, frames=[5, 10], frame=5)]), 0)
        self.assertEqual(fixes.remaining(self.fault, old, new), .05)
        with patch.object(fixes, "measure", return_value=(self.report, new)):
            fixes.check(self.args, self.report, old, None, 12, None, 2.)
        self.assertIs(self.row["tried"], False)
        self.assertEqual(self.row["fix"], fixes.FAILED)

    def test_growth_elsewhere_counts_for_the_same_obstacle(self):
        self.scenario()
        self.fault["_"]["into"] = "box"
        other = dict(self.fault, frames=[12, 16], frame=12, value=.03)
        wall = dict(other, _=dict(other["_"], into="wall"), value=.1)
        for depth, expected in ((.02, 0), (.03, 0), (.04, .04)):
            new = [dict(other, value=depth), wall]
            self.assertEqual(fixes.remaining(self.fault, [self.fault, other], new), expected)

    def test_opposite_wrist_limit_is_a_new_error(self):
        self.scenario()
        high = judge.find("joint_wrist", "error", (0, 12), 0, "Bent.", "Ease.", value=120, expected=[-72, 85], part="right-wrist")
        low = dict(high, value=-120)
        self.assertFalse(fixes.safer(self.report, [high], self.report, [low]))
        self.assertFalse(fixes.same(high, dict(low, value=-73)))
        self.assertEqual(fixes.remaining(high, [high], [low]), 48)
        self.assertEqual([fixes.amount(r) for r in (high, low, dict(high, value=80))], [35, 48, 0])

    def test_timeout_interrupts_even_under_a_debugger_and_inside_except_exception(self):
        self.scenario()
        clock, completed = [0.], []

        def slow(*args):
            clock[0] = 11.
            try:
                fixes.amount(self.fault)
            except Exception:
                pass
            completed.append(True)
            return self.report, []

        saved = sys.gettrace()
        for debugger in (None, lambda *args: None):
            with self.subTest(debugger=debugger), patch.object(fixes, "measure", slow), patch.object(fixes, "monotonic", lambda: clock[0]):
                clock[0] = 0.
                completed.clear()
                try:
                    sys.settrace(debugger)
                    fixes.check(self.args, self.report, [self.fault], None, 12, None, 2.)
                    self.assertIs(sys.gettrace(), debugger)
                finally:
                    sys.settrace(saved)
                self.assertFalse(completed)
                self.assertIs(self.row["tried"], False)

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
