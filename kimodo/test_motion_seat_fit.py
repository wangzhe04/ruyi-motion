"""A seat request can suggest local edits. A task goal alone never authorizes one."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate, ValidationError

import motion_fixes
import motion_geometry_cache as memo
import motion_keys as keys
import motion_rules as rules
import motion_seat_fit as fit
import plugin
from test_motion_keys import KeyTests, older_legs


def sit():
    seat = dict(name="bench", kind="seat", soft=.02, boxMin=[-.22, .4, -.21], boxMax=[.22, .45, .21])
    rows = []
    for f, y, z, pitch, lean in [(0, .99, .445, 0, 17), (19, .82, .3055, 10, 33), (32, .565, -.02, -6, 24),
                                 (44, .565, -.02, -6, 17), (61, .565, -.02, -6, 24)]:
        feet = ["left-foot@ground", "right-foot@ground"]
        rows.append(dict(frame=f, pelvis=dict(position=[0, y, z], pitchDegrees=pitch),
                         spine=dict(leanDegrees=lean), support=feet+(["pelvis@bench"] if f >= 32 else [])))
    return dict(frames=62, poses=rows, obstacles=[seat], layers=dict(alive=.6, seatFit=True),
                taskChecks=dict(seats=[dict(solid="bench", startFrame=32, endFrame=62)]))


class Admission(unittest.TestCase):
    def test_rule_switch_validation_and_private_values(self):
        schema = plugin.TOOLS["motion_keyframe"]["inputSchema"]
        original = dict(sit(), layers=dict(seatFit=True))
        self.assertEqual(keys.prepared(original)["layers"], dict(alive=.6, seatFit=True))
        self.assertEqual(original["layers"], dict(seatFit=True))
        for option in (False, True, "linkedHands"):
            request = dict(original, layers=dict(seatFit=option))
            validate(request, schema)
            keys.validate(request)
            with rules.by(45), self.assertRaisesRegex(ValueError, "46"):
                keys.validate(request)
        for option in ("on", 1, 0, None, {}):
            request = dict(original, layers=dict(seatFit=option))
            with self.assertRaises(ValidationError):
                validate(request, schema)
            with self.assertRaises(ValueError):
                keys.validate(request)
        for key in ("seatFitReport", "pelvisShift", "_panelReach", "eased"):
            request = dict(original, **{key: []})
            with self.assertRaises(ValidationError):
                validate(request, schema)
            with self.assertRaisesRegex(ValueError, "internal"):
                keys.validate(request)
        with self.assertRaisesRegex(ValueError, "full take"):
            keys.validate(dict(original, draft=True))

    def test_constraints_and_budget_skip_before_any_plan(self):
        q = dict(sit(), layers=dict(seatFit="linkedHands"))
        changes = [
            dict(objects=[{}]), dict(contacts=[dict(joint="left-hand")]),
            dict(partners=[{}]), dict(poses=[dict(support=["left-hand@rail"])]),
            dict(contacts=[dict(joint="right-foot", object="lift")]),
            dict(taskChecks=dict(bodyTouches=[{}])), dict(taskChecks=dict(holds=[{}])),
            dict(taskChecks=dict(touches=[{}])), dict(taskChecks=dict(places=[dict(joint="left-hand")])),
            dict(surfaceChecks=[{}]), dict(layers=dict(seatFit=True, passageFit=True)), dict(frames=361),
        ]
        original = dict(q)
        result = (object(),)
        with patch.object(fit, "_plan", side_effect=AssertionError("must not try a competing correction")):
            for change in changes:
                request = dict(q, **change)
                same, plan, found = fit.select(request, request, None, request["frames"], {}, None, result, lambda s: None)
                self.assertIs(request, same)
                self.assertIs(result, found)
                self.assertIs(plan["seatFitReport"]["kept"], False)
                self.assertNotIn("seatFitReport", request)
        self.assertEqual(q, original)

    def test_failure_loses_no_original_tracks(self):
        q = sit()
        found = (np.zeros(5), np.ones(5))
        for failure in (ValueError("out of reach"), fit._Budget()):
            with patch.object(fit, "_plan", side_effect=failure):
                request, plan, actual = fit.select(q, q, None, q["frames"], {}, None, found, lambda s: None)
            self.assertIs(request, q)
            self.assertIs(actual, found)
            self.assertIs(plan["seatFitReport"]["kept"], False)
            self.assertIn("fix", plan["seatFitReport"])


class Publication(KeyTests):
    def test_an_inapplicable_seat_fit_keeps_way_trials(self):
        from test_motion_ways import reach
        args = reach(-.17, .5, .35, layers=dict(seatFit=True))
        with patch.object(motion_fixes, "monotonic", lambda: 0):
            report, data, _ = self.author(**deepcopy(args))
        self.assertFalse(report["keys"]["seatFit"]["kept"])
        row, = report["keys"]["ways"]
        self.assertIn("write", row)
        self.assertGreater(row["tried"]["from"], .03)
        self.assertLessEqual(row["tried"]["to"], .02)
        keys.verify(data, args, report)

    def test_delivered_correction_rebuilt_without_trusting_receipt(self):
        q = keys.prepared(sit())
        before = deepcopy(q)
        with memo.job() as stats, patch.object(motion_fixes, "check", side_effect=AssertionError("nested advice")):
            report, data, _ = self.author(**q)
            self.assertEqual(q, before)
            key = report["keys"]
            note = key["seatFit"]
            self.assertIs(note["kept"], True)
            self.assertEqual(note["supportedFrames"], 30)
            self.assertLessEqual(note["afterDepthMetres"], note["softMetres"])
            self.assertGreater(note["depthMetres"], .05)
            self.assertEqual({item["key"] for item in note["edits"]}, {"pelvis"})
            self.assertIs(key["task"]["declaredPassed"], True)
            checked = keys.verify(data, q, report, new=True)
            self.assertTrue(checked["passed"])
            if memo._ENTRIES >= 20:
                self.assertGreater(stats["hits"].get("seatFit", 0), 0)
            for field, change in (("seatFit", dict(note, kept=False)), ("eased", [])):
                bad = deepcopy(report)
                bad["keys"][field] = change
                with self.assertRaisesRegex(ValueError, "Seat fit"):
                    keys.verify(data, q, bad, new=True)
            for channel, index in (("root_positions", (38, 1)), ("local_rot_mats", (37, 15, 0, 1))):
                bad = dict(data)
                bad[channel] = data[channel].copy()
                bad[channel][index] += .002
                with self.assertRaisesRegex(ValueError, "Seat fit"):
                    keys.verify(bad, q, report, new=True)
        self.assertEqual(checked, keys.verify(data, q, report, new=True))

    @older_legs()
    def test_relative_conflict_and_disabled_switch_retain_original(self):
        q = keys.prepared(sit())
        q["taskChecks"]["relative"] = [dict(joint="pelvis", space="start", direction="below",
                                             minMetres=.39, startFrame=50, endFrame=62)]
        with memo.job():
            report, data, _ = self.author(**q)
            note = report["keys"]["seatFit"]
            self.assertIs(note["kept"], False)
            self.assertEqual((note["why"], note["failedCheck"]), ("task", "relative"))
            self.assertNotIn("edits", note)
            self.assertIs(report["keys"]["task"]["checks"]["relative"][0]["passed"], True)
            self.assertIs(report["keys"]["task"]["checks"]["seats"][0]["passed"], False)
            keys.verify(data, q, report, new=True)
        # Same motion without the opt-in, both in the present and under the old report format.
        for old in (False, True):
            plain = deepcopy(q)
            if old:
                del plain["layers"]["seatFit"]
            else:
                plain["layers"]["seatFit"] = False
            with rules.by(45 if old else rules.NOW):
                ref, original, _ = self.author(**plain)
            self.assertNotIn("seatFit", ref["keys"])
            # Since rules 64 the seat carries the skin, so an older take sits a little differently anyway.
            for key in () if old else ("root_positions", "local_rot_mats", "foot_contacts"):
                np.testing.assert_array_equal(data[key], original[key])
            keys.verify(original, plain, ref, new=not old)
            if old:
                with self.assertRaisesRegex(ValueError, "older"):
                    keys.verify(original, plain, ref, new=True)
                with self.assertRaisesRegex(ValueError, "46"):
                    keys.verify(original, q, ref)


if __name__ == "__main__":
    unittest.main()
