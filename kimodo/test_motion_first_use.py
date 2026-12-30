"""Short tool questions that recur when a caller starts without a guide."""
import unittest
from unittest.mock import patch
from jsonschema import ValidationError
import plugin


class FirstUse(unittest.TestCase):
    def test_find_accepts_a_single_search_but_never_picks_between_two(self):
        with patch.object(plugin.motion_library, "find", return_value={"found": []}) as find:
            for field in ("query", "text", "want"):
                plugin.call("motion_find", {field: "truck cab exit", "count": 2})
                find.assert_called_with(want=["truck cab exit"], count=2)
            for bad in (dict(query="one", want=["two"]), dict(query="one", text="two"), dict(query="  "), dict(text="two", all="en")):
                with self.assertRaises((ValidationError, ValueError)):
                    plugin.call("motion_find", bad)
            self.assertEqual(find.call_count, 3)

    def test_read_only_truck_lookup_names_the_actual_preset(self):
        report = plugin.call("motion_guide", {"kit": "truck"})
        self.assertEqual(report["preset"], "pickup")
        self.assertEqual(report["places"], plugin.call("motion_guide", {"kit": "pickup"})["places"])
        self.assertIn("pickup", report["note"])

    def test_submission_options_are_clear_in_a_short_contract(self):
        menu = plugin.shorter()
        summary = menu.contract({"tool": "motion_keyframe"})["overview"]
        self.assertIn("50", summary["wait"])
        self.assertIn("50", menu.shown["motion_keyframe"]["description"])
        self.assertIn("tool", menu.shown["motion_contract"]["description"][:80])

    def test_keyframe_wait_is_ignored_in_a_read_only_plan(self):
        shared = dict(poses=[dict(frame=f, name="stand", support=["left-foot@ground", "right-foot@ground"], pelvis=[0, 1, 0]) for f in (0, 30)])
        original = plugin.call("motion_plan", shared)
        self.assertEqual(plugin.call("motion_plan", dict(shared, wait=15)), original)
        with self.assertRaisesRegex(ValueError, "wait"):
            plugin.call("motion_plan", dict(shared, wait=120))
