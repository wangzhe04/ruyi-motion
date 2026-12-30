"""A short example reference must expand to ordinary, auditable actions."""
import copy
import json
import unittest
from unittest.mock import patch

import motion_keys
import motion_recipes
import motion_rules
import motion_sequence
import plugin


def short(example="ground-slide", **settings):
    return dict(sequence=dict(example=example, **settings), poses=[dict(frame=0)])


class Sequence(unittest.TestCase):
    def test_browse_from_the_first_contract_page_without_an_action_name(self):
        overview = plugin.call("motion_guide", dict(contract="motion_keyframe"))["overview"]
        self.assertIn('{"example":"list"}', overview["sequence"][:180])
        self.assertIn("shortRequest", overview["sequence"][:180])
        listed = plugin.call("motion_guide", dict(example="list"))["examples"]
        for name in ("grip-lift", "ground-slide", "ankle-stretch"):
            self.assertIn(name, listed)
            result = plugin.call("motion_guide", dict(example=name))["example"]
            self.assertEqual(result["id"], name)
            self.assertIn("request", result)
        plan = plugin.call("motion_plan", short())
        self.assertIn('{"example":"list"}', plan["recipeHint"])

    def test_shipped_sweep_is_reproducible_and_retrievable(self):
        guide = plugin.call("motion_guide", dict(actions=["擦地"]))
        request = guide["shortRequests"]["ground-slide"]
        self.assertLess(len(json.dumps(request)), 250)
        whole = motion_recipes.example("ground-slide")["request"]
        self.assertEqual(motion_sequence.expand(request), whole)
        self.assertEqual(motion_sequence.expand(short()), whole)
        plan = plugin.call("motion_plan", request)
        self.assertEqual(plan, plugin.call("motion_plan", whole))
        self.assertFalse(plan["gaps"])
        motion_keys.validate(request)

    def test_change_side_timing_scale_and_floor(self):
        args = short(side="left", strokeFrames=129, period=41, origin=[.75, .3, -.25],
                     yawDegrees=80, halfWidthMetres=.09)
        args["characterScale"] = .92
        full = motion_sequence.expand(args)
        self.assertEqual(full["frames"], 304)
        self.assertEqual(full["groundMetres"], .3)
        self.assertEqual([i["part"] for i in full["surfaceChecks"]], ["left-hand", "left-knee"])
        self.assertEqual([i["endFrame"] for i in full["surfaceChecks"]], [213, 213])
        self.assertEqual(plugin.call("motion_plan", args), plugin.call("motion_plan", full))
        motion_keys.validate(args)

    def test_overrides_replace_whole_fields_at_exact_frames(self):
        args = short("pick-up-cup")
        old = copy.deepcopy(args)
        ref = motion_recipes.example("pick-up-cup")["request"]
        self.assertEqual(motion_sequence.expand(args), ref)
        args["poses"] = [dict(frame=43, head=dict(pitchDegrees=17))]
        value = motion_keys.timed(args)
        self.assertNotIn("sequence", value)
        self.assertEqual(next(p["head"] for p in value["poses"] if p["frame"] == 43), {"pitchDegrees": 17})
        self.assertEqual(motion_sequence.expand(old), ref)
        self.assertEqual(args["poses"][0], dict(frame=43, head=dict(pitchDegrees=17)))
        self.assertEqual(args["sequence"], old["sequence"])

    def test_all_explicit_single_performer_examples(self):
        total = 0
        for name in motion_recipes.examples():
            whole = motion_recipes.example(name)["request"]
            if "poses" not in whole or any("frame" not in p for p in whole["poses"]):
                continue
            with self.subTest(name=name):
                self.assertEqual(motion_keys.prepared(short(name)), motion_keys.prepared(whole))
                total += 1
        self.assertGreaterEqual(total, 22)

    def test_expansion_precedes_submission(self):
        args = short(period=52, strokeFrames=106)
        with patch.object(plugin, "submit", return_value=dict(id="job", state="running")) as f:
            result = plugin.call("motion_keyframe", args)
        self.assertEqual(result["id"], "job")
        f.assert_called_once()
        actual = f.call_args.args[1]
        self.assertNotIn("sequence", actual)
        self.assertEqual(actual["poses"], motion_keys.prepared(motion_sequence.expand(args))["poses"])
        self.assertEqual(actual["frames"], 281)
        self.assertEqual(len(args["poses"]), 1)

    def test_invalid_edits_cannot_be_silently_dropped(self):
        for bad in (dict(poses=[dict(frame=9)]),dict(poses=[dict(frame=0),dict(frame=0)]),
                    dict(poses=[dict(frame=10),dict(frame=0)]),dict(poses=[dict(frame=10,like="head")]),
                    dict(frames=45),dict(groundMetres=.1),dict(base=dict(source="jobs/motion.npz"))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                motion_sequence.expand({**short(), **bad})
        for args in (short("car-full-cycle", side="left"), short("pull-up-from-bench"),
                     short("dance-two-eights"), short("unknown"), short(period=90,strokeFrames=89)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                plugin.call("motion_plan", args)
        with motion_rules.by(19), self.assertRaisesRegex(ValueError, "rules 20"):
            motion_sequence.expand(short())
        self.assertRaises(ValueError,plugin.call,"motion_plan",short(strokeFrames=1326))
