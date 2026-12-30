"""A proposed pickup must survive a fresh submission and leave the original take alone."""

from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate

import motion_focus
import motion_geometry_cache as cache
import motion_keys as keys
import motion_palm_fit as fit
import motion_palm_transfer as transfer
import motion_rules
import plugin
from test_motion_keys import KeyTests
from test_motion_palm_author import fixture, load


def edits(receipt):
    status = dict(id="c" * 32, result={}, state="done", rlink={})
    return motion_focus.suggestions(status, dict(graspFit=receipt))["alternatives"]["graspFit"]


class Proposals(unittest.TestCase):
    def test_permission_is_versioned_and_needs_a_full_take(self):
        for mode in ("pickup", "delayLift", "draw", "restage"):
            request = dict(fixture("early"), graspFit=mode)
            keys.validate(request)
            with motion_rules.by(55):
                with self.assertRaisesRegex(ValueError, "56"):
                    keys.validate(request)
                self.assertFalse(fit.propose(request)["tested"])
            with self.assertRaisesRegex(ValueError, "draft"):
                keys.validate(dict(request, draft=True))

    def test_cases_outside_the_scope_never_offer_partial_edits(self):
        source = dict(fixture("early"), graspFit="pickup")
        for other in (dict(objects=[]), dict(draft=True), dict(partners=[]), dict(layers=dict(lapFit=True)), dict(speech={})):
            arg = dict(source, **other)
            before = deepcopy(arg)
            result = fit.propose(arg)
            self.assertFalse(result["tested"], result)
            self.assertFalse(result["recommended"])
            self.assertFalse(result["edits"])
            self.assertNotIn("candidate", result)
            self.assertEqual(arg, before)
        suppressed = edits(dict(tested=True, recommended=False, edits=[dict(frame=9)], candidate=source))
        self.assertNotIn("candidate", suppressed)
        self.assertNotIn("edits", suppressed)

    def test_a_subframe_failure_overrules_good_integer_frames(self):
        fake = SimpleNamespace(n=3)
        plan = dict(holdFrame=1, contactFrom=1)
        for field, v, issue in (
            (0, -0.00011, "receiving hand"),
            (1, -0.002, "centre"),
            (2, 0.00012, "box cuts"),
            (3, -0.00011, "arm"),
            (0, 0.0051, "5 mm"),
            (1, np.nan, "centre"),
            (3, np.nan, "Missing"),
        ):
            rows = [np.full(9, x) for x in (0.001, 0.004, 0.0, 0.002)]
            rows[field][5] = v
            with patch.object(transfer, "_samples", return_value=fake), patch.object(transfer, "_batch", return_value=rows):
                out = transfer.measure(fake, plan)
            self.assertFalse(out["passed"])
            self.assertEqual(out["sampleFrame"], 1.25)
            self.assertIn(issue, out["why"])
            json.dumps(out, allow_nan=False)

    def test_loss_of_any_guarantee_blocks_a_recommendation(self):
        final = dict(
            geometryPassed=True,
            declaredPassed=True,
            counts=dict(error=0, warning=0),
            warnings=0,
            heldFrames=80,
            centredFrames=80,
            palmFrames=80,
            pickup=dict(startFrame=34, firstReachFrame=34),
        )
        b = dict(task=dict(checks={}, unmeasured=[]), interaction=dict(counts=dict(warning=0)), warnings=["unexpected cut"])
        summary = dict(
            mode="pickup",
            before=final,
            after=final,
            beforeTransfer=dict(passed=False),
            transfer=dict(passed=True),
            carry=dict(peakCentreMm=2.0, atGripMm=0.0, endMm=0.01, peakTurnDegrees=0.0001),
        )
        with patch.object(fit.motion_fixes, "safer", return_value=True):
            self.assertIsNone(fit._reject(b, [], b, [], summary))
            for change in (
                dict(geometryPassed=False),
                dict(declaredPassed=False),
                dict(warnings=1),
                dict(counts=dict(error=0, warning=1)),
                dict(palmFrames=79),
                dict(centredFrames=79),
                dict(pickup={}),
                dict(pickup=dict(startFrame=34, firstReachFrame=35)),
            ):
                self.assertTrue(fit._reject(b, [], b, [], dict(summary, after=dict(final, **change))))
            for change in (dict(peakTurnDegrees=0.2), dict(peakCentreMm=5.2), dict(atGripMm=0.2), dict(endMm=0.6)):
                self.assertTrue(fit._reject(b, [], b, [], dict(summary, carry=dict(summary["carry"], **change))))
            self.assertTrue(fit._reject(b, [], b, [], dict(summary, beforeTransfer=dict(passed=True))))
            changed = dict(b, task=dict(b["task"], unmeasured=["seat"]))
            self.assertTrue(fit._reject(b, [], changed, [], summary))
        with patch.object(fit.motion_fixes, "safer", return_value=False):
            self.assertTrue(fit._reject(b, [], b, [], summary))

    def test_proposals_have_isolated_cache_copies(self):
        source = keys.prepared(dict(fixture("early"), graspFit="pickup", partners=[]))
        with cache.job() as memo:
            fit.propose(source)["edits"].append("injected")
            self.assertEqual(fit.propose(source)["edits"], [])
            self.assertEqual(memo["hits"]["palmPickup"], 1)
            fit.propose(dict(source, graspFit="draw"))
            self.assertEqual(memo["hits"]["palmPickup"], 1)


class Delivery(KeyTests):
    def test_propose_replay_resubmit_and_reject_a_forged_edit(self):
        source = keys.prepared(fixture("early"))
        original = deepcopy(source)
        plain, base, _ = self.author(**source)
        request = dict(source, graspFit="pickup")
        with cache.job():
            result, data, _ = self.author(**request)
            receipt = result["keys"]["graspFit"]
            self.assertTrue(receipt["recommended"], receipt["why"])
            self.assertEqual(receipt["after"]["centredFrames"], 105)
            self.assertEqual(receipt["before"]["centredFrames"], 0)
            self.assertEqual(receipt["edits"][0]["peakPreHoldChangeMm"], 0)
            self.assertLess(receipt["carry"]["peakCentreMm"], 2)
            self.assertLess(receipt["carry"]["endMm"], 0.1)
            self.assertEqual(receipt["after"]["pickup"]["firstReachFrame"], 30)
            for key in ("transfer", "exportTransfer"):
                detail = receipt[key]
                self.assertTrue(detail["passed"])
                self.assertEqual(detail["insideSamples"], 597)
                self.assertEqual(detail["nearSamples"], 477)
            self.assertEqual(source, original)
            self.assertNotIn("graspFit", plain["keys"])
            self.assertEqual(data.keys(), base.keys())
            for name in data:
                np.testing.assert_array_equal(data[name], base[name])
            keys.verify(data, request, result, new=True)
            suggestion = edits(receipt)
            copy = suggestion["candidate"]
            self.assertNotIn("graspFit", copy)
            self.assertNotIn("wait", copy)
            self.assertEqual(copy["taskChecks"], request["taskChecks"])
            self.assertEqual(load(copy)["keys"], load(request)["keys"])
            validate(copy, plugin.TOOLS["motion_keyframe"]["inputSchema"])
            new, actual, _ = self.author(**copy)
            self.assertTrue(new["keys"]["task"]["declaredPassed"])
            self.assertEqual(new["keys"]["interaction"]["score"], receipt["after"]["score"])
            self.assertFalse(np.array_equal(actual["local_rot_mats"], data["local_rot_mats"]))
            carried = receipt["candidate"]["taskChecks"]["places"][0]["position"]
            x = carried[0]
            carried[0] += 0.0001
            with self.assertRaisesRegex(ValueError, "graspFit edits"):
                keys.verify(data, request, result, new=True)
            carried[0] = x
            receipt["candidate"]["taskChecks"].pop("places")
            with self.assertRaises(ValueError):
                keys.verify(data, request, result, new=True)
