"""Editing suggestions remain optional and are replayed as part of receipt verification."""
from copy import deepcopy
import unittest

import numpy as np
from jsonschema import validate as check

import motion_keys
import motion_rules
import plugin
from test_motion_keys import KeyTests
from test_motion_surface_fit import low


class Advice(KeyTests):
    def test_recommendation_does_not_change_channels_or_check_off_its_own_goal(self):
        normally = low()
        request = dict(deepcopy(normally), surfaceFit="suggest")
        check(request, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        _, expected, _ = self.author(**normally)
        result, got, _ = self.author(**request)
        for k in ("root_positions", "local_rot_mats"):
            np.testing.assert_array_equal(expected[k], got[k])
        advice = result["keys"]["surfaceFit"]
        self.assertTrue(advice["recommended"])
        self.assertTrue(advice["surfacesPassed"])
        self.assertFalse(result["keys"]["task"]["declaredPassed"])
        self.assertTrue(motion_keys.verify(got, request, result, new=True))
        advice["edits"][0]["position"][1] += .03
        with self.assertRaisesRegex(ValueError, "surfaceFit edits do not match the verified proposal"):
            motion_keys.verify(got, request, result, new=True)

    def test_admission(self):
        request = dict(low(), surfaceFit="insert")
        motion_keys.validate(request)
        for take in (dict(request, draft=True), dict(request, surfaceFit="force"),
                     dict(poses=request["poses"], surfaceFit="suggest")):
            with self.assertRaisesRegex(ValueError, "surfaceFit"):
                motion_keys.validate(take)
        with motion_rules.by(10), self.assertRaisesRegex(ValueError, "11"):
            motion_keys.validate(request)
