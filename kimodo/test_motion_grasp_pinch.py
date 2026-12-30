"""Real skin, authored fingers, protected controls and proposal replay."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate
from scipy.spatial.transform import Rotation

import motion_focus
import motion_geometry_cache
import motion_grasp_fit as fingers
import motion_grasp_pinch as pinch
import motion_interaction
import motion_keys as keys
import motion_keys_solve as solver
import motion_mirror
import motion_rules
import motion_skin
import plugin
from test_motion_grasp_fit import scene
from test_motion_keys import KeyTests, SK


def box():
    curls = dict(thumb=0.62, index=[0.22, 0.45, 0.52], middle=[0.345, 0.6, 0.6], ring=[0.35, 0.6, 0.61], pinky=[0.25, 0.485, 0.54])

    def pose(f, pelvis, yaw, lean, twist, hand, elbow):
        return dict(
            frame=f,
            support=["left-foot@ground", "right-foot@ground"],
            pelvis=dict(position=pelvis, yawDegrees=yaw),
            spine=dict(leanDegrees=lean, twistDegrees=twist, sideDegrees=2),
            rightHand=dict(position=hand, palm=[1, -0.2, 0], swivelDegrees=elbow, fingers=deepcopy(curls)),
        )

    return dict(
        frames=11,
        layers=dict(alive=0),
        graspFit="pinch",
        poses=[
            pose(0, [0.04, 0.984, -0.018], -10, -4, -43, [0.056, 0.968, -0.36], 98),
            pose(10, [0.036, 0.989, -0.015], -9, -3, -41, [0.018, 1.058, -0.375], 94),
        ],
        objects=[dict(name="load", origin=[0.104, 0.943, -0.36], held=[dict(joint="right-hand", startFrame=0, endFrame=11)])],
        obstacles=[
            dict(name="case", object="load", kind="handle", boxMin=[0.081, 0.93, -0.444], boxMax=[0.127, 0.956, -0.284]),
            dict(
                name="cap",
                object="load",
                kind="panel",
                shape="cylinder",
                **{"from": [0.104, 0.956, -0.427], "to": [0.104, 0.961, -0.427]},
                radius=0.008,
            ),
            dict(name="pad", object="load", kind="panel", boxMin=[0.09, 0.956, -0.315], boxMax=[0.118, 0.959, -0.299]),
        ],
    )


def offset_box():
    request = scene()
    hold = request["objects"][0]["held"][0]
    hold.update(gripApproach="pinch", gripOffsetMetres=[0.001, 0.0, 0.0])
    return request


class PinchOptions(unittest.TestCase):
    def setUp(self):
        self.enterContext(motion_rules.by(59))

    def test_only_explicit_new_controls(self):
        for data in (box(), offset_box()):
            validate(data, plugin.TOOLS["motion_keyframe"]["inputSchema"])
            keys.validate(data)
            with motion_rules.by(58):
                with self.assertRaisesRegex(ValueError, "59"):
                    keys.validate(data)
                self.assertFalse(pinch.propose(data)["tested"])
        plain = offset_box()
        del plain["objects"][0]["held"][0]["gripApproach"]
        with motion_rules.by(58):
            old = fingers._Take(plain, SK)
        with patch.object(pinch, "move", side_effect=AssertionError("Unexpected early ramp")):
            new = fingers._Take(plain, SK)
        np.testing.assert_array_equal(old.stage.local, new.stage.local)
        np.testing.assert_array_equal(old.stage.root, new.stage.root)
        bad = offset_box()
        del bad["objects"][0]["held"][0]["gripOffsetMetres"]
        with self.assertRaisesRegex(ValueError, "gripOffsetMetres"):
            keys.validate(bad)
        with self.assertRaisesRegex(ValueError, "draft"):
            keys.validate(dict(box(), draft=True))

    def test_decline_unsupported_or_ambiguous_authorship(self):
        mixed = box()
        mixed["poses"][1]["rightHand"]["fingers"] = "open"
        missing = box()
        missing["obstacles"] = []
        multi = box()
        multi["obstacles"][0].pop("kind")
        open_end = box()
        open_end["objects"][0]["held"][0]["endFrame"] = 9
        for args in (mixed, missing, multi, open_end, scene(transfer=True), scene(cup=True)):
            with self.subTest(take=args["frames"]):
                old = deepcopy(args)
                report = pinch.propose(args)
                self.assertFalse(report["recommended"], report)
                self.assertNotIn("candidate", report)
                self.assertEqual(report["edits"], [])
                self.assertTrue(report["why"])
                self.assertEqual(args, old)

    def test_local_edit_keeps_the_wrist_and_other_hand(self):
        request = box()
        original = deepcopy(request)
        motion_skin.body()
        with motion_geometry_cache.job() as cache:
            report = pinch.propose(request)
            self.assertEqual(report, pinch.propose(request))
            self.assertEqual(cache["hits"].get("pinchGrip"), 1)
        self.assertEqual(request, original)
        self.assertTrue(report["recommended"], report["why"])
        self.assertEqual(report["search"]["replays"], 1)
        self.assertEqual(report["search"]["translations"], 0)
        self.assertEqual(report["after"]["withinFrames"], 11)
        pairs = report["after"]["thumbPairs"]
        self.assertTrue(pairs)
        self.assertGreaterEqual(sum(x["frames"] for x in pairs.values()), 11)
        self.assertTrue(all(0 <= x["peakFrame"] < 11 and 0 < x["peakMetres"] < 0.4 for x in pairs.values()))
        self.assertGreater(report["after"]["minimumMetres"], -0.002)
        self.assertEqual(report["maxWristShiftMetres"], 0.0)
        self.assertEqual(report["maxPropTurnDegrees"], 0.0)
        self.assertEqual({item["field"] for item in report["edits"]}, {"rightHand"})
        candidate = json.loads(json.dumps(report["candidate"], allow_nan=False))
        validate(candidate, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        self.assertNotIn("graspFit", candidate)
        self.assertFalse(pinch.propose(candidate)["recommended"])
        self.assertTrue(fingers._kept_tracks(fingers._Take(request, SK).stage, fingers._Take(candidate, SK).stage))
        request["poses"][0]["rightHand"]["position"][1] += 0.001
        with self.assertRaisesRegex(ValueError, "changed"):
            pinch.apply(request, report["edits"])

    def test_only_count_actual_pairs_within_window_in_world_metres(self):
        class Rig:
            def joint(self, key):
                if key == "LeftHandThumbEnd":
                    return np.zeros((7, 3))
                if key == "LeftHandPinkyEnd":
                    return np.array([[x, 0, 0] for x in (0.23, 0.2, 0.14, 0.21, 0.145, 0.13, 0.24)])
                raise AssertionError(key)

        active = np.zeros((4, 4), bool)
        active[[0, 2, 3], 3] = True
        spans = pinch._spans(Rig(), "left", 2, active)
        self.assertEqual(spans, {"pinky": dict(frames=3, peakMetres=0.145, peakFrame=4)})
        self.assertIn("145.0 mm tip span at frame 4", pinch._span_note(dict(thumbPairs=spans)))
        self.assertFalse(pinch._span_note(dict(thumbPairs=dict(spans, middle=spans["pinky"]))))
        self.assertFalse(pinch._span_note(dict(thumbPairs={})))

    def test_negative_replay_does_not_expose_unverified_edits(self):
        request = box()
        with patch.object(pinch, "_comparison", return_value="New collision at frame 5."):
            report = pinch.propose(request)
        self.assertTrue(report["tested"])
        self.assertFalse(report["recommended"])
        self.assertNotIn("candidate", report)
        self.assertEqual(report["edits"], [])
        self.assertIn("frame 5", report["why"])

    def test_smooth_approach_and_mirroring_an_offset(self):
        early = pinch.ramp(8, np.arange(14))
        self.assertEqual(early[2], 0.0)
        self.assertEqual(early[8], 1.0)
        self.assertTrue((np.diff(early) >= 0.0).all())
        self.assertGreater(early[7], 0.99)
        source = offset_box()
        other = motion_mirror.request(source)
        hold = other["objects"][0]["held"][0]
        self.assertEqual(hold["gripOffsetMetres"], [-0.001, 0.0, 0.0])
        self.assertEqual(hold["gripApproach"], "pinch")
        self.assertEqual(hold["joint"], "right-hand")
        reference = deepcopy(other)
        for field in ("gripOffsetMetres", "gripApproach"):
            del reference["objects"][0]["held"][0][field]
        old, trial = (fingers._Take(row, SK).stage for row in (reference, other))
        j = solver.SIDES["right"]["arm"][-1]
        np.testing.assert_allclose(old.turned[:, j], trial.turned[:, j], atol=3.0e-6)
        np.testing.assert_allclose(np.linalg.norm(old.xyz[:, j] - trial.xyz[:, j], axis=1), 0.001, atol=3.0e-6)
        self.assertTrue(pinch.offset._arm(motion_interaction.angles(old), trial, "right"))


class PinchReceipts(KeyTests):
    def setUp(self):
        super().setUp()
        self.enterContext(motion_rules.by(59))

    def test_submission_and_exact_tenth_millimetre_change(self):
        request = box()
        with motion_geometry_cache.job():
            report, data, _ = self.author(**request)
            fit = report["keys"]["graspFit"]
            response = motion_focus.suggestions(dict(id="0" * 32, result=report, state="done", rlink={}), report["keys"])
            candidate = response["alternatives"]["graspFit"]["candidate"]
            self.assertEqual(response["alternatives"]["graspFit"]["after"]["thumbPairs"], fit["after"]["thumbPairs"])
            self.assertEqual(candidate, fit["candidate"])
            keys.verify(data, request, report)
            for field in ("candidate", "edits"):
                wrong = deepcopy(report)
                changed = wrong["keys"]["graspFit"][field]
                p = changed[0]["was"] if field == "edits" else changed["poses"][0]["rightHand"]
                p["position"][0] += 0.0001
                with self.assertRaisesRegex(ValueError, "edits"):
                    keys.verify(data, request, wrong)
        revised, fresh, _ = self.author(**candidate)
        self.assertNotIn("graspFit", revised["keys"])
        keys.verify(fresh, candidate, revised)

    def test_approach_rebuilds_fingers_from_inputs(self):
        request = offset_box()
        result, data, _ = self.author(**request)
        keys.verify(data, request, result)
        changed = deepcopy(data)
        j = solver.SIDES["left"]["fingers"][-1]
        changed["local_rot_mats"][8, j] = Rotation.from_euler("x", 0.03).as_matrix() @ changed["local_rot_mats"][8, j]
        with self.assertRaisesRegex(ValueError, "Grip offset"):
            keys.verify(changed, request, result)
