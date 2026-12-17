"""Source-FK foot clearance is a separate measurement from support classification."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import jsonschema
import numpy as np
from scipy.spatial.transform import Rotation

import motion_audition as audition
import motion_footprint as footprint
import motion_hyperlink as link
import motion_phases as phases
import motion_quality as quality
import plugin
from test_motion_intent import clip
import test_motion_phases as phase_tests

LIMIT = {footprint.METRIC: 0.}


def grounded(*, rotated=False):
    sk, r, p = clip(frames=44)
    xyz = quality.pose_tracks(r, p, sk, 30.)["posed_joints"]
    p[:, 1] += .007-xyz[:, footprint._indices(sk), 1].min()
    if rotated:
        # Change only the toe-base rotation. Neither the ankle nor the toe
        # base changes position, but the toe end passes through the floor.
        r[16:18, sk.bone_order_names.index("RightToeBase")] = Rotation.from_euler("x", 46., degrees=True).as_matrix()
    return sk, r, p


def sample(rotated=False):
    sk, r, p = grounded(rotated=rotated)
    return sk, quality.pose_tracks(r, p, sk, 30.)


class FootEvidence(unittest.TestCase):
    def test_actual_toe_end_with_ties_missing_ground_and_sliced_frames(self):
        sk, data = sample(True)
        prior = quality.evidence(data, sk, ground=0.)
        proof = footprint.measure(data, sk, ground=0.)
        self.assertEqual(prior["maxPenetrationMetres"], 0.)
        self.assertGreater(proof["maxPenetrationMetres"], .01)
        self.assertEqual((proof["points"], proof["joint"], proof["side"], proof["firstPeakFrame"]),
                         (6, "right-toe-end", "right", 16))
        window = {k: v[11:29] for k, v in data.items()}
        report = quality.analyze_tracks(window, sk, 30., dict(source="inbox/actor.npz", groundMetres=0.), 11)
        self.assertEqual(report["metrics"]["footClearance"], proof)
        self.assertEqual(report["status"], "measured")
        ungrounded = footprint.measure(window, sk, ground=None, offset=11)
        self.assertEqual(ungrounded, dict(proof, groundMetres=None, maxPenetrationMetres=None))
        shifted = footprint.measure(window, sk, ground=-1., offset=11)
        self.assertEqual(shifted["firstPeakFrame"], 16)
        self.assertEqual(shifted["maxPenetrationMetres"], 0.)
        self.assertEqual(quality.evidence(data, sk, ground=0.), prior)

    def test_adjacent_frames_and_exact_minimum_even_without_penetration(self):
        sk, data = sample()
        data["posed_joints"][11, sk.left_foot_joint_idx[-1], 1] = .001
        data["posed_joints"][12, sk.right_foot_joint_idx[-1], 1] = .002
        proof = footprint.measure(data, sk, ground=.001)
        self.assertEqual((proof["joint"], proof["firstPeakFrame"], proof["maxPenetrationMetres"]),
                         ("left-toe-end", 11, 0.))
        data["posed_joints"][12, sk.right_foot_joint_idx[-1], 1] = -.002
        proof = footprint.measure(data, sk, ground=.001)
        self.assertEqual((proof["joint"], proof["firstPeakFrame"], proof["maxPenetrationMetres"]),
                         ("right-toe-end", 12, .003))
        data["foot_contacts"] = np.zeros_like(data["foot_contacts"])
        self.assertEqual(quality.evidence(data, sk)["contactEvidence"]["status"], "no_support")
        self.assertEqual(footprint.measure(data, sk, ground=.001), proof)
        data["posed_joints"][11, sk.left_foot_joint_idx[-1], 1] = np.nan
        with self.assertRaises(ValueError):
            footprint.measure(data, sk, ground=.001)

    def test_no_interpolation_of_missing_bones_or_fitted_poses(self):
        for n in (22, 30, 34, 77):
            sk, r, p = clip(joints=n)
            data = quality.pose_tracks(r, p, sk, 30.)
            proof = footprint.measure(data, sk, ground=0., estimated=n == 77)
            self.assertEqual(proof["status"], "unavailable")
            self.assertEqual(proof["points"], 4)
            self.assertIsNone(proof["maxPenetrationMetres"])
            values = audition._probe(data, sk, 30., LIMIT, None, ground=0., estimated=n == 77)
            self.assertEqual(values["footClearance"], proof)
            self.assertIsNone(values[footprint.METRIC])
        fitted = quality.analyze_tracks(data, sk, 30., dict(source="inbox/pose.json", groundMetres=0.), 0)
        self.assertEqual(fitted["metrics"]["footClearance"], proof)
        for corruption in ("name", "parent", "duplicate", "missing", "zero"):
            copy = SimpleNamespace(name=sk.name, bone_order_names=list(sk.bone_order_names),
                                   neutral_joints=sk.neutral_joints.clone(), joint_parents=sk.joint_parents.clone(),
                                   left_foot_joint_idx=list(sk.left_foot_joint_idx),
                                   right_foot_joint_idx=list(sk.right_foot_joint_idx))
            if corruption == "name":
                copy.bone_order_names[-1] = "Other"
            elif corruption == "parent":
                copy.joint_parents[-1] = copy.left_foot_joint_idx[1]
            elif corruption == "duplicate":
                copy.right_foot_joint_idx[-1] = copy.left_foot_joint_idx[-1]
            elif corruption == "missing":
                copy.left_foot_joint_idx.pop()
            else:
                copy.neutral_joints[-1] = copy.neutral_joints[-2]
            with self.subTest(corrupt=corruption):
                self.assertEqual(footprint.measure(data, copy, ground=0.), proof)

    def test_admission_requires_a_real_plane_and_bounded_threshold(self):
        self.assertTrue(link.capabilities()["capabilities"]["footClearance"])
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]
        req = dict(motions=["inbox/actor.npz"], criteria=LIMIT)
        plan = [dict(startFrame=0, endFrame=10, intent="idle"), dict(startFrame=10, endFrame=20, criteria=LIMIT)]
        for args in (req, dict(motions=req["motions"], phases=plan)):
            jsonschema.validate(dict(args, groundMetres=0.), schema)
            audition.validate(dict(args, groundMetres=0.))
            with self.assertRaises(ValueError):
                audition.validate(args)
            for value in (False, None, float("nan"), float("inf"), 10001.):
                with self.assertRaises(ValueError):
                    audition.validate(dict(args, groundMetres=value))
        for value in (-1., 10.001, None, float("nan"), True):
            with self.assertRaises(ValueError):
                audition.validate(dict(req, groundMetres=0., criteria={footprint.METRIC: value}))


class FootWorker(unittest.TestCase):
    setUp = phase_tests.PhaseWorker.setUp
    publish = phase_tests.PhaseWorker.publish
    work = phase_tests.PhaseWorker.work

    def test_real_fk_side_peak_ranking_and_incomplete_evidence(self):
        ok = self.publish("pass", *grounded()[1:])
        bad = self.publish("bad", *grounded(rotated=True)[1:])
        unknown = self.publish("four", *clip(joints=30, frames=44)[1:])
        plan = [dict(startFrame=0, endFrame=16, criteria=LIMIT), dict(startFrame=16, endFrame=44, criteria=LIMIT)]
        result = self.work([bad, ok, unknown], plan, groundMetres=0., criteria=LIMIT)
        self.assertEqual((result["eligibleCount"], result["recommendedIndex"]), (1, 2))
        passed, missing, failed = result["candidates"]
        self.assertEqual([item["status"] for item in (passed, missing, failed)], ["passed", "inconclusive", "failed"])
        self.assertEqual(missing["issues"][0]["action"], "missing_evidence")
        self.assertIsNone(missing["issues"][0]["frames"])
        self.assertEqual(failed["issues"][0]["joint"], "right-toe-end")
        self.assertEqual(failed["issues"][0]["action"], "review_foot_clearance")
        self.assertEqual(failed["issues"][0]["frames"], [16, 17])
        self.assertEqual(failed["metrics"]["maxPenetrationMetres"], 0.)
        self.assertEqual([r["status"] for r in failed["phases"]], ["passed", "failed"])
        self.assertEqual(failed["phases"][1]["metrics"]["footClearance"], failed["metrics"]["footClearance"])
        self.assertEqual(failed["phases"][1]["issues"][0]["frames"], [16, 17])
        for field, fake in (("joint", "LeftToeEnd"), ("side", "left"), ("firstPeakFrame", 50), ("groundMetres", 1.),
                            ("points", 4), ("minimumMetres", 0.), ("maxPenetrationMetres", 0.)):
            row = deepcopy(failed)
            row["metrics"]["footClearance"][field] = fake
            with self.subTest(field=field), self.assertRaises(ValueError):
                footprint.verify_candidates(self.args, [row])
        bogus = deepcopy(result)
        bogus["candidates"][2]["phases"][1]["metrics"]["footClearance"]["firstPeakFrame"] = 15
        with self.assertRaises(ValueError):
            phases.verify(self.args, bogus)
        failed["eligible"] = True
        with self.assertRaises(ValueError):
            footprint.verify_candidates(self.args, [failed])
        legacy = self.work([bad], [dict(startFrame=0, endFrame=16, criteria=dict(framesMin=16)),
                                   dict(startFrame=16, endFrame=44, limits=dict(maxPenetrationMetres=0.))],
                           groundMetres=0., limits=dict(maxPenetrationMetres=0.))
        self.assertEqual(legacy["status"], "passed")
        self.assertNotIn("footClearance", legacy["candidates"][0]["metrics"])


if __name__ == "__main__":
    unittest.main()
