"""Pinned FK evidence without inference, including direction, handedness and SO(3) counterexamples."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import jsonschema
import numpy as np
from scipy.spatial.transform import Rotation

import engine
import motion_audition as audition
import motion_hyperlink as link
import motion_phases as phases
import motion_pose_pins as pins
import motion_quality as quality
import motion_time_suggestion as advice
import plugin
import test_motion_phases as phase_tests
import test_motion_time_suggestion as advice_tests
from test_motion_intent import clip


def key(group="fullbody", source=3, target=3, join=None, distance=0., angle=0., speed=0., spin=0.):
    value = dict(type=group, sourceFrame=source, targetFrame=target, maxDistanceMetres=distance)
    if group == "fullbody":
        value["maxRotationDegrees"] = angle
    if join:
        value["join"] = dict(order=join, maxVelocityGapMetresPerSecond=speed)
        if group == "fullbody":
            value["join"]["maxAngularGapDegreesPerSecond"] = spin
    return value


def plan(*keys):
    return dict(source="inbox/source.npz", keys=list(keys))


def rotate(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


class Contract(unittest.TestCase):
    def test_lightweight_discovery_and_valid_bounds(self):
        directory = str(Path(pins.__file__).resolve().parent)
        command = ("import sys; sys.path.insert(0, sys.argv[1]); import motion_pose_pins; "
                   "assert not {'numpy','scipy','torch','engine','plugin'} & set(sys.modules)")
        subprocess.run([sys.executable, "-I", "-B", "-S", "-c", command, directory], check=True, timeout=20)
        requests = [
            plan(key("fullbody", 9599, 0, "source_then_target", 10., 180., 1000., 21600.)),
            plan(key("fullbody", 0, 9599, "target_then_source")),
            plan(*(key(group, 1, 4, "target_then_source") for group in pins.TYPES[1:])),
            plan(*(key("left-foot", source=0, target=i) for i in reversed(range(16))))]
        for request in requests:
            self.assertIsNone(pins.validate(request))
            jsonschema.validate(request, pins.PIN_TARGETS)

    def test_schema_and_preflight_reject_incomplete_or_ambiguous_rules(self):
        full = key(join="source_then_target")
        foot = key("right-foot", join="target_then_source")
        invalid = [None, {}, plan(), dict(plan(full), other=True), dict(plan(full), source=""),
                   plan(*[key(target=i) for i in range(17)]), plan(None),
                   plan(dict(full, type="root2d")), plan(dict(full, targetFrame=9600)),
                   plan(dict(full, sourceFrame=9600)),
                   plan(dict(full, sourceFrame=-1)), plan(dict(full, sourceFrame=True)),
                   plan(dict(full, targetFrame=1.5)), plan(dict(full, maxDistanceMetres=10.01)),
                   plan(dict(full, maxRotationDegrees=-1.)), plan(dict(full, maxRotationDegrees=180.01)),
                   plan(dict(full, maxDistanceMetres=False)), plan(dict(full, unexpected=0)),
                   plan(dict(foot, maxRotationDegrees=0)), plan(dict(foot, join={})),
                   plan(dict(foot, join=dict(foot["join"], maxAngularGapDegreesPerSecond=4))),
                   plan({k: v for k, v in full.items() if k != "maxRotationDegrees"}),
                   plan({k: v for k, v in full.items() if k != "maxDistanceMetres"})]
        for name in ("order", "maxVelocityGapMetresPerSecond", "maxAngularGapDegreesPerSecond"):
            invalid.append(plan(dict(full, join={k: v for k, v in full["join"].items() if k != name})))
        for changes in (dict(order="either"), dict(maxVelocityGapMetresPerSecond=True),
                        dict(maxVelocityGapMetresPerSecond=1001), dict(maxAngularGapDegreesPerSecond=21601),
                        dict(maxAngularGapDegreesPerSecond=-1.), dict(other=True)):
            invalid.append(plan(dict(full, join=dict(full["join"], **changes))))
        for req in invalid:
            with self.subTest(req=req):
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(req, pins.PIN_TARGETS)
                with self.assertRaises(ValueError):
                    pins.validate(req)
        for request in (plan(full, foot), plan(foot, full), plan(foot, dict(foot, sourceFrame=6)),
                        plan(dict(full, maxDistanceMetres=float("nan"))),
                        plan(dict(full, maxRotationDegrees=float("inf"))),
                        plan(dict(full, join=dict(full["join"], maxVelocityGapMetresPerSecond=float("nan"))))):
            with self.assertRaises(ValueError):
                pins.validate(request)
        for path in ("inbox/demo.json", "../pose.npz", "jobs//pose.npz", "/root.npz", "C:/root.npz", "a\\b.npz"):
            with self.assertRaises(ValueError):
                pins.validate(dict(plan(full), source=path))


class PoseChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name).resolve()
        self.enterContext(patch.object(plugin, "HOME", home))
        self.path = home/"inbox"/"source.npz"
        self.path.parent.mkdir()
        self.sk, self.r, self.p = clip(frames=9)
        self.write(self.r, self.p)

    def write(self, r, p):
        # A stale cached FK field must not become the source of truth.
        np.savez(self.path, local_rot_mats=r, root_positions=p, posed_joints=np.zeros((len(r), r.shape[1], 3)))

    def data(self, *, r=None, p=None):
        # pose_tracks returns its rotation and root inputs by reference. Copy them so a test that
        # corrupts one candidate cannot silently corrupt the fixture behind later candidates.
        r, p = (self.r if r is None else r).copy(), (self.p if p is None else p).copy()
        return quality.pose_tracks(r, p, self.sk, 30.)

    def compare(self, data, *keys):
        prepared, _ = pins.prepare(plan(*keys))
        return pins.compare(prepared, data, self.sk, estimated=False)

    def test_immutable_summary_and_sparse_source_fk(self):
        self.p[:, 0] = np.arange(len(self.p))*.25
        self.write(self.r, self.p)
        request = plan(key(source=8, target=8, join="source_then_target"),
                       key("left-hand", 1, 1), key("right-foot", 1, 1),
                       key("right-hand", 1, 3, join="target_then_source"))
        keys = deepcopy(request["keys"])
        with patch.object(quality, "pose_tracks", wraps=quality.pose_tracks) as fk:
            prepared, summary = pins.prepare(request)
        fk.assert_called_once()
        self.assertEqual(fk.call_args.args[0].shape[0], 4)  # {1,2,7,8}
        self.assertEqual(summary, dict(frames=9, fps=30, skeleton="somaskel77", keys=keys,
                                       sourceSha256=link.sha256(self.path)))
        self.assertNotIn("source.npz", json.dumps(summary))
        request["keys"][1]["targetFrame"] = 5
        self.assertEqual(summary["keys"], keys)
        summary["keys"][2]["targetFrame"] = 7
        rows = pins.compare(prepared, self.data(), self.sk, estimated=False)
        self.assertEqual([r["status"] for r in rows], ["inconclusive", "passed", "passed", "failed"])
        self.assertEqual(rows[0]["reason"], "missing_neighbour")
        self.assertAlmostEqual(rows[3]["distanceMetres"], .5)
        self.assertEqual(rows[3]["velocityGapMetresPerSecond"], 0.)
        self.assertTrue(all(r["rotationDegrees"] is None for r in rows[1:]))

    def test_world_space_positions_full_body_and_only_the_requested_palm_or_ankle(self):
        unchanged, = self.compare(self.data(), key())
        self.assertEqual(unchanged, dict(status="passed", distanceMetres=0., rotationDegrees=0.,
                                        velocityGapMetresPerSecond=None, angularGapDegreesPerSecond=None, reason=None))
        shifted = self.p+[.03, .04, .12]
        displaced, = self.compare(self.data(p=shifted), key(distance=.129))
        self.assertEqual(displaced["status"], "failed")
        self.assertAlmostEqual(displaced["distanceMetres"], .13)
        self.assertEqual(displaced["rotationDegrees"], 0.)
        pose = self.r.copy()
        pose[3, self.sk.bone_order_names.index("LeftArm")] = rotate("z", 60.)
        pose[3, self.sk.bone_order_names.index("RightLeg")] = rotate("x", 20.)
        data = self.data(r=pose)
        rows = self.compare(data, *(key(name) for name in pins.TYPES[1:]))
        self.assertEqual([row["status"] for row in rows], ["failed", "passed", "passed", "failed"])
        self.assertTrue(all(r["rotationDegrees"] is None and r["reason"] is None for r in rows))
        for n, name in enumerate(pins.TYPES[1:]):
            self.assertAlmostEqual(rows[n]["distanceMetres"],
                                   np.linalg.norm(quality.target_points(data, self.sk, name)[3]-quality.target_points(self.data(), self.sk, name)[3]))
        pose = self.r.copy()
        for name in pins.TYPES[1:]:
            pose[3, quality.effector_index(self.sk, name)] = rotate("y", 90.)
        rows = self.compare(self.data(r=pose), *(key(name) for name in pins.TYPES[1:]))
        for name, row in zip(pins.TYPES[1:], rows):
            self.assertEqual(row["status"], "failed" if name.endswith("hand") else "passed")
            self.assertAlmostEqual(row["distanceMetres"], np.sqrt(2)*.085 if name.endswith("hand") else 0.)

    def test_reversed_velocity_is_not_matched_by_equal_speeds_at_both_splice_orders(self):
        for order, src, dst in (("source_then_target", 8, 0), ("target_then_source", 0, 8)):
            with self.subTest(order=order):
                self.p[:, 0] = .01*(np.arange(9)-src)
                self.write(self.r, self.p)
                linear = self.p.copy()
                linear[:, 0] = .01*(np.arange(9)-dst)
                matched, = self.compare(self.data(p=linear), key(source=src, target=dst, join=order, speed=1e-10))
                self.assertEqual(matched["status"], "passed")
                linear[:, 0] *= -1
                bad, = self.compare(self.data(p=linear), key("left-hand", src, dst, order, speed=.59))
                self.assertEqual((bad["status"], bad["distanceMetres"]), ("failed", 0.))
                self.assertAlmostEqual(bad["velocityGapMetresPerSecond"], .6)
                self.assertIsNone(bad["angularGapDegreesPerSecond"])

    def test_rotation_wrap_parent_frame_increment_and_reversal(self):
        # The toe end is a leaf. Its local angle can change without moving
        # any joint origin, making the angular gate independently observable.
        joint = self.sk.bone_order_names.index("LeftToeEnd")
        self.r[2, joint], self.r[3, joint] = rotate("x", 177.), rotate("x", 179.)
        self.write(self.r, self.p)
        r = self.r.copy()
        r[4, joint] = rotate("x", -179.)
        wrap, = self.compare(self.data(r=r), key(join="source_then_target", spin=1e-9))
        self.assertEqual(wrap["status"], "passed")
        self.assertAlmostEqual(wrap["angularGapDegreesPerSecond"], 0.)
        r[3, joint] = rotate("x", -179.)
        angle, = self.compare(self.data(r=r), key(angle=1.))
        self.assertEqual(angle["status"], "failed")
        self.assertAlmostEqual(angle["rotationDegrees"], 2.)
        self.r[2, joint], self.r[3, joint] = np.eye(3), rotate("x", 90.)
        self.write(self.r, self.p)
        r[3, joint] = rotate("y", 90.)
        r[4, joint] = rotate("x", 90.) @ r[3, joint]
        aligned, = self.compare(self.data(r=r), key(join="source_then_target", angle=180., spin=1e-8))
        self.assertEqual(aligned["status"], "passed")
        self.assertAlmostEqual(aligned["angularGapDegreesPerSecond"], 0.)
        r[4, joint] = rotate("x", -90.) @ r[3, joint]
        reversed_spin, = self.compare(self.data(r=r), key(join="source_then_target", angle=180., spin=5399.))
        self.assertEqual(reversed_spin["status"], "failed")
        self.assertEqual(reversed_spin["velocityGapMetresPerSecond"], 0.)
        self.assertAlmostEqual(reversed_spin["angularGapDegreesPerSecond"], 5400.)

    def test_bad_source_or_missing_input_context_rejects_before_comparison(self):
        for item in (key(source=9), key(source=0, join="source_then_target"), key(source=8, join="target_then_source")):
            with self.subTest(item=item), self.assertRaises(ValueError):
                pins.prepare(plan(item))
        with patch.object(quality, "estimated_source", return_value=True), self.assertRaises(ValueError):
            pins.prepare(plan(key()))
        for n in (22, 30, 34):
            _, r, p = clip(joints=n, frames=9)
            self.write(r, p)
            with self.assertRaises(ValueError):
                pins.prepare(plan(key()))
        for value in (float("inf"), float("nan"), 10001.):
            p = self.p.copy()
            p[3, 1] = value
            self.write(self.r, p)
            with self.assertRaises(ValueError):
                pins.prepare(plan(key()))
        for value in (float("nan"), 0., -1.):
            r = self.r.copy()
            r[3, 0, 0, 0] = value
            self.write(r, self.p)
            with self.assertRaises(ValueError):
                pins.prepare(plan(key()))

    def test_candidate_errors_are_per_key_and_omit_partial_measurements(self):
        request = plan(key(target=10), key(target=8, join="source_then_target"),
                       key(target=0, join="target_then_source"), key(target=3))
        prepared, _ = pins.prepare(request)
        bad = self.data()
        bad["local_rot_mats"][3, 0, 1, 1] = -1.
        rows = pins.compare(prepared, bad, self.sk, estimated=False)
        self.assertEqual([r["reason"] for r in rows],
                         ["outside_clip", "missing_neighbour", "missing_neighbour", "missing_evidence"])
        self.assertEqual(pins.compare(prepared, self.data(), self.sk, estimated=False)[-1]["status"], "passed")
        self.assertEqual({r["reason"] for r in pins.compare(prepared, self.data(), self.sk, estimated=False, rate=24)},
                         {"unsupported_rate"})
        groups = [(bad, self.sk, False, None),
                  (self.data(), self.sk, True, "estimated_source"),
                  (self.data(), clip(joints=30)[0], False, "unsupported_rig"),
                  ({}, self.sk, False, "missing_evidence")]
        for data, sk, estimated, expected in groups:
            for row in pins.compare(prepared, data, sk, estimated=estimated):
                self.assertEqual(row["status"], "inconclusive")
                if expected:
                    self.assertEqual(row["reason"], expected)
                self.assertTrue(all(v is None for k, v in row.items() if k not in ("status", "reason")))
        for name in ("root_positions", "local_rot_mats", "posed_joints"):
            corrupt = self.data()
            corrupt[name][4] = np.nan
            ignored, joined = self.compare(corrupt, key("left-hand"), key("right-foot", join="source_then_target"))
            self.assertEqual(ignored["status"], "passed")
            self.assertEqual(joined["reason"], "missing_evidence")


class PinAudition(unittest.TestCase):
    publish = phase_tests.PhaseWorker.publish

    def setUp(self):
        phase_tests.PhaseWorker.setUp(self)
        _, r, p = clip()
        self.master = self.publish("master", r, p)
        self.same = self.publish("same", r, p)
        shifted = p.copy()
        shifted[:, 0] += .5  # Miss the pin without introducing a root jump.
        self.bad = self.publish("offset", r, shifted)
        self.four = self.publish("four", *clip(joints=30)[1:])
        self.reference = self.publish("reference", *clip(speed=1., cycles=2.)[1:])
        pin_key = key(source=8, target=8, join="source_then_target", distance=.05, angle=1.,
                      speed=1000., spin=21600.)
        self.criteria = {pins.METRIC: dict(plan(pin_key), source=self.master)}

    def work(self, names, plan=None, **extra):
        self.counter += 1
        self.job = self.home/"jobs"/f"{self.counter:032x}"
        self.job.mkdir()
        self.args = dict(motions=names, **extra)
        if plan is not None:
            self.args["phases"] = plan
        self.expected = {p: link.sha256(self.home/p) for p in link.sources(self.args)}
        request = dict(name="motion_audition", args=self.args, expectedSources=self.expected)
        jsonschema.validate(dict(self.args, expectedSources=self.expected), plugin.TOOLS["motion_audition"]["inputSchema"])
        plugin.save(self.job/"request.json", request)
        with patch.object(quality, "pose_tracks", wraps=quality.pose_tracks) as fk, \
                patch.object(engine, "generate", side_effect=AssertionError("Unexpected inference")):
            engine.work(self.job)
        status = self.status = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(status["state"], "done", status)
        self.assertEqual(status["timing"]["modelLoadMs"], 0)
        # Pin preparation computes one sparse source FK before the per-candidate tracks.
        trials = (status["result"].get("timeMapSuggestion") or {}).get("trialCount", 0)
        self.assertEqual(fk.call_count, len(names)+int("reference" in extra)
                         + int(pins.METRIC in extra.get("criteria", {})) + trials)
        self.assertEqual(status["rlink"]["sourceHashes"], self.expected)
        self.assertEqual(status["rlink"]["audition"], plugin.read(self.job/"audition.json"))
        if plan is not None:
            self.assertEqual(status["result"]["phaseCount"], len(plan))
            self.assertEqual(status["result"]["phasesSha256"], phases.digest(plan))
        self.assertEqual(request, plugin.read(self.job/"request.json"))
        self.assertFalse((self.job/"analysis.json").exists())
        return status["result"]

    def test_capabilities_schema_and_pin_admission(self):
        self.assertTrue(link.capabilities()["capabilities"]["pinTargets"])
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]
        args = dict(motions=[self.same], criteria=self.criteria)
        jsonschema.validate(args, schema)
        audition.validate(args)
        with self.assertRaisesRegex(ValueError, "30 fps"):
            audition.validate(dict(args, sourceFps=24))
        phase = dict(startFrame=0, endFrame=20, criteria=self.criteria)
        with_pins = dict(motions=[self.same], phases=[phase, dict(startFrame=20, endFrame=40, intent="walk")])
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(with_pins, schema)
        with self.assertRaisesRegex(ValueError, "whole-clip"):
            audition.validate(with_pins)
        with self.assertRaisesRegex(ValueError, "expectedSources"):
            link.verify_inputs(args, {self.same: link.sha256(self.home/self.same)}, plugin.source)

    def test_worker_reports_passed_failed_and_inconclusive_pins(self):
        result = self.work([self.same, self.bad, self.four], criteria=self.criteria)
        passed, missing, failed = result["candidates"]
        self.assertEqual((passed["index"], passed["status"], passed["eligible"]), (1, "passed", True))
        self.assertEqual(passed["sha256"], self.expected[self.same])
        self.assertEqual(passed["metrics"][pins.METRIC][0]["status"], "passed")
        self.assertEqual((missing["index"], missing["status"], missing["eligible"]), (3, "inconclusive", False))
        self.assertEqual((missing["issues"][0]["metric"], missing["issues"][0]["action"],
                          missing["issues"][0]["pin"]), (pins.METRIC, "missing_evidence", 0))
        self.assertEqual(missing["metrics"][pins.METRIC][0]["reason"], "unsupported_rig")
        self.assertIsNone(missing["issues"][0]["frames"])  # missing evidence has no reviewable range
        self.assertEqual((failed["index"], failed["status"], failed["eligible"]), (2, "failed", False))
        issue = failed["issues"][0]
        self.assertEqual({k: issue[k] for k in ("metric", "action", "pin", "quantity", "limit")},
                         dict(metric=pins.METRIC, action="review_pose_pin", pin=0, quantity="distanceMetres",
                              limit=.05))
        self.assertAlmostEqual(issue["value"], .5)
        self.assertEqual(issue["frames"], [8, 10])
        self.assertEqual(failed["metrics"][pins.METRIC][0]["status"], "failed")
        self.assertEqual((result["eligibleCount"], result["recommendedIndex"]), (1, 1))
        self.assertEqual(result["pinTargets"]["sourceSha256"], self.expected[self.master])
        self.assertIn(self.master, self.status["rlink"]["sourceHashes"])

    def test_pin_source_may_also_be_a_candidate(self):
        result = self.work([self.master, self.bad], criteria=self.criteria)
        passed, failed = result["candidates"]
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["pinTargets"]["sourceSha256"], self.expected[self.master])
        self.assertEqual(result["recommendedIndex"], 1)
        self.assertEqual((passed["index"], passed["status"], passed["eligible"]), (1, "passed", True))
        self.assertEqual(passed["sha256"], self.expected[self.master])
        self.assertEqual(passed["metrics"][pins.METRIC][0]["status"], "passed")
        self.assertEqual((failed["index"], failed["status"], failed["eligible"]), (2, "failed", False))

    def test_receipt_verification_rejects_tampering_and_unrequested_pins(self):
        result = self.work([self.same, self.bad, self.four], criteria=self.criteria)
        self.assertIsNone(pins.verify(self.args, deepcopy(result), self.expected))

        def candidate(data, status):
            return next(row for row in data["candidates"] if row["status"] == status)

        cases = {
            "distance": lambda d: candidate(d, "failed")["metrics"][pins.METRIC][0].update(distanceMetres=0.),
            "status": lambda d: candidate(d, "failed")["metrics"][pins.METRIC][0].update(status="passed"),
            "eligible": lambda d: candidate(d, "failed").update(eligible=True),
            "digest": lambda d: d["pinTargets"].update(sourceSha256="0"*64),
            "keys": lambda d: d["pinTargets"]["keys"][0].update(maxDistanceMetres=5.),
            "missing": lambda d: candidate(d, "failed")["metrics"].pop(pins.METRIC),
        }
        for name, mutate in cases.items():
            altered = deepcopy(result)
            mutate(altered)
            with self.subTest(case=name), self.assertRaises(ValueError):
                pins.verify(self.args, altered, self.expected)

        args = dict(motions=self.args["motions"])
        hashes = {name: self.expected[name] for name in args["motions"]}
        with self.assertRaisesRegex(ValueError, "Unexpected pose pin evidence"):
            link.describe(self.job, "motion_audition", args, deepcopy(result), hashes)

    def test_reference_and_pin_targets_share_the_request(self):
        result = self.work([self.same, self.bad], criteria=self.criteria, reference=self.reference)
        self.assertEqual(len(self.expected), 4)
        # Receipts keep the reference last; the pin source sits between candidates and reference.
        self.assertEqual(self.status["rlink"]["sources"], [self.same, self.bad, self.master, self.reference])
        self.assertEqual(result["reference"]["sourceSha256"], self.expected[self.reference])
        self.assertEqual(result["pinTargets"]["sourceSha256"], self.expected[self.master])
        self.assertEqual((result["eligibleCount"], result["recommendedIndex"]), (1, 1))
        passed, failed = result["candidates"]
        self.assertEqual((passed["index"], passed["status"]), (1, "passed"))
        self.assertEqual((failed["issues"][0]["metric"], failed["issues"][0]["action"]),
                         (pins.METRIC, "review_pose_pin"))

    def test_empty_metrics_exemption_requires_the_target_window_row_shape(self):
        result = self.work([self.same, self.bad, self.four], criteria=self.criteria)
        genuine = dict(index=2, sha256=self.expected[self.bad], status="inconclusive", eligible=False, score=None,
                       checks={}, metrics={}, issueCount=1,
                       issues=[dict(metric="targetErrorMetres", action="missing_evidence", value=None, frames=None)])

        def verify(target):
            altered = deepcopy(result)
            altered["candidates"][2] = deepcopy(target)
            return pins.verify(self.args, altered, self.expected)

        self.assertIsNone(verify(genuine))
        for change in (dict(eligible=True), dict(checks={"criteria": "passed"}), dict(status="passed"),
                       dict(metrics={"distanceMetres": 0.}),
                       dict(issues=[dict(genuine["issues"][0], metric=pins.METRIC)]),
                       dict(issues=genuine["issues"] + [dict(metric="maxRootAcceleration", action="review_path",
                                                             value=900., limit=1., frames=None)])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(dict(genuine, **change))

    def test_pin_gate_status_criteria_and_eligibility_hardening(self):
        result = self.work([self.same, self.bad, self.four], criteria=self.criteria)
        self.assertIsNone(pins.verify(self.args, deepcopy(result), self.expected))
        cases = [
            ("failed_status", "failed", lambda row: row.update(status="passed")),
            ("failed_criteria", "failed", lambda row: row["checks"].update(criteria="passed")),
            ("inconclusive_status", "inconclusive", lambda row: row.update(status="passed")),
            ("inconclusive_criteria", "inconclusive", lambda row: row["checks"].update(criteria="passed")),
            ("inconclusive_eligible", "inconclusive", lambda row: row.update(eligible=True)),
        ]
        for name, status, mutate in cases:
            altered = deepcopy(result)
            mutate(next(row for row in altered["candidates"] if row["status"] == status))
            with self.subTest(case=name), self.assertRaises(ValueError):
                pins.verify(self.args, altered, self.expected)

    def test_pin_issue_tampering_and_truncation(self):
        result = self.work([self.same, self.bad, self.four], criteria=self.criteria)

        def verify(mutate):
            altered = deepcopy(result)
            mutate(next(row for row in altered["candidates"] if row["status"] == "failed"))
            return pins.verify(self.args, altered, self.expected)

        filler = dict(metric="maxRootAcceleration", action="review_path", value=900., limit=1., frames=None)
        cases = {
            "remove": lambda row: (row["issues"].clear(), row.update(issueCount=0)),
            "value": lambda row: row["issues"][0].update(value=0.),
            "limit": lambda row: row["issues"][0].update(limit=.06),
            "quantity": lambda row: row["issues"][0].update(quantity="rotationDegrees"),
            "frames": lambda row: row["issues"][0].update(frames=[8, 9]),
            "duplicate": lambda row: (row["issues"].append(deepcopy(row["issues"][0])), row.update(issueCount=3)),
            "count_below_issues": lambda row: (row["issues"].append(deepcopy(filler)), row.update(issueCount=1)),
            "replaced_not_truncated": lambda row: row.update(issues=[deepcopy(filler)], issueCount=1),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                verify(mutate)

        def truncated(row):
            row["issues"] = [dict(filler) for _ in range(3)]
            row["issueCount"] = 4

        self.assertIsNone(verify(truncated))

    def test_pin_reason_frames_and_numeric_bounds(self):
        result = self.work([self.same, self.bad, self.four], criteria=self.criteria)

        def row(data, status):
            return next(row for row in data["candidates"] if row["status"] == status)

        def metric(data, status):
            return row(data, status)["metrics"][pins.METRIC][0]

        def reject(name, mutate):
            altered = deepcopy(result)
            mutate(altered)
            with self.subTest(case=name), self.assertRaises(ValueError):
                pins.verify(self.args, altered, self.expected)

        reject("infinite", lambda d: metric(d, "failed").update(velocityGapMetresPerSecond=float("inf")))
        reject("nan", lambda d: metric(d, "passed").update(distanceMetres=float("nan")))
        reject("negative", lambda d: metric(d, "passed").update(distanceMetres=-.1))
        reject("negative_zero", lambda d: metric(d, "passed").update(distanceMetres=-0.))
        reject("int", lambda d: metric(d, "passed").update(distanceMetres=0))
        reject("rotation", lambda d: metric(d, "failed").update(rotationDegrees=181.))
        reject("outside_clip_inside", lambda d: metric(d, "inconclusive").update(reason="outside_clip"))
        reject("missing_neighbour_inside", lambda d: metric(d, "inconclusive").update(reason="missing_neighbour"))
        reject("outside_clip_after_join", lambda d: (row(d, "inconclusive").update(frames=9),
                                                     metric(d, "inconclusive").update(reason="outside_clip")))
        reject("missing_neighbour_before_clip", lambda d: (row(d, "inconclusive").update(frames=8),
                                                           metric(d, "inconclusive").update(reason="missing_neighbour")))
        reject("short_passed_frames", lambda d: row(d, "passed").update(frames=9))
        # A source join neighbour outside summary['frames'] while the source frame itself is inside.
        second = dict(plan(key(source=8, target=8, join="target_then_source", distance=.05, angle=1.,
                               speed=1000., spin=21600.)), source=self.master)
        args = dict(self.args, criteria={pins.METRIC: second})
        summary = dict(result["pinTargets"], keys=second["keys"])
        passed = deepcopy(row(result, "passed"))
        self.assertIsNone(pins.verify(args, dict(pinTargets=summary, candidates=[passed]), self.expected))
        for frames in (8, 9):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                pins.verify(args, dict(pinTargets=dict(summary, frames=frames), candidates=[passed]), self.expected)

    def test_describe_summary_must_follow_candidate_eligibility(self):
        result = self.work([self.same, self.bad, self.four], criteria=self.criteria)
        manifest = link.describe(self.job, "motion_audition", self.args, deepcopy(result), self.expected)
        self.assertEqual((manifest["audition"]["eligibleCount"], manifest["audition"]["recommendedIndex"]), (1, 1))

        def row(data, status):
            return next(row for row in data["candidates"] if row["status"] == status)

        cases = {
            "eligible_count": lambda d: d.update(eligibleCount=2),
            "recommended_ineligible": lambda d: d.update(recommendedIndex=2),
            "passed_without_passed_row": lambda d: row(d, "passed").update(status="measured"),
            "eligible_failed_row": lambda d: row(d, "failed").update(eligible=True),
        }
        for name, mutate in cases.items():
            altered = deepcopy(result)
            mutate(altered)
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, "Audition summary"):
                link.describe(self.job, "motion_audition", self.args, altered, self.expected)

    def test_suggest_time_map_admission_and_worker_with_pins(self):
        approach = self.publish("approach", *advice_tests.approach(size=77))
        request = advice_tests.request()
        pin_key = key(source=8, target=8, join="source_then_target", distance=10., angle=180., speed=1000., spin=21600.)
        criteria = {pins.METRIC: dict(plan(pin_key), source=self.master)}
        args = dict(request, criteria=criteria)
        bound = {path: link.sha256(self.home/path) for path in (approach, self.master)}
        self.assertEqual(advice.validate(args, bound), 0)
        link.verify_inputs(args, bound, plugin.source)
        missing = {approach: bound[approach]}
        for validate in (lambda: advice.validate(args, missing),
                         lambda: link.verify_inputs(args, missing, plugin.source)):
            with self.assertRaisesRegex(ValueError, "expectedSources"):
                validate()
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]
        three = dict(args, reference=self.reference)
        expected = {path: link.sha256(self.home/path) for path in link.sources(three)}
        self.assertEqual(len(expected), 3)
        jsonschema.validate(dict(three, expectedSources=expected), schema)
        link.verify_inputs(three, expected, plugin.source)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(dict(three, expectedSources=dict(expected, **{"inbox/four.npz": "0"*64})), schema)
        result = self.work([approach], request["phases"], groundMetres=request["groundMetres"],
                           suggestTimeMap=request["suggestTimeMap"], criteria=criteria, reference=self.reference)
        candidate = result["candidates"][0]
        self.assertEqual(candidate["metrics"][pins.METRIC][0]["status"], "passed")
        self.assertIsNone(candidate["metrics"][pins.METRIC][0]["reason"])
        self.assertEqual(result["timeMapSuggestion"]["status"], "proposed")

    def test_phased_target_window_error_with_pins_stays_a_candidate_outcome(self):
        # A short candidate cannot reach a target; phase rows then add issues and checks to the
        # TargetWindowError row. That must stay an inconclusive candidate, not a failed job.
        _, r, p = clip()
        n = len(r)
        short = self.publish("short", r[:n//2], p[:n//2])
        plan = [phase_tests.window(0, 10, intent="walk"), phase_tests.window(n//2+2, n-2, intent="walk")]
        targets = [dict(joint="left-hand", frame=n-3, position=[0., 0., 0.])]
        result = self.work([self.same, short], plan, criteria=self.criteria, targets=targets)
        row = next(c for c in result["candidates"] if c["sha256"] == self.expected[short])
        self.assertEqual((row["status"], row["eligible"], row["metrics"]), ("inconclusive", False, {}))
        self.assertEqual(row["issues"][0]["action"], "missing_evidence")
        self.assertGreater(row["issueCount"], 1)
        self.assertIn("phases", row)
        self.assertNotIn(pins.METRIC, [i["metric"] for i in row["issues"]])


if __name__ == "__main__":
    unittest.main()
