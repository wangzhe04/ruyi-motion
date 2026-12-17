"""Single-foot transfers on FK+IK skeletons and CPU-only mixed-candidate replay."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import jsonschema
import numpy as np
from scipy.spatial.transform import Rotation

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import motion_audition as audition
import motion_edit as edit
import motion_hyperlink as link
import motion_intent as intent
import motion_phases as phases
import motion_quality as quality
import motion_step as step
import plugin
from test_motion_intent import clip
import test_motion_phases as phase_tests


def transfer(*, joints=77, foot="right", travel=(0., .36), yaw=0., rise=0., lift=.055, follow=.45,
             slide=0., jump=False, pulse=False, ground=0., delayed=False, pop=False, slide_after_lift=False):
    """Generate both leg chains with fixed lengths and preserve the ankle orientations."""
    sk, r, p = clip(joints=joints, yaw=yaw, frames=76)
    src = quality.pose_tracks(r, p, sk, 30.)
    t = np.clip((np.arange(len(p))-23)/21, 0., 1.)
    arc = np.sin(t*np.pi)
    if pulse:
        arc[:] = 0.
        arc[35] = 1.
    if slide_after_lift:
        arc = np.sin(np.clip(t*3., 0., 1.)*np.pi)
    w = (t**2*(3.-2.*t))[:, None]
    # Define test directions in the skeleton's actual hip frame. SMPL-X
    # rest hips have a small fore-aft offset even without any root yaw.
    right, left = sk.hip_joint_idx[:2]
    axis = sk.neutral_joints.numpy()[right]-sk.neutral_joints.numpy()[left]
    sx, sz = axis[[0, 2]]/np.linalg.norm(axis[[0, 2]])
    direction = [-sx*travel[0]+sz*travel[1], 0., -sz*travel[0]-sx*travel[1]]
    forward = Rotation.from_euler("y", yaw, degrees=True).apply(direction)
    p[:, 1] = ground+.77+min(0., rise)
    progress = np.roll(w, 23, axis=0) if delayed else w
    if delayed:
        progress[:23] = 0.
    p += ((progress > .5) if pop else progress)*forward*follow
    tracks = quality.pose_tracks(r, p, sk, 30.)
    for side, group in (("left", sk.left_foot_joint_idx), ("right", sk.right_foot_joint_idx)):
        ankle = int(group[0])
        target = src["posed_joints"][:, ankle].copy()
        target[:, 1] += ground+.014-src["posed_joints"][0, list(group[:2]), 1].min()
        if side == foot or jump:
            target += w*forward
            target[:, 1] += arc*lift+rise*w[:, 0]
        else:
            target[:, 0] += np.linspace(0., slide, len(p))
        clamped = edit.solve_limb(r, tracks, sk, side+"-foot", target-tracks["posed_joints"][:, ankle])
        if clamped.any():
            raise AssertionError("Infeasible test pose")
    return sk, r, p


def rule(a=10, b=70, **criteria):
    return dict(startFrame=a, endFrame=b, intent="step", criteria=dict(stepsMin=1, stepsMax=1, **criteria))


def repeated(*, span=20, gap=5, height=.06, ledge=0., alternating=False):
    """Two right-foot taps, or four short alternating shuffles, with known ground contacts."""
    count = 4 if alternating else 2
    n = 28 + count*(span+gap)
    sk, r, p = clip(frames=n)
    orig = quality.pose_tracks(r, p, sk, 30.)
    p[:, 1] = .72
    field = quality.pose_tracks(r, p, sk, 30.)
    for k, (side, group) in enumerate((("right", sk.right_foot_joint_idx), ("left", sk.left_foot_joint_idx))):
        ankle = int(group[0])
        target = orig["posed_joints"][:, ankle].copy()
        target[:, 1] += .014-orig["posed_joints"][0, list(group[:2]), 1].min()
        for i in range(count):
            if (i%2 if alternating else 0) != k:
                continue
            t = np.clip((np.arange(n)-13-i*(span+gap))/span, 0., 1.)
            target[:, 1] += height*np.sin(np.pi*t) + (1 if i%2 == 0 else -1)*ledge*t
            if alternating:
                target[:, 2] += .05*t
        if edit.solve_limb(r, field, sk, side+"-foot", target-field["posed_joints"][:, ankle]).any():
            raise AssertionError("Infeasible double tap")
    data = quality.pose_tracks(r, p, sk, 30., 0.)
    feet, labels = quality.contact_tracks(data, sk)
    suspects = step._apex_frames(labels.reshape(n, 2, 2).any(2),
                                feet.reshape(n, 2, 2, 3)[..., 1].min(axis=2), intent._leg_length(sk))
    events = intent.step_events(data, sk)
    return events["steps"], len(suspects.intersection(events["stepFrames"]))


def apex_study():
    """Developer-only sensitivity probe. The hypothetical subtraction is never used in a decision."""
    import json
    outcomes = {"raw": [0, 0, 0], "hypothetical": [0, 0, 0]}
    for duration in (9, 12, 16, 20, 24, 32, 40):
        for height in (.015, .025, .035, .045, .055, .070, .085, .103, .127, .165):
            for pause in (2, 4, 7):
                total, suspects = repeated(span=duration, height=height, gap=pause)
                for label, count in (("raw", total), ("hypothetical", total-suspects)):
                    outcomes[label][0 if count == 2 else 1 if count < 2 else 2] += 1
    print(json.dumps(dict(order=["exact", "undercount", "overcount"], **outcomes)))


def evaluate(*, policy=None, estimated=False, plane=None, **kw):
    sk, r, p = transfer(**kw)
    tracks = quality.pose_tracks(r, p, sk, 30., plane)
    row, = phases.evaluate(tracks, sk, 30., [policy or rule()], estimated=estimated, ground=plane, progress=lambda *_: None)
    step.verify(row, row["endFrame"] > len(r))
    return row


class SingleStep(unittest.TestCase):
    def test_explicit_phase_is_the_only_new_schema_location(self):
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]
        self.assertTrue(link.capabilities()["capabilities"]["singleStepIntent"])
        self.assertNotIn("step", schema["properties"]["intent"]["enum"])
        valid = dict(motions=["inbox/a.npz"], phases=[dict(startFrame=0, endFrame=10, intent="idle"), rule()])
        audition.validate(valid)
        jsonschema.validate(valid, schema)
        bad = [dict(motions=valid["motions"], intent="step", criteria=rule()["criteria"])]
        for obj in (None, {}, {"stepsMin": 1}, {"stepsMax": 1}, {"stepsMin": 0, "stepsMax": 1},
                    {"stepsMin": 1, "stepsMax": 2}, {"stepsMin": True, "stepsMax": 1}):
            req = deepcopy(valid)
            if obj is None:
                del req["phases"][1]["criteria"]
            else:
                req["phases"][1]["criteria"] = obj
            bad.append(req)
        for req in bad:
            with self.subTest(request=req):
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(req, schema)
                with self.assertRaises(ValueError):
                    audition.validate(req)
        prior = link.audition_support
        with patch.object(phases, "audition_support", side_effect=lambda k: k != "singleStepIntent" and prior(k)):
            partial = phases.schema(schema["properties"], audition.CRITERIA)
            self.assertNotIn("step", partial["items"]["properties"]["intent"]["enum"])
            with self.assertRaises(ValueError):
                audition.validate(valid)

    def test_foot_identity_world_heading_and_direction_are_independent(self):
        for n in (22, 30, 77):
            for side, travel, yaw in (("left", (0., .36), 100.), ("right", (0., -.36), -85.),
                                      ("right", (-.36, 0.), 190.), ("left", (.36, 0.), 20.)):
                with self.subTest(joints=n, side=side, travel=travel):
                    row = evaluate(joints=n, foot=side, travel=travel, yaw=yaw, plane=1., ground=1.)
                    cue = row["intent"]
                    s = cue["signals"]
                    self.assertEqual((row["status"], cue["status"]), ("passed", "supported"), row)
                    self.assertEqual(s["stepFoot"], side)
                    self.assertEqual(row["metrics"]["stepFrames"], [s["landingFrame"]])
                    self.assertTrue(21 <= s["takeoffFrame"] < s["landingFrame"] <= 45)
                    self.assertAlmostEqual(s["swingTravelMetres"], .36, delta=.01)
                    self.assertAlmostEqual(s["stanceDriftMetres"], 0., places=5)
                    self.assertAlmostEqual(s["forwardFraction"], travel[1]/.36, places=5)
        backward = evaluate(travel=(0., -.36), policy=rule(forwardMinFraction=0.))
        self.assertEqual((backward["status"], backward["intent"]["status"]), ("failed", "supported"))
        self.assertEqual(backward["issues"][0]["metric"], "forwardMinFraction")

    def test_steps_are_not_jumps_slides_slow_camera_drift_or_a_single_lift_spike(self):
        for kw, expected in ((dict(jump=True), "two_foot_takeoff"), (dict(lift=0.), "sliding_foot"),
                             (dict(slide=.08), "stance_unsteady"), (dict(pulse=True), "subtle_step"),
                             (dict(delayed=True), "subtle_step"), (dict(pop=True), "subtle_step"),
                             (dict(slide_after_lift=True), "subtle_step"),
                             (dict(travel=(0., 0.), lift=.14), "in_place"), (dict(follow=0.), "in_place")):
            with self.subTest(case=kw):
                row = evaluate(**kw)
                self.assertEqual(row["metrics"]["steps"], 1)
                self.assertEqual(row["intent"]["reasons"], [expected], row)
                self.assertNotEqual(row["intent"]["status"], "supported")
        # A slow, low stationary foot can be classified as contact at the
        # apex as well. Never silently discard one of the measured events.
        low = evaluate(travel=(0., 0.))
        self.assertEqual(low["metrics"]["steps"], 2)
        self.assertEqual((low["status"], low["intent"]["reasons"]), ("failed", ["apex_contact"]))
        self.assertTrue(all(low["intent"]["signals"][k] is None for k in step.EXTRA))

    def test_apex_warning_preserves_the_measured_events_and_real_second_footfall(self):
        self.assertEqual(repeated(), (4, 2))
        self.assertEqual(repeated(height=.13), (2, 0))
        self.assertEqual(repeated(span=9, gap=3), (2, 0))
        self.assertEqual(repeated(span=12, ledge=.05), (2, 0))
        self.assertEqual(repeated(span=12, alternating=True), (8, 4))
        self.assertEqual(repeated(height=.16, gap=1), (1, 0))
        self.assertEqual(repeated(height=.015, span=40), (0, 0))
        self.assertEqual(evaluate(travel=(.0, .07), lift=.028)["metrics"]["steps"], 0)
        row = evaluate(travel=(0., 0.))
        row["metrics"]["steps"] = 1
        with self.assertRaises(ValueError):
            step.verify(row, False)

    def test_stairs_unknown_fps_and_wrong_ground_do_not_pass(self):
        for kw, expected in ((dict(rise=.17), "support_uncertain"), (dict(rise=-.17), "support_uncertain"),
                             (dict(estimated=True), "missing_evidence"), (dict(ground=1.), "support_uncertain"),
                             (dict(plane=.4), "ground_conflict"), (dict(plane=-.4), "ground_conflict")):
            with self.subTest(case=kw):
                cue = evaluate(**kw)["intent"]
                self.assertEqual(cue["reasons"], [expected], cue)
                self.assertIn(cue["status"], ("inconclusive", "conflict"))
                self.assertTrue(all(cue["signals"][k] is None for k in step.EXTRA))

    def test_first_contact_still_belongs_to_window_without_claiming_the_swing(self):
        complete = evaluate()
        land = complete["intent"]["signals"]["landingFrame"]
        boundary = evaluate(policy=rule(land, 70))
        self.assertEqual(boundary["metrics"]["stepFrames"], [land])
        self.assertEqual(boundary["status"], "passed")
        self.assertEqual(boundary["intent"]["reasons"], ["step_window"])
        for plan in (rule(36, 68), rule(10, land+1), rule(40, 46), rule(20, 98)):
            row = evaluate(policy=plan)
            self.assertEqual(row["intent"]["status"], "inconclusive", row)
            self.assertIsNone(row["intent"]["score"])

    def test_signal_identity_nulls_and_frames_bound_the_receipt(self):
        base = evaluate()
        for key, fake in (("stepFoot", "hand"), ("landingFrame", 23), ("takeoffFrame", 0),
                          ("swingLiftMetres", float("nan")), ("stanceDriftMetres", -1.), ("swingTravelMetres", None)):
            row = deepcopy(base)
            row["intent"]["signals"][key] = fake
            with self.subTest(field=key), self.assertRaises(ValueError):
                step.verify(row, False)
        row = evaluate(estimated=True)
        row["intent"]["signals"]["stepFoot"] = "right"
        with self.assertRaises(ValueError):
            step.verify(row, False)
        base["intent"]["score"] = 50.
        with self.assertRaises(ValueError):
            step.verify(base, False)


class StepWorker(unittest.TestCase):
    setUp = phase_tests.PhaseWorker.setUp
    publish = phase_tests.PhaseWorker.publish
    work = phase_tests.PhaseWorker.work

    def test_same_footfall_count_distinguishes_alternatives_and_retains_walk(self):
        names = [self.publish(label, *transfer(**kw)[1:]) for label, kw in (
            ("jump", dict(jump=True)), ("tap", dict(follow=0.)), ("transfer", {}))]
        plan = [dict(startFrame=0, endFrame=10, criteria=dict(stepsMax=0)), rule()]
        strict = dict(stepsMin=1, stepsMax=1)
        result = self.work(names, plan, criteria=strict)
        self.assertEqual((result["recommendedIndex"], result["eligibleCount"]), (3, 3))
        self.assertEqual([r["phaseIntentStatus"] for r in result["candidates"]], ["supported", "weak", "conflict"])
        self.assertTrue(result["reviewRequired"])
        self.assertIsNone(self.work(names[:1], plan, criteria=strict)["recommendedIndex"])
        previous = self.work(names[-1:], [plan[0], dict(plan[1], intent="walk")], criteria=strict)
        cue = previous["candidates"][0]["phases"][1]["intent"]
        self.assertNotIn("stepFoot", cue["signals"])
        self.assertNotEqual(cue["status"], "supported")
        missing = self.work(names[-1:], [plan[0], rule(10, 85)], criteria=strict)
        self.assertEqual(missing["candidates"][0]["phases"][1]["intent"], step.missing())


if __name__ == "__main__":
    if sys.argv[1:] == ["--apex-study"]:
        apex_study()
    else:
        unittest.main()
