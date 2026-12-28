"""Absolute-frame phases, step evidence and CPU-only receipt contracts."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jsonschema
import numpy as np

import engine
import motion_audition as audition
import motion_hyperlink as link
import motion_intent as intent
import motion_phases as phases
import motion_quality as quality
import plugin
from test_motion_intent import clip


def window(a, b, **opts):
    return dict(startFrame=a, endFrame=b, **opts)


def evaluate(args):
    return audition.validate(dict(motions=["inbox/test.npz"], **args))


def swing(posed, sk, mask, height=.05):
    """Raise each foot while its labels are off."""
    posed = posed.copy()
    for side, group in enumerate((sk.left_foot_joint_idx, sk.right_foot_joint_idx)):
        off = ~mask[:, 2*side:2*side+2].any(axis=1)
        for joint in group:
            posed[off, int(joint), 1] += height
    return posed


class PhasePolicy(unittest.TestCase):
    def test_node_float64_vector_is_stable_across_key_order_and_negative_zero(self):
        rows = [{"endFrame": 30, "startFrame": 0, "intent": "walk",
                 "criteria": {"forwardMinFraction": .5, "stepsMin": 1, "riseMinMetres": -0.}},
                {"startFrame": 30, "endFrame": 63, "criteria": {"turnMaxDegrees": -45.2}, "intent": "turn"}]
        # Independent Node crypto.createHash / Buffer.writeDoubleBE vector.
        expected = "011e56360faf57abaa03ce15663f5abbdcc293f3048b001e67ed5cabab787657"
        self.assertEqual(phases.digest(rows), expected)
        rows[0]["criteria"].update(riseMinMetres=0, stepsMin=1.)
        self.assertEqual(phases.digest(json.loads(json.dumps(rows, sort_keys=True))), expected)
        rows[0]["criteria"]["stepsMin"] = True
        self.assertNotEqual(phases.digest(rows), expected)
        rows[0]["criteria"]["stepsMin"] = float("nan")
        with self.assertRaises(ValueError):
            phases.digest(rows)

    def test_phase_budget_order_schema_and_absolute_frame_semantics(self):
        a = window(0, 15, intent="walk")
        b = window(15, 30, criteria=dict(stepsMax=1))
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]
        self.assertTrue(link.capabilities()["capabilities"]["motionPhases"])
        self.assertTrue(link.capabilities()["capabilities"]["stepEvents"])
        self.assertEqual(link.capabilities()["limits"]["phaseEvaluations"], 24)
        names = [f"inbox/{n}.npz" for n in range(12)]
        accepted = dict(motions=names, phases=[a, b])
        audition.validate(accepted)
        jsonschema.validate(accepted, schema)
        with self.assertRaises(ValueError):
            audition.validate(dict(accepted, phases=[a, b, window(30, 45, intent="turn")]))
        c = window(18, 21, targets=[dict(joint="left-foot", position=[0., 0., 0.], frame=18)])
        evaluate(dict(phases=[a, c]))
        failures = [
            [a], [a]*9, [b, a], [a, dict(b, startFrame=14)], [a, dict(b, endFrame=17)],
            [a, dict(b, endFrame=9601)], [a, dict(b, startFrame=True)], [a, window(25, 40)],
            [a, dict(b, source="inbox/a.npz")], [a, dict(b, label="text")], [a, dict(b, loopMode="travel")],
            [a, dict(b, limits=dict(maxPenetrationMetres=.1))],
            [a, dict(b, criteria=dict(maxLoopRotationDegrees=5.))],
            [a, dict(b, criteria=dict(stepsMin=3, stepsMax=0))],
            [a, dict(b, criteria=dict(stepsMin=.5))], [a, dict(b, criteria=dict(stepsMin=True))],
            [a, dict(b, targets=[dict(c["targets"][0], frame=30)])],
            [a, dict(b, criteria=dict(trajectoryXZ=dict(mode="keys", toleranceMetres=0.,
                                                     points=[dict(frame=3, x=0., z=0.)])))],
            [a, dict(b, criteria=dict(grip=dict(distanceMetres=.2, toleranceMetres=0., endFrame=31)))],
            [a, dict(b, scene=[dict(joint="left-hand", mode="contact", position=[0., 0., 0.], startFrame=10)])],
            [a, dict(b, space=[dict(joint="right-foot", mode="reach", position=[0., 0., 0.], endFrame=15)])]]
        for rows in failures:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(dict(phases=rows))
        with self.assertRaises(ValueError):
            evaluate(dict(phases=[a, b], intent="walk"))
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(dict(accepted, intent="walk"), schema)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(dict(accepted, phases=[a, dict(b, name="untrusted")]), schema)

    def test_footfall_onsets_exclude_initial_stance_chatter_and_simultaneous_duplicates(self):
        sk, r, p = clip(frames=25)
        data = quality.pose_tracks(r, p, sk, 30.)
        mask = np.zeros((25, 4), bool)
        mask[:4, :2] = True  # already supported at the start
        mask[6:10, :] = True  # both land together
        mask[11:14, :2] = True  # one-frame dropout
        mask[16, 2:] = True  # transient
        mask[19:22, 2:] = True
        data["foot_contacts"] = mask
        # Labels alone are not footfalls. A settled stance or a composed seam can lose
        # its predicted support for a few frames while both feet stay planted.
        still = data["posed_joints"]
        quiet = dict(steps=0, stepFrames=[], stepSupportStatus="estimated")
        self.assertEqual(intent.step_events(data, sk, offset=15), quiet)
        self.assertEqual(intent.step_events(dict(data, posed_joints=swing(still, sk, mask, .009)), sk)["steps"], 0)
        dragged = still.copy()
        dragged[:, :, 0] += np.linspace(0., .04, 25)[:, None]
        self.assertEqual(intent.step_events(dict(data, posed_joints=dragged), sk)["steps"], 0)
        dragged[:, :, 0] += np.where(np.arange(25) >= 5, .3, 0.)[:, None]
        self.assertEqual(intent.step_events(dict(data, posed_joints=dragged), sk)["stepFrames"], [6])
        data["posed_joints"] = swing(still, sk, mask)
        self.assertEqual(intent.step_events(data, sk, offset=15),
                         dict(steps=2, stepFrames=[21, 34], stepSupportStatus="estimated"))
        self.assertIsNone(intent.step_events(data, sk, estimated=True)["steps"])
        for labels in (None, np.zeros_like(mask), np.eye(25, 4, dtype=bool)):
            row = intent.step_events(dict(data, foot_contacts=labels), sk)
            self.assertIsNone(row["steps"])
            self.assertEqual(row["stepFrames"], [])
        data["foot_contacts"] = np.ones_like(mask)
        self.assertEqual(intent.step_events(data, sk)["steps"], 0)
        self.assertIsNone(intent.step_events({k: v[:3] for k, v in data.items()}, sk)["steps"])

    def test_absolute_support_events_are_bounded_in_the_receipt(self):
        sk, r, p = clip(frames=120)
        data = quality.pose_tracks(r, p, sk, 30.)
        mask = np.zeros((120, 4), bool)
        mask[np.arange(120) % 6 >= 3, :2] = True
        data["foot_contacts"] = mask
        data["posed_joints"] = swing(data["posed_joints"], sk, mask)
        result = intent.step_events(data, sk, offset=7)
        self.assertEqual(result["steps"], 20)
        self.assertEqual(result["stepFrames"], list(range(10, 82, 6)))


class PhaseWorker(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        for path in ("inbox", "motions", "jobs"):
            (self.home/path).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))
        self.counter = 0
        self.sk, self.r, self.p = clip(speed=1., cycles=2.)
        self.walk = self.publish("walk", self.r, self.p)
        self.idle = self.publish("idle", *clip()[1:])

    def publish(self, name, rotations, positions):
        path = "inbox/"+name+".npz"
        np.savez(self.home/path, root_positions=positions, local_rot_mats=rotations)
        return path

    def work(self, names, plan, **extra):
        self.counter += 1
        self.job = self.home/"jobs"/f"{self.counter:032x}"
        self.job.mkdir()
        self.args = dict(motions=names, phases=plan, **extra)
        self.expected = {p: link.sha256(self.home/p) for p in link.sources(self.args)}
        request = dict(name="motion_audition", args=self.args, expectedSources=self.expected)
        jsonschema.validate(dict(self.args, expectedSources=self.expected), plugin.TOOLS["motion_audition"]["inputSchema"])
        plugin.save(self.job/"request.json", request)
        with patch.object(quality, "pose_tracks", wraps=quality.pose_tracks) as fk, \
                patch.object(engine, "generate", side_effect=AssertionError("Unexpected inference")):
            engine.work(self.job)
        status = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(status["state"], "done", status)
        self.assertEqual(status["timing"]["modelLoadMs"], 0)
        self.assertEqual(fk.call_count, len(names)+int("reference" in extra))
        self.assertEqual(status["rlink"]["sourceHashes"], self.expected)
        self.assertEqual(status["rlink"]["audition"], plugin.read(self.job/"audition.json"))
        self.assertEqual(status["result"]["phaseCount"], len(plan))
        self.assertEqual(status["result"]["phasesSha256"], phases.digest(plan))
        self.assertEqual(request, plugin.read(self.job/"request.json"))
        self.assertFalse((self.job/"analysis.json").exists())
        return status["result"]

    def test_phase_conflict_excludes_recommendation_but_does_not_rewrite_hard_eligibility(self):
        plan = [window(0, 30, intent="idle"), window(30, 61, intent="idle", criteria=dict(framesMin=31))]
        chosen = self.work([self.walk, self.idle], plan)
        self.assertEqual((chosen["recommendedIndex"], chosen["eligibleCount"]), (2, 2))
        self.assertEqual(chosen["candidates"][1]["phaseIntentStatus"], "conflict")
        absent = self.work([self.walk], plan)
        self.assertEqual((absent["recommendedIndex"], absent["status"]), (None, "passed"))
        diagnostic = self.work([self.idle], [window(0, 20, intent="idle"), window(30, 60, intent="idle")])
        self.assertEqual((diagnostic["status"], diagnostic["recommendedIndex"]), ("inconclusive", 1))
        self.assertEqual(diagnostic["candidates"][0]["checks"]["phases"], "measured")

    def test_missing_windows_do_not_hide_observed_failures_or_shorten_the_phase(self):
        short = self.publish("short", self.r[:32], self.p[:32])
        plan = [window(0, 26, criteria=dict(speedMin=.5)), window(26, 61, intent="walk")]
        result = self.work([short, self.walk], plan)
        self.assertEqual((result["status"], result["recommendedIndex"]), ("passed", 2))
        row = result["candidates"][1]
        self.assertEqual((row["status"], row["eligible"]), ("inconclusive", False))
        self.assertEqual(row["phases"][0]["status"], "passed")
        self.assertEqual(row["phases"][1]["metrics"], {})
        self.assertEqual(row["issues"][0]["metric"], "phaseWindow")
        plan[0]["criteria"]["speedMin"] = 2.
        result = self.work([short], plan)
        self.assertEqual(result["status"], "failed")
        result = self.work([short], plan, targets=[dict(joint="left-hand", frame=55, position=[0., 0., 0.])])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["candidates"][0]["phases"][0]["status"], "failed")

    def test_gesture_ranking_respects_sides_intent_and_incomplete_windows(self):
        from test_motion_gestures import sequence
        wave = self.publish("wave", *sequence("wave")[1:])
        stop = self.publish("stop", *sequence("stop-hand")[1:])
        plan = [window(0, 10, criteria=dict(framesMin=10)), window(10, 60, gesture="wave")]
        result = self.work([stop, wave], plan)
        self.assertEqual((result["recommendedIndex"], result["eligibleCount"]), (2, 2))
        row = result["candidates"][0]
        self.assertEqual((row["index"], row["phaseGestureStatus"]), (2, "supported"))
        cue = row["phases"][1]["gesture"]
        self.assertEqual(cue["hand"], "right")
        for key, bad in (("hand", "left"), ("reason", "no_match"),
                         ("metrics", dict(cue["metrics"], peakFrame=60)),
                         ("metrics", dict(cue["metrics"], handUp=1.5))):
            altered = deepcopy(result)
            altered["candidates"][0]["phases"][1]["gesture"][key] = bad
            with self.assertRaises(ValueError):
                link.describe(self.job, "motion_audition", self.args, altered, self.expected)
        plan[1]["hand"] = "left"
        result = self.work([stop, wave], plan)
        self.assertEqual((result["status"], result["recommendedIndex"]), ("passed", None))
        self.assertTrue(all(r["phaseGestureStatus"] == "conflict" for r in result["candidates"]))
        plan[1] = window(10, 60, gesture="wave", intent="run")
        result = self.work([wave], plan)
        row = result["candidates"][0]
        self.assertEqual((row["phaseGestureStatus"], row["phaseIntentStatus"]), ("supported", "conflict"))
        self.assertIsNone(result["recommendedIndex"])
        plan[1] = window(10, 61, gesture="wave")
        result = self.work([wave], plan)
        self.assertEqual((result["status"], result["recommendedIndex"]), ("inconclusive", None))
        self.assertEqual(result["candidates"][0]["phases"][1]["gesture"]["reason"], "window_outside_motion")

    def test_nested_route_grip_target_box_and_scene_retain_source_frame_coordinates(self):
        body = quality.pose_tracks(self.r, self.p, self.sk, 30.)
        wrist = body["posed_joints"][33, quality.effector_index(self.sk, "left-hand")].tolist()
        key = dict(joint="left-hand", frame=33, position=wrist, toleranceMetres=.001)
        scene = [dict(joint="left-hand", mode="contact", startFrame=33, endFrame=34, position=wrist)]
        point = dict(frame=38, x=.1, z=float(self.p[38, 2]))
        grip = dict(startFrame=35, endFrame=36, distanceMetres=0., toleranceMetres=0.)
        box = dict(anchor="both-hands", sizeMetres=[.1]*3, startFrame=31, endFrame=32,
                   obstacles=[dict(boxMin=[-5.]*3, boxMax=[5.]*3)])
        criteria = dict(grip=grip, trajectoryXZ=dict(points=[point], mode="keys", toleranceMetres=0.), carriedBox=box)
        plan = [window(0, 30, criteria=dict(framesMax=30)),
                window(30, 61, targets=[key], scene=scene, criteria=criteria,
                       space=[dict(joint="left-hand", mode="reach", position=wrist, startFrame=33, endFrame=34)])]
        original = deepcopy(plan)
        result = self.work([self.walk], plan)
        self.assertEqual(plan, original)
        row = result["candidates"][0]
        stage = row["phases"][1]
        self.assertEqual(stage["checks"], dict(targets="passed", scene="passed", space="passed", criteria="failed"))
        self.assertEqual(stage["metrics"]["trajectoryPeakFrame"], 38)
        self.assertAlmostEqual(stage["metrics"]["trajectoryErrorMetres"], .1)
        self.assertEqual(stage["metrics"]["gripPeakFrame"], 35)
        self.assertEqual(stage["metrics"]["carriedBoxPeakFrame"], 31)
        self.assertEqual((len(row["issues"]), len(stage["issues"]), stage["issueCount"]), (3, 2, 3))
        self.assertEqual(sorted([i["frames"] for i in row["issues"]]), [[31, 32], [35, 36], [38, 39]])
        self.assertTrue(all(i["phaseIndex"] == 2 for i in row["issues"]))
        self.assertNotIn("boxMin", json.dumps(row))

    def test_global_constraints_cover_transitions_and_per_phase_limits_are_local(self):
        p = self.p.copy()
        p[:30, 2] = -.1
        p[30:, 2] = .1
        snap = self.publish("snap", self.r, p)
        wall = dict(joint="pelvis", mode="avoid", boxMin=[-10., -10., -.01], boxMax=[10., 10., .01])
        stage = dict(limits=dict(maxRootStepMetres=.1), scene=[wall])
        plan = [window(0, 30, **stage), window(30, 61, **stage)]
        local = self.work([snap], plan)
        self.assertEqual(local["status"], "passed")
        whole = self.work([snap], plan, scene=[wall])
        self.assertEqual(whole["status"], "failed")
        self.assertEqual(whole["candidates"][0]["issues"][0]["frames"], [29, 31])
        self.assertEqual(whole["candidates"][0]["checks"]["phases"], "passed")
        # A two-metre jump between otherwise clean phases fails the whole source.
        p[:, 2] *= 10
        jump = self.work([self.publish("jump", self.r, p)], plan)
        self.assertEqual((jump["status"], jump["recommendedIndex"]), ("failed", None))
        row, = jump["candidates"]
        self.assertEqual(row["checks"]["phases"], "passed")
        self.assertEqual((row["issues"][0]["metric"], row["issues"][0]["frames"]), ("rootLeapMetres", [29, 31]))

    def test_recommendation_id_and_phase_identity_are_checked_before_publishing(self):
        plan = [window(0, 29, intent="idle"), window(29, 61, criteria=dict(stepsMin=0))]
        result = self.work([self.idle], plan, reference=self.walk)
        self.assertEqual(result["recommendedIndex"], 1)
        for key, bad in (("phaseCount", 1), ("phasesSha256", "0"*64), ("recommendedIndex", None)):
            with self.assertRaises(ValueError):
                link.describe(self.job, "motion_audition", self.args, dict(result, **{key: bad}), self.expected)
        for key, bad in (("index", 4), ("endFrame", 30), ("status", "passed")):
            altered = deepcopy(result)
            altered["candidates"][0]["phases"][0][key] = bad
            with self.assertRaises(ValueError):
                link.describe(self.job, "motion_audition", self.args, altered, self.expected)
        self.assertEqual(result["candidates"][0]["phases"][1]["metrics"]["stepContext"], "source_2off_2on_v1")
        legacy = deepcopy(result)
        del legacy["candidates"][0]["phases"][1]["metrics"]["stepContext"]
        link.describe(self.job, "motion_audition", self.args, legacy, self.expected)
        for key, bad in (("stepFrames", [1]), ("steps", None), ("steps", -1), ("stepContext", "guessed")):
            altered = deepcopy(result)
            altered["candidates"][0]["phases"][1]["metrics"][key] = bad
            with self.assertRaises(ValueError):
                link.describe(self.job, "motion_audition", self.args, altered, self.expected)


if __name__ == "__main__":
    unittest.main()
