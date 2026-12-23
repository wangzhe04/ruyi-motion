"""Movement cue counterexamples and exact source-frame hard criteria. No model calls."""
import json
from pathlib import Path
import shutil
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
import motion_biomechanics as bio
import motion_hyperlink as link
import motion_intent as intent
from motion_quality import motion_profile, pose_tracks
import plugin
from runtime_payload import RUNTIME
from test_motion_ik import pose


def clip(speed=0., *, joints=77, fps=30, frames=61, cycles=0., side=False,
         arc=0., yaw=0., turn=0., offset=(0., 0., 0.)):
    sk, r, p = pose(joints, frames=frames, height=.88)
    t = np.linspace(0., 1., frames)
    if cycles:
        for limb, sign in (("leftThigh", 1.), ("rightThigh", -1.)):
            wave = sign*.6*np.sin(t*2.*np.pi*cycles)
            r[:, bio._references(sk)[limb][0]] = Rotation.from_euler("x", wave[:, None]).as_matrix()
    p[1:, 0 if side else 2] = np.cumsum(np.full(frames-1, speed, dtype=float))/fps
    p[:, 1] += arc*np.maximum(0., 1.-((t-.5)/.3)**2)
    p = Rotation.from_euler("y", yaw, degrees=True).apply(p)+offset
    r[:, 0] = Rotation.from_euler("y", (yaw+turn*t)[:, None], degrees=True).as_matrix()
    return sk, r, p


def evidence(*, estimated=False, fps=30, **kw):
    sk, r, p = clip(fps=fps, **kw)
    data = pose_tracks(r, p, sk, fps, 0.)
    return intent.measure(data, sk, fps, estimated=estimated)


def check(activity, **kw):
    value = intent.assess(activity, evidence(**kw))
    json.dumps(value, allow_nan=False)
    return value


class Cues(unittest.TestCase):
    def test_fifths_weight_fractional_boundaries(self):
        # 11 intervals, exactly 2.2 of them per window. A simple integer
        # split assigns the last sample to the wrong relative phase.
        speed = np.arange(11.)
        windows = intent._fifths(speed)
        self.assertAlmostEqual(windows[0], (1.+2.*.2)/2.2)
        self.assertAlmostEqual(windows[2], 5.)
        self.assertAlmostEqual(windows[-1], 10.-windows[0])
        self.assertAlmostEqual(windows.mean(), speed.mean())
        self.assertIsNone(intent._fifths(speed[:9]))

    def test_walk_run_and_frozen_glide_are_distinct(self):
        for joints in (22, 30, 77):
            for speed, cycles, expected in ((0., 0., "idle"), (1., 2., "walk"), (3.9, 4., "run")):
                with self.subTest(joints=joints, expected=expected):
                    data = evidence(joints=joints, speed=speed, cycles=cycles)
                    reports = {name: intent.assess(name, data) for name in ("idle", "walk", "run")}
                    self.assertEqual([key for key, row in reports.items() if row["status"] == "supported"],
                                     [expected])
                    if cycles:
                        self.assertGreaterEqual(reports[expected]["signals"]["stepAlternations"], 3)
        rigid = check("walk", speed=1.6)
        self.assertEqual(rigid["status"], "conflict")
        self.assertIn("no_alternation", rigid["reasons"])
        self.assertEqual(check("walk", cycles=2.)["status"], "weak")
        self.assertEqual(check("idle", speed=.05, frames=1501)["status"], "conflict")

    def test_stopping_requires_sustained_entry_and_terminal_slowdown(self):
        slowdown = np.r_[np.full(20, 4.), np.linspace(4., 0., 32), np.zeros(8)]
        data = evidence(speed=slowdown, cycles=3.)
        self.assertEqual(intent.assess("stop", data)["status"], "supported")
        self.assertEqual(intent.assess("run", data)["status"], "conflict")
        self.assertEqual(check("stop", speed=slowdown[::-1], cycles=3.)["status"], "conflict")
        self.assertEqual(check("stop", speed=4., cycles=4.)["status"], "conflict")
        self.assertEqual(check("stop", speed=slowdown)["status"], "weak")
        spike = np.r_[80., np.zeros(59)]
        self.assertNotEqual(check("stop", speed=spike, cycles=2.)["status"], "supported")
        self.assertIsNone(check("stop")["signals"]["brakingFraction"])

    def test_world_transform_direction_and_angle_unwrap(self):
        for sign in (-1, 1):
            rotated = check("turn", yaw=175., turn=sign*112., offset=(20., 0., 10.))
            self.assertAlmostEqual(rotated["signals"]["absTurnDegrees"], 112., places=4)
            self.assertEqual(rotated["status"], "supported")
            slide = check("slide", yaw=sign*135., speed=sign*.85, side=True)
            self.assertAlmostEqual(slide["signals"]["sidewaysFraction"], 1., places=5)
            self.assertEqual(slide["status"], "weak")  # no corroborating stance at this speed
        self.assertEqual(check("turn", yaw=170., turn=18.)["status"], "conflict")
        self.assertEqual(check("slide", speed=1.3, cycles=2.)["status"], "conflict")
        self.assertIsNone(check("slide")["signals"]["sidewaysFraction"])

    def test_bilateral_steps_and_counter_motion_guard_against_translated_poses(self):
        sk, r, p = clip(speed=1.25, cycles=2.)
        r[:, bio._references(sk)["rightThigh"][0]] = np.eye(3)
        moving = intent.measure(pose_tracks(r, p, sk, 30.), sk, 30.)
        self.assertGreaterEqual(moving["signals"]["stepAlternations"], 2)
        self.assertEqual(intent.assess("walk", moving)["status"], "weak")
        self.assertEqual(check("walk", speed=1.25, cycles=2., side=True)["status"], "weak")
        self.assertEqual(check("walk", speed=-1.25, cycles=2.)["status"], "supported")
        self.assertEqual(check("idle", cycles=0.)["status"], "supported")
        sk, r, p = clip()
        swing = 1.2*np.sin(np.linspace(0., np.pi, len(r)))
        r[:, bio._references(sk)["leftThigh"][0]] = Rotation.from_euler("x", swing[:, None]).as_matrix()
        raised = intent.measure(pose_tracks(r, p, sk, 30.), sk, 30.)
        self.assertEqual(intent.assess("idle", raised)["status"], "weak")

    def test_ground_is_opt_in_and_cannot_prove_a_buried_landing(self):
        for activity, kw, offset in (("walk", dict(speed=1.25, cycles=2.), 2.), ("jump", dict(arc=.3), -1.8)):
            sk, r, p = clip(offset=(0., offset, 0.), **kw)
            data = pose_tracks(r, p, sk, 30., 0.)
            labels = data["foot_contacts"].copy()
            with_floor = intent.measure(data, sk, 30., ground=0.)
            self.assertEqual(intent.assess(activity, with_floor)["status"], "weak")
            self.assertFalse(intent.measure(data, sk, 30.)["floorConflict"])
            self.assertFalse(intent.measure(data, sk, 30., ground=offset)["floorConflict"])
            np.testing.assert_array_equal(data["foot_contacts"], labels)

    def test_signed_direction_is_rig_relative_with_a_minimum_baseline(self):
        for joints in (22, 30, 77):
            for speed in (-1.2, 1.2):
                evidence_row = evidence(speed=speed, joints=joints, yaw=123., offset=(50., 7., -20.))
                # Each neutral rig has its own small hip yaw relative to world +Z.
                base = evidence(speed=speed, joints=joints)["signals"]["forwardFraction"]
                self.assertGreater(base*np.sign(speed), .99)
                self.assertAlmostEqual(evidence_row["signals"]["forwardFraction"], base, places=7)
        for options in (dict(cycles=2.), dict(speed=1., joints=34), dict(estimated=True, speed=1.),
                        dict(speed=.01), dict(speed=np.tile([.3, -.3], 30))):
            self.assertIsNone(evidence(**options)["signals"]["forwardFraction"])
        for jump in (90., 175., -175.):
            sk, r, p = clip(speed=1.)
            r[30:, 0] = Rotation.from_euler("y", jump, degrees=True).as_matrix()
            data = pose_tracks(r, p, sk, 30.)
            self.assertIsNone(motion_profile(data, sk, 30.)["turnDegrees"])
            cues = intent.measure(data, sk, 30.)["signals"]
            self.assertIsNone(cues["forwardFraction"])
            self.assertIsNone(cues["absTurnDegrees"])

    def test_jump_needs_a_coherent_arc_and_landing(self):
        leap = check("jump", arc=.42)
        self.assertEqual(leap["status"], "supported")
        self.assertAlmostEqual(leap["signals"]["apexMetres"], .42)
        self.assertEqual(check("jump", speed=4., cycles=4.)["status"], "conflict")
        sk, r, p = clip(arc=.42)
        data = pose_tracks(r, p, sk, 30.)
        data["foot_contacts"] = None
        sparse = intent.assess("jump", intent.measure(data, sk, 30.))
        self.assertEqual(sparse["status"], "weak")
        self.assertIn("support_uncertain", sparse["reasons"])
        self.assertIsNone(sparse["signals"]["doubleSupportFraction"])
        p[:, 1] = .88
        p[21, 1] += .5
        one = intent.assess("jump", intent.measure(pose_tracks(r, p, sk, 30.), sk, 30.))
        self.assertNotEqual(one["status"], "supported")

    def test_ambiguous_short_or_nonhuman_never_claims_action(self):
        for options in (dict(frames=8), dict(fps=240, frames=15), dict(joints=34), dict(estimated=True)):
            data = evidence(**options)
            for activity in intent.ACTIVITIES:
                row = intent.assess(activity, data)
                self.assertIsNone(row["score"])
                self.assertEqual(row["status"], "inconclusive")
        sk, r, p = clip()
        r[15, 0] = Rotation.from_euler("y", 172., degrees=True).as_matrix()
        data = intent.measure(pose_tracks(r, p, sk, 30.), sk, 30.)
        self.assertIsNone(data["signals"]["absTurnDegrees"])
        self.assertEqual(intent.assess("turn", data)["status"], "inconclusive")


class IntentAudition(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for name in ("inbox", "jobs", "motions"):
            (self.home/name).mkdir()
        for component in (plugin, engine):
            self.enterContext(patch.object(component, "HOME", self.home))
        self.count = 0

    def write(self, name, **options):
        _, r, p = clip(**options)
        path = "inbox/"+name+".npz"
        np.savez(self.home/path, root_positions=p, local_rot_mats=r)
        return path

    def work(self, motions, **options):
        args = dict(motions=motions, **options)
        hashes = {name: link.sha256(self.home/name) for name in link.sources(args)}
        jsonschema.validate(dict(args, expectedSources=hashes), plugin.TOOLS["motion_audition"]["inputSchema"])
        audition.validate(args)
        self.count += 1
        self.job = self.home/"jobs"/f"{self.count:032x}"
        self.job.mkdir()
        plugin.save(self.job/"request.json", dict(name="motion_audition", args=args, expectedSources=hashes))
        with patch.object(engine, "generate", side_effect=AssertionError("Unexpected inference")):
            engine.work(self.job)
        result = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(result["state"], "done", result)
        self.assertEqual(result["result"], result["rlink"]["audition"])
        self.assertEqual(result["rlink"]["sourceHashes"], hashes)
        self.assertEqual(result["timing"]["modelLoadMs"], 0)
        self.assertEqual(result["result"], plugin.read(self.job/"audition.json"))
        schema = Path(__file__).resolve().parents[1]/"docs/ruyi-hyperlink-v1.schema.json"
        if schema.is_file():
            jsonschema.validate(result["rlink"], json.loads(schema.read_text("utf8")))
        for row in result["result"]["candidates"]:
            self.assertEqual("intent" in row, "intent" in options)
            if "intent" in row:
                cue = row["intent"]
                self.assertEqual(cue["activity"], options["intent"])
                self.assertIn(cue["status"], intent.ORDER)
                self.assertEqual(set(cue["signals"]), set(intent._blank()))
                self.assertLessEqual(len(cue["reasons"]), 4)
        return result["result"]

    def test_intent_precedes_reference_without_rewriting_eligibility(self):
        run = self.write("run", speed=4., cycles=4.)
        ref = self.write("approved", speed=4.05, cycles=4.)
        stop = self.write("stop", speed=np.linspace(4., 0., 60), cycles=3.)
        still = self.write("still")
        common = dict(reference=ref, criteria=dict(framesMin=20))
        plain = self.work([run, still, stop], **common)
        self.assertEqual(plain["recommendedIndex"], 1)
        chosen = self.work([run, still, stop], intent="stop", **common)
        self.assertEqual((chosen["recommendedIndex"], chosen["eligibleCount"]), (3, 3))
        self.assertLess(chosen["candidates"][0]["selectionScore"], chosen["candidates"][1]["selectionScore"])
        absent = self.work([run, still], intent="stop", **common)
        self.assertEqual((absent["recommendedIndex"], absent["eligibleCount"], absent["status"]), (None, 2, "passed"))
        self.assertTrue(all(r["intent"]["status"] == "conflict" for r in absent["candidates"]))
        absent["recommendedIndex"] = 1
        args = dict(motions=[run, still], intent="stop", **common)
        hashes = {name: link.sha256(self.home/name) for name in link.sources(args)}
        with self.assertRaisesRegex(ValueError, "recommendation"):
            link.describe(self.job, "motion_audition", args, absent, hashes)

    def test_hard_gates_and_unknowns_take_priority(self):
        walk = self.write("walk", speed=1.2, cycles=2.)
        still = self.write("idle")
        report = self.work([still, walk], intent="walk", criteria=dict(endSpeedMax=.15))
        self.assertEqual((report["eligibleCount"], report["recommendedIndex"]), (1, None))
        lost = report["candidates"][1]
        self.assertEqual(lost["intent"]["status"], "supported")
        self.assertEqual(lost["issues"][0]["action"], "review_intent")
        self.assertAlmostEqual(lost["metrics"]["endSpeedMetresPerSecond"], 1.2)
        just_cues = self.work([still, walk], intent="walk")
        self.assertEqual((just_cues["status"], just_cues["recommendedIndex"]), ("inconclusive", 2))
        short = self.write("short", frames=8)
        no_speed = self.work([short], criteria=dict(endSpeedMax=.1))
        self.assertEqual(no_speed["status"], "inconclusive")
        self.assertEqual(no_speed["candidates"][0]["issues"][0]["action"], "missing_evidence")
        unresolved = self.work([short, still], intent="walk", criteria=dict(framesMin=3))
        self.assertEqual(unresolved["candidates"][0]["intent"]["status"], "inconclusive")
        self.assertEqual(unresolved["recommendedIndex"], 1)
        window = self.work([short, walk], intent="walk", targets=[
            dict(frame=10, joint="left-hand", position=[0, 0, 0], toleranceMetres=4)])
        self.assertEqual(window["recommendedIndex"], 2)
        self.assertEqual(window["candidates"][1]["intent"]["status"], "inconclusive")

    def test_explicit_numeric_criteria_work_without_soft_intent(self):
        turn = self.write("right", turn=-95.)
        leap = self.write("leap", arc=.4)
        slide = self.write("side", speed=.7, side=True)
        stop = self.write("slow", speed=np.linspace(4., 0., 60))
        clips = [turn, leap, slide, stop]
        for index, rule in enumerate([dict(absTurnMinDegrees=60.), dict(apexMinMetres=.3),
                                      dict(sidewaysMinFraction=.75), dict(startSpeedMin=2., endSpeedMax=.5,
                                                                         brakingMinFraction=.8)], 1):
            with self.subTest(rule=rule):
                result = self.work(clips, criteria=rule)
                self.assertEqual((result["eligibleCount"], result["recommendedIndex"]), (1, index))
                chosen = result["candidates"][0]
                for key in rule:
                    self.assertIn(intent.RULES[key][2], chosen["metrics"])
        self.assertIsNone(self.work([turn], criteria=dict(brakingMinFraction=.5))["recommendedIndex"])

    def test_inconsistent_intents_and_invalid_limits_are_rejected(self):
        self.assertTrue(link.capabilities()["capabilities"]["motionIntent"])
        self.assertTrue(link.capabilities()["capabilities"]["directionalTravel"])
        for opts in [dict(intent="dance"), dict(intent="walk", biomechanics=dict(activity="run")),
                     dict(intent=None), dict(criteria=dict(sidewaysMinFraction=1.1)),
                     dict(criteria=dict(forwardMinFraction=.2, forwardMaxFraction=0.)),
                     dict(criteria=dict(forwardMaxFraction=1.1)), dict(criteria=dict(forwardMinFraction=-1.1)),
                     dict(criteria=dict(brakingMinFraction=True)), dict(criteria=dict(absTurnMinDegrees=-30.))]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                audition.validate(dict(motions=["inbox/test.npz"], **opts))
        audition.validate(dict(motions=["inbox/test.npz"], intent="jump", biomechanics=dict(activity="general")))

    def test_directional_hard_gate_distinguishes_zero_unknown_and_opposite(self):
        clips = [self.write("stationary", cycles=2.), self.write("balanced", speed=np.r_[np.ones(30), -np.ones(30)]),
                 self.write("front", speed=1.2, cycles=2.), self.write("back", speed=-1.2, cycles=2.)]
        for expected, rule in [(2, dict(forwardMinFraction=0., forwardMaxFraction=0.)),
                               (3, dict(forwardMinFraction=.5)), (4, dict(forwardMaxFraction=-.5))]:
            result = self.work(clips, criteria=rule)
            self.assertEqual((result["eligibleCount"], result["recommendedIndex"]), (1, expected))
            rows = {row["index"]: row for row in result["candidates"]}
            self.assertEqual(rows[1]["status"], "inconclusive")
            self.assertIsNone(rows[1]["metrics"]["forwardFraction"])
            self.assertEqual(rows[2]["metrics"]["forwardFraction"], 0.)
            self.assertLess(rows[4]["metrics"]["forwardFraction"], 0.)
        _, r, p = clip()
        r[30:, 0] = Rotation.from_euler("y", 175., degrees=True).as_matrix()
        np.savez(self.home/clips[0], root_positions=p, local_rot_mats=r)
        broken = self.work(clips[:1], criteria=dict(turnMinDegrees=150., absTurnMinDegrees=150.))
        self.assertEqual(broken["status"], "inconclusive")
        self.assertIsNone(broken["recommendedIndex"])
        self.assertEqual(len(broken["candidates"][0]["issues"]), 2)

    def test_partial_install_does_not_advertise_unavailable_derivatives(self):
        source = Path(__file__).resolve().parent
        dest = self.home/"minimal"
        dest.mkdir()
        away = {f"motion_{name}.py" for name in ("scene", "space", "biomechanics", "intent", "trajectory", "phases", "gestures", "step", "footprint", "time_map", "time_suggestion", "pose_pins", "craft")}
        for name in ("models.json", "motion_rules.json", *(name for name in RUNTIME if name.endswith(".py") and name not in away)):
            shutil.copyfile(source/name, dest/name)
        program = """
import sys, os
sys.path.insert(0, os.getcwd())
import plugin
cap=plugin.rlink.capabilities()['capabilities']
assert cap['motionAudition'] and not any(cap[k] for k in ('referenceProfile','motionIntent','carriedBox','trajectoryXZ'))
assert not cap['directionalTravel'] and not cap['sceneSweep'] and not cap['motionPhases'] and not cap['stepEvents']
props=plugin.TOOLS['motion_audition']['inputSchema']['properties']
assert 'reference' not in props and 'intent' not in props and 'phases' not in props
assert 'carriedBox' not in props['criteria']['properties'] and 'endSpeedMax' not in props['criteria']['properties']
assert 'trajectoryXZ' not in props['criteria']['properties']
assert 'numpy' not in sys.modules and 'torch' not in sys.modules
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", program], cwd=dest, check=True, timeout=120)


if __name__ == "__main__":
    unittest.main()
