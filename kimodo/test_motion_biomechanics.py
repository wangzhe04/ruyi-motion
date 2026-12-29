"""Known rotations, missing references, policy gates and independent CPU review."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jsonschema import validate
import numpy as np
from scipy.spatial.transform import Rotation

import engine
import motion_biomechanics as bio
import motion_hyperlink as link
from motion_quality import generation_preflight, pose_tracks
from motion_revise import QualityRejected, search
import plugin
from test_motion_ik import pose


def rule(metric, *, kind="hard", **limits):
    return dict(metric=metric, kind=kind, **limits)


def twist(sk, r, bone, degrees):
    i, child = bio._references(sk)[bone]
    axis = (sk.neutral_joints[child]-sk.neutral_joints[i]).numpy().astype(float)
    axis /= np.linalg.norm(axis)
    r[:, i] = Rotation.from_rotvec(np.deg2rad(np.asarray(degrees)[..., None])*axis).as_matrix()


def motion(r, p):
    return dict(local_rot_mats=r, root_positions=p)


def evaluate(sk, r, p, limits=None, *, fps=30, offset=0, **options):
    if limits:
        options["limits"] = limits
    report = bio.evaluate(motion(r, p), sk, fps, options, offset=offset, detail=True)
    json.dumps(report, allow_nan=False)
    return report, {a["metric"]: a for a in report["angles"]}


class Angles(unittest.TestCase):
    def test_repair_counts_local_neck_violations_without_editing_them(self):
        policy = dict(limits=[rule("neckSwing", maxDegrees=65.)])
        for n in (30, 77):
            sk, r, p = pose(n)
            r[4:9, 5:7] = Rotation.from_euler("x", [[120], [-120]], degrees=True).as_matrix()
            result, repair = bio.repair_angles(r, p, sk, dict(biomechanics=policy))
            self.assertEqual((repair["violationsBefore"], repair["violationsAfter"]), (5, 5))
            self.assertEqual((repair["status"], repair["reason"]), ("unchanged", "protected_or_diagnostic"))
            np.testing.assert_array_equal(result, r)
            twist(sk, r[12:17], "leftUpperArm", 23.)
            mixed = dict(limits=[*policy["limits"], rule("leftUpperArmTwist", maxDegrees=20.)])
            result, repair = bio.repair_angles(r, p, sk, dict(biomechanics=mixed))
            self.assertEqual((repair["status"], repair["violationsBefore"], repair["violationsAfter"]), ("applied", 10, 5))
            np.testing.assert_array_equal(result[:, 4:7], r[:, 4:7])

    def test_a_hard_neck_maximum_checks_each_local_bend(self):
        limits = [rule("neckSwing", maxDegrees=65.)]
        for n in (30, 77):
            sk, r, p = pose(n)
            r[:, 6] = Rotation.from_euler("x", 15., degrees=True).as_matrix()
            clean, _ = evaluate(sk, r, p, limits)
            self.assertEqual((clean["status"], clean["limits"][0]["value"]), ("passed", 0.))
            self.assertAlmostEqual(clean["limits"][0]["localPeaks"]["Head"], 15.)
            r[:, 6] = np.eye(3)
            for second, head in ((120, 0), (120, -120), (0, 120)):
                with self.subTest(n=n, second=second, head=head):
                    r[4:9, 5:7] = Rotation.from_euler("x", [[second], [head]], degrees=True).as_matrix()
                    report, rows = evaluate(sk, r, p, limits, offset=100)
                    self.assertEqual(rows["neckSwing"]["maxDegrees"], 0.)
                    self.assertEqual(report["status"], "failed")
                    limit, = report["limits"]
                    self.assertEqual((limit["peakFrame"], limit["violatedFrames"]), (104, 5))
                    self.assertAlmostEqual(limit["value"], 120., places=4)
                    self.assertIn(limit["part"], {"Neck2", "Head"} if second and head else {"Neck2" if second else "Head"})
                    self.assertEqual(set(limit["localPeaks"]), {"Neck1", "Neck2", "Head"})
                    self.assertEqual(next(bio.issues(report))["part"], limit["part"])
            estimated = bio.evaluate(motion(r, p), sk, 30, dict(limits=limits), estimated=True)
            self.assertEqual(estimated["status"], "inconclusive")

    def test_elbow_and_knee_are_zero_straight_and_ignore_world_heading(self):
        for n in (22, 30, 77):
            with self.subTest(joints=n):
                sk, r, p = pose(n, frames=5)
                angles = np.array([0., 90., 44., 162., -158.])[:, None]
                r[:, 0] = Rotation.from_euler("y", angles, degrees=True).as_matrix()
                rest = sk.neutral_joints.numpy().astype(float)
                for key in ("leftForearm", "rightShin"):
                    mid, end = bio._references(sk)[key]
                    incoming = rest[mid]-rest[int(sk.joint_parents[mid])]
                    outgoing = rest[end]-rest[mid]
                    incoming /= np.linalg.norm(incoming)
                    outgoing /= np.linalg.norm(outgoing)
                    straighten = Rotation.align_vectors(incoming, outgoing)[0]
                    axis = np.cross(incoming, [0., 0., 1.])
                    axis /= np.linalg.norm(axis)
                    profile = np.array([0., 30., 60., 90., 120.])
                    r[:, mid] = (Rotation.from_rotvec(np.deg2rad(profile[:, None])*axis)*straighten).as_matrix()
                report, rows = evaluate(sk, r, p, [rule("leftElbowFlexion", maxDegrees=100.)], offset=10)
                self.assertEqual((report["status"], report["eligible"]), ("failed", False))
                self.assertEqual(list(bio.issues(report))[0]["frames"], [14, 15])
                for name in ("leftElbowFlexion", "rightKneeFlexion"):
                    self.assertAlmostEqual(rows[name]["minDegrees"], 0., places=4)
                    self.assertAlmostEqual(rows[name]["maxDegrees"], 120., places=4)
                    self.assertAlmostEqual(rows[name]["peakSpeedDegreesPerSecond"], 900., places=3)
                    self.assertEqual(rows[name]["peakFrame"], 14)

    def test_twist_crossing_180_has_continuous_span_and_speed(self):
        sk, r, p = pose(77, frames=5)
        twist(sk, r, "rightUpperArm", [177., 179., -179., -177., -175.])
        report, rows = evaluate(sk, r, p, [rule("rightUpperArmTwist", maxSpeedDegreesPerSecond=65.)])
        self.assertEqual(report["status"], "passed")
        row = rows["rightUpperArmTwist"]
        self.assertAlmostEqual(row["spanDegrees"], 8., places=4)
        self.assertAlmostEqual(row["maxChangeDegreesPerFrame"], 2., places=4)
        self.assertAlmostEqual(row["peakSpeedDegreesPerSecond"], 60., places=3)
        self.assertAlmostEqual(rows["rightUpperArmSwing"]["maxDegrees"], 0., places=4)

    def test_opposite_spine_rotations_and_projected_yaw(self):
        sk, r, p = pose(30)
        twist(sk, r, "lowerSpine", 40.)
        twist(sk, r, "middleSpine", -40.)
        result, rows = evaluate(sk, r, p, [rule("middleSpineTwist", minDegrees=-25.)])
        self.assertEqual(result["status"], "failed")
        self.assertAlmostEqual(rows["middleSpineTwist"]["minDegrees"], -40., places=4)
        self.assertAlmostEqual(rows["lowerSpineTwist"]["maxDegrees"], 40., places=4)
        self.assertLess(abs(rows["shoulderPelvisYaw"]["maxDegrees"]), 1.)
        _, r, _ = pose(30)
        _, rest = evaluate(sk, r, p)
        r[:, sk.bone_order_names.index("Chest")] = Rotation.from_euler("y", 32., degrees=True).as_matrix()
        _, rows = evaluate(sk, r, p)
        delta = rows["shoulderPelvisYaw"]["minDegrees"]-rest["shoulderPelvisYaw"]["minDegrees"]
        self.assertAlmostEqual(delta, 32., places=3)
        r[:, 0] = Rotation.from_euler("z", 90., degrees=True).as_matrix()
        result, rows = evaluate(sk, r, p, [rule("shoulderPelvisYaw", maxDegrees=60.)])
        self.assertEqual(result["status"], "inconclusive")
        self.assertIsNone(rows["shoulderPelvisYaw"]["peakSpeedDegreesPerSecond"])

    def test_missing_distal_axis_and_singular_swing_are_never_passes(self):
        for n in (22, 34):
            sk, r, p = pose(n)
            result, rows = evaluate(sk, r, p, [rule("leftWristTwist", maxDegrees=60.)])
            self.assertFalse(result["eligible"])
            self.assertEqual(result["status"], "inconclusive")
            self.assertIsNone(result["score"])
            self.assertIsNone(rows["leftWristTwist"]["maxDegrees"])
            soft, _ = evaluate(sk, r, p, [rule("leftWristTwist", kind="soft", maxDegrees=2.)])
            self.assertTrue(soft["eligible"])
            self.assertIsNone(soft["score"])
        sk, r, p = pose(77)
        joint, child = bio._references(sk)["leftForearm"]
        axis = (sk.neutral_joints[child]-sk.neutral_joints[joint]).numpy().astype(float)
        direction = np.cross(axis, [0., 0., 1.])
        r[12, joint] = Rotation.from_rotvec(np.pi*direction/np.linalg.norm(direction)).as_matrix()
        result, rows = evaluate(sk, r, p, [rule("leftForearmTwist", maxDegrees=30.)])
        self.assertEqual(rows["leftForearmTwist"]["measuredFrames"], 30)
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(list(bio.issues(result))[0]["action"], "missing_evidence")
        self.assertAlmostEqual(rows["leftForearmSwing"]["maxDegrees"], 180., places=3)

    def test_support_states_and_airtime_are_estimates_not_violations(self):
        sk, r, p = pose(77, frames=20)
        tracks = pose_tracks(r, p, sk, 30)
        labels = tracks["foot_contacts"]
        labels[:] = False
        labels[:5, 0] = True
        labels[5:10, 2] = True
        labels[10:13] = True
        report = bio.evaluate(tracks, sk, 30, dict(activity="run"), offset=30, detail=True, fk=True)
        phase = report["support"]
        self.assertEqual((phase["leftFraction"], phase["rightFraction"], phase["doubleFraction"],
                          phase["airFraction"]), (.25, .25, .15, .35))
        self.assertEqual(phase["runs"][-1], dict(state="none", startFrame=43, endFrame=50))
        self.assertFalse(any(row["action"] == "review_support" for row in report["hints"]))
        self.assertNotIn("runs", bio.compact(report)["support"])
        labels[:] = False
        labels[0, 0] = True
        unknown = bio.evaluate(tracks, sk, 30, {}, fk=True)
        self.assertEqual(unknown["support"]["status"], "sparse")
        self.assertIsNone(unknown["support"]["airFraction"])

    def test_stale_fk_does_not_override_source_rotations(self):
        sk, r, p = pose(77, frames=6)
        input_data = pose_tracks(r, p, sk, 30)
        input_data["posed_joints"][:] = 0.
        result = bio.evaluate(input_data, sk, 30, dict(limits=[rule("trunkLean", maxDegrees=30.)]))
        self.assertTrue(result["eligible"])
        self.assertEqual(result["status"], "passed")

    def test_inferred_15_point_motion_cannot_certify_unseen_joint_twist(self):
        sk, r, p = pose(77)
        limits = [rule("rightForearmTwist", maxDegrees=60.)]
        report = bio.evaluate(motion(r, p), sk, 30, dict(limits=limits), estimated=True, detail=True)
        self.assertEqual((report["status"], report["reason"]), ("inconclusive", "estimated_pose"))
        self.assertFalse(report["eligible"])
        self.assertIsNone(report["score"])
        local = [item for item in report["angles"] if item["metric"].endswith(("Swing", "Twist"))]
        self.assertTrue(all(item["measuredFrames"] == 0 for item in local))
        result, repair = bio.repair_angles(r, p, sk, dict(biomechanics=dict(limits=limits)), estimated=True)
        self.assertEqual(repair["reason"], "estimated_pose")
        np.testing.assert_array_equal(result, r)

    def test_soft_scores_preserve_candidates_hard_limits_exclude_them(self):
        sk, r, p = pose(77)
        twist(sk, r[15:16], "leftUpperArm", 42.)
        metric = "leftUpperArmTwist"
        soft = rule(metric, kind="soft", maxChangeDegreesPerFrame=5.)
        neutral, _ = evaluate(sk, r, p, [soft])
        self.assertTrue(neutral["eligible"])
        self.assertLess(neutral["score"], 100.)
        self.assertEqual(list(bio.issues(neutral)), [])
        expressive, _ = evaluate(sk, r, p, [soft], style="expressive")
        self.assertGreater(expressive["score"], neutral["score"])
        hard, _ = evaluate(sk, r, p, [rule(metric, maxChangeDegreesPerFrame=5.)], offset=90)
        self.assertFalse(hard["eligible"])
        self.assertIn(list(bio.issues(hard))[0]["frames"], ([104, 106], [105, 107]))
        self.assertEqual(hard["hardFailures"], 1)
        self.assertLess(bio.rank_key(neutral), bio.rank_key(hard))

    def test_limits_and_generation_preflight(self):
        policy = dict(activity="walk", limits=[rule("leftKneeFlexion", maxDegrees=85.)])
        bio.validate(policy)
        for request in (dict(activity="static"), dict(style="other"), dict(limits=[]),
                        dict(limits=policy["limits"]*2), dict(limits=[rule("madeUp", minDegrees=0.)]),
                        dict(limits=[rule("leftKneeFlexion", minDegrees=25., maxDegrees=20.)]),
                        dict(limits=[rule("leftKneeFlexion", weight=1., maxDegrees=20.)]),
                        dict(limits=[rule("leftKneeFlexion", maxDegrees=float("nan"))])):
            with self.assertRaises(ValueError):
                bio.validate(request)
        args = dict(segments=[dict(text="Walk", seconds=1)], biomechanics=policy,
                    quality=dict(attempts=1, mode="per_candidate"))
        validate(args, plugin.TOOLS["kimodo_generate"]["inputSchema"])
        with self.assertRaisesRegex(ValueError, "outside"):
            generation_preflight(dict(args, scene=[dict(endFrame=31)]), plugin.DEFAULT)
        with self.assertRaisesRegex(ValueError, "G1"):
            generation_preflight(args, "Kimodo-G1-RP-v1.2")
        wrist = dict(limits=[rule("rightWristSwing", maxDegrees=90.)])
        with self.assertRaisesRegex(ValueError, "distal"):
            generation_preflight(dict(args, biomechanics=wrist), "Kimodo-SMPLX-RP-v1.2")

    def test_generation_rejects_only_empty_hard_angle_domains(self):
        args = dict(segments=[dict(text="Walk", seconds=1.)])
        for name in bio.METRICS:
            if name.endswith(("Flexion", "Swing")) or name == "trunkLean":
                invalid, edge = dict(maxDegrees=-.001), dict(maxDegrees=0.)
            elif name.endswith("Tilt"):
                invalid, edge = dict(maxDegrees=-90.1), dict(maxDegrees=-90.)
            else:
                invalid, edge = dict(minDegrees=180.), dict(maxDegrees=-180.)
            policy = dict(limits=[rule(name, **invalid)])
            bio.validate(policy)  # assessment still accepts the request and can explain a conflict
            with self.subTest(metric=name), self.assertRaisesRegex(ValueError, "Hard angle range"):
                generation_preflight(dict(args, biomechanics=policy), plugin.DEFAULT)
            for bound in (rule(name, **edge), rule(name, kind="soft", **invalid),
                          rule(name, maxSpeedDegreesPerSecond=0.), rule(name, maxChangeDegreesPerFrame=0.)):
                generation_preflight(dict(args, biomechanics=dict(limits=[bound])), plugin.DEFAULT)

    def test_point_contact_preflight_respects_tangency_half_open_windows_and_zero(self):
        target = dict(joint="right-hand", mode="contact", startFrame=1, endFrame=5, position=[0., 0., 0.])
        other = dict(target, startFrame=4, endFrame=8, position=[.01, 0., 0.])
        args = dict(segments=[dict(text="Contact", seconds=1.)])
        for a, b in ((target, other), (target, dict(other, startFrame=5, position=[5., 0., 0.])),
                     (target, dict(other, joint="left-hand", position=[5., 0., 0.])),
                     (dict(target, toleranceMetres=0.), dict(other, toleranceMetres=.01)),
                     (target, dict(other, toleranceMetres=.005-1e-10))):
            generation_preflight(dict(args, scene=[a, b]), plugin.DEFAULT)
        with self.assertRaisesRegex(ValueError, "Disjoint point contacts"):
            generation_preflight(dict(args, scene=[target, dict(other, toleranceMetres=0.)]), plugin.DEFAULT)


class CandidateChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for folder in ("jobs", "inbox", "motions"):
            (self.home/folder).mkdir()
        self.enterContext(patch.object(plugin, "HOME", self.home))
        self.enterContext(patch.object(engine, "HOME", self.home))
        self.sk, self.r, self.p = pose(77, frames=30)
        self.metric = "leftUpperArmTwist"
        self.policy = dict(limits=[rule(self.metric, maxDegrees=40.),
                                   rule(self.metric, kind="soft", maxChangeDegreesPerFrame=10.)])
        self.obstacle = dict(mode="avoid", joint="pelvis", boxMin=[2., 2., 2.], boxMax=[3., 3., 3.])
        self.volume = dict(mode="inside", joint="body", radiusMetres=.05,
                           boxMin=[-3., -3., -3.], boxMax=[3., 3., 3.])
        self.options = dict(scene=[self.obstacle], space=[self.volume], biomechanics=self.policy)

    def run_worker(self, index, operation, **args):
        job = self.home/"jobs"/f"{index:032x}"
        job.mkdir()
        expected = {path:link.sha256(self.home/path) for path in link.sources(args)}
        validate(dict(args, expectedSources=expected), plugin.TOOLS[operation]["inputSchema"])
        plugin.save(job/"request.json", dict(name=operation, args=args, expectedSources=expected))
        engine.work(job)
        result = plugin.call("kimodo_status", dict(id=job.name))
        self.assertEqual(result["state"], "done", result.get("error"))
        return result

    def test_impossible_requests_never_start_a_generation_job_but_can_be_measured(self):
        policy = dict(limits=[rule("pelvisTilt", minDegrees=130.)])
        goals = [dict(mode="contact", joint="left-hand", position=[0., 0., z]) for z in (0., 2.)]
        with patch.object(plugin, "ready_models", side_effect=AssertionError("Unexpected model probe")), \
                patch.object(plugin.subprocess, "Popen", side_effect=AssertionError("Unexpected worker")):
            for options, reason in ((dict(biomechanics=policy), "Hard angle range"),
                                    (dict(scene=goals), "Disjoint point contacts")):
                with self.assertRaisesRegex(ValueError, reason):
                    plugin.call("kimodo_generate", dict(segments=[dict(text="Move", seconds=1.)], **options))
        self.assertFalse(list((self.home/"jobs").iterdir()))
        np.savez(self.home/"inbox/a.npz", local_rot_mats=self.r, root_positions=self.p)
        report = self.run_worker(1, "motion_analyze", source="inbox/a.npz", biomechanics=policy, scene=goals)
        for key in ("biomechanics", "scene"):
            self.assertEqual(report["rlink"]["analysis"][key]["status"], "failed")

    def test_patch_windows_use_recorded_master_count_before_worker_start(self):
        name = "jobs/"+"f"*32+"/01/motion.npz"
        source = self.home/name
        source.parent.mkdir(parents=True)
        np.savez(source, local_rot_mats=self.r, root_positions=self.p)
        master = dict(type="motion.clip", role="master", fidelity="generated", frames=30, joints=77, fps=30)
        args = dict(segments=[dict(text="Move", seconds=1.)], expectedSources={name: link.sha256(source)},
                    replaceRange=dict(source=name, startFrame=4, endFrame=26))
        with patch.object(plugin, "ready_models", return_value=[plugin.DEFAULT]), \
                patch.object(link, "source_artifact", return_value=master), \
                patch.object(plugin.subprocess, "Popen", side_effect=AssertionError("Unexpected worker")):
            for group, row in (("scene", self.obstacle), ("space", self.volume)):
                for bounds in (dict(startFrame=30), dict(startFrame=29, endFrame=31)):
                    with self.assertRaisesRegex(ValueError, group+" constraint lies outside"):
                        plugin.call("kimodo_generate", dict(args, **{group: [dict(row, **bounds)]}))
        self.assertEqual(list((self.home/"jobs").iterdir()), [source.parent.parent])

    def test_combined_selection_and_outside_patch_is_preserved(self):
        bad = self.r.copy()
        twist(self.sk, bad[3:4], "leftUpperArm", 72.)
        rejected = motion(bad, self.p)
        approved = motion(self.r, self.p)
        with self.assertRaises(QualityRejected) as error:
            search(lambda seed: [rejected], None, 8, requested=self.options)
        self.assertEqual(error.exception.report["attempts"][0]["failedLimits"], [["biomechanics"]])
        args = dict(mode="per_candidate", attempts=2, maxTotalSamples=3)
        calls = []
        def sample(seed, count):
            calls.append((seed, count))
            return [rejected, approved] if count == 2 else [approved]
        batch, _, report = search(sample, args, 42, samples=2, requested=self.options)
        self.assertEqual(calls, [(42, 2), (43, 1)])
        self.assertEqual(len(batch), 2)
        self.assertEqual([r["sample"] for r in report["accepted"]], [2, 1])
        _, _, local = search(lambda seed: [rejected], None, 8, dict(startFrame=9, endFrame=18),
                             requested=self.options)
        bio_row = local["attempts"][0]["decisions"][0]["biomechanics"]
        self.assertEqual((bio_row["sourceStart"], bio_row["sourceEnd"]), (8, 19))
        invalid = dict(self.options, space=[dict(self.volume, boxMax=[.01, .01, .01])],
                       scene=[dict(self.obstacle, startFrame=30, endFrame=40)])
        with self.assertRaises(QualityRejected) as error:
            search(lambda seed: [approved], None, 3, requested=invalid)
        first = error.exception.report["attempts"][0]
        self.assertEqual(first["failedLimits"], [["scene", "space"]])
        self.assertEqual(first["decisions"][0]["sceneSummary"]["status"], "inconclusive")
        self.assertEqual(first["decisions"][0]["sceneSummary"]["issues"][0]["action"], "missing_evidence")
        self.assertTrue(first["decisions"][0]["spaceSummary"]["issues"])

    def test_worker_uses_rank_without_renumbering_or_overriding_preview(self):
        import torch
        from kimodo.exports.motion_io import complete_motion_dict
        sk, base, root = self.sk, self.r, self.p

        class Network:
            fps = 30
            skeleton = sk
            def __call__(self, texts, lengths, *, num_samples, **kwargs):
                samples = []
                for degrees in (25., 0., 75.)[:num_samples]:
                    r = base.copy()
                    twist(sk, r[15:16], "leftUpperArm", degrees)
                    result = complete_motion_dict(torch.tensor(r).float(), torch.tensor(root).float(), sk, 30)
                    samples.append({k: v.numpy() for k, v in result.items()})
                return {k: np.stack([s[k] for s in samples]) for k in samples[0]}

        self.enterContext(patch("kimodo.load_model", return_value=Network()))
        self.enterContext(patch.object(engine, "run_model", side_effect=lambda args, progress, fn: fn("cpu")))
        self.enterContext(patch.object(engine, "convert", side_effect=lambda src, out, opts: out.write_text("export")))
        result = self.run_worker(1, "kimodo_generate", samples=3, segments=[dict(text="Move", seconds=1)],
                                 quality=dict(mode="per_candidate", targetAccepted=2, attempts=1), **self.options)
        manifest = result["rlink"]
        self.assertEqual([row["candidate"] for row in manifest["ranking"]], [2, 1])
        masters = [a for a in manifest["artifacts"] if a["role"] == "master"]
        self.assertEqual([item["sample"] for item in masters], [1, 2])
        self.assertEqual(manifest["quality"]["attempts"][0]["failedLimits"][2], ["biomechanics"])
        self.assertFalse((self.home/"jobs"/result["id"]/"03").exists())
        self.assertEqual(masters[0]["spaceSummary"]["status"], "passed")
        self.assertEqual(masters[0]["sceneSummary"]["status"], "passed")
        view = plugin.call("kimodo_status", dict(id=result["id"], scope="masters"))
        self.assertEqual(view["rlink"]["ranking"], manifest["ranking"])
        for name in ("biomechanics_limits", "scene_constraints", "space_constraints"):
            self.assertIn(dict(name=name, status="passed"), view["rlink"]["checks"])
        report = self.run_worker(2, "motion_analyze", source=masters[0]["path"], **self.options)
        self.assertEqual(bio.compact(report["result"]["biomechanics"]), masters[0]["biomechanics"])
        self.assertEqual(report["result"]["status"], "passed")
        self.assertEqual(report["result"]["issues"], [])
        batch_args = dict(promptBatch={}, segments=[dict(text="Idle", seconds=1), dict(text="Turn", seconds=1)])
        independent = self.run_worker(3, "kimodo_generate", **batch_args, **self.options)
        self.assertNotIn("ranking", independent["rlink"])
        self.assertEqual(len(independent["rlink"]["quality"]["attempts"]), 1)
        self.assertEqual(len(independent["rlink"]["quality"]["attempts"][0]["decisions"]), 2)
        soft = self.run_worker(4, "kimodo_generate", samples=3, segments=[dict(text="Wave", seconds=1)],
                               biomechanics={"limits":[rule(self.metric, kind="soft", maxDegrees=10.)]})
        self.assertEqual(len(soft["timing"]["rounds"]), 1)
        self.assertGreater(soft["timing"]["analysisMs"], 0.)
        self.assertEqual(len(soft["rlink"]["ranking"]), 3)
        self.assertNotIn("quality", soft["rlink"])
        self.assertNotIn("numerical_quality", [c["name"] for c in soft["rlink"]["checks"]])
        self.assertNotIn("biomechanics_limits", [c["name"] for c in soft["rlink"]["checks"]])
        soft_prompts = self.run_worker(5, "kimodo_generate", **batch_args, biomechanics={})
        self.assertEqual(len(soft_prompts["timing"]["rounds"]), 2)
        self.assertNotIn("quality", soft_prompts["rlink"])
        self.assertNotIn("ranking", soft_prompts["rlink"])
        self.assertEqual(soft_prompts["result"]["candidates"][0]["biomechanics"]["status"], "measured")

    def test_analysis_reuses_fk_and_separates_published_limits(self):
        import motion_quality
        source = "inbox/body.npz"
        twist(self.sk, self.r[15:16], "leftUpperArm", 64.)
        np.savez(self.home/source, local_rot_mats=self.r, root_positions=self.p)
        with patch.object(motion_quality, "pose_tracks", wraps=motion_quality.pose_tracks) as fk:
            report = motion_quality.analyze(self.home, dict(source=source, **self.options), lambda _: None,
                                             persist=False, probe=lambda data, sk, rate: {"frames":len(data["posed_joints"])})
            self.assertEqual(fk.call_count, 1)
        self.assertFalse((self.home/"analysis.json").exists())
        self.assertEqual(report["measurements"]["frames"], 30)
        self.assertEqual((report["status"], report["numericStatus"]), ("failed", "measured"))
        edit = self.run_worker(1, "motion_compose", clips=[dict(source=source)],
                               blender=False, unreal=False, **self.options)
        master = next(a for a in edit["rlink"]["artifacts"] if a["role"] == "master")
        self.assertEqual(master["biomechanics"]["status"], "failed")
        self.assertEqual(master["space"]["status"], "passed")
        self.assertIn(dict(name="biomechanics_limits", status="failed"), edit["rlink"]["checks"])
        self.assertEqual(self.options["biomechanics"], edit["rlink"]["settings"]["biomechanics"])
        self.assertNotIn("angles", master["biomechanics"])
        self.assertIn("angles", edit["result"]["biomechanics"])


class LocalCorrections(unittest.TestCase):
    def setUp(self):
        self.sk, self.r, self.p = pose(77)
        self.metric = "leftUpperArmTwist"
        self.rule = rule(self.metric, maxDegrees=20.)
        self.args = dict(biomechanics=dict(limits=[self.rule]), repairBiomechanics=True)

    def test_angle_bound_improves_only_explicit_out_of_range_frames(self):
        twist(self.sk, self.r[12:17], "leftUpperArm", 23.)
        expected = self.r.copy()
        corrected, report = bio.repair_angles(self.r, self.p, self.sk, self.args)
        self.assertEqual((report["status"], report["affectedFrames"]), ("applied", 5), report)
        self.assertLessEqual(report["maxRotationDegrees"], 5.)
        self.assertLessEqual(report["maxDisplacementMetres"], .08)
        self.assertEqual((report["violationsBefore"], report["violationsAfter"]), (5, 0))
        np.testing.assert_array_equal(self.r, expected)
        np.testing.assert_array_equal(self.r[:12], corrected[:12])
        np.testing.assert_array_equal(self.r[17:], corrected[17:])
        np.testing.assert_array_equal(self.r[:, 0], corrected[:, 0])
        final, _ = evaluate(self.sk, corrected, self.p, [self.rule])
        self.assertEqual(final["status"], "passed")

    def test_elbow_correction_uses_physical_segment_flexion(self):
        joint = bio._references(self.sk)["rightForearm"][0]
        self.r[15, joint] = Rotation.from_euler("z", 32., degrees=True).as_matrix()
        elbow = rule("rightElbowFlexion", maxDegrees=29.)
        args = dict(biomechanics=dict(limits=[elbow]), repairBiomechanics=True)
        result, row = bio.repair_angles(self.r, self.p, self.sk, args)
        self.assertEqual(row["status"], "applied", row)
        final, _ = evaluate(self.sk, result, self.p, [elbow])
        self.assertEqual(final["status"], "passed")

    def test_huge_request_is_partial_and_no_style_edit_is_implicit(self):
        twist(self.sk, self.r[15:16], "leftUpperArm", 65.)
        result, report = bio.repair_angles(self.r, self.p, self.sk, self.args)
        self.assertEqual((report["status"], report["violationsAfter"]), ("applied", 1))
        self.assertLessEqual(report["maxRotationDegrees"], 5.)
        final, _ = evaluate(self.sk, result, self.p, [self.rule])
        self.assertFalse(final["eligible"])
        soft = dict(self.args, biomechanics=dict(limits=[dict(self.rule, kind="soft")]))
        candidate, row = bio.repair_angles(self.r, self.p, self.sk, soft)
        np.testing.assert_array_equal(candidate, self.r)
        self.assertEqual(row["status"], "unchanged")

    def test_anchors_scene_space_support_and_loop_are_protected(self):
        twist(self.sk, self.r[15:16], "leftUpperArm", 23.)
        for extra in (dict(scene=[dict(startFrame=14, endFrame=16)]),
                      dict(space=[dict(startFrame=14, endFrame=17)]),
                      dict(targets=[dict(joint="left-hand", frame=15)])):
            edited, report = bio.repair_angles(self.r, self.p, self.sk, dict(self.args, **extra))
            self.assertEqual(report["status"], "unchanged")
            np.testing.assert_array_equal(edited, self.r)
        twist(self.sk, self.r, "leftUpperArm", 23.)
        edited, _ = bio.repair_angles(self.r, self.p, self.sk, dict(self.args, loopMode="travel"))
        np.testing.assert_array_equal(edited[[0,1,-2,-1]], self.r[[0,1,-2,-1]])
        twist(self.sk, self.r, "leftThigh", 23.)
        lower = dict(self.args, biomechanics=dict(limits=[rule("leftThighTwist", maxDegrees=20.)]))
        edited, report = bio.repair_angles(self.r, self.p, self.sk, lower, support=np.ones((31,4), dtype=bool))
        np.testing.assert_array_equal(edited, self.r)

    def test_speed_guard_never_changes_a_continuous_pan(self):
        spike = rule("leftUpperArmTwist", maxSpeedDegreesPerSecond=90.)
        args = dict(self.args, biomechanics=dict(limits=[spike]))
        twist(self.sk, self.r[15:16], "leftUpperArm", 6.)
        result, report = bio.repair_angles(self.r, self.p, self.sk, args)
        self.assertEqual(report["violationsAfter"], 0)
        self.assertEqual(report["affectedFrames"], 1)
        twist(self.sk, self.r, "leftUpperArm", np.arange(31)*4.)
        original, report = bio.repair_angles(self.r, self.p, self.sk, args)
        np.testing.assert_array_equal(original, self.r)
        self.assertEqual(report["status"], "unchanged")

    def test_edit_is_explicit_and_reports_actual_recheck(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            self.enterContext(patch.object(plugin, "HOME", home))
            self.enterContext(patch.object(engine, "HOME", home))
            (home/"inbox").mkdir()
            twist(self.sk, self.r[15:16], "leftUpperArm", 23.)
            source = "inbox/pose.npz"
            np.savez(home/source, local_rot_mats=self.r, root_positions=self.p)
            digest = link.sha256(home/source)
            for index, repair in enumerate((False, True)):
                job = home/"jobs"/f"{index+1:032x}"
                job.mkdir(parents=True)
                args = dict(self.args, source=source, loopMode="travel", repairBiomechanics=repair,
                            unreal=False, blender=False)
                validate(args, plugin.TOOLS["motion_loop"]["inputSchema"])
                plugin.save(job/"request.json", dict(name="motion_loop", args=args, expectedSources={source:digest}))
                engine.work(job)
                status = plugin.call("kimodo_status", dict(id=job.name))
                self.assertEqual(status["state"], "done", status.get("error"))
                master = next(item for item in status["rlink"]["artifacts"] if item["role"] == "master")
                evidence = master["biomechanics"]
                self.assertEqual(evidence["eligible"], repair)
                self.assertEqual("repair" in evidence, repair)
                self.assertLess(master["loop"]["after"]["angularVelocityGapDegreesPerSecond"], .005)
                self.assertEqual(link.sha256(home/source), digest)
                with np.load(home/master["path"], allow_pickle=False) as actual:
                    measured = bio.evaluate(actual, self.sk, 30, self.args["biomechanics"])
                self.assertEqual({k:v for k,v in evidence.items() if k != "repair"}, measured)


if __name__ == "__main__":
    unittest.main()
