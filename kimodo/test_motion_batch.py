"""Bounded quality search, support intervals and accepted-sample identity."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import engine
import motion_hyperlink as link
import plugin
from motion_quality import assess, leap_warning, leaps, motion_profile, quality_policy
from motion_revise import QualityRejected, measure, search


def candidate(delta, n=31):
    values = np.zeros((n, 3))
    values[1:, 0] = delta
    return dict(root_positions=values, local_rot_mats=np.tile(np.eye(3), (n, 22, 1, 1)))


def foot_motion():
    return dict(candidate(0), posed_joints=np.zeros((31, 22, 3)), foot_contacts=np.ones((31, 4)))


class MotionQuality(unittest.TestCase):
    def test_absent_brief_and_missing_contacts_do_not_pass_a_slip_limit(self):
        missing = candidate(.001)
        self.assertEqual(measure(missing)["contactEvidence"]["status"], "unavailable")
        profile = motion_profile(missing, None, 30)
        self.assertEqual(profile["startSupport"], "unknown")
        self.assertIsNone(profile["turnDegrees"])
        thresholds = dict(maxContactStepMetres=.01)
        for count, expected in ((0, "no_support"), (1, "sparse"), (2, "sparse"), (3, "sparse"), (4, "estimated")):
            with self.subTest(count=count):
                clip = foot_motion()
                clip["foot_contacts"][count:] = 0.
                metric = measure(clip)
                evidence = metric["contactEvidence"]
                self.assertEqual(evidence["status"], expected)
                self.assertEqual(evidence["supportedFrames"], count)
                self.assertEqual(evidence["longestRunFrames"], count)
                self.assertAlmostEqual(evidence["coverage"], count/31)
                if expected == "estimated":
                    self.assertEqual(assess(metric, thresholds, [])["status"], "passed")
                else:
                    self.assertEqual(assess(metric, thresholds, [])["status"], "inconclusive")
                    with self.assertRaises(QualityRejected):
                        search(lambda _: [clip], thresholds, 42)

    def test_config_fingerprint_is_technical_only_and_tracks_actual_device(self):
        meta = dict(model=plugin.DEFAULT, diffusion_steps=30, texts=["private prompt"])
        draft = dict(meta=meta, tracks=[dict(type="root2d", frame_indices=[0], smooth_root_2d=[[1., 2.]])],
                     fps=30, segmentFrames=[30], device="cpu")
        payload = dict(segments=[dict(text="private prompt", seconds=1)], constraintFile="inbox/private.json")
        cpu = engine.generation_config(draft, payload)
        self.assertNotIn("private", json.dumps(cpu))
        self.assertEqual(cpu["modelRevision"], plugin.LOCK["nvidia/"+plugin.DEFAULT]["rev"])
        self.assertEqual(cpu, engine.generation_config(draft, dict(payload, segments=[], constraintFile="other")))
        cuda = engine.generation_config(dict(draft, device="cuda", compute=dict(encoder="cpu")), payload)
        self.assertNotEqual(link.delivery_digest(cpu), link.delivery_digest(cuda))
        self.assertNotEqual(link.delivery_digest(cpu), link.delivery_digest(engine.generation_config(
            draft, dict(payload, heading=1.))))
        self.assertNotEqual(link.delivery_digest(cpu), link.delivery_digest(engine.generation_config(
            dict(draft, tracks=[]), payload)))

    def test_a_path_over_two_segments_has_a_key_where_each_segment_ends(self):
        def path(frames, places, **more):
            return dict(type="root2d", frame_indices=frames, smooth_root_2d=places, **more)
        keys = path([0, 45, 90, 135, 179], [[0, 0], [0, 1.95], [0, 3.9], [0, 5.85], [0, 7.8]])
        added, = engine.boundary_keys([keys], [90, 90])
        self.assertEqual((added["type"], added["frame_indices"]), ("root2d", [89]))
        np.testing.assert_allclose(added["smooth_root_2d"], [[0, 3.9*89/90]], atol=.01)
        added, = engine.boundary_keys([path([0, 60, 120, 179], [[0, 0], [0, 2.4], [1.2, 4.4], [2, 5]])], [60, 60, 60])
        self.assertEqual(added["frame_indices"], [59, 119])
        # A key at the end, no later key, or one segment need nothing.
        for tracks, frames in (([path([0, 89, 179], [[0, 0], [0, 4], [0, 8]])], [90, 90]), ([path([0, 40], [[0, 0], [0, 2]])], [90, 90]),
                               ([keys], [180]), ([], [90, 90])):
            self.assertEqual(engine.boundary_keys(tracks, frames), [])
        for kind in ("fullbody", "left-hand", "right-foot"):
            pins = dict(type=kind, frame_indices=[100], root_positions=[[1., .9, 3.]])
            added, = engine.boundary_keys([pins], [90, 90])
            np.testing.assert_allclose(added["smooth_root_2d"], [[.89, 2.67]], atol=1e-3)
            # Far ahead the text decides how the body gets there.
            self.assertEqual(engine.boundary_keys([dict(pins, frame_indices=[179])], [90, 90]), [])
        # Out and back is no order to stand still.
        self.assertEqual(engine.boundary_keys([path([0, 179], [[0, 0], [0, .1]])], [90, 90]), [])

    def test_a_teleport_is_told_and_a_sprint_is_not(self):
        p = np.zeros((40, 3))
        p[:, 2] = np.arange(40)*.28
        self.assertEqual((leaps(p, 30), leap_warning(p, 30, "")), ([], []))
        p[20:] += [0, 0, 3.8]
        row, = leaps(p, 30, 100)
        self.assertEqual((row["metric"], row["frames"], row["action"]), ("rootLeapMetres", [119, 121], "review_root"))
        self.assertAlmostEqual(row["value"], 4.08)
        self.assertIn("4.08 m in one frame, in frames 19 to 20", leap_warning(p, 30, "")[0])
        # Twice the speed, still steady. Review the rate without failing the clip.
        self.assertEqual(leaps(p[:20], 60), [])
        self.assertIn("16.80 m/s", leap_warning(p[:20], 60, "")[0])

    def test_a_generated_teleport_is_in_the_result(self):
        r = np.tile(np.eye(3), (40, 77, 1, 1))
        from compose import derive, skeleton
        import torch
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for jump in (0., 3.8):
            p = np.tile([0., .95, 0.], (40, 1))
            p[20:, 2] += jump
            single = {k: v.numpy() for k, v in derive(r, p, skeleton(77), 0., torch.float32).items()}
            draft = dict(batch=[single], quality=None, original=None, tracks=[], segmentFrames=[40], fps=30, device="cpu",
                         meta=dict(model=plugin.DEFAULT, seed=1, diffusion_steps=1, num_samples=1, texts=["walk"]),
                         boundaryKeys=dict(type="root2d", frame_indices=[19], smooth_root_2d=[[0., 0.]]))
            job = folder/str(jump)
            job.mkdir()
            with patch.object(engine, "convert"):
                result = engine._publish_generated(job, draft, dict(segments=[]))
            self.assertEqual(result["boundaryKeys"]["frame_indices"], [19])
            if jump:
                self.assertIn("Candidate 1: The character teleports", result["warnings"][0])
            else:
                self.assertNotIn("warnings", result)

    def test_slow_slide_fails_drift_not_step(self):
        clip = foot_motion()
        clip["posed_joints"][:, 7, 0] = np.arange(31) * .003
        before = measure(clip)
        self.assertAlmostEqual(before["maxContactStepMetres"], .003)
        self.assertAlmostEqual(before["maxContactDriftMetres"], .09)
        self.assertEqual((before["driftChannel"], before["driftPeakFrame"]), (0, 30))
        self.assertEqual(before["driftWindow"], [0, 31])
        with self.assertRaises(QualityRejected) as error:
            search(lambda _: [clip], dict(maxContactStepMetres=.005, maxContactDriftMetres=.03), 42)
        self.assertEqual(error.exception.report["attempts"][0]["failedLimits"], [["maxContactDriftMetres"]])

    def test_separate_foot_contacts_do_not_add_an_airborne_gap(self):
        clip = foot_motion()
        clip["foot_contacts"][10:16] = 0.
        clip["posed_joints"][10:, 7, 0] = 2.
        report = measure(clip)
        self.assertAlmostEqual(report["maxContactDriftMetres"], 0.)
        self.assertEqual(report["supportRuns"], 8)
        self.assertIsNone(report["maxPenetrationMetres"])
        clip["posed_joints"][22, 7, 0] += .2
        clip["posed_joints"][20, 8, 1] -= .06
        report = measure(clip, ground=0.)
        self.assertEqual(report["driftWindow"], [16, 31])
        self.assertAlmostEqual(report["maxContactPathMetres"], .4)
        self.assertAlmostEqual(report["maxContactNetMetres"], 0.)
        self.assertAlmostEqual(report["maxPenetrationMetres"], .06)
        self.assertEqual(report["penetrationFrame"], 20)
        self.assertEqual(report["penetrationRuns"], [dict(firstFrame=20, lastFrame=20, depthMetres=.06)])
        with self.assertRaisesRegex(ValueError, "groundMetres"):
            quality_policy(dict(maxPenetrationMetres=.01), 1)

    def test_only_missing_candidates_are_generated(self):
        seen = []
        def render(seed, size):
            seen.append((seed, size))
            return [candidate(step) for step in ([.01, .02, .03, .20] if size == 4 else [.04])]
        options = dict(mode="per_candidate", maxRootStepMetres=.05, attempts=3)
        batch, seed, report = search(render, options, 42, samples=4)
        self.assertEqual((seed, seen), (42, [(42, 4), (43, 1)]))
        self.assertEqual(report["totalSamples"], 5)
        self.assertEqual(report["acceptedCount"], 4)
        self.assertEqual([r["seed"] for r in report["accepted"]], [42, 42, 42, 43])
        self.assertEqual([r["sample"] for r in report["accepted"]], [1, 2, 3, 1])
        self.assertEqual([r["root_positions"][1, 0] for r in batch], [.01, .02, .03, .04])
        seen.clear()
        batch, _, report = search(render, dict(options, targetAccepted=3), 42, samples=4)
        self.assertEqual(len(batch), 3)
        self.assertEqual(seen, [(42, 4)])
        self.assertTrue(report["passed"])
        with self.assertRaises(QualityRejected) as strict:
            search(lambda s: render(s, 4), dict(maxRootStepMetres=.05, attempts=3), 42, samples=4)
        self.assertEqual(strict.exception.report["acceptedCount"], 0)
        self.assertEqual(strict.exception.report["totalSamples"], 12)

    def test_budget_preflight_and_partial_results(self):
        options = dict(mode="per_candidate", maxRootStepMetres=.05, attempts=3)
        def render(seed, size):
            return [candidate(.01), candidate(.3)] if size == 2 else [candidate(.4)]
        for invalid in (dict(targetAccepted=7), dict(maxTotalSamples=1), dict(maxSeconds=0),
                        dict(mode="strict", targetAccepted=2), dict(maxRootStepMetres=float("inf"))):
            with self.assertRaises(ValueError):
                search(render, dict(options, **invalid), 42, samples=2)
        for limit, expected in ((dict(maxTotalSamples=3), "sample_budget"),
                                (dict(attempts=1), "attempt_budget")):
            batch, _, report = search(render, dict(options, **limit), 42, samples=2)
            self.assertFalse(report["passed"])
            self.assertEqual((len(batch), report["stopReason"]), (1, expected))
        with patch("time.monotonic", side_effect=[100, 103, 103]):
            _, _, report = search(render, dict(options, maxSeconds=1), 42, samples=2)
            self.assertEqual((report["totalSamples"], report["stopReason"]), (2, "time_budget"))

    def test_partial_publish_and_recheck(self):
        # Stub only the inference network and BVH converter. Real worker dispatch, NPZ export,
        # sample provenance, validation, delivery checksum and later rechecks all run.
        import compose
        from kimodo.exports.motion_io import complete_motion_dict
        import torch
        class Network:
            fps = 30
            skeleton = compose.skeleton(77)
            def __call__(self, texts, lengths, *, num_samples, **kwargs):
                self_test.assertEqual(num_samples, 2)
                samples = []
                for step in (.5, .01):
                    p = torch.tensor([[0., 1., 0.]]).repeat(30, 1)
                    p[1:, 0] = step
                    motion = complete_motion_dict(torch.eye(3).repeat(30, 77, 1, 1), p, self.skeleton, 30)
                    samples.append({k: v.numpy() for k, v in motion.items()})
                return {k: np.stack([s[k] for s in samples]) for k in samples[0]}
        self_test = self
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            job = root / "jobs" / ("a"*32)
            job.mkdir(parents=True)
            args = dict(segments=[dict(text="Walk", seconds=1)], samples=2, review=True, reviewCandidate=2,
                        quality=dict(mode="per_candidate", attempts=1, maxRootStepMetres=.05))
            plugin.save(job / "request.json", dict(name="kimodo_generate", args=args, expectedSources={}))
            with patch.object(plugin, "HOME", root), patch.object(engine, "HOME", root), \
                    patch("kimodo.load_model", return_value=Network()), \
                    patch.object(engine, "run_model", side_effect=lambda args, progress, fn: fn("cpu")), \
                    patch.object(engine, "convert", side_effect=lambda src, out, options: out.write_text("test")):
                engine.work(job)
                status = plugin.call("kimodo_status", dict(id=job.name))
                self.assertEqual(status["state"], "partial", status)
                self.assertEqual(status["code"], "motion.partial")
                clock = status["timing"]
                self.assertIsNone(clock["firstPreviewMs"])
                self.assertEqual(clock["previewMs"], 0.)
                self.assertEqual(len(clock["rounds"]), 1)
                self.assertEqual(clock["rounds"][0]["samples"], 2)
                self.assertGreater(clock["inferenceMs"], 0.)
                self.assertGreater(clock["exportMs"], 0.)
                self.assertEqual(status["result"]["reviewUnavailable"]["candidate"], 2)
                checks = {c["name"]: c["status"] for c in status["rlink"]["checks"]}
                self.assertEqual(checks["numerical_quality"], "partial")
                self.assertEqual(checks["preview_unavailable"], "not_verified")
                masters = [a for a in status["rlink"]["artifacts"] if a["role"] == "master"]
                self.assertEqual(len(masters), 1)
                self.assertEqual((masters[0]["candidate"], masters[0]["sample"]), (1, 2))
                meta = plugin.read(job / "01/meta.json")
                self.assertEqual(meta["sample"], 2)
                config = meta["generationConfig"]
                self.assertEqual(config["sample"], 2)
                self.assertEqual(config["batchSize"], 2)
                self.assertEqual(meta["profile"], masters[0]["profile"])
                self.assertEqual(masters[0]["generationFingerprint"], link.delivery_digest(config))
                self.assertEqual(masters[0]["generationFingerprint"], status["result"]["candidates"][0]["generationFingerprint"])
                self.assertEqual(masters[0]["metrics"]["contactEvidence"]["source"], "model_output")
                self.assertEqual(link.source_fidelity(root, masters[0]["path"], masters[0]["sha256"]), "generated")
                self.assertFalse((job / "02").exists())
                (job / "01/meta.json").write_text("unreadable")
                self.assertEqual(plugin.call("kimodo_status", dict(id=job.name))["state"], "failed")
                view = plugin.call("kimodo_status", dict(id=job.name, scope="masters"))
                self.assertEqual((view["state"], view["code"]), ("partial", "motion.partial"))
                self.assertEqual(view["rlink"]["artifacts"], masters)
                self.assertEqual(view["rlink"]["quality"], status["rlink"]["quality"])
                (job / "01/motion.npz").write_bytes(b"changed")
                self.assertEqual(plugin.call("kimodo_status", dict(id=job.name))["code"], "motion.artifact_changed")
                self.assertEqual(plugin.call("kimodo_status", dict(id=job.name, scope="masters"))["state"], "failed")


if __name__ == "__main__":
    unittest.main()
