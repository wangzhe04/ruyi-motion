"""Candidate identity, seam evidence and proxy coverage. CPU-only isolated fixtures."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import engine
import motion_hyperlink as link
import plugin
from motion_revise import measure


def clip(n=31):
    return dict(root_positions=np.zeros((n, 3)), local_rot_mats=np.tile(np.eye(3), (n, 22, 1, 1)),
                posed_joints=np.zeros((n, 22, 3)), foot_contacts=np.ones((n, 4)))


class EvidenceTests(unittest.TestCase):
    def test_all_registered_skeletons(self):
        import compose
        import torch
        from kimodo.exports.motion_io import complete_motion_dict
        for count in (22, 30, 34, 77):
            with self.subTest(joints=count):
                sk = compose.skeleton(count)
                values = complete_motion_dict(torch.eye(3).repeat(12, count, 1, 1),
                                              torch.tensor([[0., 1., 0.]]).repeat(12, 1), sk, 30)
                data = {k: v.numpy() for k, v in values.items()}
                self.assertEqual(data["foot_contacts"].shape, (12, 4))
                result = measure(data)
                self.assertEqual(result["peakRotationDegrees"], 0)
                self.assertLessEqual(result["contactPairs"], 11)
                self.assertLessEqual(result["contactChannelPairs"], 44)

    def test_measured_values_are_bounded(self):
        for key, value in (("posed_joints", np.inf), ("root_positions", 1e308), ("foot_contacts", np.nan)):
            data = clip()
            data[key][:] = value
            with self.assertRaises(ValueError):
                measure(data)

    def test_statistics_describe_frames_and_channels(self):
        sk = SimpleNamespace(left_foot_joint_idx=[0, 1], right_foot_joint_idx=[2, 3])
        data = clip()
        data["posed_joints"][15:, 3, 0] = .04
        data["root_positions"][12:, 1] = 1.
        data["local_rot_mats"][22:, 8] = np.diag([-1, -1, 1])
        for channels in (4, 6):
            data["foot_contacts"] = np.ones((31, channels))
            with patch("compose.skeleton", return_value=sk):
                result = measure(data)
            self.assertEqual(result["contactPairs"], 30)
            self.assertEqual(result["contactChannelPairs"], 120)
            self.assertEqual(result["contactPeakPair"], [14, 15])
            self.assertEqual(result["rotationPeakPair"], [21, 22])
            self.assertEqual(result["peakPair"], [11, 12])
            seam = dict(startFrame=0, frames=31, contactCorrectionMetres=0.)
            report = link.seam_evidence(data, sk, [seam])[0]
            for key, value in result.items():
                if key == "contactEvidence":
                    self.assertEqual(value["source"], "model_output")
                    value = dict(value, source="fk_velocity_height")
                self.assertEqual(report[key], value)
            short = link.seam_evidence(data, sk, [dict(seam, startFrame=10, frames=18)])[0]
            self.assertEqual(short["contactPeakPair"], [14, 15])
            self.assertEqual(short["rotationPeakPair"], [21, 22])
            self.assertEqual(short["contactPairs"], 17)

    def test_unknown_contact(self):
        data = clip()
        data["foot_contacts"][:] = 0
        result = measure(data)
        self.assertEqual(result["contactPairs"], 0)
        self.assertEqual(result["contactChannelPairs"], 0)
        self.assertIsNone(result["maxContactStepMetres"])
        self.assertIsNone(result["contactPeakPair"])
        data["foot_contacts"] = np.ones((30, 4))
        with self.assertRaisesRegex(ValueError, "contact tracks"):
            measure(data)

    def test_requested_preview_validation(self):
        request = dict(segments=[dict(text="Wave.", seconds=1)], reviewCandidate=2)
        for payload in (request, dict(request, review=True), dict(request, samples=2, review=False)):
            with self.assertRaisesRegex(ValueError, "reviewCandidate"):
                plugin.call("kimodo_generate", payload)

    def test_candidate_manifest_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            job = root / "jobs" / ("1" * 32)
            args = dict(samples=2, review=True, reviewCandidate=2)
            result = dict(model=plugin.DEFAULT, samples=2, frames=31, fps=30, candidates=[])
            for i in (1, 2):
                folder = job / f"{i:02d}"
                folder.mkdir(parents=True)
                data = clip()
                data["root_positions"][:, 1] = i
                np.savez(folder / "motion.npz", **data)
                for filename in ("meta.json", "constraints.json", "motion_soma-bvh.bvh"):
                    (folder / filename).write_bytes(b"fixture")
                result["candidates"].append(dict(candidate=i, seed=37, batch=1, sample=i, batchSize=2,
                                                 metrics=measure(data)))
            digest = link.sha256(job / "02/motion.npz")
            review = dict(sourceSha256=digest, sourceStart=0, sourceEnd=31, frameAligned=True,
                          sourceFps=30, frameCount=31, fps=30)
            result["review"] = review
            def write_review(ident):
                folder = root / "motions" / ident
                folder.mkdir(parents=True)
                for file in ("motion.json", "animation.blend", "review.mp4", "sheet.png", "report.json"):
                    (folder / file).write_bytes(b"fixture")
            write_review(job.name)
            manifest = link.describe(job, "kimodo_generate", args, result, {})
            masters = [a for a in manifest["artifacts"] if a["role"] == "master"]
            self.assertEqual([a["sample"] for a in masters], [1, 2])
            self.assertNotEqual(masters[0]["sha256"], digest)
            self.assertEqual(masters[1]["sha256"], digest)
            self.assertIn("metrics", masters[1])
            for item in (a for a in manifest["artifacts"] if a["role"] in ("preview", "proxy")):
                self.assertEqual((item["candidate"], item["sourceSha256"]), (2, digest))
                self.assertEqual((item["sourceStart"], item["sourceEnd"]), (0, 31))
            wrong = dict(args, reviewCandidate=1)
            with self.assertRaisesRegex(ValueError, "Preview source"):
                link.describe(job, "kimodo_generate", wrong, result, {})
            status = dict(id=job.name, state="done", rlink=manifest)
            plugin.save(job / "status.json", status)
            plugin.save(job / "delivery.json", dict(sha256=link.delivery_digest(status)))
            replay = root / "jobs" / ("2" * 32)
            replay.mkdir()
            write_review(replay.name)
            name = masters[1]["path"]
            separate = link.describe(replay, "kimodo_review", dict(source=name), review, {name: digest})
            self.assertIn("sheet.png", [Path(a["path"]).name for a in separate["artifacts"]])
            preview = next(a for a in separate["artifacts"] if a["path"].endswith("review.mp4"))
            self.assertEqual((preview["candidate"], preview["sourceSha256"]), (2, digest))

    def test_resampled_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            job = root / "jobs" / ("3" * 32)
            job.mkdir(parents=True)
            source = root / "source.npz"
            np.savez(source, **clip())
            def worker(*args, input, **kwargs):
                import json
                folder = Path(json.loads(input)["directory"])
                plugin.save(folder / "report.json", {"summary": dict(frameCount=12, fps=24)})
                for name in ("motion.json", "review.mp4", "sheet.png", "animation.blend"):
                    (folder / name).write_bytes(b"fixture")
                return SimpleNamespace(returncode=0)
            with patch.object(engine, "HOME", root), patch.object(engine.subprocess, "run", side_effect=worker):
                summary = engine.review(job, source, dict(start=.5, seconds=.5, fps=24))
            self.assertEqual(summary["sourceSha256"], link.sha256(source))
            self.assertFalse(summary["frameAligned"])
            self.assertEqual((summary["sourceStart"], summary["sourceEnd"]), (15, 30))

    def test_long_window_keeps_original_hash_and_fractional_samples(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            job = root / "jobs" / ("4"*32)
            job.mkdir(parents=True)
            source = root / "source.npz"
            positions = np.zeros((9600, 22, 3), dtype=np.float32)
            positions[:, 0, 0] = np.arange(len(positions))
            np.savez(source, posed_joints=positions)
            digest = link.sha256(source)
            def renderer(*args, input, **kwargs):
                folder = Path(json.loads(input)["directory"])
                options = plugin.read(folder / "request.json")
                with np.load(folder / options["source"], allow_pickle=False) as staged:
                    xyz = staged["posed_joints"]
                self.assertLess(len(xyz), 20)
                offset = float(xyz[0, 0, 0])
                self.assertAlmostEqual(offset+options["start"]*30, 3615.45)
                self.assertGreaterEqual(float(xyz[-1, 0, 0]), 3630.)
                plugin.save(folder / "report.json", dict(summary=dict(frameCount=12, fps=24)))
                for name in ("motion.json", "review.mp4", "sheet.png", "animation.blend"):
                    (folder / name).write_bytes(b"fixture")
                return SimpleNamespace(returncode=0)
            with patch.object(engine, "HOME", root), patch.object(engine.subprocess, "run", side_effect=renderer) as proc:
                summary = engine.review(job, source, dict(start=120.515, seconds=.5, fps=24))
                self.assertEqual(summary["sourceSha256"], digest)
                self.assertEqual(link.sha256(source), digest)
                self.assertFalse(summary["frameAligned"])
                self.assertEqual((summary["sourceStart"], summary["sourceEnd"]), (3615, 3631))
                with self.assertRaisesRegex(ValueError, "past the end"):
                    engine.review(job, source, dict(start=320., seconds=.3))
                proc.assert_called_once()


if __name__ == "__main__":
    unittest.main()
