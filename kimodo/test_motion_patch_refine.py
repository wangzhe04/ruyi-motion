"""Bounded boundary corrections on a tiny synthetic native arm. No model or editor needed."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import refine_motion_patch as arm


def key(scene, frame, angle):
    channel = scene["channels"]["RightHand"]
    channel["frameHashes"][frame] = ("b" if angle else "a")*64
    channel["all"] = "c"*64
    sample = scene["samples"][frame]
    rotation = Rotation.from_euler("y", angle, degrees=True)
    sample["rotations"][3] = sample["armWorld"]["RightHand"] = rotation.as_quat().tolist()
    sample["points"][-1] = rotation.apply([-.053, 0., 0.]).tolist()


def fixture():
    names = [*arm.ARM, "Hips", *[str(i) for i in range(16)]]
    spec = dict(bodyPart="right-arm", frames=32, startFrame=5, endFrame=26, blendFrames=4, strength=.8)
    sample = dict(points=[[0., 0., 0.] for _ in range(21)]+[[-.053, 0., 0.]],
                  rotations=[[0., 0., 0., 1.] for _ in names], armWorld={j: [0., 0., 0., 1.] for j in arm.ARM})
    channels = {name: dict(all="a"*64, protected="d"*64, interpolation=1, frameHashes=["a"*64]*32)
                for name in names + ["RootPosition"]}
    source = dict(names=names, channels=channels, samples=[deepcopy(sample) for _ in range(32)])
    edited = deepcopy(source)
    key(edited, 6, 4.)
    key(edited, 15, 28.)
    key(edited, 24, -4.)
    corrected = deepcopy(edited)
    key(corrected, 6, 0.)
    key(corrected, 24, 0.)
    return dict(engine="test", Original=source, Patched=edited, Adjusted=corrected), spec


class ArmRefinement(unittest.TestCase):
    def setUp(self):
        self.trace, self.spec = fixture()

    def plans(self):
        return [arm.plan(self.trace, self.spec, direction, 0) for direction in (1, -1)]

    def test_two_disjoint_fades_keep_interior_and_restore_both_keys(self):
        edges = self.plans()
        self.assertEqual([item["status"] for item in edges], ["proposed", "proposed"])
        self.assertEqual([item["adjacentFrame"] for item in edges], [6, 24])
        proof = arm.compare(self.trace, self.spec, edges)
        self.assertEqual(proof["changedKeys"], {"RightHand": [6, 24]})
        self.assertEqual(proof["beforePeakLocalRotation"], proof["afterPeakLocalRotation"])
        self.assertEqual(proof["beforePeakLocalRotation"]["frame"], 15)
        self.assertEqual([item["conflicts"] for item in proof["edges"]], [[], []])

    def test_window_must_have_context_and_no_coupled_edge_changes(self):
        for bad in (dict(blendFrames=2), dict(blendFrames=13), dict(endFrame=14)):
            edge = arm.plan(self.trace, dict(self.spec, **bad), 1, 0)
            self.assertEqual(edge["reason"], "insufficient_window")
        for bad, direction in ((dict(startFrame=0), 1), (dict(endFrame=32), -1)):
            edge = arm.plan(self.trace, dict(self.spec, **bad), direction, 0)
            self.assertEqual(edge["reason"], "missing_context")
        key(self.trace["Patched"], 6, 0.)
        self.assertEqual(self.plans()[0]["reason"], "already_preserved")

    def test_forced_interval_or_correction_limits_precede_solver(self):
        with patch.object(arm.Fade, "solve", side_effect=AssertionError("Unnecessary solver")):
            key(self.trace["Original"], 6, 8.)
            self.trace["Original"]["channels"]["RightHand"]["frameHashes"][6] = "f"*64
            edge = arm.plan(self.trace, self.spec, 1, 80)
            self.assertEqual(edge["reason"], "forced_peak")
            self.assertIn("worldAngularSpeed", edge["conflicts"])
            key(self.trace["Patched"], 24, 7.)
            self.assertEqual(arm.plan(self.trace, self.spec, -1, 80)["reason"], "forced_displacement")

    def test_finite_search_is_opt_in_and_keeps_limits(self):
        with patch.object(arm.Fade, "curves", return_value=None), patch.object(arm.Fade, "solve") as solver:
            self.assertEqual(arm.plan(self.trace, self.spec, -1, 0)["reason"], "no_safe_curve")
            solver.assert_not_called()
            solver.return_value = None, 2
            result = arm.plan(self.trace, self.spec, -1, 2)
            self.assertEqual((result["reason"], result["iterations"]), ("search_budget", 2))
            solver.assert_called_once_with(2)
        edge = self.plans()[0]
        case = arm.Fade(*(arm.native(self.trace[name], arm.indices(edge, 4)) for name in arm.NAMES))
        weights, used = case.solve(4)
        self.assertLessEqual(used, 4)
        self.assertIsNotNone(weights)
        self.assertTrue(np.all(arm.peaks(case.trial(weights[None])) <= case.limits))

    def test_each_peak_and_incomplete_evidence_fail_closed(self):
        base = np.arange(10, dtype=float)
        for i, name in enumerate(arm.METRICS):
            altered = base.copy()
            altered[i] = np.nextafter(altered[i], np.inf)
            self.assertEqual(arm.exceeds(base, altered), [name])
        for bad in (np.ones(9), np.full(10, np.nan)):
            with self.assertRaises(ValueError):
                arm.exceeds(base, bad)
        edge = self.plans()[0]
        key(self.trace["Adjusted"], 7, -5.)
        self.assertIn("palmSpeed", arm.compare_edge(self.trace, edge, 4)["conflicts"])
        self.trace["Adjusted"]["samples"][7]["points"][3][1] = .0351
        self.assertIn("correctionDistance", arm.compare_edge(self.trace, edge, 4)["conflicts"])

    def test_raw_track_outside_approved_change_cannot_be_resaved(self):
        edges = self.plans()
        for name, frame in (("RootPosition", 6), ("RightHand", 5), ("RightHand", 6), ("RightShoulder", 15)):
            altered = deepcopy(self.trace)
            altered["Adjusted"]["channels"][name]["frameHashes"][frame] = "e"*64
            with self.assertRaises(ValueError):
                arm.compare_keys(altered, self.spec, edges)
        self.trace["Adjusted"]["channels"]["RightUpperArm"]["interpolation"] = 2
        with self.assertRaises(ValueError):
            arm.compare_keys(self.trace, self.spec, edges)
        self.trace["Adjusted"]["channels"]["RightUpperArm"]["interpolation"] = 1
        self.trace["Adjusted"]["samples"][14]["points"][3][0] = .00001
        with self.assertRaisesRegex(ValueError, "Protected runtime"):
            arm.compare(self.trace, self.spec, edges)

    def test_review_requires_both_staged_masters_manifest_and_character(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            scene = root / "Godot"
            scene.mkdir()
            inbox = root / "stage" / "studio" / "inbox"
            inbox.mkdir(parents=True)
            actions, entries, stages = [], [], {}
            for i, name in enumerate(arm.NAMES, 1):
                path = inbox / (name+".npz")
                path.write_bytes(name.encode())
                native = scene / (name+".tscn")
                native.write_text(name, "utf8")
                entries.append(dict(name=name, path=f"jobs/{str(i)*32}/01/motion.npz", sha256=arm.digest(path)))
                actions.append(dict(name=name, candidate=1, operation="kimodo_generate", fidelity="generated",
                                    fps=30, frames=32, sha256=arm.digest(path)))
                stages[name] = dict(profile="a"*64, framesChecked=32, nativeSha256=arm.digest(native))
            marker = scene / "Walker.tscn"
            marker.write_text("Walker", "utf8")
            manifest = root / "selection.json"
            arm.save(manifest, dict(schema=arm.SCHEMA, actions=entries))
            receipt = dict(schema="ruyi.motion.arm-review.v1", fps=30, replaceRange=self.spec,
                           selection=dict(schema=arm.SCHEMA, actions=actions, manifestSha256=arm.digest(manifest)),
                           stages=stages, characterSha256=arm.digest(marker), originalVerifiedWithoutRewrite=True)
            arm.save(root / "receipt.json", receipt)
            spec, hashes, frozen = arm.inputs(root)
            self.assertEqual(spec, self.spec)
            self.assertEqual(hashes["Walker"], arm.digest(marker))
            for path in frozen:
                prior = path.read_bytes()
                path.write_bytes(prior+b"changed")
                with self.assertRaises(ValueError):
                    arm.inputs(root)
                path.write_bytes(prior)

    def test_one_failed_edge_requires_fresh_readback_of_the_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "input"
            src.mkdir()
            old = src / "receipt.json"
            old.write_text("{}", "utf8")
            dest = root / "review"
            attempts = []

            def use_only_exit(editors, work, project, spec, hashes, selected):
                attempts.append([item["name"] for item in selected])
                if len(selected) == 2:
                    return [], {"entry"}
                (project / "Adjusted.tscn").write_text("exit only", "utf8")
                return [], set()

            with (patch.object(arm, "inputs", return_value=(self.spec, {}, arm.snapshot([old]))),
                  patch.object(arm, "playback", return_value=self.trace),
                  patch.object(arm, "verify_attempt", side_effect=use_only_exit)):
                report = arm.exercise(src, dest, [old])
            self.assertEqual(attempts, [["entry", "exit"], ["exit"]])
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["edges"][0]["reason"], "native_limit")
            self.assertEqual(report["sha256"]["Adjusted"], arm.digest(dest / "Godot" / "Adjusted.tscn"))

    def test_no_overwrite_or_implicit_expensive_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            editor = root / "editor"
            editor.touch()
            for target, steps in ((root, 0), (root / "nested", 0), (root.parent / "check", -1),
                                  (root.parent / "check", 81), (root.parent / "check", True)):
                with self.assertRaises(ValueError):
                    arm.exercise(root, target, [editor], steps)

    def test_failed_candidate_readback_does_not_publish_adjustment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "input"
            src.mkdir()
            old = src / "receipt.json"
            old.write_text("{}", "utf8")
            dest = root / "review"
            with (patch.object(arm, "inputs", return_value=(self.spec, {}, arm.snapshot([old]))),
                  patch.object(arm, "playback", return_value=self.trace),
                  patch.object(arm, "verify_attempt", side_effect=ValueError("No trace"))):
                with self.assertRaisesRegex(ValueError, "No trace"):
                    arm.exercise(src, dest, [old])
            result = json.loads((dest / "receipt.json").read_text("utf8"))
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["reason"], "native_readback_failed")
            self.assertFalse((dest / "Godot").exists())
            self.assertEqual(old.read_text("utf8"), "{}")


if __name__ == "__main__":
    unittest.main()
