"""Precision checks on an explicitly authorized target cycle. No model or editor startup."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_editor as editor
import motion_editor_cycle as cycle
import motion_editor_rig as rig
from motion_hyperlink import delivery_digest


class TargetCycle(unittest.TestCase):
    def setUp(self):
        self.roles = {0: "hips", 1: "chest", 2: "head", 3: "rightupperleg"}
        self.parents = [-1, 0, 1, 0]
        self.tracks = {k: np.tile([0., 0., 0., 1.], (13, 1)) for k in self.roles}
        self.data = dict(root_positions=np.zeros((13, 3)), local_rot_mats=np.tile(np.eye(3), (13, 4, 1, 1)))
        self.tracks[1][1] = Rotation.from_euler("x", .012, degrees=True).as_quat()
        self.tracks[2][-2] = Rotation.from_euler("y", -.006, degrees=True).as_quat()
        self.after = dict(mode="travel", rootGapMetres=0., rootVelocityGapMetresPerSecond=0.,
                          footGapMetres=0., rotationGapDegrees=0., angularVelocityGapDegreesPerSecond=0.,
                          contactMismatchChannels=0)
        self.loop = dict(after=self.after, terminalClosureKey=True, periodFrames=12)
        self.status = dict(state="done", id="a"*32, result=dict(loop=self.loop, fps=30, frames=13),
                           rlink=dict(operation="motion_loop", artifacts=[dict(
                               path="jobs/" + "a"*32 + "/motion.npz", sha256="b"*64, fidelity="generated")]))

    def correct(self):
        return cycle.plan(self.tracks, self.roles, self.parents, self.data, self.status)

    def test_only_authorized_boundary_rotations_change_and_sign_is_irrelevant(self):
        original = copy.deepcopy(self.tracks)
        self.tracks[1][-1] *= -1
        tracks, report = self.correct()
        self.assertEqual(report["status"], "applied")
        self.assertEqual(report["adjustedTracks"], 2)
        self.assertAlmostEqual(report["maxCorrectionDegrees"], .006)
        self.assertAlmostEqual(report["beforeAngularVelocityGapDegreesPerSecond"], .36)
        self.assertLess(report["afterAngularVelocityGapDegreesPerSecond"], 1e-8)
        for joint in self.roles:
            edited = np.flatnonzero((tracks[joint] != self.tracks[joint]).any(axis=1))
            self.assertEqual(edited.tolist(), [1, 11] if joint in (1, 2) else [])
            np.testing.assert_array_equal(original[joint][:-1], self.tracks[joint][:-1])
        expected = cycle.edges(tracks)
        raw = expected.astype(np.float32).tolist()
        result = cycle.verify(report, expected, cycle.edges(self.tracks), raw)
        self.assertLess(result["afterAngularVelocityGapDegreesPerSecond"], .05)
        self.assertLess(result["nativeBoundaryErrorDegrees"], .001)

    def test_readback_must_match_the_correction_and_both_endpoints(self):
        updated, report = self.correct()
        target, before = cycle.edges(updated), cycle.edges(self.tracks)
        for raw in (None, [], before.tolist(), (target*0).tolist(), (target*np.nan).tolist(), target[:-1].tolist()):
            with self.assertRaises(ValueError):
                cycle.verify(report, target, before, raw)
        changed = target.copy()
        changed[3, 1] = Rotation.from_euler("x", .0011, degrees=True).as_quat()
        with self.assertRaises(ValueError):
            cycle.verify(report, target, before, changed)

    def test_source_not_closed_is_rejected_before_edit(self):
        for change in (dict(terminalClosureKey=False), dict(periodFrames=11), dict(periodFrames=12.),
                       dict(after={"mode": "travel"}), dict(after=dict(self.after, rotationGapDegrees=.051)),
                       dict(after=dict(self.after, contactMismatchChannels=1))):
            self.status["result"]["loop"] = dict(self.loop, **change)
            tracks, report = self.correct()
            self.assertIs(tracks, self.tracks)
            self.assertEqual(report["reason"], "source_not_closed")
            self.assertIsNone(report["periodFrames"])
            self.assertIsNone(report["beforeAngularVelocityGapDegreesPerSecond"])
        self.status["result"]["loop"] = self.loop
        self.data["local_rot_mats"][1, 2] = Rotation.from_euler("x", .01, degrees=True).as_matrix()
        self.assertEqual(self.correct()[1]["reason"], "source_not_closed")

    def test_ordinary_clip_and_already_closed_clip_are_not_changed(self):
        self.status["rlink"]["operation"] = "motion_compose"
        unchanged, skipped = self.correct()
        self.assertIs(unchanged, self.tracks)
        self.assertEqual(skipped["reason"], "not_motion_loop")
        self.assertIsNone(skipped["periodFrames"])
        self.status["rlink"]["operation"] = "motion_loop"
        self.tracks[1][1] = self.tracks[2][-2] = [0., 0., 0., 1.]
        unchanged, skipped = self.correct()
        self.assertIs(unchanged, self.tracks)
        self.assertEqual(skipped["reason"], "already_closed")
        self.assertEqual(skipped["periodFrames"], 12)
        native = cycle.edges(unchanged)
        checked = cycle.verify(skipped, native, native, native.tolist())
        self.assertEqual(checked["afterAngularVelocityGapDegreesPerSecond"], 0.)

    def test_rejects_unbounded_or_nontrunk_changes_without_partial_corrections(self):
        self.tracks[3][1] = self.tracks[1][1]
        self.assertEqual(self.correct()[1]["reason"], "outside_scope")
        self.tracks[3][1] = self.tracks[3][0]
        self.parents[3] = 1
        self.assertEqual(self.correct()[1]["reason"], "outside_scope")
        self.parents[3] = 0
        self.tracks[1][1] = Rotation.from_euler("z", .021, degrees=True).as_quat()
        tracks, report = self.correct()
        self.assertIs(tracks, self.tracks)
        self.assertEqual(report["reason"], "correction_limit")
        self.assertEqual(report["adjustedTracks"], 0)
        self.tracks[1][-1] = self.tracks[1][1]
        self.assertEqual(self.correct()[1]["reason"], "target_not_closed")

    def test_unresolved_constraints_or_estimated_motion_keep_every_track(self):
        for group in ("scene", "space", "biomechanics", "targets", "seams"):
            self.status["result"][group] = [dict(frame=1)]
            self.assertEqual(self.correct()[1]["reason"], "protected")
            del self.status["result"][group]
        self.status["rlink"]["artifacts"][0]["fidelity"] = "contains_estimated_pose"
        self.assertEqual(self.correct()[1]["reason"], "protected")

    def test_source_receipt_metadata_and_edit_must_match(self):
        hashes = {item["path"]: item["sha256"] for item in self.status["rlink"]["artifacts"]}
        stamp = {"sha256": delivery_digest(self.status)}
        args = [self.status, self.status["id"], hashes, stamp, self.status["result"]]
        cycle.check_source(*args)
        for index, replacement in ((1, "f"*32), (2, {}), (3, {}), (4, {})):
            bad = list(args)
            bad[index] = replacement
            with self.assertRaises(ValueError):
                cycle.check_source(*bad)

    def test_local_authorization_is_independent_and_incompatible_with_foot_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "project.godot"
            for kwargs in ({}, dict(writable=True), dict(writable=True, character="res://A.tscn", foot_lock=True),
                           dict(writable=True, character="res://A.tscn", root_motion="inPlace")):
                with patch.object(editor, "grant_file", return_value=Path(tmp) / "never.json"), self.assertRaises(ValueError):
                    editor.bind("cycle_local_test", "godot", path, cycle_closure=True, **kwargs)
            with self.assertRaises(ValueError):
                rig.validate(path, dict(rootMotion="travel", footLock=True, cycleClosure=True))

    def test_new_profile_does_not_reinterpret_an_old_authorization(self):
        from test_motion_editor_rig import humanoid, target
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp).resolve() / "project.godot"
            marker.touch()
            marker.with_name("hero.tscn").write_text("character")
            params = (marker, "res://hero.tscn", target(humanoid()), {}, "travel")
            original = rig.profile(*params)
            self.assertEqual(rig.profile(*params, cycle_closure=False), original)
            self.assertNotIn("cycleClosure", original)
            profile = rig.profile(*params, cycle_closure=True)
            rig.validate(marker, original)
            rig.validate(marker, profile)
            self.assertNotEqual(profile["profile"], original["profile"])
            with self.assertRaisesRegex(ValueError, "profile changed"):
                rig.validate(marker, dict(original, cycleClosure=True))
            with self.assertRaises(ValueError):
                rig.profile(*params, foot_lock=True, cycle_closure=True)


if __name__ == "__main__":
    unittest.main()
