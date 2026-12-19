"""A synthetic planted turn exercises the target retargeter without loading a model."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_editor as editor
import motion_editor_foot_lock as lock
import motion_editor_rig as rig
from motion_editor_comparison import Comparison
from test_motion_editor_rig import humanoid, target


class FootLock(unittest.TestCase):
    def setUp(self):
        # Rotation around a planted right foot. The wider target pelvis
        # introduces a predictable drift absent from the source character.
        self.sk = humanoid()
        self.actor = target(self.sk)
        self.actor["footLock"] = True
        self.ids = rig.indices(self.actor["names"], self.actor["parents"], self.actor["mapping"])
        self.actor["positions"][self.ids["rightupperleg"]][0] -= .08
        n = 41
        rotations = np.tile(np.eye(3), (n, len(self.sk["names"]), 1, 1))
        rotations[:, 0] = Rotation.from_euler("y", np.linspace(0, 42, n)[:, None], degrees=True).as_matrix()
        rotations[:, self.ids["rightlowerleg"]] = Rotation.from_euler("x", 34, degrees=True).as_matrix()
        self.data = dict(root_positions=np.tile([0., 1., 0.], (n, 1)), local_rot_mats=rotations,
                         foot_contacts=np.zeros((n, 4)))
        self.data["foot_contacts"][:28, 2] = 1
        base = Comparison(self.data, self.sk, self.actor, self.plain())
        self.data["root_positions"] -= base.source[:, 4]-base.source[0, 4]
        self.status = dict(state="done", result=dict(rootMotion="travel", seams=[]))

    def plain(self):
        actor = {k: v for k, v in self.actor.items() if k != "footLock"}
        return rig.retarget(self.data, self.sk, actor, list(range(41)))

    def corrected(self):
        return rig.retarget(self.data, self.sk, self.actor, list(range(41)), source=self.status)

    def test_only_supported_leg_keys_change_and_world_ankle_orientation_survives(self):
        original = self.plain()
        source = copy.deepcopy(self.data)
        fixed = self.corrected()
        self.assertNotIn("footLock", original)
        evidence = fixed["footLock"]
        self.assertEqual((evidence["status"], evidence["reason"]), ("applied", "improved"))
        self.assertEqual((evidence["adjustedRuns"], evidence["adjustedFrames"]), (1, 27))
        self.assertLess(evidence["afterDriftMetres"], evidence["beforeDriftMetres"]-.009)
        self.assertLessEqual(evidence["maxCorrectionMetres"], .03)
        self.assertLessEqual(evidence["maxRotationDegrees"], 5.)
        self.assertEqual(original["origin"], fixed["origin"])
        allowed = {self.ids["right"+part] for part in ("upperleg", "lowerleg", "foot")}
        for a, b in zip(original["tracks"], fixed["tracks"]):
            if a["index"] not in allowed:
                self.assertEqual(a, b)
            else:
                self.assertEqual(a["rotations"][0], b["rotations"][0])
                self.assertEqual(a["rotations"][28:], b["rotations"][28:])
                self.assertNotEqual(a["rotations"][1:28], b["rotations"][1:28])
        for a, b in zip(original["expected"], fixed["expected"]):
            for part in ("rightfoot", "righttoes"):
                index = self.ids[part]
                self.assertAlmostEqual(a["positions"][index][1], b["positions"][index][1])
                old = Rotation.from_quat(a["rotations"][index])
                new = Rotation.from_quat(b["rotations"][index])
                self.assertLess((new*old.inv()).magnitude(), 1e-10)
        for key, array in source.items():
            np.testing.assert_array_equal(self.data[key], array)
        self.assertEqual(fixed, self.corrected())

    def test_protected_windows_and_loop_tangents(self):
        original = self.plain()
        row = dict(startFrame=12, endFrame=13)
        for condition in (dict(targets=[dict(frame=5)]), dict(semantics="unknown", biomechanics={}),
                          dict(rootMotion="inPlace"), dict(loop=dict(after=dict(mode="travel"))),
                          dict(space=dict(constraints=[row])), dict(scene=dict(constraints=[row])),
                          dict(seams=[dict(startFrame=19, endExclusive=22)])):
            with self.subTest(condition=condition):
                self.status = dict(state="done", result=condition)
                fixed = self.corrected()
                self.assertEqual(fixed["footLock"]["reason"], "protected")
                self.assertEqual(fixed["tracks"], original["tracks"])
        self.status = dict(state="done", result=dict(targets=[dict(frame=33)]))
        self.assertEqual(self.corrected()["footLock"]["status"], "applied")
        self.status["rlink"] = dict(artifacts=[dict(fidelity="contains_estimated_pose")])
        self.assertEqual(self.corrected()["footLock"]["status"], "skipped")

    def test_no_contact_singletons_and_tiny_improvement_remain_untouched(self):
        self.data["foot_contacts"][:] = 0
        self.data["foot_contacts"][:3, 2] = 1
        self.assertEqual(self.corrected()["footLock"]["reason"], "no_sustained_contact")
        del self.data["foot_contacts"]
        self.assertIsNone(self.corrected()["footLock"]["beforeDriftMetres"])
        self.data["foot_contacts"] = np.zeros((41, 4))
        self.data["foot_contacts"][:28, 2] = 1
        self.actor["positions"][self.ids["rightupperleg"]][0] += .08
        result = self.corrected()
        self.assertEqual(result["footLock"]["reason"], "no_extra_drift")
        self.assertEqual(result["tracks"], self.plain()["tracks"])

    def test_compose_and_hyperlink_seams_protect_only_the_transition_and_neighbours(self):
        for boundary in (dict(frames=4), dict(endExclusive=21), dict(frames=4, endExclusive=21)):
            self.status["result"]["seams"] = [dict(startFrame=17, **boundary)]
            protected = lock._protected(self.status, 41)
            self.assertEqual(np.flatnonzero(protected).tolist(), [0, 16, 17, 18, 19, 20, 21, 40])
            for start, end, applied in ((0, 14, True), (7, 28, False), (24, 40, True)):
                with self.subTest(boundary=boundary, start=start, end=end):
                    self.data["foot_contacts"][:] = 0
                    self.data["foot_contacts"][start:end, 2] = 1
                    result = self.corrected()
                    self.assertEqual(result["footLock"]["status"], "applied" if applied else "skipped")
                    for old, new in zip(self.plain()["tracks"], result["tracks"]):
                        self.assertEqual(old["rotations"][16:22], new["rotations"][16:22])
        self.status["result"]["seams"] = [dict(startFrame=0, frames=2), dict(startFrame=39, endExclusive=41)]
        self.assertEqual(np.flatnonzero(lock._protected(self.status, 41)).tolist(), [0, 1, 2, 38, 39, 40])

    def test_invalid_seam_evidence_disables_corrections(self):
        for seams in (None, {}, [None], [{}], [dict(startFrame=-1, frames=1)], [dict(startFrame=1)],
                      [dict(startFrame=1, frames=0)], [dict(startFrame=True, frames=4)],
                      [dict(startFrame=1, frames=False)], [dict(startFrame=1, frames=2.)],
                      [dict(startFrame=1, frames=-2)], [dict(startFrame=40, frames=2)],
                      [dict(startFrame=17, endExclusive=16)], [dict(startFrame=19, endExclusive=42)],
                      [dict(startFrame=1, frames=2, endExclusive=5)], [dict(startFrame=1, endExclusive=None)],
                      [dict(startFrame=2, frames=2), dict(startFrame=41, frames=1)]):
            with self.subTest(seams=seams):
                self.status["result"]["seams"] = seams
                self.assertTrue(lock._protected(self.status, 41).all())
        result = self.corrected()
        self.assertEqual(result["footLock"]["reason"], "protected")
        self.assertEqual(result["tracks"], self.plain()["tracks"])

    def test_no_out_of_window_corrections_on_an_adjacent_singleton(self):
        self.data["foot_contacts"][28, 3] = 1
        self.assertEqual(self.corrected()["footLock"]["status"], "applied")
        for old, new in zip(self.plain()["tracks"], self.corrected()["tracks"]):
            self.assertEqual(old["rotations"][28:], new["rotations"][28:])

    def test_unreachable_or_bad_solution_rolls_back_before_writing(self):
        original = self.plain()
        with patch.object(lock, "_solve", return_value=None):
            impossible = self.corrected()
        self.assertEqual(impossible["footLock"]["status"], "rejected")
        self.assertEqual(impossible["tracks"], original["tracks"])

        def invalid(joints, rest, bind, poses, tracks, units, points, frames, delta):
            return {joints[0]: np.tile([0., 1., 0., 0.], (len(frames), 1))}, .1

        with patch.object(lock, "_solve", side_effect=invalid):
            broken = self.corrected()
        self.assertEqual(broken["footLock"]["reason"], "quality_guard")
        self.assertEqual(broken["tracks"], original["tracks"])

    def test_native_measurement_is_required_to_claim_an_improvement(self):
        planned = self.corrected()["footLock"]
        report = dict(targetDriftMetres=planned["afterDriftMetres"]+.000001, nativePositionMaxMetres=.000001)
        self.assertEqual(lock.verify(planned, report)["afterDriftMetres"], report["targetDriftMetres"])
        for changed in (dict(report, targetDriftMetres=None), dict(report, targetDriftMetres=.5),
                        dict(report, nativePositionMaxMetres=.001), dict(report, targetDriftMetres=0.)):
            with self.assertRaises(ValueError):
                lock.verify(planned, changed)

    def test_local_profile_opt_in_keeps_legacy_digest_and_rejects_modified_grant(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            marker = root / "project.godot"
            marker.touch()
            (root / "hero.tscn").touch()
            args = marker, "res://hero.tscn", self.actor, {}, "travel"
            old = rig.profile(*args)
            self.assertEqual(old, rig.profile(*args, foot_lock=False))
            self.assertNotIn("footLock", old)
            requested = rig.profile(*args, foot_lock=True)
            self.assertNotEqual(old["profile"], requested["profile"])
            rig.validate(marker, requested)
            with self.assertRaises(ValueError):
                rig.validate(marker, dict(old, footLock=True))
            with patch.object(editor, "GRANTS", root / "grants"):
                for options in (dict(), dict(character="res://hero.tscn", root_motion="inPlace", writable=True),
                                dict(character="res://hero.tscn", writable=False)):
                    with self.assertRaisesRegex(ValueError, "Foot lock"):
                        editor.bind("foo", "godot", marker, foot_lock=True, **options)
                self.assertFalse((root / "grants").exists())


if __name__ == "__main__":
    unittest.main()
