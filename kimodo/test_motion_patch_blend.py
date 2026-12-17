"""A softer arm seam must not trade a boundary jump for a larger neighbouring peak."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import engine
import motion_revise as revise
from compose import skeleton
from motion_edit import edited_indices, verify_mask
from motion_hyperlink import delivery_digest
from test_motion_edit import clip


def speeds(data, selected, wrist):
    """Check the full output independently of the fade's own local scoring window."""
    values = []
    for key, indices in (("local_rot_mats", selected), ("global_rot_mats", selected),
                         ("posed_joints", selected), ("posed_joints", [wrist])):
        p = data[key][:, indices].astype(float)
        if p.ndim == 4:
            r = Rotation.from_matrix(p[:-1].reshape(-1, 3, 3)).inv()*Rotation.from_matrix(p[1:].reshape(-1, 3, 3))
            v = np.degrees(r.as_rotvec()).reshape(len(p)-1, -1, 3)
        else:
            v = np.diff(p, axis=0)
        for terms in (v, np.diff(v, axis=0)):
            values.append(float(np.linalg.norm(terms, axis=-1).max())*30)
    return np.array(values)


class ArmBlend(unittest.TestCase):
    def setUp(self):
        self.spec = dict(startFrame=15, endFrame=45, bodyPart="right-arm", strength=.8, blendFrames=5)

    def edited(self, source, donor, spec):
        with patch.object(revise, "arm_blend", return_value=False):
            legacy = revise.patch(source, donor, spec)
        modern = revise.patch(source, donor, spec)
        verify_mask(source, modern, spec)
        a, b, blend = spec["startFrame"], spec["endFrame"], spec["blendFrames"]
        for key in source:
            for frames in (slice(None, a), [a, b-1], slice(b, None)):
                self.assertEqual(modern[key][frames].tobytes(), source[key][frames].tobytes(), key)
            center = slice(a+blend, b-blend)
            self.assertEqual(modern[key][center].tobytes(), legacy[key][center].tobytes(), key)
        return legacy, modern

    @staticmethod
    def donor(n, side):
        data = clip(n, 30)
        names = skeleton(n).bone_order_names
        shoulder = names.index(side+"_shoulder" if n == 22 else side.title()+"Arm")
        data["local_rot_mats"][:, shoulder] = Rotation.from_euler("z", 70., degrees=True).as_matrix()
        return data

    def test_guarded_derivatives_keep_full_strength_middle_and_bound_real_fk(self):
        for n, side, strength in [(77, "right", .8), (30, "left", .25), (22, "right", 1.)]:
            with self.subTest(n=n):
                source = clip(n)
                spec = dict(self.spec, bodyPart=side+"-arm", strength=strength)
                legacy, updated = self.edited(source, self.donor(n, side), spec)
                selected = edited_indices(skeleton(n), spec["bodyPart"])
                wrist = skeleton(n).bone_order_names.index(side+"_wrist" if n == 22 else side.title()+"Hand")
                self.assertFalse(np.array_equal(legacy["local_rot_mats"][16], source["local_rot_mats"][16]))
                for key in source:
                    self.assertEqual(updated[key][[16, 43]].tobytes(), source[key][[16, 43]].tobytes(), key)
                before = speeds(legacy, selected, wrist)
                after = speeds(updated, selected, wrist)
                np.testing.assert_array_less(after, before+1e-4)
                self.assertLess(after[0], before[0])

    def test_short_or_touching_fades_retain_the_old_rotation_mix(self):
        original, donor = clip(30), self.donor(30, "right")
        for length, blend in ((4, 2), (6, 3), (7, 3), (10, 5), (11, 5), (30, 2)):
            spec = dict(self.spec, startFrame=0, endFrame=length, blendFrames=blend)
            before, after = self.edited(original, donor, spec)
            np.testing.assert_array_equal(before["local_rot_mats"], after["local_rot_mats"])

    def test_peak_regression_in_any_measurement_retains_legacy_fade(self):
        original, donor = clip(30), self.donor(30, "right")
        for index in range(8):
            def reject(values, *_):
                peaks = np.ones((len(values), 8))
                peaks[1:, index] *= 1.000001
                return peaks
            with patch.object(revise, "_arm_peaks", side_effect=reject) as guard:
                before, after = self.edited(original, donor, self.spec)
                self.assertEqual(guard.call_count, 2)
                np.testing.assert_array_equal(after["local_rot_mats"], before["local_rot_mats"])

    def test_one_edge_can_fall_back_independently(self):
        def score(values, *_):
            scores = np.ones((len(values), 8))
            if guard.call_count == 1:
                scores[1:, 0] *= 2
            return scores
        with patch.object(revise, "_arm_peaks", side_effect=score) as guard:
            source = clip(30)
            prior, after = self.edited(source, self.donor(30, "right"), self.spec)
            np.testing.assert_array_equal(after["local_rot_mats"][15:20], prior["local_rot_mats"][15:20])
            np.testing.assert_array_equal(after["local_rot_mats"][43], source["local_rot_mats"][43])

    def test_incomplete_peak_evidence_cannot_accept_an_edit(self):
        def missing(values, *_):
            peaks = np.ones((len(values), 8))
            peaks[0, 3] = np.inf
            return peaks
        with patch.object(revise, "_arm_peaks", side_effect=missing):
            before, after = self.edited(clip(30), self.donor(30, "right"), self.spec)
            np.testing.assert_array_equal(after["local_rot_mats"], before["local_rot_mats"])

    def test_pi_crossing_and_edits_at_file_edges(self):
        source, donor = clip(30), self.donor(30, "right")
        index = skeleton(30).bone_order_names.index("RightArm")
        donor["local_rot_mats"][:, index] = Rotation.from_euler("y", np.linspace(177., 184., 30)[:, None],
                                                               degrees=True).as_matrix()
        for start, strength in ((0, .25), (30, 1.)):
            before, after = self.edited(source, donor, dict(self.spec, startFrame=start,
                                                            endFrame=start+30, strength=strength))
            ids = edited_indices(skeleton(30), "right-arm")
            wrist = skeleton(30).bone_order_names.index("RightHand")
            np.testing.assert_array_less(speeds(after, ids, wrist), speeds(before, ids, wrist)+1e-4)

    def test_new_identity_only_for_humanoid_arm_patches(self):
        draft = dict(device="cpu", tracks=[], fps=30, segmentFrames=[30], meta=dict(model="Kimodo-SOMA-1",
                                                                                 diffusion_steps=12))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "motion.npz"
            path.write_bytes(b"source")
            with patch.object(engine, "source", return_value=path):
                for model, part, enabled in (("Kimodo-SOMA-1", "left-arm", True),
                                             ("Kimodo-SMPLX-1", "right-arm", True),
                                             ("Kimodo-G1-1", "right-arm", False),
                                             ("Kimodo-SOMA-1", "left-hand", False)):
                    draft["meta"]["model"] = model
                    config = engine.generation_config(draft, dict(replaceRange=dict(
                        self.spec, source="inbox/motion.npz", bodyPart=part)))
                    digest = delivery_digest(config)
                    value = config["replaceRange"].pop("blendProfile", None)
                    self.assertEqual(value, revise.ARM_BLEND_PROFILE if enabled else None)
                    self.assertEqual(digest != delivery_digest(config), enabled)

    def test_compact_review_mapping_matches_full_skeleton_and_runtime(self):
        from verify_motion_patch import compact_indices, subtree
        full, compact = skeleton(77), skeleton(30)
        ids = compact_indices(full.bone_order_names)
        self.assertEqual([full.bone_order_names[i] for i in ids], list(compact.bone_order_names))
        mask = subtree(full.bone_order_names, full.joint_parents.tolist())
        np.testing.assert_array_equal(np.flatnonzero(mask[ids]), edited_indices(compact, "right-arm"))


if __name__ == "__main__":
    unittest.main()
