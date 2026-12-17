"""Local rotation edits and physically measurable, bounded interventions."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from kimodo.exports.motion_io import complete_motion_dict

from compose import skeleton
from motion_edit import edited_indices, verify_mask
from motion_revise import patch


def clip(n=77, count=60, angle=0):
    rotations = np.tile(Rotation.from_euler("y", angle, degrees=True).as_matrix(), (count, n, 1, 1))
    p = np.tile([0., 1., 0.], (count, 1))
    p[:, 0] = 0.1 * np.sin(np.linspace(0, np.pi, count))
    data = complete_motion_dict(torch.Tensor(rotations), torch.Tensor(p), skeleton(n), 30)
    return {key: value.numpy() for key, value in data.items()}


class MotionEditTests(unittest.TestCase):
    def test_subtree_selection(self):
        for n in (22, 30, 34, 77):
            sk = skeleton(n)
            groups = {key: set(edited_indices(sk, key))
                      for key in ("upper-body", "lower-body", "left-arm", "right-arm",
                                  "left-leg", "right-leg", "left-hand", "right-hand")}
            self.assertEqual(groups["upper-body"] | groups["lower-body"], set(range(1, n)))
            self.assertFalse(groups["upper-body"] & groups["lower-body"])
            self.assertFalse(groups["left-arm"] & groups["right-arm"])
            for side in ("left", "right"):
                self.assertLess(groups[side+"-hand"], groups[side+"-arm"])
                self.assertLess(groups[side+"-arm"], groups["upper-body"])
                self.assertLess(groups[side+"-leg"], groups["lower-body"])
            if n == 34:
                with self.assertRaisesRegex(ValueError, "G1"):
                    edited_indices(sk, "head")
            else:
                self.assertLess(set(edited_indices(sk, "head")), groups["upper-body"])
        with self.assertRaises(ValueError):
            edited_indices(skeleton(77), "eyes")

    def test_local_edits_do_not_change_other_parts(self):
        for n in (22, 30, 34, 77):
            original, generated = clip(n), clip(n, 30, 15)
            for part in ("right-arm", "left-leg", "lower-body", "upper-body"):
                with self.subTest(joints=n, part=part):
                    spec = dict(startFrame=15, endFrame=45, blendFrames=5, bodyPart=part)
                    out = patch(original, generated, spec)
                    verify_mask(original, out, spec)
                    ids = edited_indices(skeleton(n), part)
                    self.assertFalse(np.allclose(out["local_rot_mats"][25, ids], original["local_rot_mats"][25, ids]))
                    for key, value in out.items():
                        self.assertEqual(value[:15].tobytes(), original[key][:15].tobytes())
                        self.assertEqual(value[45:].tobytes(), original[key][45:].tobytes())
                        self.assertTrue(np.isfinite(value).all())
                    self.assertEqual(out["root_positions"].tobytes(), original["root_positions"].tobytes())
                    # Unselected positions, including feet in an upper-body edit, match the FK of the final pose.
                    _, posed, _ = skeleton(n).fk(torch.Tensor(out["local_rot_mats"]), torch.Tensor(out["root_positions"]))
                    np.testing.assert_allclose(posed.numpy(), out["posed_joints"], atol=1e-5)

    def test_strength_and_tamper(self):
        original, generated = clip(), clip(77, 30, 20)
        spec = dict(startFrame=15, endFrame=45, blendFrames=5, bodyPart="right-arm", strength=.25)
        out = patch(original, generated, spec)
        angle = np.degrees(Rotation.from_matrix(out["local_rot_mats"][29, 40]).magnitude())
        self.assertAlmostEqual(angle, 5., places=4)
        verify_mask(original, out, spec)
        out["local_rot_mats"][25, 12, 0, 0] = .1
        with self.assertRaisesRegex(ValueError, "Protected joints"):
            verify_mask(original, out, spec)
        with self.assertRaisesRegex(ValueError, "strength"):
            patch(original, generated, dict(spec, strength=0))

    def test_compact_auxiliary_track(self):
        original = clip()
        sub = skeleton(30)
        ids = [skeleton(77).bone_order_names.index(n) for n in sub.bone_order_names]
        original["posed_joints_norootpos"] = sub.fk(
            torch.Tensor(original["local_rot_mats"][:, ids]), torch.Tensor(original["root_positions"]))[2].numpy()
        original["foot_contacts"] = original["foot_contacts"][:, [0, 1, 1, 2, 3, 3]]
        spec = dict(startFrame=10, endFrame=15, blendFrames=2, bodyPart="left-hand")
        out = patch(original, clip(77, 30, 20), spec)
        verify_mask(original, out, spec)
        self.assertEqual(out["foot_contacts"].shape, (60, 6))
        self.assertEqual(out["posed_joints_norootpos"].shape, (60, 30, 3))

    def test_compact_master_accepts_native_expanded_soma_output(self):
        original = clip(30)
        generated = clip(77, 30, 10)
        spec = dict(startFrame=15, endFrame=45, blendFrames=5, bodyPart="right-arm")
        out = patch(original, generated, spec)
        verify_mask(original, out, spec)
        self.assertEqual(out["local_rot_mats"].shape, (60, 30, 3, 3))
        self.assertEqual(out["foot_contacts"].shape, (60, 4))
        ids = edited_indices(skeleton(30), "right-arm")
        names = skeleton(77).bone_order_names
        expected = [names.index(skeleton(30).bone_order_names[i]) for i in ids]
        np.testing.assert_allclose(out["local_rot_mats"][29, ids], generated["local_rot_mats"][14, expected])


if __name__ == "__main__":
    unittest.main()
