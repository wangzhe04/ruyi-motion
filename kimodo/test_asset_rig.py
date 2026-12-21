"""Synthetic motion transfers. Set RUYI_TEST_BLENDER=1 to include a real bpy round trip."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from compose import skeleton
import motion_asset_rig as asset
import motion_editor_rig as rig
from test_motion_editor_fingers import build, motion, MIXAMO, UNREAL, RIGIFY


def clip(style=MIXAMO, count=9, fps=30, **kwargs):
    probe, _ = build(style, zup=True, **kwargs)
    pos, rot, _, _ = rig.rest_pose(probe)
    rest = np.column_stack((pos, Rotation.from_matrix(rot).as_quat()))
    return dict(names=probe["names"], parents=probe["parents"], rest=rest, fps=fps,
                frames=np.tile(rest, (count, 1, 1)))


def posed(sk, local, root):
    rest = sk.neutral_joints.numpy()
    xyz, world = np.zeros(local.shape[:3]), local.copy()
    xyz[:, 0] = root
    for j, parent in enumerate(sk.joint_parents.tolist()):
        if parent >= 0:
            world[:, j] = world[:, parent] @ world[:, j]
            xyz[:, j] = xyz[:, parent]+world[:, parent] @ (rest[j]-rest[parent])
    return xyz, world


class AssetRigTests(unittest.TestCase):
    def test_soma_roundtrip_preserves_pose_finger_twist_and_translation_despite_arbitrary_rolls(self):
        sk = skeleton(77)
        generator = np.random.default_rng(9)
        local = Rotation.from_rotvec(generator.normal(size=(7*77, 3))*.2).as_matrix().reshape(7, 77, 3, 3)
        root = generator.normal(size=(7, 3))
        xyz, world = posed(sk, local, root)
        rolls = Rotation.random(77, random_state=9).as_matrix()
        turn = Rotation.from_euler("x", 90., degrees=True).as_matrix()
        turn = Rotation.from_euler("z", .93).as_matrix() @ turn
        def sample(points, angles):
            quats = Rotation.from_matrix(turn @ angles @ rolls).as_quat()
            return np.column_stack((points @ turn.T, quats))
        data = dict(names=list(sk.bone_order_names), parents=sk.joint_parents.tolist(), fps=30,
                    rest=sample(sk.neutral_joints.numpy(), np.eye(3)),
                    frames=[sample(p, r) for p, r in zip(xyz, world)])
        actual, p, report = asset.retarget(data, dict(scale=1.))
        self.assertEqual(report["fingerJoints"], 38)
        self.assertFalse(report["unmapped"])
        mapped = [data["names"].index(name) for name in report["mapping"].values()]
        np.testing.assert_allclose(actual[:, mapped], local[:, mapped], atol=1e-7)
        np.testing.assert_allclose(p-p[0], root-root[0], atol=1e-8)

    def test_mixamo_namespace_facing_size_frame_rate_and_in_place(self):
        data = clip(count=12, fps=60, size=100., roll=17)
        data["names"] = ["Character|mixamorig:"+n for n in data["names"]]
        t = np.arange(12)
        data["frames"][:, :, :3] += np.column_stack((t, -t*2., t*.5))[:, None]
        actual, p, report = asset.retarget(data, dict(facing="-Y", scale=.01))
        self.assertEqual(actual.shape, (6, 77, 3, 3))
        self.assertEqual(report["mapping"]["leftlowerleg"], "Character|mixamorig:LeftLeg")
        self.assertEqual(report["fingerJoints"], 30)
        self.assertIn("leftindexmetacarpal", report["unmapped"])
        np.testing.assert_allclose(p[-1]-p[0], [.1, .05, .2], atol=1e-8)
        _, stationary, other = asset.retarget(data, dict(rootMotion="inPlace", groundOffsetMetres=.15))
        np.testing.assert_allclose(stationary[:, [0, 2]], 0., atol=1e-8)
        self.assertAlmostEqual(stationary[0, 1], p[0, 1]+.15, places=6)
        self.assertAlmostEqual(stationary[-1, 1]-stationary[0, 1], 5.*other["scale"])
        self.assertAlmostEqual(other["scale"], rig.REFERENCE_LEG/other["sourceLegMetres"])

    def test_a_pose_and_animated_segments_follow_unequal_bones(self):
        for style in (UNREAL, RIGIFY, MIXAMO):
            with self.subTest(style=style["upperarm"]):
                data = clip(style=style, arms=45., wrist=40., roll=19)
                if style is UNREAL:
                    data["names"] = [n.replace("toe_", "ball_") for n in data["names"]]
                mapping = asset.inspect_rig(data, {})["mapping"]
                if style is UNREAL:
                    self.assertEqual(mapping["lefttoes"], "ball_l")
                i, j = (data["names"].index(mapping[role]) for role in ("leftupperarm", "leftlowerarm"))
                # A translated helper joint changes the arm direction as well as its twist.
                data["frames"][:, j, :3] += np.linspace([0, 0, 0], [0, -.15, .05], 9)
                local, root, report = asset.retarget(data, dict(facing="-Y"))
                xyz, _ = posed(skeleton(77), local, root)
                self.assertTrue(report["ready"])
                unit = lambda v: v/np.linalg.norm(v, axis=1)[:, None]  # noqa: E731
                expect = data["frames"][:, j, :3]-data["frames"][:, i, :3]
                np.testing.assert_allclose(unit(xyz[:, 13]-xyz[:, 12]), unit(expect[:, [0, 2, 1]]*[1, 1, -1]), atol=1e-7)
                np.testing.assert_allclose(np.linalg.det(local), 1., atol=1e-7)

    def test_manny_spine_and_blender_deform_chain(self):
        names = ["root", "pelvis", "head", "neck_01", "neck_02", "ball_r"]
        mapping = asset._named(names+[f"spine_0{i}" for i in range(1, 6)])
        self.assertEqual([mapping[role] for role in rig.TRUNK],
                         ["pelvis", "spine_01", "spine_03", "spine_05", "neck_01", "neck_02", "head"])
        names = ["DEF-spine", "DEF-hand.R", "head", "hand.R", "ORG-hand.R"]
        mapping = asset._named(names+[f"DEF-spine.00{i}" for i in range(1, 7)])
        self.assertEqual([mapping[role] for role in rig.TRUNK], ["DEF-spine"]+[f"DEF-spine.00{i}" for i in range(1, 7)])
        self.assertEqual(mapping["righthand"], "DEF-hand.R")

    def test_bvh_names_and_topology_fallback_with_out_of_order_parents(self):
        mapping = asset._named(["hip", "abdomen", "chest", "lCollar", "lShldr", "lForeArm", "lHand"])
        self.assertEqual([mapping[k] for k in ("spine", "leftshoulder", "leftupperarm")], ["abdomen", "lCollar", "lShldr"])
        data = clip(digits=())
        n = len(data["names"])
        data["names"] = [f"joint{i}" for i in reversed(range(n))]
        data["parents"] = [n-1-i if i >= 0 else -1 for i in reversed(data["parents"])]
        data["rest"] = data["rest"][::-1]
        data["frames"] = data["frames"][:, ::-1]
        _, _, report = asset.retarget(data, {})
        self.assertEqual(report["matched"], "shape")
        self.assertEqual(report["mapping"]["leftupperleg"], "joint9")
        self.assertEqual(report["mapping"]["righthand"], "joint16")

    def test_partial_mapping_and_ambiguity_are_visible_before_import(self):
        data = clip(digits=())
        data["names"][data["names"].index("LeftForeArm")] = "custom_elbow"
        report = asset.inspect_rig(data, dict(mapping=dict(leftlowerarm="custom_elbow", neck=None)))
        self.assertTrue(report["ready"])
        self.assertNotIn("neck", report["mapping"])
        self.assertEqual(report["fingerJoints"], 0)
        for mapping, reason in ((dict(leftlowerarm=None), "Missing humanoid bones"),
                                (dict(leftlowerarm="unknown"), "Unknown role"),
                                (dict(leftlowerarm="LeftHand"), "distinct"),
                                (dict(leftlowerarm="RightForeArm", rightlowerarm="custom_elbow"), "hierarchy")):
            with self.subTest(mapping=mapping):
                report = asset.inspect_rig(data, dict(mapping=mapping))
                self.assertFalse(report["ready"])
                with self.assertRaisesRegex(ValueError, reason):
                    asset.retarget(data, dict(mapping=mapping))

    def test_degenerate_samples_and_duration_fail(self):
        data = clip(count=4, fps=120)
        with self.assertRaisesRegex(ValueError, "range"):
            asset.retarget(data, {})
        data["fps"] = 30
        i, j = (data["names"].index(n) for n in ("LeftUpLeg", "LeftLeg"))
        data["frames"][1, j] = data["frames"][1, i]
        with self.assertRaisesRegex(ValueError, "Collapsed"):
            asset.retarget(data, {})
        data["rest"][j] = data["rest"][i]
        self.assertFalse(asset.inspect_rig(data, {})["ready"])

    @unittest.skipUnless(os.getenv("RUYI_TEST_BLENDER") == "1", "Set RUYI_TEST_BLENDER=1 for real export and import")
    def test_bake_readback_including_animated_fingers_and_root(self):
        sk, source = skeleton(77), motion()
        local, root = source["local_rot_mats"], source["root_positions"]
        xyz, _ = posed(sk, local, root)
        spec = dict(names=sk.bone_order_names, parents=sk.joint_parents.tolist(), rest=sk.neutral_joints.tolist(), fps=30)
        scripts = Path(__file__).resolve().parent
        cmd = [sys.executable, "-I", "-B", "-X", "utf8"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"skeleton.json").write_text(json.dumps(spec), "utf8")
            np.savez(folder/"motion.npz", posed_joints=xyz, **source)
            subprocess.run(cmd+[scripts/"bake.py"], cwd=tmp, timeout=180, check=True)
            proof = json.loads((folder/"export-readback.json").read_text("utf8"))
            self.assertEqual((proof["joints"], proof["framesChecked"], proof["fps"]), (77, len(root), 30))
            import hashlib
            self.assertEqual(proof["masterSha256"], hashlib.sha256((folder/"motion.npz").read_bytes()).hexdigest())
            for file in ("source.fbx", "full.blend"):
                with self.subTest(file=file):
                    self.assertEqual(proof["files"][file]["sha256"], hashlib.sha256((folder/file).read_bytes()).hexdigest())
                    self.assertLess(proof["files"][file]["maxPositionErrorMetres"], .0002)
                    (folder/"request.json").write_text(json.dumps(dict(source=str(folder/file))), "utf8")
                    subprocess.run(cmd+[scripts/"motion_asset_blender.py", "request.json"], cwd=tmp, timeout=180, check=True)
                    data = json.loads((folder/"result.json").read_text("utf8"))
                    self.assertNotIn("error", data)
                    actual, p, report = asset.retarget(data, {})
                    self.assertEqual(report["fingerJoints"], 38)
                    after, _ = posed(sk, actual, p)
                    # Bare FBX may carry the first pose as bind. A fingertip's direction can be recovered
                    # even when its exact axial twist can't. Compare all positions including the tips.
                    np.testing.assert_allclose(p-p[0], root-root[0], atol=2e-5)
                    np.testing.assert_allclose(after-after[:, :1], xyz-xyz[:, :1], atol=2e-5)


if __name__ == "__main__":
    unittest.main()
