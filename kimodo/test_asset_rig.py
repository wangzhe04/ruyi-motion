"""Synthetic motion transfers. Set RUYI_TEST_BLENDER=1 to include a real bpy round trip."""
import json
import math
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
        self.assertAlmostEqual(stationary[0, 1], p[0, 1]+.15, places=3)               # Nobody stands in this clip, so its floor is the height of a tenth of the frames.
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

    def test_ue_root_goes_where_the_body_goes_for_any_rest_facing(self):
        data = clip(style=UNREAL, count=9)
        for degrees in (0, 90, 180):
            turn = Rotation.from_euler("z", degrees, degrees=True)

            def turned(rows):
                rows = np.asarray(rows).reshape(-1, 7)
                return np.column_stack((turn.apply(rows[:, :3]), (turn*Rotation.from_quat(rows[:, 3:])).as_quat()))
            base = np.r_[np.zeros(3), turn.as_quat()]
            frames = np.stack([np.vstack((base, turned(frame))) for frame in data["frames"]])
            frames[:, :, :3] += np.linspace(0, 1.5, 9)[:, None, None]*turn.apply([.2, -1., 0.])
            rig_ = dict(names=["root", *data["names"]], parents=[-1, *(p+1 for p in data["parents"])], fps=30,
                        rest=np.vstack((base, turned(data["rest"]))), frames=frames, meta=dict(format="ue", rootMotion=True))
            with self.subTest(degrees=degrees):
                _, root, report = asset.retarget(rig_, {})
                track = asset.ue_trajectory(rig_, report, len(root))
                np.testing.assert_allclose(track[-1], [.3, 1.5, 0.], atol=1e-7)
                np.testing.assert_allclose(track[:, :2], (root-root[0])[:, [0, 2]], atol=.003)

    def test_a_spine_with_other_names_still_bends(self):
        def lean(spine):
            """How far the neck of the master leans when the spine bends forward by 60 degrees."""
            data = clip(digits=())
            names, rest = data["names"], data["rest"]
            old = [names.index(n) for n in ("Spine", "Spine2")]
            keep = [i for i in range(len(names)) if i not in old]
            hips = names.index("Hips")
            new = ["Hips", *spine, *(names[i] for i in keep if i != hips)]
            parent = {n: p for n, p in zip(spine, ["Hips", *spine])}
            for i in keep:
                p = data["parents"][i]
                parent[names[i]] = None if p < 0 else spine[-1] if p in old else names[p]
            at = {names[i]: rest[i] for i in keep}
            for n, z in zip(spine, np.linspace(1.08, 1.4, len(spine))):
                at[n] = np.array([0, 0, z, 0, 0, 0, 1.])
            parents = [new.index(parent[n]) if parent[n] else -1 for n in new]
            points = np.array([at[n] for n in new])
            step, frame, world = Rotation.from_euler("x", 60/len(spine), degrees=True), points.copy(), []
            for i, n in enumerate(new):
                before = world[parents[i]] if i else Rotation.identity()
                if i:
                    frame[i, :3] = frame[parents[i], :3]+before.apply(points[i, :3]-points[parents[i], :3])
                world.append(before*step if n in spine else before)
                frame[i, 3:] = (world[i]*Rotation.from_quat(points[i, 3:])).as_quat()
            local, root, report = asset.retarget(dict(names=new, parents=parents, rest=points, fps=30,
                                                      frames=np.stack((points, frame, frame))), {})
            xyz, _ = posed(skeleton(77), local, root)
            bones = list(skeleton(77).bone_order_names)
            way = xyz[-1, bones.index("Neck1")]-xyz[-1, 0]
            return np.degrees(np.arctan2(way[2], way[1])), report

        usual, plain = lean(["Spine", "Spine1", "Spine2"])
        self.assertEqual([plain["mapping"][k] for k in ("spine", "spine2", "chest")], ["Spine", "Spine1", "Spine2"])
        self.assertFalse(any("pine" in w for w in plain["warnings"]))
        for spine, mapped, left in ((["Chest", "Chest2", "Chest3", "Chest4"], ["Chest", "Chest3", "Chest4"], "Chest2"),
                                    (["L5", "L3", "T12", "T8"], ["L5", "T12", "T8"], "L3")):
            with self.subTest(spine=spine):
                angle, report = lean(spine)
                self.assertEqual([report["mapping"][k] for k in ("spine", "spine2", "chest")], mapped)
                self.assertTrue(any(f"Unmapped spine bones: {left}." in w for w in report["warnings"]))
                self.assertLess(abs(angle-usual), 3.)

    def test_the_spine_of_known_rigs_and_of_the_caller_stays(self):
        manny = ["root", "pelvis", *(f"spine_0{i}" for i in range(1, 6)), "clavicle_l", "upperarm_l", "clavicle_r", "upperarm_r"]
        parents = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 6, 9]
        mapped = asset._named(manny)
        before = dict(mapped)
        self.assertEqual(asset._trunk(manny, parents, mapped), [])
        self.assertEqual(mapped, before)
        data = clip(digits=())
        data["names"][data["names"].index("Spine2")] = "Torso"
        mapping = asset.inspect_rig(data, dict(mapping=dict(spine="Torso")))["mapping"]
        self.assertEqual((mapping["spine"], mapping.get("chest")), ("Torso", None))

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

    def test_a_foot_with_a_bone_below_it_and_no_toes_is_told(self):
        data = clip(digits=())
        told = lambda **args: [w for w in asset.inspect_rig(data, args)["warnings"] if w.startswith("No toes")]  # noqa: E731
        self.assertEqual(told(), [])
        toes = asset.inspect_rig(data, {})["mapping"]["lefttoes"]
        data["names"][data["names"].index(toes)] = "forepaw"
        self.assertEqual(told(), ["No toes were recognised for the left foot, though it has a bone below it: forepaw. If that is the toes, name it as lefttoes in mapping."])
        self.assertEqual(told(mapping=dict(lefttoes="forepaw")), [])
        # Who leaves the toes out on purpose is not asked about them.
        self.assertEqual(told(mapping=dict(lefttoes=None)), [])

    def test_a_bvh_on_its_side_names_the_axes_that_fit(self):
        data = clip()
        upright = asset.inspect_rig(data, dict(source="inbox/a.bvh"))
        self.assertTrue(upright["ready"])
        self.assertFalse(any("inger" in w for w in upright["warnings"]))
        # What Blender makes of a file with Z up and Y forward when it is told Y up and -Z forward, and the other way round.
        for read, degrees, fits in ((dict(), 90, "bvhUp=Z and bvhForward=Y"), (dict(bvhUp="Z"), -90, "bvhUp=Y and bvhForward=-Z")):
            turn = Rotation.from_euler("x", degrees, degrees=True)
            lying = np.column_stack((turn.apply(data["rest"][:, :3]), (turn*Rotation.from_quat(data["rest"][:, 3:])).as_quat()))
            with self.subTest(read=read):
                args = dict(source="inbox/a.bvh", **read)
                report = asset.inspect_rig(dict(data, rest=lying), args)
                self.assertTrue(report["ready"], report.get("error"))
                self.assertEqual(report["restPose"]["from"], "frame")
                # No axis makes this bind pose stand. The sampled frames decide.
                flat = lying.copy()
                flat[:, :3] = np.arange(len(flat))[:, None]*[.1, 0., 0.]
                report = asset.inspect_rig(dict(data, rest=flat, frames=[lying]*4), args)
                self.assertFalse(report["ready"])
                self.assertIn(fits, report["error"])
        report = asset.inspect_rig(dict(data, rest=lying), dict(source="inbox/a.fbx"))
        self.assertTrue(any("no standing body" in w and "frame 0" in w for w in report["warnings"]))
        report = asset.inspect_rig(dict(data, rest=lying, frames=[lying]*3), dict(source="inbox/a.fbx"))
        self.assertFalse(report["ready"])
        self.assertIn("restSource", report["error"])

    def test_the_own_bvh_is_sent_to_the_converter(self):
        sk = skeleton(77)
        # Its rest pose is a chain of offsets along the bones, not a body that stands.
        points = np.column_stack((sk.neutral_joints.numpy()[:, [1, 0, 2]], np.tile([0., 0., 0., 1.], (77, 1))))
        report = asset.inspect_rig(dict(names=list(sk.bone_order_names), parents=sk.joint_parents.tolist(), rest=points),
                                   dict(source="inbox/walk.bvh"))
        self.assertFalse(report["ready"])
        self.assertIn("kimodo_convert", report["error"])

    def test_only_missing_fingers_are_told(self):
        few = asset.inspect_rig(clip(digits=("thumb", "index")), {})
        self.assertTrue(any("Unmapped finger joints" in w for w in few["warnings"]))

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
            rests = {}
            for file in ("source.fbx", "full.blend"):
                with self.subTest(file=file):
                    self.assertEqual(proof["files"][file]["sha256"], hashlib.sha256((folder/file).read_bytes()).hexdigest())
                    self.assertLess(proof["files"][file]["maxPositionErrorMetres"], .0002)
                    (folder/"request.json").write_text(json.dumps(dict(source=str(folder/file))), "utf8")
                    subprocess.run(cmd+[scripts/"motion_asset_blender.py", "request.json"], cwd=tmp, timeout=180, check=True)
                    data = json.loads((folder/"result.json").read_text("utf8"))
                    self.assertNotIn("error", data)
                    rests[file] = {name: np.asarray(place[:3], float) for name, place in zip(data["names"], data["rest"])}
                    actual, p, report = asset.retarget(data, {})
                    self.assertEqual(report["fingerJoints"], 38)
                    after, _ = posed(sk, actual, p)
                    # Bare FBX may carry the first pose as bind. A fingertip's direction can be recovered
                    # even when its exact axial twist can't. Compare all positions including the tips.
                    np.testing.assert_allclose(p-p[0], root-root[0], atol=2e-5)
                    np.testing.assert_allclose(after-after[:, :1], xyz-xyz[:, :1], atol=2e-5)
            # The bones of the FBX rest in the T-pose of the skeleton, not in the first frame of the clip. The other programs measure from there.
            rest = {name: place for name, place in zip(spec["names"], np.asarray(spec["rest"], float) @ [[1, 0, 0], [0, 0, 1], [0, -1, 0]])}      # Z is up in both files.
            for name, parent in ((sk.bone_order_names[j], sk.bone_order_names[p]) for j, p in enumerate(spec["parents"]) if p > 0):
                wanted = rest[name]-rest[parent]
                if np.linalg.norm(wanted) > .02:
                    for file, places in rests.items():
                        way = places[name]-places[parent]
                        self.assertGreater(way@wanted/np.linalg.norm(way)/np.linalg.norm(wanted), math.cos(math.radians(1.)), (file, name))
            # And it stands: Unity and Godot take the size of a body from the height of its hips at rest.
            places = np.array(list(rests["source.fbx"].values()))
            self.assertAlmostEqual(places[:, 2].min(), 0., places=3)
            self.assertAlmostEqual(rests["source.fbx"][sk.bone_order_names[0]][2], rest[sk.bone_order_names[0]][2]-min(place[2] for place in rest.values()), places=3)


    @unittest.skipUnless(os.getenv("RUYI_TEST_BLENDER") == "1", "Set RUYI_TEST_BLENDER=1 for real export and import")
    def test_bake_far_from_the_origin(self):
        import torch
        from compose import derive, export
        sk = skeleton(77)
        root = np.tile([0., 1., 3000.], (5, 1))
        local = np.tile(np.eye(3), (5, 77, 1, 1))
        local[:, 12] = Rotation.from_euler("x", np.arange(5)[:, None]*9., degrees=True).as_matrix()
        with tempfile.TemporaryDirectory() as tmp:
            report = dict(frames=5, rootMotion="travel")
            export(Path(tmp), save(Path(tmp), derive(local, root, sk, 0., torch.float32)), sk, report,
                   lambda text: None, unreal=False, blender=True)
            for row in report["exportReadback"]["files"].values():
                self.assertTrue(.0002 < row["maxPositionErrorMetres"] < .003, row)


def save(folder, motion):
    from kimodo.exports.motion_io import save_kimodo_npz
    save_kimodo_npz(str(folder/"motion.npz"), motion)
    return motion


if __name__ == "__main__":
    unittest.main()
