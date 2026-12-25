"""Target character mapping, retargeting, motion checks and local grant boundaries."""
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import motion_editor as editor
import motion_editor_rig as rig


def humanoid():
    names = ["Hips", "Spine", "Chest", "Neck", "Head"]
    parents = [-1, 0, 1, 2, 3]
    rest = [[0, 0, 0], [0, .2, 0], [0, .4, 0], [0, .65, 0], [0, .75, 0]]
    for s, side in [(1., "Left"), (-1., "Right")]:
        start = len(names)
        names += [side + part for part in ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg",
                                           "LowerLeg", "Foot", "Toes")]
        parents += [2, start, start + 1, start + 2, 0, start + 4, start + 5, start + 6]
        rest += [[s * .08, .6, 0], [s * .2, .6, 0], [s * .52, .6, 0], [s * .8, .6, 0],
                 [s * .11, -.1, 0], [s * .11, -.5, 0], [s * .11, -.95, 0], [s * .11, -1., .15]]
    return dict(names=names, parents=parents, rest=rest)


def target(sk):
    n = len(sk["names"])
    local = np.array(sk["rest"])
    for i, parent in enumerate(sk["parents"]):
        if parent >= 0:
            local[i] -= sk["rest"][parent]
    local[0, 1] = 1.
    quats = np.tile([0., 0., 0., 1.], (n, 1))
    return dict(profile="a" * 64, character="res://hero.tscn", skeleton="Root/Bones", skinnedMeshes=1,
                rootMotion="travel", names=sk["names"], mapping=rig.autodetect(sk["names"]),
                parents=sk["parents"], positions=local.tolist(), rotations=quats.tolist(), scales=[1.] * n,
                dependencies=[])


def motion(sk):
    root = np.array([[3., 1., 4.], [3.5, 1.1, 5.], [4., 1., 6.]])
    return dict(root_positions=root, local_rot_mats=np.tile(np.eye(3), (3, len(sk["names"]), 1, 1)))


class RigTests(unittest.TestCase):
    def setUp(self):
        self.sk = humanoid()
        self.rig = target(self.sk)
        self.data = motion(self.sk)

    def transfer(self):
        return rig.retarget(self.data, self.sk, self.rig, [0, 1, 2])

    def test_missing_or_unresolved_mesh_binding_explains_how_to_repair(self):
        for count in (None, False, True, -1, 0, 1.5):
            with self.assertRaisesRegex(ValueError, "MeshInstance3D Skeleton path, Skin and bone weights"):
                rig.profile(Path("unused"), "res://Walker.tscn", dict(self.rig, skinnedMeshes=count), {}, "travel")

    def test_identity_fk_and_input_unchanged(self):
        output = self.transfer()
        expected = self.data["root_positions"] - [3., 0., 4.]
        np.testing.assert_allclose(output["origin"], expected)
        for t in range(3):
            np.testing.assert_allclose(output["expected"][t]["positions"], np.array(self.sk["rest"]) + expected[t])
        np.testing.assert_array_equal(self.data["local_rot_mats"], motion(self.sk)["local_rot_mats"])
        self.assertEqual(output["targetRig"]["mapped"], len(self.sk["names"]))

    def test_target_facing_proportion_and_inplace(self):
        self.rig["rotations"][0] = Rotation.from_euler("y", 90, degrees=True).as_quat().tolist()
        self.rig["scales"][0] = 1.5
        output = self.transfer()
        self.assertAlmostEqual(output["targetRig"]["scale"], 1.5)
        np.testing.assert_allclose(output["origin"][-1], [3., 1., -1.5], atol=1e-7)
        self.rig["rootMotion"] = "inPlace"
        fixed = self.transfer()
        np.testing.assert_allclose(fixed["origin"], [[0, 1., 0], [0, 1.15, 0], [0, 1., 0]], atol=1e-7)
        self.assertEqual(output["tracks"], fixed["tracks"])

    def test_yup_facing_stays_in_scene_degrees(self):
        for yaw in (0., 13.68, 180.):
            self.rig["rotations"][0] = Rotation.from_euler("y", yaw, degrees=True).as_quat().tolist()
            self.assertAlmostEqual(self.transfer()["targetRig"]["facingDegrees"], yaw, delta=.001)

    def test_zup_facing_measures_front_in_scene_space(self):
        self.rig["up"] = [0., 0., 1.]
        for yaw in (0., 30., 90., 180.):
            self.rig["rotations"][0] = (Rotation.from_euler("z", yaw, degrees=True)
                                        * Rotation.from_euler("x", 90, degrees=True)).as_quat().tolist()
            self.assertAlmostEqual(self.transfer()["targetRig"]["facingDegrees"], yaw, delta=.001)

    def test_a_turned_parent_node_counts_towards_the_facing(self):
        for yaw in (0., 40., -120.):
            self.rig["turn"] = Rotation.from_euler("y", yaw, degrees=True).as_quat().tolist()
            self.assertAlmostEqual(self.transfer()["targetRig"]["facingDegrees"], yaw, delta=.001)

    def test_centimetre_rig_reports_metres(self):
        expected = editor.character_scale(self.rig)
        self.assertAlmostEqual(expected, .9932, places=4)
        self.rig["positions"] = (np.asarray(self.rig["positions"]) * 100).tolist()
        self.rig["metresPerUnit"] = .01
        self.assertAlmostEqual(editor.character_scale(self.rig), expected, places=4)
        output = self.transfer()
        self.assertAlmostEqual(output["targetRig"]["scale"], 100., places=3)

    def test_target_a_pose_and_source_turn(self):
        i = self.sk["names"].index("LeftUpperArm")
        j = self.sk["names"].index("LeftHand")
        self.rig["rotations"][i] = Rotation.from_euler("z", -35, degrees=True).as_quat().tolist()
        self.data["local_rot_mats"][1, 0] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        out = self.transfer()
        np.testing.assert_allclose(out["expected"][0]["positions"][j], [.8, 1.6, 0], atol=1e-7)
        np.testing.assert_allclose(out["expected"][1]["positions"][j], [.5, 1.7, .2], atol=1e-7)
        self.assertEqual(len(out["tracks"]), len(self.sk["names"]))

    def test_playback_axes_follow_target(self):
        self.rig["rotations"][0] = Rotation.from_euler("y", 45, degrees=True).as_quat().tolist()
        axes = rig.playback_axes(self.rig)
        self.assertEqual(axes["hip"], 0)
        self.assertEqual(axes["hipName"], "Hips")
        np.testing.assert_allclose(axes["up"], [0, 1, 0], atol=1e-6)
        np.testing.assert_allclose(axes["forward"], [0, 0, 1], atol=1e-6)

    def test_leaning_spines_and_uneven_hips_never_raise_forward_motion(self):
        # SOMA's reference head sits ahead of the hip centre. The head-hip line
        # used as vertical would turn a 100 m sprint into a several-metre climb.
        self.sk["rest"][self.sk["names"].index("Head")][2] += .028
        self.sk["rest"][self.sk["names"].index("LeftUpperLeg")][1] += .002
        self.data["root_positions"] = np.asarray([[0., 1., 0.], [15., 1., 50.], [30., 1., 100.]])
        target_lean = self.rig["names"].index("Head")
        self.rig["positions"][target_lean][2] -= .12
        output = self.transfer()
        np.testing.assert_allclose(np.asarray(output["origin"])[:, 1], 1., atol=1e-9)
        self.rig["rootMotion"] = "inPlace"
        np.testing.assert_allclose(self.transfer()["origin"], [[0., 1., 0.]] * 3, atol=1e-9)

    def test_rotated_skeleton_space_uses_real_scene_vertical(self):
        # A DCC import may have a +Z up local skeleton and a rotated parent.
        self.data["root_positions"][2, 1] = 1.2
        self.rig["rotations"][0] = Rotation.from_euler("x", 90, degrees=True).as_quat().tolist()
        self.rig["up"] = [0., 0., 1.]
        self.rig["positions"][0] = [0., 0., 1.]
        result = self.transfer()
        np.testing.assert_allclose(result["origin"], [[0., 0., 1.], [.5, -1., 1.1], [1., -2., 1.2]], atol=1e-7)
        np.testing.assert_allclose(rig.playback_axes(self.rig)["up"], [0., 0., 1.], atol=1e-7)
        self.rig["up"] = [0., 0., -1.]
        with self.assertRaisesRegex(ValueError, "vertical"):
            self.transfer()

    def test_contact_height_shift_is_constant_and_does_not_pin_airborne_feet(self):
        self.data["root_positions"][2, 1] = 1.2
        initial = self.transfer()
        self.data["foot_contacts"] = np.zeros((3, 6))
        self.data["foot_contacts"][1, 4] = 1.
        self.data["foot_contacts"][2, 2] = 1.  # SOMA toe end is not the ankle or toe.
        output = self.transfer()
        self.assertEqual(output["targetRig"]["supportFrames"], 1)
        self.assertAlmostEqual(output["targetRig"]["heightOffsetMetres"], -.1)
        np.testing.assert_allclose(np.diff(output["origin"], axis=0), np.diff(initial["origin"], axis=0))
        np.testing.assert_allclose(np.asarray(output["origin"])[:, 1], [.9, 1., 1.1])
        self.data["foot_contacts"] = np.zeros((3, 4))
        self.assertEqual(self.transfer(), initial)
        self.data["foot_contacts"] = np.ones((3, 3))
        with self.assertRaisesRegex(ValueError, "contact"):
            self.transfer()

    def test_overlap_rejects_unplayable_sequences(self):
        clips = [dict(frames=n, tracks=22) for n in [12, 20, 12]]
        editor.validate_clips(clips, 10)
        editor.validate_clips(clips, 0)
        for invalid in (11, 12, -1, 10.0, True, 121):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                editor.validate_clips(clips, invalid)
        with self.assertRaises(ValueError):
            editor.validate_clips(clips[:1], 2)
        with self.assertRaises(ValueError):
            editor.validate_clips(clips + [dict(frames=12, tracks=21)], 2)

    def test_playback_evidence_requires_every_seam_and_valid_peaks(self):
        clips = [dict(name=label, frames=30) for label in ("Idle", "Walk", "Stop")]
        seams = [dict(name=label, startFrame=end-8, endFrame=end, maxRootStepMetres=0.04, peakRotationDegrees=15.)
                 for label, end in [("Walk", 30), ("Stop", 52)]]
        valid = dict(phase="playback", names=["Idle", "Walk", "Stop"], skinnedMeshes=1, framesChecked=74.0,
                     transitions=2, seams=seams, maxRootStepMetres=.05, rootPeakFrame=21,
                     peakRotationDegrees=18., rotationPeakFrame=22)
        editor.validate_runtime(valid, clips, 8, 74, 1)
        self.assertIs(type(valid["framesChecked"]), int)
        for invalid in (dict(phase="create"), dict(framesChecked=73), dict(skinnedMeshes=2),
                        dict(rootPeakFrame=74), dict(rotationPeakFrame=-1), dict(transitions=3),
                        dict(seams=seams[:1]), dict(seams=seams[::-1]), dict(maxRootStepMetres=.01),
                        dict(peakRotationDegrees=181.), dict(rotationPeakFrame=float("inf")),
                        dict(seams=[dict(seams[0], peakRotationDegrees=float("nan")), seams[1]])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                editor.validate_runtime({**valid, **invalid}, clips, 8, 74, 1)

    def test_names_of_known_skeletons_give_their_roles(self):
        # Per side: shoulder, upper arm, lower arm, hand, upper leg, lower leg, foot, toes. {S} is Left or Right, {s} L or R, {w} left or right. "-" is a role without a bone.
        smpl = "collar shoulder elbow wrist hip knee ankle foot"
        godot = "{S}Shoulder {S}UpperArm {S}LowerArm {S}Hand {S}UpperLeg {S}LowerLeg {S}Foot {S}Toes"
        table = [
            ("Mixamo", " ".join("mixamorig:{S}"+n for n in "Shoulder Arm ForeArm Hand UpLeg Leg Foot ToeBase".split())),
            ("SOMA, CMU", "{S}Shoulder {S}Arm {S}ForeArm {S}Hand {S}Leg {S}Shin {S}Foot {S}ToeBase"),
            ("Godot, VRM", godot),
            ("Unreal, ball joints are read by the asset import", "clavicle_{s} upperarm_{s} lowerarm_{s} hand_{s} thigh_{s} calf_{s} foot_{s} ball_{s}",
             "clavicle_{s} upperarm_{s} lowerarm_{s} hand_{s} thigh_{s} calf_{s} foot_{s} -"),
            ("a helper at the ankle beside a real foot", "clavicle_{s} upperarm_{s} lowerarm_{s} hand_{s} thigh_{s} calf_{s} foot_{s} ball_{s}",
             "clavicle_{s} upperarm_{s} lowerarm_{s} hand_{s} thigh_{s} calf_{s} foot_{s} -", "ankle_{s}"),
            ("the same helper beside a foot without toes", "clavicle_{s} upperarm_{s} lowerarm_{s} hand_{s} thigh_{s} calf_{s} foot_{s}",
             "clavicle_{s} upperarm_{s} lowerarm_{s} hand_{s} thigh_{s} calf_{s} foot_{s} -", "ankle_{s}"),
            ("a collar of cloth beside a clavicle", "clavicle_{s} upperarm_{s} lowerarm_{s} hand_{s} thigh_{s} calf_{s} foot_{s} toe_{s}", None, "collar_{s}"),
            ("a collar of cloth beside a shoulder", "shoulder.{s} arm.{s} forearm.{s} hand.{s} thigh.{s} shin.{s} foot.{s} toe.{s}", None, "collar.{s}"),
            ("a collar that is the clavicle, as in Daz", "{s}Collar {s}UpperArm {s}ForeArm {s}Hand {s}Thigh {s}Shin {s}Foot {s}Toe"),
            ("Rigify", " ".join("DEF-"+n+".{s}" for n in "shoulder upper_arm forearm hand thigh shin foot toe".split())),
            ("Biped", " ".join("Bip001 {s} "+n for n in ("Clavicle", "UpperArm", "Forearm", "Hand", "Thigh", "Calf", "Foot", "Toe0"))),
            ("SMPL", " ".join("{w}_"+n for n in smpl.split())),
            ("SMPL, short sides in front", " ".join("{s}_"+n.title() for n in smpl.split())),
            ("SMPL, short sides behind", " ".join(n+"_{s}" for n in smpl.split())),
            ("a clavicle that is called so, and a shoulder for the upper arm", "{s}_Clavicle {s}_Shoulder {s}_Elbow {s}_Wrist {s}_Hip {s}_Knee {s}_Ankle {s}_Toe"),
            ("a clavicle, a shoulder and an upper arm: the roles stay as before", "{s}_Clavicle {s}_UpperArm {s}_Elbow {s}_Wrist {s}_Hip {s}_Knee {s}_Foot {s}_Toe",
             "{s}_Shoulder {s}_UpperArm {s}_Elbow {s}_Wrist {s}_Hip {s}_Knee {s}_Foot {s}_Toe", "{s}_Shoulder"),
            ("a shoulder that is the clavicle", "{S}Shoulder {S}Arm {S}ForeArm {S}Hand {S}UpLeg {S}Leg {S}Foot {S}Toe_End", "{S}Shoulder {S}Arm {S}ForeArm {S}Hand {S}UpLeg {S}Leg {S}Foot -"),
            ("a collar and an upper arm", "{S}Collar {S}UpperArm {S}Elbow {S}Wrist {S}Hip {S}Knee {S}Foot {S}Toes"),
            *((f"an ankle with {toe} below it", "{S}Shoulder {S}UpperArm {S}LowerArm {S}Hand {S}UpperLeg {S}LowerLeg {S}Ankle {S}"+toe) for toe in ("Toe", "ToeBase", "Toes", "Toe0")),
            ("short sides, an ankle and a toe", "{s}_Shoulder {s}_UpperArm {s}_Elbow {s}_Wrist {s}_Hip {s}_Knee {s}_Ankle {s}_Toe"),
        ]
        for label, names, *more in table:
            expected, extra = (more+[None, None])[:2]
            sides = [dict(S=side, s=side[0], w=side.lower()) for side in ("Left", "Right")]
            given = [name for words in sides for name in self.split(f"{names} {extra or ''}", words)]
            found = rig.autodetect(given)
            for words in sides:
                with self.subTest(label, side=words["S"]):
                    want = self.split(expected or names, words)
                    self.assertEqual([found.get(words["w"]+limb, "-") for limb in rig.LIMB], want)

    @staticmethod
    def split(names, words):
        """The names of one side. Those of Biped have blanks in them."""
        return [name.format(**words) for name in re.findall(r"Bip001 \{s\} \S+|\S+", names)]

    def test_spine_and_limb_aliases(self):
        mix = rig.autodetect(["mixamorigHips", "mixamorigLeftUpLeg", "mixamorigLeftLeg", "LeftFoot",
                              "Spine", "Spine1", "Spine2", "upper_arm.R", "forearm.R"])
        self.assertEqual(mix["leftupperleg"], "mixamorigLeftUpLeg")
        self.assertEqual(mix["leftlowerleg"], "mixamorigLeftLeg")
        self.assertEqual(mix["chest"], "Spine2")
        self.assertEqual(mix["spine2"], "Spine1")
        self.assertEqual(mix["rightupperarm"], "upper_arm.R")
        biped = rig.autodetect(["Bip001 Pelvis", "Bip001 L Thigh", "Bip001 L Calf", "Bip001 L Foot", "Bip001 L Toe0", "Bip001 R Foot", "Bip001 R Toe0"])
        self.assertEqual([biped.get(role) for role in ("leftfoot", "lefttoes", "righttoes")], ["Bip001 L Foot", "Bip001 L Toe0", "Bip001 R Toe0"])
        smpl = rig.autodetect(["pelvis", "left_collar", "left_shoulder", "left_ankle", "left_foot"])
        self.assertEqual(smpl["leftupperarm"], "left_shoulder")
        self.assertEqual(smpl["leftfoot"], "left_ankle")
        self.assertEqual(smpl["lefttoes"], "left_foot")
        soma = rig.autodetect(["Hips", "Spine1", "Spine2", "Chest", "LeftLeg", "LeftShin", "LeftArm"])
        self.assertEqual(soma["leftupperleg"], "LeftLeg")
        self.assertEqual(soma["leftlowerleg"], "LeftShin")
        self.assertNotIn("leftupperleg", rig.autodetect(["LeftUpLeg", "Left_Up_Leg"]))

    def unnamed(self, *, turn=None, facing=1., names=None):
        """The same body with names that say nothing."""
        names = names or [f"bone_{i}" for i in range(len(self.sk["names"]))]
        rest = np.array(self.sk["rest"])*[1, 1, facing]
        return names, self.sk["parents"], rest if turn is None else rest @ turn.T, np.array([0., 1., 0.]) if turn is None else turn[:, 1]

    def test_names_that_say_nothing_are_told_by_shape(self):
        asked = {role: self.sk["names"].index(name) for role, name in rig.autodetect(self.sk["names"]).items()}
        for label, options in (("upright", {}), ("z up", dict(turn=Rotation.from_euler("x", 90, degrees=True).as_matrix())),
                               ("turned", dict(turn=Rotation.from_euler("y", 130, degrees=True).as_matrix()))):
            with self.subTest(label):
                names, parents, rest, up = self.unnamed(**options)
                found = rig.by_shape(names, parents, rest, up)
                self.assertEqual({role: names.index(name) for role, name in found.items()}, asked)
        # A body that faces the other way has its left on the other side.
        names, parents, rest, up = self.unnamed(facing=-1.)
        found = rig.by_shape(names, parents, rest, up)
        self.assertEqual(names.index(found["leftfoot"]), asked["rightfoot"])
        self.assertEqual(names.index(found["lefthand"]), asked["righthand"])
        # Two necks, a crown above the head, and both.
        head, neck = self.sk["names"].index("Head"), self.sk["parents"][self.sk["names"].index("Head")]
        tall = np.ptp(np.array(self.sk["rest"])[:, 1])
        def longer(*steps):
            names, parents, rest, up = self.unnamed()
            parents, rest = [*parents], [*rest]
            for step in steps:
                parents.append(len(rest) if len(rest) > len(names) or step is None else head)
                parents[-1] = head if len(rest) == len(names) else len(rest)-1
                rest.append(rest[parents[-1]]+np.array([0, step*tall, 0]))
            return rig.by_shape([f"bone_{i}" for i in range(len(rest))], parents, np.array(rest), up)
        self.assertEqual((longer(.11)["head"], longer(.11)["neck"]), (f"bone_{head}", f"bone_{neck}"))
        first = len(self.sk["names"])
        two = longer(.04)
        self.assertEqual((two["head"], two["neck2"], two["neck"]), (f"bone_{first}", f"bone_{head}", f"bone_{neck}"))
        both = longer(.04, .11)
        self.assertEqual((both["head"], both["neck2"], both["neck"]), (f"bone_{first}", f"bone_{head}", f"bone_{neck}"))
        # With wings nobody can tell which of the two are the arms.
        names, parents, rest, up = self.unnamed()
        parents, rest, chest = [*parents], [*rest], parents[[i for i, n in enumerate(self.sk["names"]) if n == "LeftShoulder"][0]]
        for way in (1, -1):
            for k in range(4):
                parents.append(chest if k == 0 else len(rest)-1)
                rest.append(rest[chest]+np.array([way*(.05+.45*k), .05, -.1]))
        self.assertEqual(rig.by_shape([f"bone_{i}" for i in range(len(rest))], parents, np.array(rest), up), {})
        # Nothing is guessed from half a body or from a table.
        keep = [i for i, name in enumerate(self.sk["names"]) if "Right" not in name]
        parents = [keep.index(self.sk["parents"][i]) if self.sk["parents"][i] >= 0 else -1 for i in keep]
        self.assertEqual(rig.by_shape([f"b{i}" for i in keep], parents, np.array(self.sk["rest"])[keep], [0, 1, 0]), {})
        table = [[0, 1, 0]]+[[x, y, z] for x in (-.5, .5) for z in (-.3, .3) for y in (1, .5, 0)]
        self.assertEqual(rig.by_shape([f"b{i}" for i in range(13)], [-1]+[0 if i % 3 == 0 else i for i in range(12)], table, [0, 1, 0]), {})

    def test_a_profile_says_when_the_shape_told_and_what_stops_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp).resolve()/"project.godot"
            marker.touch()
            (marker.parent/"hero.tscn").write_text("character")
            grant = lambda probe, mapping={}: rig.profile(marker, "res://hero.tscn", probe, mapping, "travel")  # noqa: E731
            named = grant(self.rig)
            self.assertNotIn("matched", named)
            # Hair may be uneven, a thigh may not.
            count = len(self.rig["names"])
            hair = dict(self.rig, names=[*self.rig["names"], "hair", "curl"], parents=[*self.rig["parents"], self.rig["names"].index("Head"), count],
                        uneven=["hair"], **{key: [*self.rig[key], *[value]*2] for key, value in
                                            dict(positions=[0., .1, 0.], rotations=[0., 0., 0., 1.], scales=1.).items()})
            loose = grant(hair)
            rig.validate(marker, loose)
            self.assertEqual(loose["uneven"], ["hair"])
            self.assertEqual(rig.retarget(self.data, self.sk, loose, [0])["loose"], [count, count+1])
            self.assertNotIn("uneven", named)
            self.assertNotIn("loose", rig.retarget(self.data, self.sk, named, [0]))
            with self.assertRaisesRegex(ValueError, "LeftUpperLeg"):
                grant(dict(self.rig, uneven=["LeftUpperLeg"]))
            blank = dict(self.rig, names=[f"bone_{i}" for i in range(len(self.rig["names"]))])
            told = grant(blank)
            self.assertEqual((told["matched"], set(told["mapping"])), ("shape", set(named["mapping"])))
            rig.validate(marker, told)
            with self.assertRaisesRegex(ValueError, "--mapping.*bone_0"):
                grant(dict(blank, positions=[[0., .1, 0.]]*len(blank["names"])))

    def test_bad_bone_mapping_and_scale(self):
        for invalid in ("LeftUpperArm", "RightLowerArm", "Missing"):
            self.rig["mapping"]["lefthand"] = invalid
            with self.assertRaisesRegex(ValueError, "Invalid mapping"):
                self.transfer()
        self.rig = target(self.sk)
        self.rig["mapping"].update(lefthand="RightHand", righthand="LeftHand")
        with self.assertRaisesRegex(ValueError, "hierarchy"):
            self.transfer()
        self.rig = target(self.sk)
        self.rig["scales"][1] = 0.
        with self.assertRaisesRegex(ValueError, "rest transforms"):
            self.transfer()
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            rig.order([1, 0])

    def test_local_assets_and_profile_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            marker = root / "project.godot"
            marker.touch()
            (root / "hero.tscn").write_text("character")
            other = root / "skin.res"
            other.write_bytes(b"skin")
            self.rig["dependencies"] = ["res://skin.res"]
            profile = rig.profile(marker, "res://hero.tscn", self.rig, {}, "travel")
            rig.validate(marker, profile)
            with self.assertRaisesRegex(ValueError, "profile changed"):
                rig.validate(marker, dict(profile, rootMotion="inPlace"))
            other.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "profile changed"):
                rig.validate(marker, profile)
            for name in ("../x", "res:///x", "res://../x", "res://C:/a", "res://hero.tscn:stream", "http://x"):
                with self.assertRaises(ValueError):
                    rig.project_path(marker, name)

    def test_report_incomplete_or_wrong(self):
        evidence = dict(profile=self.rig["profile"], mapped=len(self.rig["mapping"]), scale=1., rootMotion="travel",
                        skinnedMeshes=1, maxPositionErrorMetres=.001, maxRotationErrorDegrees=.1)
        expected = len(self.rig["mapping"]) + 1
        editor.check_rig_report(self.rig, dict(tracks=expected, targetRig=evidence))
        for patch in (dict(profile="b" * 64), dict(mapped=1), dict(scale=float("inf")),
                      dict(maxPositionErrorMetres=.003), dict(maxRotationErrorDegrees=float("nan"))):
            with self.assertRaises(ValueError):
                editor.check_rig_report(self.rig, dict(tracks=expected, targetRig={**evidence, **patch}))
        info = dict(evidence, supportFrames=7., heightOffsetMetres=-.1, supportHeightP95Metres=.01)
        result = dict(tracks=expected, frames=9, targetRig=info)
        editor.check_rig_report(self.rig, result)
        self.assertIs(type(info["supportFrames"]), int)
        for patch in (dict(supportFrames=10), dict(supportFrames=2.2), dict(supportHeightP95Metres=-.1),
                      dict(heightOffsetMetres=float("nan"))):
            with self.assertRaisesRegex(ValueError, "support"):
                editor.check_rig_report(self.rig, dict(result, targetRig={**info, **patch}))

    def test_sampling_hits_peak_and_contact_cut(self):
        data = dict(local_rot_mats=np.tile(np.eye(3), (120, 30, 1, 1)), foot_contacts=np.zeros((120, 4)))
        data["foot_contacts"][32:89, :] = 1
        data["local_rot_mats"][51, 10] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        seam = dict(startFrame=17, endExclusive=34, peakPair=[29, 30])
        frames = editor.inspection_frames(data, {"rlink": {"seams": [seam]}})
        self.assertLessEqual(len(frames), 12)
        self.assertTrue({0, 60, 119, 29, 30, 32, 89, 50, 51}.issubset(frames))


if __name__ == "__main__":
    unittest.main()
