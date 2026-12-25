"""Fingers of characters with other names, rest poses, bone rolls, axes, units and numbers of joints."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import motion_editor as editor
import motion_editor_fingers as fingers
import motion_editor_rig as rig
import motion_keys_solve as solver

SK = compose.skeleton(77)
NAMES = list(SK.bone_order_names)
MASTER = dict(names=NAMES, parents=SK.joint_parents.tolist(), rest=SK.neutral_joints.tolist())
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
MIXAMO = dict(hips="Hips", spine="Spine", chest="Spine2", neck="Neck", head="Head", shoulder="{S}Shoulder", upperarm="{S}Arm",
              lowerarm="{S}ForeArm", hand="{S}Hand", upperleg="{S}UpLeg", lowerleg="{S}Leg", foot="{S}Foot", toes="{S}ToeBase",
              digit="{S}Hand{D}{n}", tip="{S}Hand{D}{n}")
UNREAL = dict(hips="pelvis", spine="spine_01", chest="spine_03", neck="neck_01", head="head", shoulder="clavicle_{s}",
              upperarm="upperarm_{s}", lowerarm="lowerarm_{s}", hand="hand_{s}", upperleg="thigh_{s}", lowerleg="calf_{s}",
              foot="foot_{s}", toes="toe_{s}", digit="{d}_0{n}_{s}", metacarpal="{d}_metacarpal_{s}")
RIGIFY = dict(hips="hips", spine="spine", chest="chest", neck="neck", head="head", shoulder="DEF-shoulder.{s1}", upperarm="DEF-upper_arm.{s1}",
              lowerarm="DEF-forearm.{s1}", hand="DEF-hand.{s1}", upperleg="DEF-thigh.{s1}", lowerleg="DEF-shin.{s1}", foot="DEF-foot.{s1}",
              toes="DEF-toe.{s1}", digit="DEF-f_{d}.0{n}.{s1}", thumb="DEF-thumb.0{n}.{s1}", metacarpal="DEF-palm.0{m}.{s1}")


def turned(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def build(style, *, arms=0., curl=(0., 0., 0.), digits=DIGITS, joints=3, thumb=3, metacarpals=False, tips=False, roll=0,
          axis=(0., 1., 0.), mirrored=False, zup=False, units=1., size=1., wrist=0.):
    """A character from points in the world. Bones point along `axis` of their own, with any roll about it."""
    rng, points, bones = np.random.default_rng(roll), {}, []

    def bone(name, parent, at, way=None):
        points[name] = np.asarray(at, float)
        bones.append((name, parent, way))
    for role, parent, at in (("hips", None, (0, 1., 0)), ("spine", "hips", (0, 1.12, 0)), ("chest", "spine", (0, 1.3, 0)),
                             ("neck", "chest", (0, 1.5, 0)), ("head", "neck", (0, 1.6, .02))):
        bone(style[role], parent and style[parent], at, (0., 1., 0.))
    ends = {}
    for side, x in (("left", 1.), ("right", -1.)):
        words = dict(S=side.capitalize(), s=side[0], s1=side[0].upper())
        name = lambda role, **more: style[role].format(**words, **more)  # noqa: E731
        flip = np.array([x, 1., 1.])
        bone(name("shoulder"), style["chest"], flip*(.03, 1.44, 0))
        root, down = np.array([.17, 1.44, 0.]), turned("z", -arms)
        place = lambda v: flip*(root+down @ v)  # noqa: E731
        bone(name("upperarm"), name("shoulder"), place(np.zeros(3)))
        bone(name("lowerarm"), name("upperarm"), place(np.array([.27, 0, 0])))
        bone(name("hand"), name("lowerarm"), place(np.array([.52, 0, 0])), flip*(down @ (1., 0., 0.)))
        # The hand is turned about the forearm at rest, as in a character that stands with its palms to the thighs.
        palm = lambda v: place(np.array([.52, 0, 0])+turned("x", wrist) @ v)  # noqa: E731
        for m, digit in enumerate(digits):
            style_of = "thumb" if digit == "thumb" and "thumb" in style else "digit"
            count = thumb if digit == "thumb" else joints
            parent = name("hand")
            if digit == "thumb":
                at, turn = np.array([.025, -.012, .03]), turned("y", -35.) @ turned("z", -25.)
                lengths = (.045, .03, .025) if thumb == 3 else (.06, .035)
                at = at if count > 1 else at*1.2
            else:
                width = dict(index=.026, middle=.004, ring=-.016, pinky=-.034)[digit]
                at, turn = np.array([.095-abs(width-.004)*.35, 0., width]), turned("y", -width*200.)
                lengths = {3: (.042, .026, .022), 2: (.045, .04), 1: (.09,)}[joints]
                if metacarpals:
                    joint = name("metacarpal", d=digit, D=digit.capitalize(), m=m)
                    bone(joint, parent, palm(at*(.3, 1., .6)))
                    parent = joint
            for n in range(1, count+1):
                if digit != "thumb":
                    turn = turn @ turned("z", -curl[n-1])
                joint = name(style_of, d=digit, D=digit.capitalize(), n=n)
                way = flip*(down @ turned("x", wrist) @ turn @ (1., 0., 0.))
                bone(joint, parent, palm(at), way)
                parent, at = joint, at+turn @ (lengths[n-1], 0., 0.)
            if tips:
                bone(name("tip", d=digit, D=digit.capitalize(), n=count+1), parent, palm(at), way)
            ends[joint] = palm(at)
        for role, above, at in (("upperleg", None, (.1, .95, 0)), ("lowerleg", "upperleg", (.11, .52, .01)),
                                ("foot", "lowerleg", (.12, .09, 0)), ("toes", "foot", (.12, .02, .13))):
            bone(name(role), name(above) if above else style["hips"], flip*at, (0., 0., 1.) if role == "toes" else None)
    names, axis = [b[0] for b in bones], np.array(axis, float)
    parents = [-1 if b[1] is None else names.index(b[1]) for b in bones]
    world = {}
    for i, (name, _, way) in enumerate(bones):
        child = next((j for j, p in enumerate(parents) if p == i), None)
        way = points[names[child]]-points[name] if way is None else way
        own = -axis if mirrored and ("_r" in name or "Right" in name) else axis
        swing = fingers._swing(own, np.asarray(way, float))
        world[i] = swing @ Rotation.from_rotvec(axis*rng.uniform(-np.pi, np.pi)).as_matrix()
    ends = {name: world[names.index(name)].T @ (at-points[name]) for name, at in ends.items()}
    whole = turned("x", 90.) if zup else np.eye(3)
    positions, rotations = [], []
    for i, name in enumerate(names):
        p = parents[i]
        base = np.eye(3) if p < 0 else world[p]
        at = points[name] if p < 0 else base.T @ (points[name]-points[names[p]])
        positions.append((whole @ at if p < 0 else at)*size*units)
        rotations.append(Rotation.from_matrix(whole @ world[i] if p < 0 else base.T @ world[i]).as_quat())
    probe = dict(names=names, parents=parents, positions=np.array(positions).tolist(), rotations=np.array(rotations).tolist(),
                 scales=[1.]*len(names), skeleton="Root/Bones", skinnedMeshes=1, dependencies=[],
                 up=[0., 0., 1.] if zup else [0., 1., 0.], metresPerUnit=1./units)
    return probe, {name: v*size*units for name, v in ends.items()}


def granted(probe, overrides=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        (root / "project.godot").touch()
        (root / "hero.tscn").write_text("character")
        return rig.profile(root / "project.godot", "res://hero.tscn", probe, overrides or {}, "travel")


def motion():
    """A master whose arms, hands and fingers move."""
    n, shapes = 9, ["open", "grip", "relaxed", "point", dict(index=.6, thumb=.6), dict.fromkeys(DIGITS, 1.), dict(index=-.3, middle=.5, spread=1.),
                    dict(index=[0, 1, 1], ring=[1, .2, .1], pinky=.3, thumb=0.), dict(dict.fromkeys(DIGITS, 0.), spread=1.)]
    r = np.tile(np.eye(3), (n, 77, 1, 1))
    wave = np.sin(np.arange(n)*.7)[:, None]
    for joint, axis in (("Hips", (.1, .9, .1)), ("Chest", (.2, .1, .1)), ("LeftArm", (.2, .3, -.9)), ("RightArm", (.4, -.3, .8)), ("LeftForeArm", (.2, -.8, 0)),
                        ("RightForeArm", (.1, .9, 0)), ("LeftHand", (.5, .2, .4)), ("RightHand", (-.4, .3, .5)), ("LeftLeg", (-.6, .1, .1))):
        r[:, NAMES.index(joint)] = Rotation.from_rotvec(wave*np.array(axis)).as_matrix()
    for side, spec in solver.SIDES.items():
        for t, shape in enumerate(shapes):
            r[t, list(spec["fingers"])] = solver.finger_joints(side, shape)
    return dict(local_rot_mats=r, root_positions=np.c_[np.zeros(n), np.full(n, 1.), np.arange(n)*.03])


def unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def seen(directions, turns, first, last):
    """Directions in the palm that a hand carries, from where its two outer knuckles rest, seen from the wrist."""
    along = unit(first+last)
    up = unit(np.cross(along, first-last))
    return np.einsum("fji,fj->fi", turns, directions) @ np.stack((along, up, np.cross(along, up)), axis=1)


class FingerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = motion()
        r, parents = cls.data["local_rot_mats"], MASTER["parents"]
        rest, world, at = np.array(MASTER["rest"]), r.copy(), np.zeros((len(r), 77, 3))
        for j, p in enumerate(parents):
            if p >= 0:
                world[:, j] = world[:, p] @ r[:, j]
                at[:, j] = at[:, p]+world[:, p] @ (rest[j]-rest[p])
        cls.master = {name: at[:, j] for j, name in enumerate(NAMES)}
        cls.turns = {name: world[:, j] for j, name in enumerate(NAMES)}

    def play(self, hero):
        return rig.retarget(self.data, MASTER, hero, list(range(len(self.data["root_positions"]))))

    def worst(self, hero, ends, joints=3, knuckles=("index", "pinky"), digits=DIGITS, thumb=3):
        """Degrees between the end of each finger and the one of the master, each seen from its own palm."""
        out, names = self.play(hero), hero["names"]
        position = np.array([row["positions"] for row in out["expected"]])
        rotation = Rotation.from_quat(np.array([row["rotations"] for row in out["expected"]]).reshape(-1, 4)).as_matrix().reshape(*position.shape, 3)
        rows = {}
        for side in ("left", "right"):
            S, mapping = side.capitalize()+"Hand", hero["mapping"]
            hand, (rest, bind, _, _) = names.index(mapping[side+"hand"]), rig.rest_pose(hero)
            spot = lambda at, joint, wrist: np.asarray(at[joint])-at[wrist]  # noqa: E731
            palm = [rotation[:, hand] @ bind[hand].T, *(spot(rest, names.index(mapping[side+d+"proximal"]), hand) for d in knuckles)]
            theirs = [self.turns[S], *(spot(MASTER["rest"], NAMES.index(S+d.capitalize()+"2"), NAMES.index(S)) for d in knuckles)]
            for digit in digits:
                name = [mapping[role] for role in fingers.CHAINS[side][digit] if role in mapping][-1]
                i = names.index(name)
                way = (rotation[:, i] @ ends[name][:, None])[..., 0]
                count = thumb if digit == "thumb" else joints
                start = (4 if digit != "thumb" else 3)-(3-count)
                want = self.master[f"{S}{digit.capitalize()}End"]-self.master[f"{S}{digit.capitalize()}{start}"]
                dot = np.sum(seen(unit(way), *palm)*seen(unit(want), *theirs), axis=-1)
                rows[side+digit] = float(np.degrees(np.arccos(np.clip(dot, -1., 1.))).max())
        return rows

    def test_three_skeletons_follow_the_fingers(self):
        cases = (
            ("mixamo, T pose, tips, any roll", dict(style=MIXAMO, tips=True, roll=1), {}),
            ("unreal, A pose, curled, metacarpals, centimetres, Z up, mirrored bones", dict(
                style=UNREAL, arms=45., curl=(15., 20., 10.), metacarpals=True, roll=2, axis=(1., 0., 0.), mirrored=True, zup=True,
                units=100., wrist=25.), {}),
            ("blender, A pose, three fingers of two joints, large", dict(
                style=RIGIFY, arms=30., curl=(10., 15.), digits=("thumb", "index", "middle", "pinky"), joints=2, thumb=2, roll=3, size=1.7),
             dict(joints=2, thumb=2, digits=("thumb", "index", "middle", "pinky"))))
        for title, spec, ask in cases:
            with self.subTest(title):
                spec = dict(spec)
                probe, ends = build(spec.pop("style"), **spec)
                worst = self.worst(granted(probe), ends, **ask)
                self.assertLess(max(worst.values()), .1, worst)

    def test_the_body_moves_as_before(self):
        """Profiles without fingers stay valid, and fingers change no other bone by a bit. The knuckles tell where a palm faces."""
        for spec in (dict(style=MIXAMO, tips=True), dict(style=UNREAL, arms=45., metacarpals=True, zup=True, units=100., axis=(1., 0., 0.))):
            spec = dict(spec)
            probe, _ = build(spec.pop("style"), **spec)
            hero = granted(probe)
            old = dict(hero, mapping={role: name for role, name in hero["mapping"].items() if role not in fingers.ROLES})
            new, before = self.play(hero), self.play(old)
            self.assertEqual(new["origin"], before["origin"])
            tracks = {row["index"]: row["rotations"] for row in new["tracks"]}
            self.assertGreater(len(tracks), len(before["tracks"]))
            hands = {hero["names"].index(hero["mapping"][side+"hand"]) for side in ("left", "right")}
            self.assertTrue(all(tracks[row["index"]] == row["rotations"] for row in before["tracks"] if row["index"] not in hands))
            extra = {hero["names"][i] for i in tracks}-{hero["names"][row["index"]] for row in before["tracks"]}
            self.assertTrue(all(fingers.digit_of(name) for name in extra))
            editor.check_rig_report(hero, dict(tracks=len(tracks)+1, frames=9, targetRig=dict(
                new["targetRig"], maxPositionErrorMetres=0., maxRotationErrorDegrees=0.)))

    def test_arms_that_rest_lower_bend_no_wrist(self):
        """A palm goes where the one of the master goes, however the character rests."""
        for title, spec in (("T pose", dict(style=MIXAMO, tips=True)), ("A pose", dict(style=RIGIFY, arms=30., roll=3)),
                            ("A pose, hands turned, Z up", dict(style=UNREAL, arms=45., wrist=25., metacarpals=True, zup=True, units=100., roll=2))):
            for known in (True, False):
                with self.subTest(title, fingers=known):
                    spec_of = dict(spec)
                    probe, _ = build(spec_of.pop("style"), **spec_of)
                    hero = granted(probe)
                    at = {role: hero["names"].index(name) for role, name in hero["mapping"].items()}
                    if not known:
                        hero["mapping"] = {role: name for role, name in hero["mapping"].items() if role not in fingers.ROLES}
                    out, whole = self.play(hero), turned("x", -90.) if spec.get("zup") else np.eye(3)
                    points = np.array([row["positions"] for row in out["expected"]]) @ whole.T
                    for side in ("left", "right"):
                        S = side.capitalize()+"Hand"
                        ways = [(points[:, at[side+"indexproximal"]]+points[:, at[side+"pinkyproximal"]])/2-points[:, at[side+"hand"]],
                                points[:, at[side+"indexproximal"]]-points[:, at[side+"pinkyproximal"]]]
                        wants = [(self.master[S+"Index2"]+self.master[S+"Pinky2"])/2-self.master[S], self.master[S+"Index2"]-self.master[S+"Pinky2"]]
                        ways[1], wants[1] = np.cross(*ways), np.cross(*wants)
                        off = [np.degrees(np.arccos(np.clip(np.sum(unit(a)*unit(b), axis=-1), -1, 1))).max() for a, b in zip(ways, wants)]
                        # The metacarpals of the master move its knuckles by up to 3 degrees, seen from the wrist. Without
                        # its fingers only the direction of the forearm is known. That of a hand is close to it.
                        self.assertLess(off[0], 3.5 if known else 15., off)
                        if known:
                            self.assertLess(off[1], 3.5, off)

    def test_names_of_many_tools(self):
        def lines(hand, *chains):
            names, parents = ["Hand"], [-1]
            for chain in chains:
                for k, name in enumerate(chain):
                    parents.append(len(names)-1 if k else 0)
                    names.append(name)
            rest = [np.zeros(3)]
            for chain in chains:
                rest += [np.array([.09+.03*k, 0., 0.]) for k in range(len(chain))]
            return fingers.detect(names, parents, np.array(rest), {hand: "Hand"})
        index = ["leftindexproximal", "leftindexintermediate", "leftindexdistal"]
        for chain in (["mixamorig:LeftHandIndex1", "mixamorig:LeftHandIndex2", "mixamorig:LeftHandIndex3", "mixamorig:LeftHandIndex4"],
                      ["index_01_l", "index_02_l", "index_03_l"], ["LeftIndexProximal", "LeftIndexIntermediate", "LeftIndexDistal"],
                      ["f_index.01.L", "f_index.02.L", "f_index.03.L", "f_index.03.L_end"], ["IndexFinger1_L", "IndexFinger2_L", "IndexFinger3_L"],
                      ["Bip001 L Finger1", "Bip001 L Finger11", "Bip001 L Finger12", "Bip001 L Finger1Nub"], ["left_index1", "left_index2", "left_index3"]):
            self.assertEqual(lines("lefthand", chain), dict(zip(index, chain)))
        # The name of the character may contain a finger, a tip or a helper.
        for space in ("mixamorig:", "Spring:", "Midori:", "Legend:", "Defender:", "Pippa:", "Helper:", "Armature|"):
            for chain in (["LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3", "LeftHandIndex4"], ["Bip001 L Finger1", "Bip001 L Finger11", "Bip001 L Finger12", "Bip001 L Finger1Nub"]):
                chain = [space+name for name in chain]
                self.assertEqual(lines("lefthand", chain), dict(zip(index, chain)), space)
        little = ["LeftLittleProximal", "LeftLittleIntermediate", "LeftLittleDistal"]
        self.assertEqual(list(lines("lefthand", little)), [n.replace("index", "pinky") for n in index])
        meta = ["index_metacarpal_l", "index_01_l", "index_02_l", "index_03_l"]
        self.assertEqual(lines("lefthand", meta), dict(zip(["leftindexmetacarpal", *index], meta)))
        thumb = ["LeftThumbMetacarpal", "LeftThumbProximal", "LeftThumbDistal"]
        self.assertEqual(lines("lefthand", thumb), {name.lower(): name for name in thumb})
        # Palms of Rigify, a mitten, helpers beside a joint, two lines that claim the same finger, and too many joints.
        self.assertEqual(lines("righthand", ["DEF-palm.01.R", "DEF-f_index.01.R", "DEF-f_index.02.R", "DEF-f_index.03.R"])["rightindexmetacarpal"], "DEF-palm.01.R")
        self.assertEqual(lines("lefthand", ["hand_fingers_l"]), dict(leftmiddleproximal="hand_fingers_l"))
        self.assertEqual(lines("lefthand", ["ring_twist_l"]), {})
        self.assertEqual(lines("lefthand", ["index_a"], ["index_b"]), {})
        self.assertEqual(lines("lefthand", ["index_1", "index_2", "index_3", "index_4", "index_5", "index_6"]), {})
        # The master itself.
        found = fingers.detect(NAMES, MASTER["parents"], np.array(MASTER["rest"]), dict(lefthand="LeftHand", righthand="RightHand"))
        self.assertEqual(len(found), 38)
        self.assertEqual((found["rightpinkymetacarpal"], found["leftindexdistal"], found["leftthumbmetacarpal"]),
                         ("RightHandPinky1", "LeftHandIndex4", "LeftHandThumb1"))

    def test_hands_without_mapped_fingers_stay_as_they_are(self):
        probe, _ = build(MIXAMO, digits=())
        self.assertFalse(set(fingers.ROLES) & granted(probe)["mapping"].keys())
        # A mitten with a thumb. Its one bone points where the middle finger ends.
        style = dict(MIXAMO, digit="{S}HandFingers", thumb="{S}HandThumb{n}")
        probe, ends = build(style, digits=("thumb", "middle"), joints=1, thumb=2, curl=(8.,), arms=40., roll=5)
        hero = granted(probe)
        self.assertEqual({r for r in hero["mapping"] if r in fingers.ROLES},
                         {s+r for s in ("left", "right") for r in ("thumbmetacarpal", "thumbproximal", "middleproximal")})
        out, names = self.play(hero), hero["names"]
        for side in ("Left", "Right"):
            hand, i = names.index(side+"Hand"), names.index(side+"HandFingers")
            fold = []
            for row in out["expected"]:
                turns = Rotation.from_quat(row["rotations"])
                fold.append(unit(turns[i].apply(ends[side+"HandFingers"])) @ unit(np.subtract(row["positions"][i], row["positions"][hand])))
            # Open, gripping, and a fist.
            self.assertGreater(fold[0], .9)
            self.assertLess(fold[1], .5)
            self.assertLess(fold[5], -.2)

    def test_a_master_without_fingers_leaves_them_in_the_hand(self):
        """Its clips still have the same tracks as the others, so that they can play one after the other."""
        from test_motion_editor_rig import humanoid, motion as still
        probe, _ = build(MIXAMO, tips=True)
        hero, sk = granted(probe), humanoid()
        out = rig.retarget(still(sk), sk, hero, [0])
        self.assertEqual({row["index"] for row in out["tracks"]} | {hero["names"].index("Spine")}, {row["index"] for row in self.play(hero)["tracks"]})
        for row in out["tracks"]:
            if fingers.digit_of(hero["names"][row["index"]]):
                turn = Rotation.from_quat(row["rotations"])*Rotation.from_quat(hero["rotations"][row["index"]]).inv()
                self.assertLess(turn.magnitude().max(), 1e-6)

    def test_an_uneven_finger_stays_in_the_hand(self):
        probe, _ = build(MIXAMO, tips=True)
        name = next(n for n in probe["names"] if "LeftHandIndex1" in n)
        whole, less = granted(probe)["mapping"], granted(dict(probe, uneven=[name]))["mapping"]
        gone = {role for role in whole if role.startswith("leftindex")}
        self.assertTrue(gone)
        self.assertEqual(set(whole)-set(less), gone)

    def test_the_owner_decides(self):
        probe, _ = build(MIXAMO, tips=True)
        hero = granted(probe, dict(leftindexproximal="LeftHandIndex2", leftindexintermediate="LeftHandIndex3", leftindexdistal=None, rightthumbdistal=None))
        mapping = hero["mapping"]
        self.assertEqual((mapping["leftindexproximal"], mapping["leftindexintermediate"]), ("LeftHandIndex2", "LeftHandIndex3"))
        self.assertFalse({"leftindexdistal", "rightthumbdistal"} & mapping.keys())
        self.assertEqual(json.loads(json.dumps(hero)), hero)
        for bad in (dict(leftindexproximal="RightHandIndex1"), dict(leftindexproximal="LeftHandIndex3", leftindexdistal="LeftHandIndex2")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "hierarchy|distinct"):
                granted(probe, bad)


if __name__ == "__main__":
    unittest.main()
