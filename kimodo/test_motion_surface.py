"""Hands that rest on a body stay on its skin: in the master, and on characters that are thinner, stouter or have other arms."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

import kimodo
import motion_editor_rig as rig
from motion_editor_comparison import Comparison
import motion_keys
import motion_keys_solve as solver
import motion_readback
import motion_surface
import test_motion_editor_rig as characters
import test_motion_keys as keys
import test_unreal_hands as mannequins
import unreal_import as ue


class Mesh:
    """Every vertex of the reference body, judged without the engine's own choice of points."""
    def __init__(self):
        data = np.load(Path(kimodo.__file__).parent/"assets/skeletons/somaskel77/skin_standard.npz")
        self.x, self.faces, self.ids, self.share = data["bind_vertices"], data["faces"], data["lbs_indices"], data["lbs_weights"]
        self.back = np.linalg.inv(data["bind_rig_transform"].astype(float))
        own = data["rig_joint_names"][self.ids[np.arange(len(self.x)), self.share.argmax(1)]]
        self.part = np.array(["trunk" if n in ("Hips", "Spine1", "Spine2", "Chest", "LeftShoulder", "RightShoulder") else
                              "hand" if "Hand" in n else "forearm" if "ForeArm" in n else
                              "near" if n in ("LeftArm", "RightArm", "LeftLeg", "RightLeg", "Neck1") else "" for n in own])
        self.side = np.array([n[:4].lower().strip("r") for n in own])

    def depth(self, tracks, frame, side):
        """Centimetres that a hand and a forearm are inside the trunk, below zero when they are outside."""
        world = np.zeros((77, 4, 4))
        world[:, :3, :3], world[:, :3, 3], world[:, 3, 3] = tracks["global_rot_mats"][frame], tracks["posed_joints"][frame], 1.
        x = np.einsum("vwij,vj,vw->vi", (world @ self.back)[self.ids][..., :3, :], np.c_[self.x, np.ones(len(self.x))], self.share)
        a, b, c = (x[self.faces[:, k]] for k in range(3))
        normals = np.zeros_like(x)
        for k in range(3):
            np.add.at(normals, self.faces[:, k], np.cross(b-a, c-a))
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        skin = np.flatnonzero(np.isin(self.part, ["trunk", "near"]))
        tree, result = cKDTree(x[skin]), []
        for part in ("hand", "forearm"):
            mine = x[(self.part == part) & (self.side == side[:4].strip("r"))]
            far, at = tree.query(mine)
            at = skin[at]
            inside = -np.sum((mine-x[at])*normals[at], axis=1)
            result.append(100*float(np.where((inside > 0) & (self.part[at] == "trunk"), inside, -far).max()))
        return result


def hand(x, y, z, space="pelvis", **more):
    return dict(more, space=space, position=[x, y, z])


def both(x, y, z, *space, **more):
    return dict(leftHand=hand(x, y, z, *space, **more), rightHand=hand(-x, y, z, *space, **more))


FREE = dict(leftHand=dict(relax=True), rightHand=dict(relax=True))
BELT = dict(palm="backward", fingers="grip")


class MasterTests(unittest.TestCase):
    author = keys.KeyTests.author
    setUp = keys.KeyTests.setUp

    @classmethod
    def setUpClass(cls):
        cls.mesh = Mesh()

    def deepest(self, tracks, frames, part=0):
        return max(self.mesh.depth(tracks, f, side)[part] for f in frames for side in solver.SIDES)

    def verified(self, args, result, data):
        return motion_keys.verify(data, args, json.loads(json.dumps(result)))

    def test_a_hand_in_the_belly_is_put_on_its_skin(self):
        args = dict(poses=[dict(FREE, frame=0), dict(both(.06, .02, .06, **BELT), frame=20),
                           dict(both(.06, .02, .06, **BELT), frame=40, spine=dict(leanDegrees=25, twistDegrees=15)), dict(FREE, frame=60)])
        result, data, tracks = self.author(**args)
        _, _, before = self.author(surface=False, **args)
        self.assertGreater(self.deepest(before, (20, 40)), 5.)
        self.assertLess(self.deepest(tracks, range(0, 61, 2)), 1.5)
        self.assertLess(self.deepest(tracks, range(0, 61, 2), 1), 2.)
        for frame in (20, 30, 40):
            for side in solver.SIDES:
                self.assertGreater(self.mesh.depth(tracks, frame, side)[0], -1.)      # It still rests there.
        # The receipt says by how much, also for each place, and the file proves it.
        self.assertTrue(result["keys"]["passed"])
        for row in result["keys"]["surface"]:
            self.assertGreater(row["maxMovedMetres"], .05)
            self.assertTrue(0 < row["startFrame"] < row["endFrame"] < 61)
        self.assertEqual({row["joint"] for row in result["keys"]["surface"]}, {"left-hand", "right-hand"})
        self.assertGreater(min(row["movedToSkinMetres"] for row in result["keys"]["targets"]), .05)
        self.assertTrue(self.verified(args, result, data)["passed"])
        forged = json.loads(json.dumps(result))
        forged["keys"]["surface"][0]["maxMovedMetres"] += .01
        with self.assertRaisesRegex(ValueError, "Surface does not match"):
            motion_keys.verify(data, args, forged)
        # It neither jumps where it meets the skin nor where it leaves it.
        for side in solver.SIDES:
            way = solver.points(tracks, keys.SK, side+"-hand")
            self.assertLess(np.linalg.norm(np.diff(way, 2, axis=0), axis=1).max(), .012)      # About 1 g.
        arms = [j for side in solver.SIDES.values() for j in side["arm"]]
        self.assertLess(keys.rotation_steps(tracks["local_rot_mats"][:, arms]).max(), 1.2*keys.rotation_steps(before["local_rot_mats"][:, arms]).max())

    def test_the_way_between_two_places_goes_around_the_body(self):
        for name, poses in dict(
                behind=[dict(both(.07, .03, .14, **BELT), frame=0), dict(both(.05, .05, -.16, palm="backward"), frame=25)],
                across=[dict(both(.2, .05, .05), frame=0), dict(leftHand=hand(-.17, .05, .02), frame=20), dict(leftHand=hand(.2, .05, .05), frame=40)],
                folded=[dict(FREE, frame=0), dict(leftHand=hand(-.12, .03, .06, "chest", palm="backward"),
                                                  rightHand=hand(.12, .06, .08, "chest", palm="backward"), frame=20)]).items():
            with self.subTest(name):
                result, data, tracks = self.author(poses=poses)
                _, _, before = self.author(poses=poses, surface=False)
                frames = range(0, len(data["root_positions"]), 2)
                self.assertGreater(self.deepest(before, frames), 5.)
                self.assertLess(self.deepest(tracks, frames), 1.5)
                self.assertLess(self.deepest(tracks, frames, 1), 2.)
                arms = [j for side in solver.SIDES.values() for j in side["arm"]]
                self.assertLess(keys.rotation_steps(tracks["local_rot_mats"][:, arms]).max(), 30.)
                self.assertTrue(result["keys"]["passed"])

    def test_hands_outside_keep_every_bit(self):
        for poses in ([dict(both(.22, .1, .3), frame=0), dict(both(.3, .2, .2, "chest"), frame=20)],
                      [dict(both(.1, .05, .21, **BELT), frame=0), dict(both(.12, 0., .22, **BELT), frame=15)],
                      [dict(pose=dict(preset="relaxed"), frame=0), dict(pelvis=dict(position=[0, .97, 0]), frame=20)]):
            (result, one, _), (_, other, _) = (self.author(poses=poses, surface=on) for on in (True, False))
            self.assertNotIn("surface", result["keys"])
            for channel in one:
                np.testing.assert_array_equal(one[channel], other[channel])

    def test_places_in_the_scene_count_as_written_and_are_told(self):
        place = dict(position=[.06, 1.05, .04])
        result, _, tracks = self.author(poses=[dict(frame=0, leftHand=place), dict(frame=20, leftHand=place)])
        self.assertLess(np.linalg.norm(solver.points(tracks, keys.SK, "left-hand")[10]-place["position"]), .002)
        self.assertNotIn("surface", result["keys"])
        self.assertRegex(" ".join(result["keys"]["warnings"]), r"The left hand is 0\.0\d m inside the belly at frame \d+ \(frames 0 to 20\)")
        # The same place asked for on the body is kept on the skin, so nobody has to be told.
        result, _, _ = self.author(poses=[dict(frame=f, leftHand=hand(.06, .05, .04)) for f in (0, 20)])
        self.assertNotIn(" inside the ", " ".join(result["keys"]["warnings"]))

    def test_the_skin_takes_no_hand_from_its_place_in_the_scene(self):
        """Two frames after the belly a hand is at a table. What keeps it out of the belly must not reach that far."""
        table = [.3, 1.0, .35]
        poses = [dict(frame=0, leftHand=hand(.06, .05, .04)), dict(frame=10, leftHand=hand(.06, .05, .04)),
                 dict(frame=12, leftHand=dict(position=table)), dict(frame=20, leftHand=dict(position=table))]
        result, data, tracks = self.author(poses=poses)
        _, _, before = self.author(poses=poses, surface=False)
        self.assertGreater(result["keys"]["targets"][1]["movedToSkinMetres"], .02)
        for row in result["keys"]["targets"][2:]:
            self.assertNotIn("movedToSkinMetres", row)
        there, wanted = (solver.points(t, keys.SK, "left-hand")[12:] for t in (tracks, before))
        np.testing.assert_allclose(there, wanted, atol=1e-6)
        self.assertTrue(self.verified(dict(poses=poses), result, data)["passed"])

    def test_nothing_left_to_move_is_an_end(self):
        still = lambda self, *rest: (np.zeros((self.n, 3)), np.zeros(self.n))  # noqa: E731
        with patch.object(solver.Solver, "way_out", still):
            self.author(poses=[dict(both(.06, .03, .06), frame=f) for f in (0, 8)])

    def test_a_long_motion_is_asked_about_in_parts(self):
        tracks = self.author(poses=[dict(both(.06, .03, .06), frame=f) for f in (0, 8)], surface=False)[2]
        turned, xyz = (tracks[name].numpy() if hasattr(tracks[name], "numpy") else tracks[name] for name in ("global_rot_mats", "posed_joints"))
        one = motion_surface.depths(turned, xyz)
        many = motion_surface.depths(np.tile(turned, (40, 1, 1, 1)), np.tile(xyz, (40, 1, 1)))
        for key, (depth, _) in one.items():
            np.testing.assert_allclose(many[key][0], np.tile(depth, 40), atol=1e-9)

    def test_rests_are_found_in_a_motion_without_a_receipt(self):
        _, _, tracks = self.author(poses=[
            dict(both(.25, .2, .35), frame=0), dict(both(.1, .05, .15, **BELT), frame=20), dict(both(.1, .05, .15, **BELT), frame=50),
            dict(leftHand=hand(.25, .2, .35), rightHand=hand(-.1, .05, .15, **BELT), frame=70), dict(both(.25, .2, .35), frame=90)])
        rows = motion_surface.resting(tracks["global_rot_mats"], tracks["posed_joints"])
        self.assertEqual([row["joint"] for row in rows], ["left-hand", "right-hand"])
        left, right = rows
        self.assertTrue(left["body"] and left["found"])
        self.assertTrue(10 < left["startFrame"] <= 20 and 50 < left["endFrame"] < 65, left)
        self.assertTrue(10 < right["startFrame"] <= 20 and 70 < right["endFrame"] < 85, right)
        # Frames that somebody asked for stay free, what is left of the rest counts.
        wanted = [dict(joint="left-hand", startFrame=30, endFrame=32)]
        split = motion_surface.resting(tracks["global_rot_mats"], tracks["posed_joints"], wanted)
        self.assertEqual([(row["startFrame"], row["endFrame"]) for row in split if row["joint"] == "left-hand"],
                         [(left["startFrame"], 30), (32, left["endFrame"])])
        # In a loop the last frame is the first one. A rest of few frames on both sides of the seam is one.
        cut = [np.r_[tracks[key][right["endFrame"]-4:90], tracks[key][right["startFrame"]-12:right["startFrame"]+4]]
               for key in ("global_rot_mats", "posed_joints")]
        self.assertEqual(motion_surface.resting(*cut), [])
        seam = [row for row in motion_surface.resting(*cut, loop=True) if row["joint"] == "right-hand"]
        self.assertEqual([(row["startFrame"] == 0, row["endFrame"] == len(cut[0])) for row in seam], [(True, False), (False, True)])
        # A hand in front of the body, and one that only passes close to it, rest nowhere.
        _, _, tracks = self.author(poses=[dict(leftHand=hand(.25, .05, .3), frame=0), dict(leftHand=hand(-.2, .05, .3), frame=9),
                                          dict(leftHand=hand(-.2, .05, .3), frame=30)])
        self.assertEqual([row for row in motion_surface.resting(tracks["global_rot_mats"], tracks["posed_joints"]) if row["joint"] == "left-hand"], [])

    def test_the_warning_lets_skin_give_way(self):
        tracks = self.author(poses=[dict(both(.06, .03, .06), frame=f) for f in (0, 8)], surface=False)[2]
        self.assertEqual(len(motion_readback.pressed(tracks, keys.SK)[0]), 3)
        for give in ({}, dict(before=tracks)):
            told = motion_readback.pressed(self.author(poses=[dict(both(.06, .03, .06), frame=f) for f in (0, 8)])[2] if not give else tracks, keys.SK, **give)
            self.assertEqual(told, ([], []))
        # A base that is shorter than the take answers for its own frames only.
        short = {key: value[:4] for key, value in tracks.items() if key in ("posed_joints", "global_rot_mats")}
        self.assertIn("(frames 4 to 8)", motion_readback.pressed(tracks, keys.SK, before=short)[0][0])


def dressed(bind, width, depth, *, centre=(0., 0.), low=94., high=150.):
    """The vertices of a body like an elliptic pillar, with round hands and forearms, for the Unreal bones."""
    rows, spine = [], ["pelvis"]+[f"spine_0{i}" for i in range(1, 6)]
    for z in np.arange(low, high, 2.5):
        bone = max((b for b in spine if bind[b][0][2] <= z+2.5), key=lambda b: bind[b][0][2])
        for turn in np.arange(0., 2*math.pi, 2.5/max(width, depth)):
            x, y = math.cos(turn), math.sin(turn)
            way = np.array([x/width, y/depth, 0.])/np.hypot(x/width, y/depth)
            rows.append(((centre[0]+width*x, centre[1]+depth*y, float(z)), tuple(way.tolist()), [(bone, 1.)]))
    for side in ("_l", "_r"):
        for bone, start, end, radius in (("lowerarm", "lowerarm", "hand", 3.5), ("hand", "hand", "middle_01", 2.5)):
            a, b = (np.array(bind[n+side][0], float) for n in (start, end))
            b = b+(b-a)*(bone == "hand")                      # Fingers are as long as the palm.
            along = (b-a)/np.linalg.norm(b-a)
            one = np.cross(along, [0., 0., 1.])
            one /= np.linalg.norm(one)
            for x in np.linspace(0., 1., 12):
                for turn in np.arange(0., 2*math.pi, math.pi/6):
                    way = one*math.cos(turn)+np.cross(along, one)*math.sin(turn)
                    rows.append((tuple((a+(b-a)*x+radius*way).tolist()), tuple(way.tolist()), [(bone+side, 1.)]))
    return rows


class UnrealTests(unittest.TestCase):
    author = keys.KeyTests.author
    packet = mannequins.HandTests.packet
    THIN, STOUT = (11., 7.), (23., 20.)

    def setUp(self):
        mannequins.HandTests.setUp(self)

    def skin(self, shape):
        self.rows = dressed(self.bind, *shape)
        return ue.samples(self.rows, {name: row[0] for name, row in self.local.items()}, ue.PARTS, 1.)

    def depth(self, world, shape, side, part="hand"):
        """How far the vertices of a hand are inside the pillar, in centimetres. The body stands upright."""
        bone, (width, depth) = part+side, shape
        at, turned = world[bone]
        start, rest = self.bind[bone]
        hips = np.subtract(world["pelvis"][0], self.bind["pelvis"][0])
        points = np.array([ue.add(at, ue.apply(ue.mul(turned, ue.inv(rest)), ue.sub(p, start))) for p, _, w in self.rows if w[0][0] == bone])-hips
        flat = np.stack((points[:, 0]/width, points[:, 1]/depth), axis=1)
        far = np.linalg.norm(flat, axis=1, keepdims=True)
        # Along the line to the middle: exact on the skin and enough next to it.
        inside = (1.-far[:, 0])*np.linalg.norm(points[:, :2], axis=1)/np.maximum(far[:, 0], 1e-9)
        return float(inside.max())

    def belt(self):
        poses = [dict(both(.1, .05, .2, **BELT), frame=0), dict(both(.14, .12, .14, **BELT), frame=25), dict(both(.1, .05, .2, **BELT), frame=50)]
        return self.packet(poses=poses, frames=51)[0]

    def test_thin_and_stout_bodies_carry_the_hands_on_their_skin(self):
        data = self.belt()
        clear = {row["side"][0]: np.array(row["body"]["clearCm"]) for row in data["hands"]}
        self.assertLess(max(map(np.max, clear.values())), 6.)
        ratio = ue.proportion(self.bind, dict(zip(data["names"], data["referenceCm"])))
        for shape in (self.THIN, self.STOUT):
            skin, (free, _) = self.skin(shape), ue.retarget(data, self.local, self.bind)
            tracks, arms = ue.retarget(data, self.local, self.bind, skin)
            off = []
            for frame in range(0, 51, 5):
                world, old = (mannequins.play(self.local, t, frame) for t in (tracks, free))
                for side in "lr":
                    with self.subTest(shape=shape, frame=frame, side=side):
                        self.assertAlmostEqual(-self.depth(world, shape, "_"+side), clear[side][frame]*ratio, delta=1.2)
                        self.assertLess(self.depth(world, shape, "_"+side, "lowerarm"), 2.)
                    off.append(abs(-self.depth(old, shape, "_"+side)-clear[side][frame]*ratio))
            self.assertGreater(max(off), 4.)                  # The bones alone leave it in the belly or in the air.
            rows = ue.hand_report(ue.missed(arms, lambda f, b: mannequins.play(self.local, tracks, f)[b]), .01, dict(hand_l="left-hand", hand_r="right-hand"),
                                  ue.inside(arms, lambda f, b: mannequins.play(self.local, tracks, f)[b]))
            for row in rows:
                self.assertEqual((row["skin"], row["missedFrames"]), (True, 0))
                self.assertLess(row["maxInsideMetres"], .015)
            # Nothing jumps, no bone changes its length and the hand keeps its direction.
            for name in ("upperarm_l", "lowerarm_l", "upperarm_r", "lowerarm_r"):
                steps = [max(mannequins.angle(a, b) for a, b in zip(t[name][1], t[name][1][1:])) for t in (free, tracks)]
                self.assertLess(steps[1], steps[0]+5., name)
                self.assertEqual(set(tracks[name][0]), {self.local[name][1]})
            for frame in (0, 25, 50):
                worlds = [mannequins.play(self.local, t, frame) for t in (tracks, free)]
                self.assertLess(mannequins.angle(*(w["hand_l"][1] for w in worlds)), .01)

    def test_without_a_readable_skin_it_works_as_before_and_says_so(self):
        data = self.belt()
        old = json.loads(json.dumps(data))
        for row in old["hands"]:
            del row["body"]["clearCm"], row["body"]["rests"]
        self.assertEqual(ue.solve(data, self.local, self.bind), ue.solve(old, self.local, self.bind))
        # A packet of an older engine on a character whose skin is known.
        self.assertEqual(ue.solve(old, self.local, self.bind, self.skin(self.STOUT)), ue.solve(old, self.local, self.bind))
        tracks = ue.solve(data, self.local, self.bind)
        vector = lambda v: SimpleNamespace(to_tuple=lambda: v)  # noqa: E731
        bone = lambda world, name, space: SimpleNamespace(translation=vector(world[name][0]), rotation=vector(world[name][1]))  # noqa: E731
        editor = SimpleNamespace(AnimPoseEvaluationOptions=lambda: None, AnimPoseSpaces=SimpleNamespace(WORLD=0),
                                 AnimPoseExtensions=SimpleNamespace(get_bone_pose=bone))
        sequence = SimpleNamespace(get_anim_pose_at_frame=lambda frame, options: mannequins.play(self.local, tracks, frame))
        with patch.dict("sys.modules", unreal=editor), patch.object(ue, "reference", return_value=(self.local, self.bind)):
            rows = ue.check_hands(sequence, None, data)
        self.assertEqual([(row["on"], row["skin"], row["missedFrames"]) for row in rows], [("body", False, 0)]*2)
        self.assertNotIn("maxInsideMetres", rows[0])

    def test_half_a_mesh_is_no_skin(self):
        rows = dressed(self.bind, *self.THIN)
        parents = {name: row[0] for name, row in self.local.items()}
        self.assertIsNone(ue.samples([row for row in rows if row[2][0][0] != "hand_l"], parents, ue.PARTS, 1.))
        self.assertIsNone(ue.samples([], parents, ue.PARTS, 1.))
        self.assertIsNone(ue.samples([(at, ue.scale(way, -1.), shares) for at, way, shares in rows], parents, ue.PARTS, 1.))
        self.assertEqual({row[0] for row in ue.samples(rows, parents, ue.PARTS, 1.)["rows"]},
                         {"trunk", "left hand", "right hand", "left forearm", "right forearm"})

    def test_broken_distances_are_refused(self):
        data = self.belt()
        for change in (dict(clearCm=[0.]), dict(clearCm=[math.nan]*51), dict(rests=[2.]*51)):
            bad = json.loads(json.dumps(data))
            bad["hands"][0]["body"].update(change)
            with self.subTest(change), self.assertRaisesRegex(ValueError, "Invalid hand goals"):
                ue.solve(bad, self.local, self.bind)


class GodotTests(unittest.TestCase):
    author = keys.KeyTests.author
    setUp = keys.KeyTests.setUp
    SHAPES = dict(thin=(.10, .07), stout=(.24, .21))

    def probe(self, hero, shape):
        """What the probe tells of a pillar with round hands on the bones of the test character."""
        names, rows = hero["names"], []
        at, width, depth = rig.rest_pose(hero)[0], *shape
        trunk = [names.index(n) for n in ("Hips", "Spine", "Chest")]
        for y in np.arange(at[trunk[0]][1]-.08, at[names.index("Neck")][1]-.03, .025):
            bone = max((j for j in trunk if at[j][1] <= y+.09), key=lambda j: at[j][1])
            for turn in np.arange(0., 2*math.pi, .025/max(shape)):
                x, z = math.cos(turn), math.sin(turn)
                way = np.array([x/width, 0., z/depth])
                rows.append([[width*x, float(y), depth*z], (way/np.linalg.norm(way)).tolist(), [[bone, 1.]]])
        for side, s in (("Left", 1.), ("Right", -1.)):
            for bone, start, long, radius in ((names.index(side+"LowerArm"), .52, .28, .035), (names.index(side+"Hand"), .8, .18, .022)):
                for along in np.linspace(0., long, 10):
                    for turn in np.arange(0., 2*math.pi, math.pi/5):
                        way = [0., math.cos(turn), math.sin(turn)]
                        rows.append([[s*(start+float(along)), at[names.index(side+"Hand")][1]+radius*way[1], radius*way[2]], way, [[bone, 1.]]])
        return rows

    def test_characters_of_every_girth_keep_the_distance_of_the_master(self):
        poses = [dict(both(.1, .05, .2, **BELT), frame=0), dict(both(.13, .1, .15, **BELT), frame=20)]
        result, data, _ = self.author(poses=poses)
        sk = dict(names=keys.NAMES, parents=keys.SK.joint_parents.tolist(), rest=keys.SK.neutral_joints.tolist())
        hero = characters.target(characters.humanoid())
        plain = rig.retarget(data, sk, hero, [0, 10, 20], source=dict(result=result))
        comparison = Comparison(data, sk, hero, plain)
        comparison.hands = plain["hands"]
        # A profile granted before the skin was probed stays valid and says that it knows none.
        self.assertEqual([(row["skin"], row["missedFrames"]) for row in comparison.hand_errors(comparison.expected)], [(False, 0)]*2)
        idx = rig.indices(hero["names"], hero["parents"], hero["mapping"])
        rest = rig.rest_pose(hero)[0]
        leg = rig.frame(rest, idx)[1]
        palms = {}
        for name, shape in self.SHAPES.items():
            skin = rig.skin_of(dict(hero, skin=self.probe(hero, shape)), idx, rest, leg)
            self.assertLess(len(json.dumps(skin)), 150000)
            output = rig.retarget(data, sk, dict(hero, skin=json.loads(json.dumps(skin))), [0, 10, 20], source=dict(result=result))
            comparison = Comparison(data, sk, hero, output)
            comparison.hands = output["hands"]
            for row in comparison.hand_errors(comparison.expected):
                self.assertEqual((row["skin"], row["missedFrames"]), (True, 0))
                self.assertLess(row["maxInsideMetres"], .015)
                self.assertLess(row["forearmInsideMetres"], .02)
            hand_l = hero["names"].index("LeftHand")
            palms[name] = [np.subtract(row["positions"][hand_l], row["positions"][0]) for row in output["expected"]]
            self.assertEqual(output["origin"], plain["origin"])
        for thin, stout in zip(palms["thin"], palms["stout"]):
            self.assertGreater(np.linalg.norm((stout-thin)[[0, 2]]), .06)
        self.assertIsNone(rig.skin_of(hero, idx, rest, leg))

    def test_clothes_and_what_is_carried_are_not_the_body(self):
        """Under a coat are a shirt and a belly, on the back is a bag, in the hand a sword. Only the coat and the hand count."""
        hero = json.loads(json.dumps(characters.target(characters.humanoid())))
        names, count = hero["names"], len(hero["names"])
        coat = self.probe(hero, (.16, .14))
        for name, parent, at in (("Bag", "Chest", [0., .1, -.25]), ("Arm", "Bag", [0., .3, -.4]), ("Sword", "RightHand", [-.1, 0., 0.])):
            names.append(name)
            hero["parents"].append(names.index(parent))
            for key, value in (("positions", at), ("rotations", [0., 0., 0., 1.]), ("scales", 1.)):
                hero[key].append(value)
        rest, idx = rig.rest_pose(hero)[0], rig.indices(names, hero["parents"], hero["mapping"])
        leg, trunk = rig.frame(rest, idx)[1], {names.index(n) for n in ("Hips", "Spine", "Chest")}
        inner = lambda rows: [row for row in rows if row[2][0][0] in trunk]  # noqa: E731
        lining = [[at, [-v for v in way], shares] for at, way, shares in inner(coat)]
        belly = inner(self.probe(hero, (.12, .10)))
        ball = lambda joint, size: [[(rest[joint]+size*way).tolist(), way.tolist(), [[joint, 1.]]]  # noqa: E731
                                    for way in np.array([[math.cos(a)*math.cos(b), math.sin(b), math.sin(a)*math.cos(b)]
                                                         for a in np.arange(0, 6.28, .3) for b in np.arange(-1.4, 1.5, .3)])]
        blade = [[(rest[count+2]+[-.02*k, .02*s, 0.]).tolist(), [0., float(s), 0.], [[count+2, 1.]]] for k in range(50) for s in (1, -1)]
        of = lambda rows: rig.skin_of(dict(hero, skin=rows), idx, rest, leg)["rows"]  # noqa: E731
        alone, dressed_up = of(coat), of([*coat, *lining, *belly, *ball(count+1, .12), *blade])
        part = lambda rows, name: np.array([row[1] for row in rows if row[0] == name])  # noqa: E731
        radius = np.hypot(part(dressed_up, "trunk")[:, 0]/16, part(dressed_up, "trunk")[:, 2]/14)
        self.assertGreater(np.quantile(radius, .03), .9)
        self.assertAlmostEqual(len(part(dressed_up, "trunk")), len(part(alone, "trunk")), delta=.1*len(part(alone, "trunk")))
        self.assertGreater(part(dressed_up, "right hand")[:, 0].min(), -115.)
        self.assertEqual(len(part(dressed_up, "left hand")), len(part(alone, "left hand")))

    def test_arms_without_shoulders_rest_on_the_body_too(self):
        """Simple characters have their arms on the chest."""
        result, data, _ = self.author(poses=[dict(both(.1, .05, .2, **BELT), frame=0), dict(both(.13, .1, .15, **BELT), frame=20)])
        sk = dict(names=keys.NAMES, parents=keys.SK.joint_parents.tolist(), rest=keys.SK.neutral_joints.tolist())
        hero = characters.target(characters.humanoid())
        bare = dict(hero, mapping={role: name for role, name in hero["mapping"].items() if "shoulder" not in role})
        rest, idx = rig.rest_pose(bare)[0], rig.indices(bare["names"], bare["parents"], bare["mapping"])
        bare["skin"] = rig.skin_of(dict(bare, skin=self.probe(bare, self.SHAPES["stout"])), idx, rest, rig.frame(rest, idx)[1])
        free = rig.retarget(data, sk, bare, [0, 10, 20])
        output = rig.retarget(data, sk, bare, [0, 10, 20], source=dict(result=result))
        comparison = Comparison(data, sk, bare, output)
        comparison.hands = output["hands"]
        rows = comparison.hand_errors(comparison.expected)
        self.assertEqual([(row["joint"], row["skin"], row["missedFrames"]) for row in rows], [("left-hand", True, 0), ("right-hand", True, 0)])
        for row in rows:
            self.assertLess(row["maxInsideMetres"], .015)
        self.assertEqual([row["index"] for row in free["tracks"]], [row["index"] for row in output["tracks"]])


if __name__ == "__main__":
    unittest.main()
