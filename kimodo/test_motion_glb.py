"""The GLB of a take: a valid glTF 2.0 file whose joints, skin and things are where the master has them."""
import json
import math
import struct
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_asset_gltf
import motion_body
import motion_glb
import motion_hyperlink as link
import motion_mask
import motion_take
import plugin
from test_motion_view import Studio, hanging, moving

SIZES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
TYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
PARTS = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)


class File:
    """A small glTF reader of its own. It shares no line with the writer and stops at every broken rule."""

    def __init__(self, raw):
        magic, version, total = struct.unpack_from("<4sII", raw)
        assert (magic, version, total) == (b"glTF", 2, len(raw)) and total % 4 == 0
        size, tag = struct.unpack_from("<I4s", raw, 12)
        assert tag == b"JSON" and size % 4 == 0
        self.doc = json.loads(raw[20:20+size])
        length, tag = struct.unpack_from("<I4s", raw, 20+size)
        assert tag == b"BIN\0" and length % 4 == 0 and 28+size+length == total
        self.blob = raw[28+size:]
        self.parent = {}
        self.rules()

    def rules(self):
        doc = self.doc
        assert doc["asset"]["version"] == "2.0" and len(doc["buffers"]) == 1 and doc["buffers"][0]["byteLength"] == len(self.blob)
        assert not any(value == [] for value in doc.values())
        seen = 0
        for view in doc["bufferViews"]:
            assert view["byteOffset"] % 4 == 0 and view["byteLength"] > 0 and view["byteOffset"] >= seen
            seen = view["byteOffset"]+view["byteLength"]
            assert seen <= len(self.blob) and view.get("target", 34962) in (34962, 34963) and "byteStride" not in view
        for row in doc["accessors"]:
            view = doc["bufferViews"][row["bufferView"]]
            stride = SIZES[row["componentType"]]*PARTS[row["type"]]
            assert row["count"] >= 1 and row["count"]*stride == view["byteLength"]
            assert view.get("target") != 34962 or stride % 4 == 0
        for k in range(len(doc["accessors"])):
            data = self.numbers(k)
            assert np.isfinite(data).all()
            for key, function in (("min", np.min), ("max", np.max)):
                if key in doc["accessors"][k]:
                    np.testing.assert_array_equal(np.array(doc["accessors"][k][key], data.dtype), function(data, axis=0))
        for k, node in enumerate(doc["nodes"]):
            assert node["name"] and "matrix" not in node
            for child in node.get("children", ()):
                assert child not in self.parent and child != k
                self.parent[child] = k
            if "rotation" in node:
                assert abs(math.sqrt(sum(v*v for v in node["rotation"]))-1) < 1e-6
        roots = doc["scenes"][doc["scene"]]["nodes"]
        assert sorted(roots) == [k for k in range(len(doc["nodes"])) if k not in self.parent]
        for mesh in doc["meshes"]:
            for part in mesh["primitives"]:
                points, order = self.numbers(part["attributes"]["POSITION"]), self.numbers(part["indices"])
                assert "min" in doc["accessors"][part["attributes"]["POSITION"]] and order.max() < len(points) and len(order) % 3 == 0
                assert order.max() != {"<u2": 65535, "<u4": 2**32-1}[order.dtype.str]
                normals = self.numbers(part["attributes"]["NORMAL"])
                assert len(normals) == len(points) and np.abs(np.linalg.norm(normals, axis=1)-1).max() < 1e-5
                assert 0 <= part["material"] < len(doc["materials"])
                for target in part.get("targets", ()):
                    assert len(self.numbers(target["POSITION"])) == len(points)
                assert len(part.get("targets", ())) == len(mesh.get("weights", ())) == len(mesh.get("extras", {}).get("targetNames", ()))
        for clip in doc.get("animations", ()):
            targets = [(c["target"]["node"], c["target"]["path"]) for c in clip["channels"]]
            assert len(set(targets)) == len(targets) and len(clip["samplers"]) == len(targets)
            for channel in clip["channels"]:
                sampler = clip["samplers"][channel["sampler"]]
                times, values = self.numbers(sampler["input"])[:, 0], self.numbers(sampler["output"])
                assert "min" in doc["accessors"][sampler["input"]] and "max" in doc["accessors"][sampler["input"]]
                assert times[0] >= 0 and (np.diff(times) > 0).all() and sampler["interpolation"] == "LINEAR"
                # Morph weights have one number for every target and time.
                each = len(doc["meshes"][doc["nodes"][channel["target"]["node"]]["mesh"]]["weights"]) if channel["target"]["path"] == "weights" else 1
                assert len(values) == each*len(times)
                if channel["target"]["path"] == "rotation":
                    assert np.abs(np.linalg.norm(values, axis=1)-1).max() < 1e-6
                    assert (np.sum(values[1:]*values[:-1], axis=1) >= 0).all()

    def numbers(self, k):
        row = self.doc["accessors"][k]
        view = self.doc["bufferViews"][row["bufferView"]]
        return np.frombuffer(self.blob, TYPES[row["componentType"]], row["count"]*PARTS[row["type"]], view["byteOffset"]).reshape(row["count"], -1)

    def node(self, name):
        return next(k for k, row in enumerate(self.doc["nodes"]) if row["name"] == name)

    def matrices(self, time=None, clip=0):
        """The world matrix of every node, at rest or at a time, as a player interpolates it."""
        local = []
        for row in self.doc["nodes"]:
            local.append([np.array(row.get("translation", (0, 0, 0)), float), np.array(row.get("rotation", (0, 0, 0, 1)), float)])
        for channel in self.doc["animations"][clip]["channels"] if time is not None else ():
            sampler = self.doc["animations"][clip]["samplers"][channel["sampler"]]
            times, values = self.numbers(sampler["input"])[:, 0].astype(float), self.numbers(sampler["output"]).astype(float)
            k = int(np.clip(np.searchsorted(times, time, "right")-1, 0, max(0, len(times)-2)))
            w = 0. if len(times) == 1 else float(np.clip((time-times[k])/(times[k+1]-times[k]), 0, 1))
            value = values[k] if len(times) == 1 else values[k]*(1-w)+values[k+1]*w
            local[channel["target"]["node"]][channel["target"]["path"] == "rotation"] = value
        world = {}

        def at(k):
            if k not in world:
                here = np.eye(4)
                here[:3, :3], here[:3, 3] = Rotation.from_quat(local[k][1]).as_matrix(), local[k][0]
                world[k] = at(self.parent[k]) @ here if k in self.parent else here
            return world[k]
        return [at(k) for k in range(len(local))]

    def joints(self, time, skin=0, clip=0):
        world = self.matrices(time, clip)
        return np.array([world[k][:3, 3] for k in self.doc["skins"][skin]["joints"][1:]])

    def skinned(self, time=None, skin=0):
        """Every vertex of the figure as a graphics card places it."""
        world, row = self.matrices(time), self.doc["skins"][skin]
        binds = self.numbers(row["inverseBindMatrices"]).reshape(-1, 4, 4).swapaxes(1, 2).astype(float)
        move = np.array([world[k] @ bind for k, bind in zip(row["joints"], binds)])
        mesh = next(node["mesh"] for node in self.doc["nodes"] if node.get("skin") == skin)
        found = []
        for part in self.doc["meshes"][mesh]["primitives"]:
            names = part["attributes"]
            points, ids, share = (self.numbers(names[key]) for key in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
            assert ids.max() < len(row["joints"]) and (share >= 0).all() and np.abs(share.astype(float).sum(axis=1)-1).max() < 1e-6
            full = np.column_stack((points, np.ones(len(points))))
            found.append(np.einsum("vk,vkij,vj->vi", share, move[ids], full)[:, :3])
        return np.concatenate(found)


def take_of(data, **more):
    frames = len(data["root_positions"])
    return dict(fps=30, frames=frames, bodies=[motion_take.body(data, more.pop("size", 1.))],
                **dict(dict(things=[], cameras=[], marks=[], notes=[], name=None, sha256=None, loop=False, ground=0.), **more))


class Figures(unittest.TestCase):
    def test_all_skeletons_move_as_the_master(self):
        for count in (22, 30, 34, 77):
            for size in (1., .55):
                with self.subTest(joints=count, size=size):
                    take = take_of(moving(31, count), size=size)
                    file = File(motion_glb.build(take))
                    for k in (0, 13, 30):
                        self.assertLess(np.abs(file.joints(k/30)-take["bodies"][0]["xyz"][k]).max(), 2e-6)
                    names = [file.doc["nodes"][k]["name"] for k in file.doc["skins"][0]["joints"]]
                    self.assertEqual((names[0], len(names), len(set(names))), ("Root", count+1, count+1))
                    self.assertEqual(file.doc["extras"]["characters"][0]["joints"], names[1:])
                    # The root goes along under the hips, on the floor of the job.
                    floor = File(motion_glb.build(dict(take, ground=-.4)))
                    at = floor.matrices(1.)[floor.doc["skins"][0]["joints"][0]][:3, 3]
                    np.testing.assert_allclose(at, take["bodies"][0]["root"][30]*[1, 0, 1]+[0, -.4, 0], atol=2e-6)
                    self.assertLess(np.abs(floor.joints(1.)-take["bodies"][0]["xyz"][30]).max(), 2e-6)

    def test_the_figure_stands_on_the_floor_in_its_bind_pose(self):
        for count, height in ((22, (1.6, 1.85)), (30, (1.65, 1.85)), (77, (1.65, 1.85)), (34, (1.2, 1.4))):
            with self.subTest(joints=count):
                file = File(motion_glb.build(take_of(moving(5, count))))
                rest = file.skinned()
                points = np.concatenate([file.numbers(part["attributes"]["POSITION"]) for part in file.doc["meshes"][0]["primitives"]])
                np.testing.assert_allclose(rest, points, atol=1e-6)
                self.assertLess(abs(rest[:, 1].min()), .09)
                self.assertTrue(height[0] < np.ptp(rest[:, 1]) < height[1], np.ptp(rest[:, 1]))
                # It looks along +Z: the visor is in front, and the left hand is at +X.
                visor = next(part for part in file.doc["meshes"][0]["primitives"] if file.doc["materials"][part["material"]]["name"] == "dark")
                head = file.numbers(visor["attributes"]["POSITION"])
                head = head[head[:, 1] > rest[:, 1].max()-.2]
                self.assertGreater(head[:, 2].mean(), .03)
                binds = file.numbers(file.doc["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4)
                np.testing.assert_array_equal(binds[:, :3, :3], np.tile(np.eye(3), (count+1, 1, 1)))
                self.assertLess(len(points), 12000)

    def test_the_skin_follows_the_bones(self):
        take = take_of(moving(31))
        file = File(motion_glb.build(take))
        skin, xyz = file.skinned(20/30), take["bodies"][0]["xyz"][20]
        # Around every joint there is skin, as far away as the thickest part of the body.
        names = take["bodies"][0]["rig"]["names"]
        for name in ("Head", "LeftHand", "RightHandIndex3", "LeftHandPinkyEnd", "RightHandThumb2", "LeftShin", "RightFoot", "LeftToeBase", "RightForeArm", "Spine2"):
            self.assertLess(np.linalg.norm(skin-xyz[names.index(name)], axis=1).min(), .16 if name in ("Spine2", "Head") else .075, name)

    def test_faces_look_outside(self):
        for count in (77, 34, 22):
            for name, part in motion_body.build(motion_take.rigs()[count]).items():
                faces = part["indices"].reshape(-1, 3)
                a, b, c = (part["points"][faces[:, k]] for k in range(3))
                way = np.cross(b-a, c-a)
                big = np.linalg.norm(way, axis=1) > 1e-9
                self.assertGreater(np.mean(np.einsum("ij,ij->i", way, part["normals"][faces[:, 0]])[big] > 0), .995, name)

    def test_turning_round_and_round_takes_the_short_way(self):
        frames = 90
        data = moving(frames)
        data["local_rot_mats"][:, 0] = Rotation.from_euler("y", np.linspace(0, 1980, frames)[:, None], degrees=True).as_matrix()
        data["local_rot_mats"][:, 12] = Rotation.from_euler("x", np.linspace(0, -1500, frames)[:, None], degrees=True).as_matrix()
        take = take_of(data)
        file = File(motion_glb.build(take))
        between = file.joints(41.5/30)
        self.assertLess(np.linalg.norm(between-(take["bodies"][0]["xyz"][41]+take["bodies"][0]["xyz"][42])/2, axis=1).max(), .1)

    def test_the_root_turns_with_the_body_and_never_jumps(self):
        """An engine that takes travel and turning from the root needs both there. The body stays where the master has it."""
        frames = 120
        t = np.arange(frames)
        sway = 8*np.sin(t*2*np.pi/20)
        turns = dict(walk=[[90*np.clip((k-40)/40, 0, 1)+sway[k], 0, 0] for k in t], roll=[[30, 360*np.clip((k-30)/45, 0, 1), 3] for k in t],
                     cartwheel=[[-40, 2, 360*np.clip((k-30)/45, 0, 1)] for k in t], spin=[[14*k, 0, 0] for k in t], lies=[[20, 88, 0] for k in t], head=[[0, 180, 0] for k in t])
        for name, angles in turns.items():
            with self.subTest(name):
                data = moving(frames)
                data["local_rot_mats"][:, 0] = Rotation.from_euler("YXZ", angles, degrees=True).as_matrix()
                take = take_of(data)
                file = File(motion_glb.build(take))
                root = file.doc["skins"][0]["joints"][0]
                for k in (0, 47, 119):
                    self.assertLess(np.abs(file.joints(k/30)-take["bodies"][0]["xyz"][k]).max(), 3e-6)
                yaw = np.degrees(motion_glb.heading(take["bodies"][0]["local"][:, 0]))
                front = file.matrices(100/30)[root][:3, 2]
                self.assertAlmostEqual(math.degrees(math.atan2(front[0], front[2])), (yaw[100]+180) % 360-180, places=3)
                self.assertLess(np.abs(np.diff(yaw)).max(), 15)
                if name != "head":
                    # Seen over a while it is the heading of the body, without its sway.
                    asked = np.array(angles)[:, 0]
                    middle = np.r_[2:18, 95:118]
                    self.assertLess(np.abs((yaw-asked+sway*(name == "walk")+180)[middle] % 360-180).max(), 7)
        # A loop goes on without a kink from its last frame to its first.
        k = np.arange(41)
        way = motion_glb.heading(Rotation.from_euler("y", (90*k/40+10*np.sin(k*np.pi/20))[:, None], degrees=True).as_matrix(), loop=True)
        self.assertAlmostEqual(way[-1]-way[0], np.pi/2, places=9)
        self.assertAlmostEqual(way[-1]-way[-2], way[1]-way[0], delta=.02)

    def test_what_rests_costs_two_keys(self):
        data = moving(300)
        data["local_rot_mats"][:, 15:39] = data["local_rot_mats"][:1, 15:39]
        still = File(motion_glb.build(take_of(data)))
        node = still.node("LeftHandIndex2")
        sampler = next(still.doc["animations"][0]["samplers"][c["sampler"]] for c in still.doc["animations"][0]["channels"] if c["target"] == dict(node=node, path="rotation"))
        self.assertEqual(still.numbers(sampler["input"])[:, 0].tolist(), [0., np.float32(299)/np.float32(30)])
        self.assertLess(len(motion_glb.build(take_of(data))), len(motion_glb.build(take_of(moving(300))))-90000)

    def test_far_from_the_origin_and_one_frame(self):
        data = moving(12)
        data["root_positions"] += np.array([9000., 0, -9000.], np.float32)
        with self.subTest("far"):
            File(motion_glb.build(take_of(data)))
        one = {key: value[:1] for key, value in moving(4).items()}
        file = File(motion_glb.build(take_of(one)))
        self.assertLess(np.abs(file.joints(0.)-take_of(one)["bodies"][0]["xyz"][0]).max(), 2e-6)

    def test_names_of_the_humanoids(self):
        for count, bones in ((22, 21), (30, 22), (77, 55)):
            rig = motion_take.rigs()[count]
            names = rig.get("alias", rig["names"])
            table = motion_glb.humanoid(names)
            self.assertTrue(set(table["unity"].values()) <= set(names))
            # Unity refuses an avatar without these fifteen.
            required = {"Hips", "Spine", "Head", *(side+bone for side in ("Left", "Right") for bone in ("UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm", "Hand"))}
            self.assertTrue(required <= table["unity"].keys())
            self.assertGreaterEqual(len(table["unity"]), bones-1)
            self.assertEqual(len(set(table["unity"].values())), len(table["unity"]))
        self.assertEqual((table["unity"]["Left Index Proximal"], table["godot"]["LeftIndexProximal"]), ("LeftHandIndex2",)*2)
        self.assertEqual((table["unity"]["Right Thumb Proximal"], table["godot"]["RightThumbMetacarpal"]), ("RightHandThumb1",)*2)
        self.assertEqual(table["godot"]["LeftLittleDistal"], "LeftHandPinky4")
        self.assertNotIn("humanoid", File(motion_glb.build(take_of(moving(3, 34)))).doc["extras"]["characters"][0])


class Scene(unittest.TestCase):
    def test_things_and_cameras(self):
        frames = 40
        t = np.arange(frames)/30
        turned = Rotation.from_rotvec(np.outer(t*3, [0, 1, 0])).as_matrix()
        at = np.stack((t, 1+t*0, -t), axis=1)
        boxes = [dict(name="blade", object="sword", boxMin=[-.02, 1.1, -.01], boxMax=[.02, 1.9, .01])]
        row = dict(name="sword", origin=[0, 1, 0], points=[0, .9, 0])
        table = motion_take.box("table", [1, .7, 0], [2, .74, 1])
        things = [dict(name="sword", turned=turned, at=at, fixed=False, held=[], parts=motion_take.parts(row, boxes)),
                  dict(name="table", turned=np.eye(3)[None], at=table["at"][None], fixed=True, held=[], parts=[dict(table, at=np.zeros(3))]),
                  dict(name="ball", turned=turned, at=at+1, fixed=False, held=[], parts=motion_take.parts(dict(name="ball"), []))]
        film = [dict(name="film-1", start=0, eye=at[:15]+[0, 0, 5], look=at[:15], roll=np.zeros(15), fov=np.full(15, 40.)),
                dict(name="film-2", start=15, eye=at[15:]+[4, 0, 0], look=at[15:], roll=np.full(25, 10.), fov=np.full(25, 55.))]
        file = File(motion_glb.build(take_of(moving(frames), things=things, cameras=film, loop=True), "Test"))
        self.assertEqual(file.doc["animations"][0]["name"], "Test-loop")
        world = file.matrices(20/30)
        np.testing.assert_allclose(world[file.node("sword")][:3], np.column_stack((turned[20], at[20])), atol=2e-6)
        blade = file.node("sword blade")
        points = file.numbers(file.doc["meshes"][file.doc["nodes"][blade]["mesh"]]["primitives"][0]["attributes"]["POSITION"])
        placed = points @ world[blade][:3, :3].T+world[blade][:3, 3]
        expected = np.array([[x, y, z] for x in (-.02, .02) for y in (.1, .9) for z in (-.01, .01)]) @ turned[20].T+at[20]
        self.assertLess(max(np.linalg.norm(placed-corner, axis=1).min() for corner in expected), 2e-6)
        grip = file.node("sword grip")
        self.assertAlmostEqual(float((world[grip][:3, 3]-at[20]) @ turned[20][:, 1]), .025, places=5)
        table = file.node("table")
        self.assertNotIn(table, [c["target"]["node"] for c in file.doc["animations"][0]["channels"]])
        np.testing.assert_allclose(world[table][:3, 3], [1.5, .72, .5], atol=1e-6)
        # A camera looks along -Z of its node.
        for k, name in ((10, "film-1"), (20, "film-2")):
            here = file.matrices(k/30)[file.node(name)]
            way = at[k]-here[:3, 3]
            np.testing.assert_allclose(-here[:3, 2], way/np.linalg.norm(way), atol=1e-5)
        self.assertAlmostEqual(file.doc["cameras"][1]["perspective"]["yfov"], math.radians(55))
        self.assertEqual({row["name"] for row in file.doc["nodes"] if "camera" in row}, {"film-1", "film-2"})

    def test_hair_and_a_cape_are_bones_with_a_skin_of_their_own(self):
        take = take_of(moving(40))
        person = take["bodies"][0]
        person["chains"] = hanging(person)
        file = File(motion_glb.build(take))
        skin = file.doc["skins"][0]
        names = [file.doc["nodes"][k]["name"] for k in skin["joints"]]
        self.assertEqual(names[78:], ["hair 1", "hair 2", "hair 3", *(f"cape-{c} {k}" for c in (1, 2, 3) for k in (1, 2))])
        self.assertEqual(file.doc["nodes"][file.parent[file.node("hair 1")]]["name"], "Head")
        for frame in (0, 26):
            found = file.joints(frame/30)
            expected = np.concatenate([person["xyz"][frame], *(row["at"][frame, :-1] for row in person["chains"])])
            self.assertLess(np.abs(found-expected).max(), 3e-6)
        # Everything seen of them stays with their points, also the end that has no bone.
        world = file.matrices(26/30)
        binds = file.numbers(skin["inverseBindMatrices"]).reshape(-1, 4, 4).swapaxes(1, 2).astype(float)
        move = np.array([world[k] @ bind for k, bind in zip(skin["joints"], binds)])
        for name, rows, near in (("hair", person["chains"][:1], .035), ("cape", person["chains"][1:], .03)):
            node = file.doc["nodes"][file.node("Character "+name)]
            part, = file.doc["meshes"][node["mesh"]]["primitives"]
            points, ids, share = (file.numbers(part["attributes"][key]) for key in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
            seen = np.einsum("vk,vkij,vj->vi", share, move[ids], np.column_stack((points, np.ones(len(points)))))[:, :3]
            line = np.concatenate([row["at"][26] for row in rows])
            away = np.linalg.norm(line[:, None]-seen[None], axis=-1).min(axis=1)
            self.assertLess(away.max(), near, name)
            self.assertEqual(file.doc["materials"][part["material"]].get("doubleSided", False), name == "cape")
        self.assertEqual(file.doc["extras"]["characters"][0]["chains"][0], dict(name="hair", kind="hair", joint="Head", bones=["hair 1", "hair 2", "hair 3"]))
        bald = take_of(moving(9))
        motion_glb.alike(take, [(bald, "bald")])
        self.assertEqual(take["bodies"][0]["chains"], [])
        self.assertIn("Hair and cloth were left out", take["notes"][0])

    def test_every_kind_of_solid_is_closed_and_in_its_place(self):
        parts = [dict(name=kind, type=kind, size=size, at=np.zeros(3), turn=np.eye(3), **more) for kind, size, more in (
            ("box", [.4, .2, .6], {}), ("sphere", [.3], {}), ("cylinder", [.1, .5], {}), ("cylinder", [.4, .02], {}), ("capsule", [.1, .5], {}), ("ring", [.2, .03], {}),
            ("convex", [1, 1, 1], {key: value for key, value in motion_take.solid(dict(name="hull", shape="convex", points=[
                [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [.3, .3, .3]])).items() if key in ("points", "faces")}))]
        reach = dict(box=[.4, .2, .6], sphere=[.6]*3, capsule=[.2, .7, .2], ring=[.43, .03, .43], convex=[1, 1, 1])
        for part in parts:
            with self.subTest(part["name"], size=part["size"]):
                shape = motion_glb.solid(part)
                points, faces = shape["points"], shape["indices"].reshape(-1, 3)
                a, b, c = (points[faces[:, k]] for k in range(3))
                way = np.cross(b-a, c-a)
                np.testing.assert_allclose(way.sum(axis=0), 0, atol=1e-9)                                   # closed
                self.assertGreater(np.einsum("ij,ij->", a, np.cross(b, c))/6, 0)                              # outwards
                self.assertGreater(np.einsum("ij,ij->i", way, shape["normals"][faces[:, 0]]).min(), -1e-9)
                r, h = part["size"][0], part["size"][-1]
                np.testing.assert_allclose(np.ptp(points, axis=0), reach.get(part["type"], [2*r, h, 2*r]), atol=.004)
        rows = [dict(name="pane", kind="glass", boxMin=[0, 1, 0], boxMax=[1, 2, .01]), dict(name="rim", shape="ring", center=[0, 1, 1], axis=[0, 1, 0], radius=.2, thickness=.03)]
        things = [dict(name=row["name"], turned=np.eye(3)[None], at=np.zeros((1, 3)), fixed=True, held=[], parts=[motion_take.solid(row)]) for row in rows]
        file = File(motion_glb.build(take_of(moving(3), things=things)))
        glass = next(row for row in file.doc["materials"] if row["name"] == "glass")
        self.assertEqual((glass["alphaMode"], glass["pbrMetallicRoughness"]["baseColorFactor"][3]), ("BLEND", .25))

    def test_names_in_any_language(self):
        name = "剑 \"</script>\" \U0001f5e1"
        part = motion_take.box("刃", [0, 0, 0], [1, 1, 1])
        take = take_of(moving(5), things=[dict(name=name, turned=np.eye(3)[None], at=np.ones((1, 3)), fixed=True, held=[], parts=[part])],
                       marks=[motion_take.mark(2, "key", "落地，收住"), motion_take.mark(3, "review", "Worth a look")], sha256="d"*64)
        raw = motion_glb.build(take)
        file = File(raw)
        self.assertIn(name, [row["name"] for row in file.doc["nodes"]])
        clip, = file.doc["extras"]["clips"]
        self.assertEqual((clip["marks"], clip["sourceSha256"]), ([dict(frame=2, kind="key", label="落地，收住")], "d"*64))

    def test_a_set_of_clips_for_one_character(self):
        walk, jump, turn = (take_of(moving(count, seed=count), loop=count == 30) for count in (30, 50, 41))
        with self.subTest("file"):
            file = File(motion_glb.build(walk, "walk", [(jump, "jump"), (turn, "turn left")]))
            self.assertEqual([row["name"] for row in file.doc["animations"]], ["walk-loop", "jump", "turn left"])
            self.assertEqual([(row["name"], row["frames"], row.get("loop", False)) for row in file.doc["extras"]["clips"]], [("walk-loop", 30, True), ("jump", 50, False), ("turn left", 41, False)])
            self.assertEqual((len(file.doc["skins"]), len(file.doc["meshes"])), (1, 1))
            for k, take in enumerate((walk, jump, turn)):
                self.assertLess(np.abs(file.joints(17/30, clip=k)-take["bodies"][0]["xyz"][17]).max(), 2e-6)
                # Every clip moves every joint, so that none keeps the pose of another.
                self.assertEqual(len({row["target"]["node"] for row in file.doc["animations"][k]["channels"]}), 78)
        for other in (take_of(moving(9, 34)), take_of(moving(9), size=.7)):
            with self.assertRaisesRegex(ValueError, "clips of one character"):
                motion_glb.alike(walk, [(other, "other")])

    def test_a_face_is_kept_if_only_a_later_clip_has_one(self):
        """The figure was made from the first clip alone, and without a face there the others lost theirs without a word."""
        plain, faced = (take_of(moving(20)) for _ in range(2))
        name = motion_mask.TARGETS[0]
        faced["bodies"][0]["face"] = {name: np.linspace(0, 1, faced["frames"])}
        for first, second, which in ((plain, faced, 1), (faced, plain, 0)):
            file = File(motion_glb.build(first, "one", [(second, "two")]))
            tracks = [[channel for channel in clip["channels"] if channel["target"]["path"] == "weights"] for clip in file.doc["animations"]]
            self.assertEqual([len(row) for row in tracks], [1, 1])
            values = [file.numbers(clip["samplers"][row[0]["sampler"]]["output"]).max() for clip, row in zip(file.doc["animations"], tracks)]
            self.assertAlmostEqual(values[which], 1., places=5)
            self.assertEqual(values[1-which], 0.)
        self.assertFalse(any("targetNames" in str(mesh) for mesh in File(motion_glb.build(plain, "one", [(plain, "two")])).doc["meshes"]))

    def test_two_characters_do_not_share_bones(self):
        one, two = (dict(take_of(moving(20+5*k, seed=k)), notes=[]) for k in range(2))
        both = motion_take.together([one, two])
        file = File(motion_glb.build(both))
        self.assertEqual(len(file.doc["skins"]), 2)
        self.assertFalse(set(file.doc["skins"][0]["joints"]) & set(file.doc["skins"][1]["joints"]))
        self.assertLess(np.abs(file.joints(24/30, 1)-two["bodies"][0]["xyz"][24]).max(), 2e-6)
        self.assertLess(np.abs(file.joints(24/30, 0)-one["bodies"][0]["xyz"][19]).max(), 2e-6)
        # They wear different colours and share the rest.
        self.assertEqual([row["name"] for row in file.doc["materials"]], ["shell", "suit", "dark", "accent", "suit 2"])


class Jobs(Studio):
    def test_switch_on_every_tool_that_exports(self):
        source = self.clip()
        plain, job = self.job("motion_compose", dict(clips=[dict(source=source)], blender=False, unreal=False))
        self.assertFalse((job/"motion.glb").exists())
        self.assertIsNone(self.artifact(plain, "export"))
        clip = moving(41)
        clip["local_rot_mats"][-1], clip["root_positions"][:, 1] = clip["local_rot_mats"][0], 1.
        for tool, args in (("motion_compose", dict(clips=[dict(source=source)], blender=False, unreal=False)),
                           ("motion_loop", dict(source=self.clip("loop.npz", **clip), loopMode="travel", blender=False, unreal=False)),
                           ("motion_keyframe", dict(frames=12, poses=[dict(frame=0), dict(frame=11, head=dict(yawDegrees=30))]))):
            with self.subTest(tool):
                status, job = self.job(tool, dict(args, glb=True))
                self.assertEqual(status["state"], "done", status.get("error"))
                item, master = self.artifact(status, "export"), self.artifact(status, "master")
                self.assertEqual((item["type"], item["path"], item["sourceSha256"]), ("glb", f"jobs/{job.name}/motion.glb", master["sha256"]))
                self.assertEqual((item["frames"], item["joints"], item["fidelity"]), (master["frames"], 77, master["fidelity"]))
                self.assertLess(status["result"]["glb"]["maxPositionErrorMetres"], 1e-4)
                # It changes no motion, so an old workbench need not know it to repeat the take.
                self.assertNotIn("glb", status["rlink"].get("settings", {}))
                file = File((job/"motion.glb").read_bytes())
                self.assertEqual(file.doc["animations"][0]["name"], f"Ruyi {job.name[:8]}"+("-loop" if tool == "motion_loop" else ""))
                with np.load(job/"motion.npz") as master:
                    self.assertLess(np.abs(file.joints(5/30)-master["posed_joints"][5]).max(), 5e-6)
        self.assertIn("glb", plugin.TOOLS["motion_asset_import"]["inputSchema"]["properties"])

    def test_an_existing_take_as_it_is(self):
        _, made = self.job("motion_compose", dict(clips=[dict(source=self.clip())], blender=False, unreal=False))
        source = f"jobs/{made.name}/motion.npz"
        with patch("engine.convert", side_effect=AssertionError("nothing to convert")):
            status, job = self.job("kimodo_convert", dict(source=source, to="glb", expectedSources={source: link.sha256(made/"motion.npz")}))
        self.assertEqual(status["state"], "done", status.get("error"))
        self.assertEqual(status["files"], [f"jobs/{job.name}/motion.glb"])
        item = self.artifact(status, "export")
        self.assertEqual((item["sourceSha256"], item["fidelity"], status["timing"]["lane"]), (link.sha256(made/"motion.npz"), "untracked", "cpu"))
        with np.load(made/"motion.npz") as master:
            self.assertLess(np.abs(File((job/"motion.glb").read_bytes()).joints(9/30)-master["posed_joints"][9]).max(), 5e-6)
        for wrong in (dict(others=[source]), dict(clipName="walk")):
            with self.assertRaisesRegex(ValueError, "others belongs"):
                plugin.call("kimodo_convert", dict(source=source, to="amass", **wrong))

    def test_a_set_of_moves_from_several_jobs(self):
        a, b = self.clip("a.npz"), self.clip("b.npz", **moving(25, seed=9))
        args = dict(source=a, to="glb", clipName="idle", clips=[dict(source=b, name="hop")])
        status, job = self.job("kimodo_convert", dict(args, expectedSources={path: link.sha256(self.root/path) for path in (a, b)}))
        self.assertEqual(status["state"], "done", status.get("error"))
        self.assertEqual([row["name"] for row in status["result"]["glb"]["clips"]], ["idle", "hop"])
        self.assertEqual(status["rlink"]["sources"], [a, b])
        self.assertEqual([row["name"] for row in File((job/"motion.glb").read_bytes()).doc["animations"]], ["idle", "hop"])
        for wrong in (dict(clipName="hop"), dict(clipName="Hop"), dict(others=[b])):
            with self.assertRaisesRegex(ValueError, "a name of its own"):
                plugin.call("kimodo_convert", dict(args, **wrong))
        with self.assertRaisesRegex(ValueError, "clipName"):
            plugin.call("kimodo_convert", {key: value for key, value in args.items() if key != "clipName"})

    def test_a_failure_is_told_and_nothing_half_is_left(self):
        source = self.clip()
        with patch.object(motion_glb, "places", return_value=[np.zeros((16, 77, 3))]):
            status, job = self.job("motion_compose", dict(clips=[dict(source=source)], blender=False, unreal=False, glb=True))
        self.assertEqual(status["state"], "failed")
        self.assertIn("differs from the master", status["error"])
        self.assertFalse((job/"motion.glb").exists())
        self.assertEqual(self.job("kimodo_convert", dict(source=self.clip("bad.npz", positions=np.zeros((4, 3))), to="glb"))[0]["state"], "failed")

    def test_the_importer_of_this_engine_reads_it(self):
        """Blender opens it, the bones are recognized by their names, and the motion that comes back is the one that went out."""
        data = moving(12)
        data["root_positions"][:, [0, 2]] -= data["root_positions"][:1, [0, 2]]
        self.clip(**data)
        status, job = self.job("kimodo_convert", dict(source="inbox/a.npz", to="glb"))
        (self.root/"inbox/back.glb").write_bytes((job/"motion.glb").read_bytes())
        doc, tail = motion_asset_gltf.unpack(job/"motion.glb")
        self.assertEqual(doc["extras"]["schema"], "ruyi.motion.glb.v1")
        self.assertTrue(tail)
        status, back = self.job("motion_asset_import", dict(source="inbox/back.glb", scale=1, action=doc["animations"][0]["name"]))
        self.assertEqual(status["state"], "done", status.get("error"))
        self.assertEqual(status["result"]["asset"]["rig"]["matched"], "names")
        with np.load(back/"motion.npz") as found:
            _, xyz = motion_take.fk(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), motion_take.rigs()[77])
            # The importer puts the feet of an unknown clip on the floor. This one floats.
            lift = found["posed_joints"][0, 0]-xyz[0, 0]
            self.assertLess(np.abs(lift[[0, 2]]).max(), 1e-4)
            self.assertLess(np.linalg.norm(found["posed_joints"]-lift-xyz, axis=-1).max(), .001)


if __name__ == "__main__":
    unittest.main()
