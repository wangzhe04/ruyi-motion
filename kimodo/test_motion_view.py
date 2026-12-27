"""The viewer file next to a master: what it holds, how large it gets, and that it never costs anybody a motion."""
import base64
from contextlib import redirect_stderr
import io
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import engine
import motion_hyperlink as link
import motion_take
import motion_view
import plugin

RNG = np.random.default_rng(7)


def moving(frames, joints=77, seed=3):
    """A smooth clip in which every joint turns."""
    t = np.linspace(0, 2*np.pi, frames)[:, None, None]
    axes = np.random.default_rng(seed).normal(size=(1, joints, 3))
    turned = Rotation.from_rotvec((axes*.3*np.sin(t+np.arange(joints)[None, :, None])).reshape(-1, 3)).as_matrix().reshape(frames, joints, 3, 3)
    root = np.stack((np.linspace(0, 2, frames), 1+.02*np.sin(t[:, 0, 0]), np.linspace(0, 5, frames)), axis=1)
    return dict(local_rot_mats=turned.astype(np.float32), root_positions=root.astype(np.float32))


def hanging(person):
    """Hair at the head and a cape of three chains at the chest, swinging, as chains.json tells them."""
    frames, rows = len(person["root"]), []
    names = person["rig"]["names"]
    t = np.arange(frames)/6
    for name, joint, start, count, long, more in (("hair", "Head", [0, .1, -.12], 4, .1, {}),
                                                  *((f"cape.{k+1}", "Chest", [.15*(k-1), .2, -.13], 3, .3, dict(cloth="cape", column=k)) for k in range(3))):
        j = names.index(joint)
        at = [person["xyz"][:, j]+person["world"][:, j] @ np.array(start, float)]
        turned = []
        for k in range(count-1):
            swing = Rotation.from_rotvec(np.stack((.3*np.sin(t+k), 0*t, .2*np.cos(t-k)), axis=1)).as_matrix()
            turned.append(swing)
            at.append(at[-1]-swing[:, :, 1]*long)
        rows.append(dict(name=name, kind=name.split(".")[0], joint=joint, radius=.02, at=np.stack(at, axis=1), turned=np.stack(turned, axis=1), **more))
    return rows


def numbers(text, kind, *shape):
    return np.frombuffer(base64.b64decode(text), dtype=kind).reshape(shape)


def places(view, k=0):
    """The joints of a character as the page computes them."""
    row = view["characters"][k]
    return (numbers(row["positions"], "<i2", view["frames"], len(row["joints"]), 3)/1000
            + numbers(row["origins"], "<f4", view["frames"], 1, 3))


def track(view, name):
    row = next(row for row in view["objects"] if row["name"] == name)
    return numbers(row["positions"], "<f4", view["frames"], 3), numbers(row["rotations"], "<f4", view["frames"], 4), row


def check(test, view):
    """Everything for which the page turns a whole file down."""
    test.assertEqual(view["schema"], "ruyi.motion.view.v1")
    test.assertTrue(1 <= view["fps"] <= 240 and 1 <= view["frames"] <= 9600)
    test.assertTrue(1 <= len(view["characters"]) <= 16 and len(view["objects"]) <= 64)
    for row in view["characters"]:
        test.assertEqual(len(row["joints"]), len(row["parents"]))
        test.assertTrue(all(-1 <= parent < k for k, parent in enumerate(row["parents"])))
        test.assertEqual(len(base64.b64decode(row["positions"])), 6*view["frames"]*len(row["joints"]))
        test.assertEqual(len(base64.b64decode(row["origins"])), 12*view["frames"])
        if "contacts" in row:
            test.assertEqual(len(base64.b64decode(row["contacts"])), view["frames"])
    for row in view["objects"]:
        p, q, _ = track(view, row["name"])
        test.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1., atol=1e-6)
        shape = row["shape"]
        test.assertGreater(min(shape["size"]), 0)
        if shape["type"] == "points":
            test.assertTrue(0 < len(shape["points"]) <= 3*2048 and len(shape["points"]) % 3 == 0 and len(shape["faces"]) % 3 == 0)
            test.assertTrue(0 <= min(shape["faces"]) and max(shape["faces"]) < len(shape["points"])//3)
        else:
            test.assertEqual(len(shape["size"]), dict(box=3, sphere=1, cylinder=2)[shape["type"]])
    test.assertLessEqual(len(view.get("cameras", ())), 16)
    for row in view.get("cameras", ()):
        test.assertTrue(0 < len(row["keys"]) <= 400)
        test.assertTrue(all(a["frame"] < b["frame"] for a, b in zip(row["keys"], row["keys"][1:])))
    for row in view.get("marks", ()):
        test.assertTrue(0 <= row["frame"] < view["frames"])
        test.assertTrue(row["frame"] < row.get("endFrame", row["frame"]+1) <= view["frames"])
        test.assertTrue(row["kind"] and row["label"] and len(row["label"]) <= 200)


class Studio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (self.root/sub).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.root))

    def clip(self, name="a.npz", **data):
        np.savez(self.root/"inbox"/name, **(data or moving(16)))
        return "inbox/"+name

    def job(self, tool, args):
        """One job through admission, worker and receipt, in this process."""
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())):
            ident = plugin.call(tool, args)["id"]
        with redirect_stderr(io.StringIO()):
            engine.work(self.root/"jobs"/ident)
        return plugin.call("kimodo_status", dict(id=ident)), self.root/"jobs"/ident

    def artifact(self, status, role):
        return next((row for row in status["rlink"]["artifacts"] if row["role"] == role), None)


class Skeletons(unittest.TestCase):
    def test_brief_camera_move(self):
        n = 1200
        film = dict(start=0, eye=np.zeros((n, 3)), look=np.ones((n, 3)), roll=np.zeros(n), fov=np.full(n, 60.))
        film["eye"][1, 0] = .35
        keys = motion_view._film([film], 1)["keys"]
        self.assertLessEqual(len(keys), motion_view.KEYS)
        self.assertEqual([row["frame"] for row in keys[:3]], [0, 1, 2])
        self.assertEqual(keys[1]["position"][0], .35)
        self.assertEqual(keys[-1]["frame"], n-1)

    def test_written_down_rigs_are_those_of_kimodo(self):
        import torch
        from compose import SMPL_NAMES, skeleton
        for count in (22, 30, 34, 77):
            sk, rig = skeleton(count), motion_take.rigs()[count]
            self.assertEqual((rig["name"], rig["names"], rig["parents"]), (sk.name, list(sk.bone_order_names), [int(p) for p in sk.joint_parents]))
            np.testing.assert_allclose(rig["rest"], sk.neutral_joints.numpy(), atol=1e-7)
            self.assertEqual(rig["feet"], [int(k) for k in (*sk.left_foot_joint_idx[:2], *sk.right_foot_joint_idx[:2])])
            data = moving(5, count)
            turned, root = (data[key].astype(float) for key in ("local_rot_mats", "root_positions"))
            world, xyz, _ = sk.fk(torch.tensor(turned), torch.tensor(root))
            ours = motion_take.fk(turned, root, rig)
            np.testing.assert_allclose(ours[0], world.numpy(), atol=1e-6)
            np.testing.assert_allclose(ours[1], xyz.numpy(), atol=1e-6)
        self.assertEqual(motion_take.rigs()[22]["alias"], SMPL_NAMES)

    def test_quaternions_are_those_of_scipy_on_the_short_arc(self):
        turned = Rotation.random(4000, random_state=5)
        half = Rotation.from_rotvec(np.concatenate((np.eye(3), -np.eye(3), [[.6, .8, 0], [0, 0, 0]]))*np.pi)      # no scalar part
        for rotations in (turned, half):
            found = motion_take.quaternions(rotations.as_matrix()[:, None])[:, 0]
            np.testing.assert_allclose(np.abs(np.sum(found*rotations.as_quat(), axis=1)), 1., atol=1e-12)
            self.assertTrue((np.sum(found[1:]*found[:-1], axis=1) >= 0).all())

    def test_a_film_camera_is_the_one_of_the_follower(self):
        from motion_follow import views
        shot = SimpleNamespace(size=(1280, 720), steady=np.tile(np.eye(3), (3, 1, 1)), at=np.array([0, 5, 9]), count=10)
        shot.steady[1] = [[.999, -.02, 14.], [.02, 1., -9.], [0., 0., 1.]]
        rows = [{key: np.asarray(value).tolist() for key, value in row.items()} for row in views(shot, (900., 12., 7., 1.6, 4.))]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"lens.json"
            plugin.save(file, [dict(row, frame=k) for k, row in enumerate(rows)])
            film, = motion_take.cameras(file, 10)
        axes = motion_take.camera_turns(film)
        ahead = film["look"]-film["eye"]
        np.testing.assert_allclose(-axes[..., 2], ahead, atol=1e-9)
        np.testing.assert_allclose(np.linalg.det(axes), 1., atol=1e-9)
        # A camera with roll b has its right side tipped down by b in the picture.
        self.assertAlmostEqual(math.degrees(math.asin(-axes[0, 1, 0]/math.cos(math.radians(12)))), -rows[0]["roll"], places=5)


class Contents(Studio):
    def test_the_joints_of_the_master_to_half_a_millimetre(self):
        for count in (22, 30, 34, 77):
            with self.subTest(joints=count):
                data = moving(40, count)
                take = motion_take.load(self.root/self.clip(f"{count}.npz", **data), name="inbox/a.npz", sha256="a"*64)
                view = json.loads(json.dumps(motion_view.describe(take)))
                check(self, view)
                self.assertEqual((view["frames"], view["fps"], view["source"]), (40, 30, dict(path="inbox/a.npz", sha256="a"*64)))
                rig = motion_take.rigs()[count]
                _, xyz = motion_take.fk(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), rig)
                self.assertLess(np.abs(places(view)-xyz).max(), .00051)
                self.assertEqual(view["characters"][0]["skeleton"], rig["name"])
                self.assertNotIn("contacts", view["characters"][0])

    def test_contacts_are_bits_and_six_channels_are_the_same_as_four(self):
        labels = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0]], np.float32)
        for tracks in (labels, np.insert(labels, (2, 4), 1., axis=1)):
            take = motion_take.load(self.root/self.clip(foot_contacts=tracks, **moving(6)))
            bits = numbers(motion_view.describe(take)["characters"][0]["contacts"], "u1", 6)
            self.assertEqual(bits.tolist(), [1, 2, 4, 8, 15, 0])

    def test_a_long_take_is_thinned_and_says_so(self):
        frames = 9000
        data = moving(frames)
        data["foot_contacts"] = np.zeros((frames, 4), bool)
        data["foot_contacts"][7001, 0] = True
        take = motion_take.load(self.root/self.clip(**data), sha256="b"*64)
        turned = np.tile(np.eye(3), (frames, 1, 1))
        part = dict(motion_take.box("lid", [0, 0, 0], [1, 1, 1]))
        take["things"] = [dict(name=f"box{k}", turned=turned, at=np.full((frames, 3), float(k)), fixed=False, held=[dict(joint="chest", startFrame=100, endFrame=9000)], parts=[part])
                          for k in range(70)]
        take["marks"] = [motion_take.mark(8999, "key", "The end"), motion_take.mark(4000, "seam", "Clip 2 joins", 4013)]
        facts = motion_view.write(self.root/"view.json", take)
        self.assertLess(facts["bytes"], motion_view.LIMIT)
        view = json.loads((self.root/"view.json").read_text("utf8"))
        check(self, view)
        step = view["step"]
        self.assertGreater(step, 1)
        self.assertEqual((view["sourceFrames"], view["sourceFps"], view["fps"]), (frames, 30, 30/step))
        self.assertAlmostEqual(view["frames"]/view["fps"], frames/30, delta=step/30)
        self.assertLess(np.abs(places(view)[5, 0]-data["root_positions"][5*step]).max(), .001)
        self.assertEqual(numbers(view["characters"][0]["contacts"], "u1", view["frames"])[7001//step], 1)
        self.assertEqual([(m["frame"], m["sourceFrame"]) for m in view["marks"]], [(8999//step, 8999), (4000//step, 4000)])
        self.assertEqual(len(view["objects"]), 64)
        self.assertEqual(len(view["notes"]), 2)
        # An ordinary clip keeps every frame.
        self.assertNotIn("step", motion_view.describe(motion_take.load(self.root/self.clip(**moving(900)))))

    def test_one_film_camera_for_all_shots(self):
        frames, edges = 2400, [0, 700, 703, 1500, 2399, 2400]
        take = motion_take.load(self.root/self.clip(**moving(frames, 22)))
        t = np.arange(frames)
        eye = np.stack((np.sin(t/90), 1.6+0*t, 4+0*t), axis=1)
        eye += np.searchsorted(edges, t, "right")[:, None]*[3., 0, 0]
        plugin.save(self.root/"lens.json", [dict(frame=int(k), eye=e.tolist(), look=(e-[0, .1, 1]).tolist(), roll=0., fov=40.) for k, e in enumerate(eye)])
        take["cameras"] = motion_take.cameras(self.root/"lens.json", frames)
        self.assertEqual([film["start"] for film in take["cameras"]], edges[:-1])
        for step in (1, 3):
            with self.subTest(step=step), patch.object(motion_view, "_step", return_value=step):
                view = motion_view.describe(take)
                check(self, view)
                film, = view["cameras"]
                keys = {row["frame"]*step: row for row in film["keys"]}
                self.assertEqual((min(keys), film["name"]), (0, "film"))
                for frame, row in keys.items():
                    np.testing.assert_allclose(row["position"], eye[frame], atol=1e-4)
                # What the page puts between two keys stays near the film, and no key stands on the wrong side of a cut.
                at = np.array(sorted(keys))
                shown = np.stack([np.interp(t[::step], at, [keys[k]["position"][axis] for k in at]) for axis in range(3)], axis=1)
                away = np.linalg.norm(shown-eye[::step], axis=1)
                self.assertLess(away.max(), .003)

    def test_warnings_take_the_frame_that_they_name(self):
        rows = motion_take.told(["leftHand is 0.05 m out of reach at frame 40 (frames 30 to 45).", "At the join the foot slides, frames 12 to 19.",
                                 "Clip 2 takes only 8 frames of its source. startFrame 3 and endFrame 9 are frames.", "Nothing was retimed."])
        self.assertEqual([(row["frame"], row.get("endFrame")) for row in rows], [(40, None), (12, 20)])

    def test_the_worst_of_the_interaction_report_is_marked(self):
        worst = [dict(frame=5, frames=[3, 9], severity="error", text="The door flies.", fix="Slower.", part="left-hand"), dict(frame=8, severity="note", text="Fine.")]
        take = motion_take.load(self.root/self.clip(), result=dict(keys=dict(interaction=dict(worst=worst))))
        self.assertEqual(take["marks"], [dict(frame=5, kind="warning", label="The door flies. Slower.", joint="LeftHand")])

    def test_feet_and_flights(self):
        frames = 60
        data = moving(frames)
        down = np.ones((frames, 4), bool)
        down[20:33] = False                                        # a jump
        down[45, :2] = False                                       # a flicker
        t = np.clip((np.arange(frames)-19)/30, 0, 14/30)
        data["root_positions"][:, 1] = 1+t*(14/30-t)*9.81/2
        take = motion_take.load(self.root/self.clip(foot_contacts=down, **data))
        found = [(row["frame"], row["kind"]) for row in take["marks"]]
        self.assertEqual([row for row in found if row[1] != "contact"], [(19, "takeoff"), (33, "landing")])
        self.assertEqual([row for row in found if row[1] == "contact"], [(20, "contact")]*2+[(33, "contact")]*2)
        data["root_positions"][:, 1] = 1.
        self.assertFalse([row for row in motion_take.load(self.root/self.clip(foot_contacts=down, **data))["marks"] if row["kind"] == "takeoff"])


class Things(Studio):
    def solved(self, **more):
        """A key-pose job whose door opens and whose lamp is held."""
        pose = dict(frame=0, rightHand=dict(position=[-.3, 1.2, .35]))
        return self.job("motion_keyframe", dict(
            frames=24, poses=[pose, dict(frame=23, name="Reached", rightHand=dict(position=[-.35, 1.3, .4]))],
            objects=[dict(name="door", origin=[-1., 0., 1.], keys=[dict(frame=0, degrees=0), dict(frame=20, degrees=-60)]),
                     dict(name="lamp", points=[0, .5, 0], held=[dict(joint="right-hand", startFrame=4, endFrame=20, snap=True)])],
            obstacles=[dict(name="leaf", object="door", boxMin=[-1., 0., .98], boxMax=[-.2, 2., 1.02]), dict(name="table", boxMin=[1., .7, 0.], boxMax=[2., .74, 1.])], **more))

    def test_things_move_as_in_the_film_and_marks_name_the_poses(self):
        for size in (1., .8):
            with self.subTest(size=size):
                status, job = self.solved(**({"characterScale": size} if size != 1. else {}))
                self.assertEqual(status["state"], "done", status.get("error"))
                view = json.loads((job/"view.json").read_text("utf8"))
                check(self, view)
                film = engine._scene(plugin.read(job/"request.json")["args"], job, 24)
                corners = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)])
                for name, k in (("door leaf", 0), ("door", 0), ("table", 1)):
                    if name not in {row["name"] for row in view["objects"]}:
                        continue
                    p, q, row = track(view, name)
                    shown = np.einsum("nij,kj->nki", Rotation.from_quat(q).as_matrix(), corners*row["shape"]["size"])+p[:, None]
                    np.testing.assert_allclose(shown, film["corners"][k]*size, atol=2e-5)
                self.assertTrue(track(view, "table")[2]["static"])
                self.assertNotIn("static", track(view, "door leaf" if "door leaf" in {row["name"] for row in view["objects"]} else "door")[2])
                lamp, _, row = track(view, "lamp shaft") if any(o["name"] == "lamp shaft" for o in view["objects"]) else track(view, "lamp")
                self.assertEqual((row["part"], row["shape"]["type"], row["held"]), ("lamp", "cylinder", [dict(joint="right-hand", startFrame=4, endFrame=20)]))
                xyz = places(view)
                self.assertLess(np.linalg.norm(lamp[10]-xyz[10, motion_take.rigs()[77]["names"].index("RightHand")]), .5)
                self.assertEqual(view.get("characterScale", 1.), size)
                self.assertAlmostEqual(float(np.linalg.norm(np.diff(xyz[0, [67, 68]], axis=0))), float(np.linalg.norm(np.diff(motion_take.rigs()[77]["rest"][[67, 68]], axis=0)))*size, delta=.0015)
                kinds = {(row["frame"], row["kind"]): row["label"] for row in view["marks"]}
                self.assertEqual(kinds[23, "key"], "Reached")
                self.assertEqual(kinds[4, "event"], "lamp goes to the right hand")
                self.assertEqual(kinds[20, "event"], "lamp is let go")

    def test_solids_that_are_no_plain_box(self):
        """The shapes that obstacles may have besides boxMin and boxMax."""
        rows = [dict(name="pillar", shape="capsule", **{"from": [0, .2, 0], "to": [.6, 1., 0]}, radius=.05, kind="frame"),
                dict(name="tyre", shape="cylinder", **{"from": [1, .3, 0], "to": [1.2, .3, 0]}, radius=.3),
                dict(name="wheel", shape="ring", center=[0, .9, .5], axis=[0, 1, -1], radius=.18, thickness=.03, kind="wheel"),
                dict(name="screen", shape="convex", points=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.2, .2, .2]], kind="glass"),
                dict(name="board", boxMin=[0, 0, 0], boxMax=[1, .1, .2], turn=[0, 90, 0]),
                dict(name="knob", shape="capsule", **{"from": [0, 1, 0], "to": [0, 1, 0]}, radius=.02)]
        take = motion_take.load(self.root/self.clip(**moving(4)))
        door = np.tile(np.eye(3), (4, 1, 1))
        for carried in (False, True):
            with self.subTest(carried=carried):
                if carried:
                    take["things"] = [dict(name="door", turned=door, at=np.full((4, 3), 5.), fixed=False, held=[], parts=motion_take.parts(dict(name="door", origin=[1, 1, 1]), rows))]
                else:
                    plugin.save(self.root/"none.json", {})
                    take["things"] = motion_take.things(dict(obstacles=rows), self.root/"no.json", 4)
                view = json.loads(json.dumps(motion_view.describe(take)))
                check(self, view)
                shift = np.array([4., 4., 4.])*carried
                name = lambda text: "door "+text if carried else text  # noqa: E731,B023
                p, q, row = track(view, name("tyre"))
                self.assertEqual((row["shape"]["type"], row["shape"]["size"]), ("cylinder", [.3, .2]))
                np.testing.assert_allclose(p[0], shift+[1.1, .3, 0], atol=1e-6)
                np.testing.assert_allclose(np.abs(Rotation.from_quat(q[0]).apply([0, 1, 0])), [1, 0, 0], atol=1e-6)
                p, q, row = track(view, name("wheel"))
                points = Rotation.from_quat(q[0]).apply(np.reshape(row["shape"]["points"], (-1, 3)))+p[0]-shift-[0, .9, .5]
                axis = np.array([0, 1, -1])/np.sqrt(2)
                wide = np.linalg.norm(points-np.outer(points @ axis, axis), axis=1)
                np.testing.assert_allclose(np.hypot(wide-.18, points @ axis), .015, atol=2e-4)
                p, _, row = track(view, name("screen"))
                hull = np.reshape(row["shape"]["points"], (-1, 3))+p[0]-shift
                self.assertEqual({tuple(point) for point in hull.round(3).tolist()}, {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)})
                p, q, row = track(view, name("board"))
                np.testing.assert_allclose(np.abs(Rotation.from_quat(q[0]).apply([1, 0, 0])), [0, 0, 1], atol=1e-6)
                self.assertEqual(track(view, name("knob"))[2]["shape"], dict(type="sphere", size=[.02]))
                self.assertEqual(track(view, name("wheel"))[2]["kind"], "wheel")

    def test_a_joined_clip_shows_its_seam_and_the_things_that_go_on(self):
        _, job = self.solved()
        source = f"jobs/{job.name}/motion.npz"
        status, job = self.job("motion_compose", dict(clips=[dict(source=source), dict(source=source)], blendFrames=6, blender=False, unreal=False, alignHeading=False))
        self.assertEqual(status["state"], "done", status.get("error"))
        view = json.loads((job/"view.json").read_text("utf8"))
        check(self, view)
        self.assertIn((18, 24, "Clip 2 joins"), [(row["frame"], row.get("endFrame"), row["label"]) for row in view["marks"] if row["kind"] == "seam"])
        self.assertTrue([row for row in view["objects"] if row["part"].startswith("lamp")])

    def test_hair_beside_a_motion(self):
        status, job = self.solved()
        name = f"jobs/{job.name}/motion.npz"
        person = motion_take.existing(name)["bodies"][0]
        pack = lambda values: base64.b64encode(np.asarray(values, "<f4").tobytes()).decode()  # noqa: E731
        rows = [dict({key: row[key] for key in ("name", "kind", "radius", "cloth", "column") if key in row}, joint=row["joint"].lower(), points=row["at"].shape[1], positions=pack(row["at"]),
                     quaternions=pack(Rotation.from_matrix(row["turned"].reshape(-1, 3, 3)).as_quat())) for row in hanging(person)]
        saved = dict(schema="ruyi.motion.chains.v1", fps=30, frames=24, chains=rows)
        plugin.save(job/"chains.json", saved)
        take = motion_take.existing(name)
        view = json.loads(json.dumps(motion_view.describe(take)))
        check(self, view)
        hair = view["characters"][0]["chains"][0]
        self.assertEqual({key: hair[key] for key in ("name", "kind", "joint", "points")}, dict(name="hair", kind="hair", joint="Head", points=4))
        at = numbers(hair["positions"], "<i2", 24, 4, 3)/1000+numbers(view["characters"][0]["origins"], "<f4", 24, 1, 3)
        self.assertLess(np.abs(at-hanging(person)[0]["at"]).max(), .00051)
        self.assertEqual([(row.get("cloth"), row.get("column")) for row in view["characters"][0]["chains"]], [(None, None), ("cape", 0), ("cape", 1), ("cape", 2)])
        for broken in (dict(saved, frames=23), dict(saved, schema="x"), dict(saved, chains=[dict(rows[0], points=5)]), dict(saved, chains=[dict(rows[0], joint="tail")]), []):
            plugin.save(job/"chains.json", broken)
            take = motion_take.existing(name)
            self.assertEqual(take["bodies"][0]["chains"], [])
            self.assertIn("Hair and cloth of this take were left out", take["notes"][0])
            self.assertTrue(take["things"])

    def test_damaged_things_leave_the_body(self):
        status, job = self.solved()
        name = f"jobs/{job.name}/motion.npz"
        saved = plugin.read(job/"objects.json")
        for broken in (dict(saved, objects=[dict(saved["objects"][0], positions=saved["objects"][0]["positions"][:5])]), dict(saved, objects="no"), [], dict(saved, objects=[
                dict(saved["objects"][0], quaternions=[[0, 0, 0, 0]]*24)]), dict(saved, characterScale=1e9)):
            plugin.save(job/"objects.json", broken)
            view = motion_view.describe(motion_take.existing(name))
            self.assertEqual(view["objects"], [])
            self.assertIn("things of this take were left out", view["notes"][0])


class Receipts(Studio):
    def test_every_new_master_has_its_file(self):
        source = self.clip()
        status, job = self.job("motion_compose", dict(clips=[dict(source=source)], blender=False, unreal=False))
        self.assertEqual(status["state"], "done", status.get("error"))
        item, master = self.artifact(status, "view"), self.artifact(status, "master")
        self.assertEqual((item["path"], item["type"]), (f"jobs/{job.name}/view.json", "motion.view"))
        self.assertEqual((item["sourceSha256"], item["frames"], item["fps"], item["joints"], item["skeleton"]), (master["sha256"], 16, 30, 77, "somaskel77"))
        self.assertIn(item["path"], status["files"])
        # A workbench drops a partial delivery that has a preview or a proxy. This is neither.
        self.assertNotIn(item["role"], ("preview", "proxy", "master", "export"))
        self.assertEqual([row["role"] for row in plugin.call("kimodo_status", dict(id=job.name, scope="masters"))["rlink"]["artifacts"]], ["master"])
        view = json.loads((job/"view.json").read_text("utf8"))
        self.assertEqual(view["characters"][0]["sourceSha256"], master["sha256"])
        schema = plugin.read(Path(__file__).resolve().parents[1]/"docs/ruyi-hyperlink-v1.schema.json")
        import jsonschema
        jsonschema.validate(status["rlink"], schema)

    def test_a_job_does_not_need_its_viewer_file(self):
        source = self.clip()
        args = dict(clips=[dict(source=source)], blender=False, unreal=False)
        for name in ("motion_view.write", "motion_view.describe", "motion_take.load"):
            with self.subTest(fails=name), patch(name, side_effect=MemoryError("no room")):
                status, job = self.job("motion_compose", args)
                self.assertEqual(status["state"], "done", status.get("error"))
                self.assertIsNone(self.artifact(status, "view"))
                self.assertFalse((job/"view.json").exists())
                self.assertTrue(self.artifact(status, "master"))

    def test_a_file_of_other_bytes_is_not_published(self):
        source = self.clip()
        real = motion_view.write

        def other(path, take):
            take["bodies"][0]["sha256"] = "c"*64
            return real(path, take)
        with patch.object(motion_view, "write", other):
            status, _ = self.job("motion_compose", dict(clips=[dict(source=source)], blender=False, unreal=False))
        self.assertEqual(status["state"], "done", status.get("error"))
        self.assertIsNone(self.artifact(status, "view"))

    def test_view_only_for_what_is_there_already(self):
        source = self.clip()
        with patch.object(engine, "review", side_effect=AssertionError("no film was asked for")):
            status, job = self.job("kimodo_review", dict(source=source, viewOnly=True))
        self.assertEqual(status["state"], "done", status.get("error"))
        self.assertEqual(status["files"], [f"jobs/{job.name}/view.json"])
        self.assertEqual(status["timing"]["lane"], "cpu")
        self.assertEqual(self.artifact(status, "view")["sourceSha256"], link.sha256(self.root/source))
        self.assertEqual((status["result"]["viewOnly"], status["result"]["view"]["frames"]), (True, 16))
        self.assertFalse(link.host_task("kimodo_review", dict(source=source, viewOnly=True)))
        self.assertTrue(link.host_task("kimodo_review", dict(source=source)))

    def test_several_motions_in_one_scene(self):
        a, b = self.clip("a.npz"), self.clip("b.npz", **moving(10, seed=5))
        status, job = self.job("kimodo_review", dict(source=a, viewOnly=True, others=[b]))
        self.assertEqual(status["state"], "done", status.get("error"))
        view = json.loads((job/"view.json").read_text("utf8"))
        check(self, view)
        self.assertEqual([row["sourceSha256"] for row in view["characters"]], [link.sha256(self.root/a), link.sha256(self.root/b)])
        self.assertEqual(status["rlink"]["sources"], [a, b])
        self.assertEqual(view["frames"], 16)
        np.testing.assert_array_equal(places(view, 1)[9], places(view, 1)[15])
        for more in (dict(views=["front"]), dict(film=True), dict(frames=[1], seconds=2)):
            with self.subTest(more), self.assertRaisesRegex(ValueError, "nothing else, so "+", ".join(sorted(more))+" would have no effect"):
                plugin.call("kimodo_review", dict(source=a, viewOnly=True, **more))
        with self.assertRaisesRegex(ValueError, "standardTPose, zUp belongs to the other formats"):
            plugin.call("kimodo_convert", dict(source=a, to="glb", zUp=True, standardTPose=True))
        with self.assertRaisesRegex(ValueError, "others belongs to viewOnly"):
            plugin.call("kimodo_review", dict(source=a, others=[b]))
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            plugin.call("kimodo_review", dict(source=a, viewOnly=True, others=["inbox/none.npz"]))

    def test_an_older_job_tells_only_what_its_receipt_vouches_for(self):
        status, job = self.job("motion_compose", dict(clips=[dict(source=self.clip()), dict(source=self.clip("b.npz"))], blendFrames=4, blender=False, unreal=False))
        name = f"jobs/{job.name}/motion.npz"
        self.assertTrue([row for row in motion_take.existing(name)["marks"] if row["kind"] == "seam"])
        changed = plugin.read(job/"status.json")
        changed["result"]["seams"][0]["startFrame"] = 3
        plugin.save(job/"status.json", changed)
        self.assertFalse([row for row in motion_take.existing(name)["marks"] if row["kind"] == "seam"])

    def test_hostile_and_unusable_motions(self):
        good = moving(8)
        bad = np.array(good["local_rot_mats"])
        bad[3, 5] *= 1.4
        nan = np.array(good["root_positions"])
        nan[2, 1] = np.nan
        cases = dict(rotation=dict(good, local_rot_mats=bad), nan=dict(good, root_positions=nan), far=dict(good, root_positions=good["root_positions"]+1e9),
                     joints=dict(good, local_rot_mats=good["local_rot_mats"][:, :50]), empty=dict(local_rot_mats=np.zeros((0, 77, 3, 3)), root_positions=np.zeros((0, 3))),
                     whole=dict(good, root_positions=np.zeros((8, 3), int)), other=dict(positions=np.zeros((8, 3))),
                     long=dict(local_rot_mats=np.zeros((9601, 22, 3, 3), np.float16), root_positions=np.zeros((9601, 3), np.float32)))
        for name, data in cases.items():
            with self.subTest(name):
                status, _ = self.job("kimodo_review", dict(source=self.clip(name+".npz", **data), viewOnly=True))
                self.assertEqual(status["state"], "failed")
                self.assertTrue(status["error"])
        (self.root/"inbox/no.npz").write_bytes(b"not a zip")
        self.assertEqual(self.job("kimodo_review", dict(source="inbox/no.npz", viewOnly=True))[0]["state"], "failed")
        with self.assertRaisesRegex(ValueError, "takes .npz"):
            (self.root/"inbox/a.mp4").write_bytes(b"x")
            plugin.call("kimodo_review", dict(source="inbox/a.mp4", viewOnly=True))

    def test_labels_are_one_line_of_plain_text(self):
        row = motion_take.mark(3, "key", "</script>\n\t<b>"+"x"*400)
        self.assertEqual(len(row["label"]), 200)
        self.assertNotIn("\n", row["label"])

    def test_it_is_told_to_agents(self):
        capabilities = plugin.info()["rlink"]["capabilities"]
        self.assertEqual(capabilities["viewFile"], "ruyi.motion.view.v1")
        self.assertTrue(all(capabilities[name] is True for name in ("viewOnly", "glb", "glbClips", "takesTogether")))


if __name__ == "__main__":
    unittest.main()
