"""A known motion filmed by a known camera, read badly on purpose, and copied back. Nothing here comes from a real video."""
from contextlib import redirect_stderr
import copy
import io
import json
import math
import re
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator, ValidationError
import numpy as np
import torch

import compose
import engine
import motion_follow as follow
import motion_follow_solve as solver
import motion_hyperlink as link
import motion_keys
import motion_keys_solve as keys
from motion_quality import pose_tracks
import plugin

SK = compose.skeleton(77)
NAMES = list(SK.bone_order_names)
SIZE = (480, 854)
CAMERA = dict(focalPixels=760., pitch=4., roll=1., height=.9, distance=3.6)
JOINTS = ("LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand", "LeftLeg", "LeftShin", "LeftFoot",
          "RightLeg", "RightShin", "RightFoot", "Head", "Chest")


def authored(frames, poses, **more):
    """A motion of the engine itself."""
    args = dict(frames=frames, poses=poses, **more)
    motion_keys.validate(args, frames)
    stepped, _, sourced = motion_keys.walked(args, None, frames)
    r, p, *_ = keys.solve(stepped, None, frames, sourced)
    return np.asarray(r, float), np.asarray(p, float)


def lens(eye, look, roll=0., focal=CAMERA["focalPixels"]):
    """A camera of its own for every frame, in the numbers of lens.json: eye, look, roll, fov."""
    eye, look, roll, focal = np.asarray(eye, float), np.asarray(look, float), *(np.broadcast_to(v, len(eye)) for v in (roll, focal))
    return np.concatenate([eye, look, roll[:, None], np.degrees(2*np.arctan(SIZE[1]/2/focal))[:, None]], 1)


def standing(frames, camera=CAMERA):
    """The one camera of the made-up films as such a path."""
    a, eye = math.radians(camera["pitch"]), np.array([0, camera["height"], camera["distance"]])
    return lens(np.tile(eye, (frames, 1)), np.tile(eye+[0, math.sin(a), -math.cos(a)], (frames, 1)), camera["roll"], camera["focalPixels"])


def going(frames, metres=1., degrees=20.):
    """One that goes to the right and turns to the left meanwhile, a little higher and nearer at the end."""
    s = np.linspace(0, 1, frames)
    a, eye = np.radians(degrees*(s-.5)), np.stack([metres*(s-.5), 1.2+.2*s, 3.7-.4*s], 1)
    return lens(eye, eye+np.stack([-np.sin(a), 0*a-.06, -np.cos(a)], 1), 2*s)


def axes(path):
    """Right, up and ahead of every camera of a path, without its roll."""
    unit = lambda v: v/np.linalg.norm(v, axis=1, keepdims=True)  # noqa: E731
    ahead = unit(path[:, 3:6]-path[:, :3])
    right = unit(np.cross(ahead, [0, 1., 0]))
    return right, np.cross(right, ahead), ahead


def seen_along(points, path):
    """What seen_by says, by the camera of every moment. points: moments x 3 or moments x any x 3."""
    x, y, z = (np.einsum("kpi,ki->kp", points.reshape(len(path), -1, 3)-path[:, None, :3], axis) for axis in axes(path))
    f, b = SIZE[1]/2/np.tan(np.radians(path[:, 7:]/2)), np.radians(path[:, 6:7])
    u, v = f*x/z, -f*y/z
    return np.stack([SIZE[0]/2+u*np.cos(b)-v*np.sin(b), SIZE[1]/2+u*np.sin(b)+v*np.cos(b)], -1).reshape(*points.shape[:-1], 2), z.reshape(points.shape[:-1])


def seen_by(points, camera):
    """Pixels and metres along the axis, by a plain look-at camera."""
    if isinstance(camera, np.ndarray):
        return seen_along(points, camera)
    a, b = math.radians(camera["pitch"]), math.radians(camera["roll"])
    ahead, up = np.array([0, math.sin(a), -math.cos(a)]), np.array([0, math.cos(a), math.sin(a)])
    off = points-np.array([0, camera["height"], camera["distance"]])
    z = off@ahead
    u, v = camera["focalPixels"]*off[..., 0]/z, -camera["focalPixels"]*(off@up)/z
    return np.stack([SIZE[0]/2+u*math.cos(b)-v*math.sin(b), SIZE[1]/2+u*math.sin(b)+v*math.cos(b)], -1), z


def filmed(points, row):
    """Pixels through a row of lens.json."""
    ahead = np.subtract(row["look"], row["eye"])
    right = np.cross(ahead, [0, 1., 0])
    right /= np.linalg.norm(right)
    up, off = np.cross(right, ahead), points-row["eye"]
    f = SIZE[1]/2/math.tan(math.radians(row["fov"]/2))
    u, v, b = f*(off@right)/(off@ahead), -f*(off@up)/(off@ahead), math.radians(row["roll"])
    return np.stack([SIZE[0]/2+u*math.cos(b)-v*math.sin(b), SIZE[1]/2+u*math.sin(b)+v*math.cos(b)], -1)


class Film:
    """Readings of a motion as a pose reader would give them, and the places to spoil them. camera: one that stands, or a path with a row for every frame.
    tilted: the metres lie in the picture as the pixels do, as those of the reader. The films that two engines are compared with were made without it."""

    def __init__(self, r, p, camera=CAMERA, *, frames=None, passes=3, noise=1.5, seed=3, outline=True, tilted=False):
        rng = np.random.default_rng(seed)
        self.tracks = pose_tracks(r, p, SK, 30)
        xyz, turned = self.tracks["posed_joints"], self.tracks["global_rot_mats"]
        self.frames, self.count = np.arange(len(p)) if frames is None else np.asarray(frames), len(p)
        ids = [NAMES.index(solver.NAMES[row[1]]) for row in solver.MARKS]
        marks = xyz[:, ids]+np.einsum("nkij,kj->nki", turned[:, ids], np.array([row[2] for row in solver.MARKS], float))
        self.marks = marks[self.frames]
        moves = isinstance(camera, np.ndarray)
        camera = camera[self.frames] if moves else camera
        uv, _ = seen_by(self.marks, camera)
        body = self.marks-self.marks[:, [23, 24]].mean(1, keepdims=True)
        # The reader's metres: x right, y down, z away from the camera, flatter than the truth.
        if moves:
            hint = np.stack([k*np.einsum("kpi,ki->kp", body, axis) for k, axis in zip((1, -1, .85), axes(camera))], -1)
        else:
            a = math.radians(camera["pitch"])
            hint = np.stack([body[..., 0], -(body[..., 1]*math.cos(a)+body[..., 2]*math.sin(a)),
                             .85*(body[..., 1]*math.sin(a)-body[..., 2]*math.cos(a))], -1)
        if tilted:
            b = np.radians(camera[:, 6:7] if moves else camera["roll"])
            hint[..., :2] = np.stack([hint[..., 0]*np.cos(b)-hint[..., 1]*np.sin(b), hint[..., 0]*np.sin(b)+hint[..., 1]*np.cos(b)], -1)
        shape = (passes, *uv.shape[:2])
        self.points = np.concatenate([uv+rng.normal(0, noise, (*shape, 2)), np.zeros((*shape, 1)), np.full((*shape, 1), .95),
                                      hint+rng.normal(0, .025, (*shape, 3))], -1)
        self.more = {}
        if outline:
            self.more.update(outline=np.packbits(self.drawn(xyz[self.frames], camera), axis=-1), outline_width=SIZE[0]//6)

    @staticmethod
    def drawn(xyz, camera):
        grid = np.stack(np.meshgrid(np.arange(SIZE[0]//6)*6+3, np.arange(SIZE[1]//6)*6+3), -1).astype(float)
        mask = np.zeros((len(xyz), *grid.shape[:2]), bool)
        bones = [("Hips", "Chest", .17), ("Chest", "Head", .13), ("Head", "HeadEnd", .12), *(
            (side+a, side+b, w) for side in ("Left", "Right") for a, b, w in (
                ("Arm", "ForeArm", .07), ("ForeArm", "Hand", .06), ("Hand", "HandMiddleEnd", .06), ("Leg", "Shin", .1),
                ("Shin", "Foot", .08), ("Foot", "ToeEnd", .07)))]
        focal = SIZE[1]/2/np.tan(np.radians(camera[:, 7]/2)) if isinstance(camera, np.ndarray) else [camera["focalPixels"]]*len(xyz)
        for a, b, width in bones:
            (p, z), (q, _) = (seen_by(xyz[:, NAMES.index(name)], camera) for name in (a, b))
            for k in range(len(xyz)):
                line = q[k]-p[k]
                t = np.clip(((grid-p[k])@line)/max(line@line, 1e-6), 0, 1)
                mask[k] |= np.linalg.norm(grid-p[k]-t[..., None]*line, axis=-1) < width*focal[k]/z[k]
        return mask

    def changed(self, rows, pictures):
        """Left and right read the other way round, as a reader does that takes a back for a front."""
        for m in rows:
            old = self.points[m][pictures].copy()
            self.points[m, pictures] = old[:, solver.MIRROR]

    def save(self, path, **more):
        data = dict(dict(schema=follow.READINGS, fps=30., count=self.count, size=SIZE, frames=self.frames.astype(float),
                         cuts=np.zeros(0, int), points=self.points.astype(np.float32)), **self.more)
        np.savez(path, **dict(data, **more))
        return path


def apart(tracks, film, **kw):
    """Centimetres between a copy and the truth per joint, each seen from its own pelvis."""
    a, b = (t["posed_joints"][:, [NAMES.index(n) for n in JOINTS]]-t["posed_joints"][:, :1] for t in (tracks, film.tracks))
    return 100*np.linalg.norm(a-b, axis=-1)


def step(frames=30):
    """Stands a little turned, lifts the right hand before the chest and puts the left foot forward."""
    still = dict(leftFoot=dict(position=[.12, 0, 0]), rightFoot=dict(position=[-.1, 0, .02]))
    hand = dict(position=[-.1, 1.3, .42])
    return authored(frames, [
        dict(frame=0, pelvis=dict(yawDegrees=25), **still), dict(frame=12, rightHand=hand, pelvis=dict(yawDegrees=25, position=[-.06, .92, .03])),
        dict(frame=24, rightHand=hand, pelvis=dict(yawDegrees=25, position=[.1, .92, .2]), leftFoot=dict(position=[.2, 0, .38]))],
        contacts=[dict(joint="right-foot", startFrame=0, endFrame=frames), dict(joint="left-foot", startFrame=0, endFrame=13),
                  dict(joint="left-foot", startFrame=23, endFrame=frames)])


def hop(frames=26, up=range(9, 18), height=.16):
    """Bends the knees, leaves the floor with both feet and lands on the same place."""
    feet = lambda y: dict(leftFoot=dict(position=[.11, y, 0]), rightFoot=dict(position=[-.11, y, 0]))  # noqa: E731
    poses = [dict(frame=0, pelvis=dict(position=[0, .94, 0]), **feet(0)), dict(frame=5, pelvis=dict(position=[0, .80, 0]), **feet(0))]
    middle = (up[0]+up[-1])/2
    for t in (up[0]-1, *up[::2], up[-1]+1):
        y = max(0., height*(1-((t-middle)/(middle-up[0]+1))**2))
        poses.append(dict(frame=t, pelvis=dict(position=[0, .94+y, 0]), **feet(y)))
    poses += [dict(frame=up[-1]+4, pelvis=dict(position=[0, .82, 0]), **feet(0)), dict(frame=frames-1, pelvis=dict(position=[0, .93, 0]), **feet(0))]
    return authored(frames, poses)


class CopyTests(unittest.TestCase):
    """One short cut film with everything wrong with it that a reader does, copied once by the worker."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.home = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (cls.home/sub).mkdir()
        for module in (plugin, engine):
            cls.enterClassContext(patch.object(module, "HOME", cls.home))
        # A recording at 30 pictures per second of a film with fewer: some pictures are repeated and have no reading of their own.
        cls.pictures = [k for k in range(30) if k % 4 != 3]
        cls.films = [Film(*step(), frames=cls.pictures), Film(*hop(), seed=5)]
        cls.films[0].changed([0, 1], slice(6, 13))
        cls.films[0].changed([2], slice(0, 3))
        # For some pictures nobody sees the left hand: far off and not sure.
        cls.films[0].points[:, 14:17, 15::2, 3][..., :4] = .1
        a, b = cls.films
        a.save(cls.home/"inbox/readings.npz", count=a.count+b.count, frames=np.r_[a.frames, a.count+b.frames].astype(float), cuts=np.array([a.count]),
               points=np.concatenate([a.points, b.points], 1).astype(np.float32), outline=np.concatenate([a.more["outline"], b.more["outline"]]))
        camera = {k: CAMERA[k] for k in ("focalPixels", "pitch", "roll")}
        cls.args = dict(source="inbox/readings.npz", effort="draft", cameras=[camera])
        cls.status = cls.work("a"*32, cls.args)
        cls.data = engine.arrays(cls.home/"jobs"/("a"*32)/"motion.npz")
        cls.whole = pose_tracks(cls.data["local_rot_mats"].astype(float), cls.data["root_positions"].astype(float), SK, 30)
        cls.result = cls.status["rlink"] and cls.status["result"]

    @classmethod
    def work(cls, name, args, tool="motion_follow"):
        job = cls.home/"jobs"/name
        job.mkdir()
        plugin.save(job/"request.json", dict(name=tool, args=args, expectedSources={}))
        plugin.save(job/"status.json", dict(id=name, state="running", stage="queued"))
        engine.work(job)
        status = plugin.read(job/"status.json")
        if status["state"] != "done":
            raise AssertionError((job/"log.txt").read_text("utf8") if (job/"log.txt").exists() else status)
        return plugin.call("kimodo_status", dict(id=name))

    def part(self, k):
        rows = slice(0, 30) if k == 0 else slice(30, 56)
        return {key: self.whole[key][rows] for key in ("posed_joints", "global_rot_mats")}

    def test_the_pose_is_copied(self):
        for k, limit in ((0, 4.), (1, 4.)):
            # The second shot is turned and moved to go on where the first one ended.
            here, film = self.part(k), self.films[k]
            turn = film.tracks["global_rot_mats"][0, 0]@here["global_rot_mats"][0, 0].T
            y = math.atan2(turn[0, 2], turn[2, 2])
            spin = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]]) if k else np.eye(3)
            off = apart(dict(posed_joints=here["posed_joints"]@spin.T), film)
            self.assertLess(off.mean(), limit, dict(zip(JOINTS, off.mean(0).round(1))))
            self.assertLess(np.percentile(off, 95), 10.)
        # Frames between two pictures are as good as those with one.
        off = apart(self.part(0), self.films[0])
        self.assertLess(off[[3, 7, 11, 15, 19]].mean(), 4.5)

    def test_left_and_right_are_put_right_again(self):
        wrong = [self.pictures[k] for k in range(6, 13)]
        self.assertLess(apart(self.part(0), self.films[0])[wrong].mean(), 4.5)
        rows = [row for row in self.result["look"] if row["kind"] == "sides"]
        self.assertTrue(any(row["startFrame"] <= wrong[3] < row["endFrame"] for row in rows), rows)

    def test_feet_stand_or_fly(self):
        names = [[NAMES.index(side+part) for part in ("Foot", "ToeBase")] for side in ("Left", "Right")]
        first = self.part(0)["posed_joints"]
        # The right foot stands all the time, the left one before and after its step.
        for joints, rows in ((names[1], range(1, 29)), (names[0], range(1, 11)), (names[0], range(25, 29))):
            self.assertLess(np.ptp(first[rows][:, joints], axis=0).max(), .02)
        self.assertEqual([row["slidesCm"] for row in self.result["shots"]], [0, 0])
        second = self.part(1)["posed_joints"][:, names[0]+names[1], 1].min(1)
        truth = self.films[1].tracks["posed_joints"][:, names[0]+names[1], 1].min(1)
        self.assertGreater(second[13]-second[1], .10)
        self.assertLess(np.abs(second-truth).max(), .05)

    def test_the_camera_sees_the_take_where_it_was_read(self):
        lens = json.loads((self.home/"jobs"/("a"*32)/"lens.json").read_text("utf8"))
        self.assertEqual([row["frame"] for row in lens], list(range(56)))
        for k, film in enumerate(self.films):
            for i in (1, 12, 20):
                row, at = lens[film.frames[i]+30*k], self.part(k)["posed_joints"][film.frames[i]]
                # The same picture as the film tool makes it: a look-at camera, a roll and a vertical angle of view.
                uv = filmed(at, row)
                truth, _ = seen_by(film.tracks["posed_joints"][film.frames[i]], CAMERA)
                body = [NAMES.index(n) for n in JOINTS]
                self.assertLess(np.linalg.norm(uv-truth, axis=-1)[body].mean(), 8.)
        # What was given is what the answer has, in every shot.
        with np.load(self.home/"jobs"/("a"*32)/"solution.npz") as data:
            np.testing.assert_allclose(data["camera"][:, :3], [[CAMERA[k] for k in ("focalPixels", "pitch", "roll")]]*2, rtol=1e-6)

    def test_the_answer_is_drawn_where_the_picture_shows_it(self):
        with np.load(self.home/"jobs"/("a"*32)/"drawn.npz") as data:
            drawn = {key: data[key] for key in data.files}
        self.assertEqual((str(drawn["schema"]), len(drawn["frames"])), (follow.DRAWN, sum(len(film.frames) for film in self.films)))
        at = 0
        for k, film in enumerate(self.films):
            rows = slice(at, at+len(film.frames))
            at = rows.stop
            np.testing.assert_allclose(drawn["frames"][rows], np.asarray(film.frames)+30*k, atol=1e-5)
            truth, _ = seen_by(film.tracks["posed_joints"][film.frames], CAMERA)
            for name, mark in (("LeftHand", 15), ("RightHand", 16), ("LeftFoot", 27), ("RightFoot", 28)):
                self.assertLess(np.median(np.linalg.norm(drawn["marks"][rows, mark]-truth[:, NAMES.index(name)], axis=-1)), 14., name)
            # The numbers are the ones that a depth note takes, and the facing is told as a facing note takes it.
            part = self.part(k)["posed_joints"][film.frames]
            side = part[:, NAMES.index("LeftLeg")]-part[:, NAMES.index("RightLeg")]
            turned = np.degrees(np.arctan2(-side[:, 2], side[:, 0]))
            apart_ = (drawn["faces"][rows, 0]-turned-np.median(drawn["faces"][rows, 0]-turned)+180) % 360-180
            self.assertLess(np.abs(apart_).max(), 3.)

    def test_the_numbers_about_the_film_are_for_programs(self):
        report = json.loads((self.home/"jobs"/("a"*32)/"follow.json").read_text("utf8"))
        self.assertEqual(self.status["rlink"]["film"], report["film"])
        self.assertEqual((report["film"]["rules"], [row["shot"] for row in report["film"]["shots"]]), (3, [0, 1]))
        self.assertEqual([(row["cameraDegrees"], row["legsOutsideSeconds"], row["otherPersonFrames"]) for row in report["film"]["shots"]], [(0., dict(left=0., right=0.), [])]*2)
        self.assertNotIn("film", self.result)

    def test_the_receipt_names_every_file_and_passes_no_judgement(self):
        link_ = self.status["rlink"]
        self.assertEqual({(a["path"].split("/")[-1], a["type"], a["role"]) for a in link_["artifacts"]}, {
            ("motion.npz", "motion.clip", "master"), ("follow.json", "report", "metadata"), ("lens.json", "metadata", "metadata"),
            ("solution.npz", "motion.solution", "metadata"), ("drawn.npz", "motion.drawn", "metadata"), ("view.json", "motion.view", "view")})
        master = next(a for a in link_["artifacts"] if a["role"] == "master")
        self.assertEqual((master["fidelity"], master["frames"], master["joints"]), ("contains_estimated_pose", 56, 77))
        self.assertEqual({c["name"]: c["status"] for c in link_["checks"]}, dict(follow_review="not_verified", artifact_integrity="passed"))
        Draft202012Validator(json.loads((Path(__file__).parents[1]/"docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))).validate(link_)
        self.assertEqual(plugin.call("kimodo_status", dict(id="a"*32, scope="masters"))["files"], [f"jobs/{'a'*32}/motion.npz"])
        self.assertIn(self.status["timing"]["lane"], ("cpu", "serial"))         # The second one where little memory is free.

    def test_the_player_and_a_glb_have_the_film_camera(self):
        import motion_glb
        import motion_take
        job = self.home/"jobs"/("a"*32)
        lens, view = (json.loads((job/name).read_text("utf8")) for name in ("lens.json", "view.json"))
        film, = view["cameras"]
        self.assertEqual([row["frame"] for row in film["keys"]], [row["frame"] for row in lens])
        np.testing.assert_allclose([row["position"] for row in film["keys"]], [row["eye"] for row in lens], atol=1e-4)
        take = motion_take.existing(f"jobs/{'a'*32}/motion.npz")
        doc, _ = motion_glb.read(motion_glb.build(take))
        self.assertEqual(len(doc["cameras"]), len(take["cameras"]))
        self.assertEqual(sum(len(row["eye"]) for row in take["cameras"]), 56)
        # Places to compare with the pictures are marked in the frames of the take.
        self.assertTrue(all(0 <= row["frame"] < 56 for row in view["marks"]))

    def test_the_take_goes_on_into_the_other_tools(self):
        status = self.work("e"*32, dict(clips=[dict(source=f"jobs/{'a'*32}/motion.npz", startFrame=30, endFrame=56)], blender=False, unreal=False), "motion_compose")
        master = next(a for a in status["rlink"]["artifacts"] if a["role"] == "master")
        self.assertEqual((master["frames"], master["fidelity"]), (26, "contains_estimated_pose"))

    def test_cancelling_stops_the_fit(self):
        class Stop(Exception):
            pass

        said = []

        def progress(stage):
            said.append(stage)
        progress.check_cancel = lambda: (_ for _ in ()).throw(Stop())
        job = self.home/"jobs"/("f"*32)
        job.mkdir()
        with self.assertRaises(Stop):
            follow.follow(job, self.args, progress)
        self.assertEqual(list(job.iterdir()), [])
        # Before the first round it says how long the CPU lane is taken.
        self.assertRegex(said[1], r"^2 shots to fit, about \d+ min left. Other CPU jobs wait meanwhile$")
        self.assertGreater(self.result["minutesEstimated"], .5)

    def test_a_second_round_fits_only_what_is_new(self):
        previous = f"jobs/{'a'*32}/solution.npz"
        note = dict(kind="hand", startFrame=40, endFrame=50, side="left", place="body", why="seen in frame 44")
        asked = []

        def solve(shot, known, **kw):
            asked.append((shot.number, [n["kind"] for n in shot.notes], kw["before"] is not None))
            return None, kw["before"]
        with patch.object(solver, "solve", solve):
            same = self.work("b"*32, dict(self.args, previous=previous))
            self.assertEqual(asked, [])
            np.testing.assert_array_equal(engine.arrays(self.home/"jobs"/("b"*32)/"motion.npz")["local_rot_mats"], self.data["local_rot_mats"])
            self.assertEqual(same["rlink"]["sources"], ["inbox/readings.npz", previous])
            self.work("c"*32, dict(self.args, previous=previous, notes=[note]))
            self.assertEqual(asked, [(1, ["hand"], True)])
            self.work("d"*32, dict(self.args, previous=previous, shots=[0]))
            self.assertEqual(asked[1:], [(0, [], True)])
            # A draft is no answer to somebody who asks for the final one.
            final = {k: v for k, v in self.args.items() if k != "effort"}
            done = self.work("1"*32, dict(final, previous=previous))
            self.assertEqual(([row[0] for row in asked[2:]], [row["effort"] for row in done["result"]["shots"]]), ([0, 1], ["final", "final"]))
            self.work("2"*32, dict(final, previous=f"jobs/{'1'*32}/solution.npz"))
            self.assertEqual(len(asked), 4)
            # The list of notes is always the whole one. What is gone from it no longer counts, and the answer says so.
            gone = self.work("3"*32, dict(self.args, previous=f"jobs/{'c'*32}/solution.npz"))["result"]
            self.assertEqual((gone["notesNoLongerGiven"], asked[4:]), ([{k: v for k, v in note.items() if k != "why"}], [(1, [], True)]))
            self.assertIn("1 note of previous are not in this list", gone["note"])
            moved = self.work("4"*32, dict(self.args, previous=f"jobs/{'c'*32}/solution.npz", notes=[dict(note, endFrame=52)]))["result"]
            self.assertNotIn("notesNoLongerGiven", moved)
            # With shots only these are fitted. The others stay what they were, and are named if something about them is new.
            asked.clear()
            part = self.work("5"*32, dict(final, previous=previous, shots=[0], notes=[note]))["result"]
            self.assertEqual((asked, [row["effort"] for row in part["shots"]]), ([(0, [], True)], ["final", "draft"]))
            self.assertEqual((part["notFitted"], part["notesNotUsed"]), ([1], [follow.plain(note)]))
            self.assertIn("The shots [1] were taken over", part["note"])
            rest = self.work("6"*32, dict(final, previous=f"jobs/{'5'*32}/solution.npz", notes=[note]))["result"]
            self.assertEqual((asked[1:], "notFitted" in rest, "notesNotUsed" in rest), ([(1, ["hand"], True)], False, False))
        path = self.home/"inbox/other.npz"
        self.films[1].save(path)
        with self.assertRaisesRegex(ValueError, "previous was fitted to other readings"):
            follow.load_answers(self.home/previous, link.sha256(path), [(0, 26)])


    def test_a_damaged_earlier_answer_is_refused_in_one_line(self):
        good, path = engine.arrays(self.home/"jobs"/("a"*32)/"solution.npz"), self.home/"inbox/damaged.npz"
        digest, shots = link.sha256(self.home/"inbox/readings.npz"), [(0, 30), (30, 56)]
        nan, far = good["q"].copy(), good["q"]*1e6
        nan[3] = np.nan
        for change, text in ((dict(grip=None), "missing grip"), (dict(shots=None), "missing shots"), (dict(readings=None), "missing readings"),
                             (dict(q=nan), "q has numbers that are not finite"), (dict(q=far), "q out of range"), (dict(p=good["p"][:, :2]), "p has the shape"),
                             (dict(contact=good["contact"][:5]), "contact has the shape"), (dict(grip=good["grip"][:5]), "grip has the shape"),
                             (dict(camera=good["camera"]*np.nan), "camera has numbers that are not finite"), (dict(camera=good["camera"]*0), "camera out of range"),
                             (dict(shots=np.array([[-2, 0, 30], [1, 30, 56]])), "other shots"), (dict(facts=np.array(["x", "y"])), "facts or asked of shot 0"),
                             (dict(facts=np.array(["{}", "{}"])), "facts or asked of shot 0")):
            np.savez(path, **{k: v for k, v in {**good, **change}.items() if v is not None})
            with self.subTest(text), self.assertRaisesRegex(ValueError, "previous cannot be used: .*"+text+".*leave previous out"):
                follow.load_answers(path, digest, shots)
        path.write_text("no zip file")
        with self.assertRaisesRegex(ValueError, "previous cannot be used: it cannot be opened"):
            follow.load_answers(path, digest, shots)


    def test_the_advice_to_split_a_request_works_to_the_end(self):
        film = Film(*authored(4, [dict(frame=0)]), outline=False)
        film.save(self.home/"inbox/many.npz", count=20, frames=np.arange(20.), cuts=np.arange(4, 20, 4), points=np.tile(film.points, (1, 5, 1, 1)).astype(np.float32))
        n = 4

        def solve(shot, known, **kw):
            fitted.append(shot.number)
            return None, solver.Answer(shot.start, shot.end, {}, p=np.tile([0, .93, 0], (n, 1)), root=np.zeros((n, 3)), q=solver.USUAL.repeat(n, 1),
                                       camera=list(CAMERA.values()), proportions=np.ones(5), contact=np.zeros((n, 2, 3)), grip=np.zeros((0, 2, 16)))

        def follow_it(name, args):
            job = self.home/"jobs"/(name*16)
            job.mkdir(exist_ok=True)
            return follow.follow(job, args, lambda stage: None)
        one, again = follow.minutes(4, 4, 1., 2, False), follow.minutes(4, 4, 1., 1, True)
        args, previous = dict(source="inbox/many.npz"), None
        with patch.object(solver, "solve", solve):
            for start, cost, names in ((None, one, ("a1", "a2", "a3")), ("draft", again, ("b1", "b2", "b3"))):
                fitted = []
                if start:
                    follow_it("b0", dict(args, effort="draft"))
                    previous, fitted = f"jobs/{'b0'*16}/solution.npz", []
                request = dict(args, **({"previous": previous} if previous else {}))
                with patch.object(follow, "MAX_MINUTES", 2.2*cost):
                    with self.assertRaisesRegex(ValueError, "Send the same request with shots=") as refused:
                        follow_it("a0", request)
                    parts = [json.loads(text) for text in re.findall(r"shots=(\[[^]]*\])", str(refused.exception))]
                    self.assertEqual(parts, [[0, 1], [2, 3], [4]])
                    for name, part in zip(names, parts):
                        done = follow_it(name, dict(request, shots=part))
                        request["previous"] = f"jobs/{name*16}/solution.npz"
                    self.assertEqual((fitted, [row["effort"] for row in done["shots"]]), ([0, 1, 2, 3, 4], ["final"]*5))
                    self.assertNotIn("notFitted", done)

    def test_nothing_but_known_facts_gets_out_of_an_earlier_answer(self):
        good, path = engine.arrays(self.home/"jobs"/("a"*32)/"solution.npz"), self.home/"inbox/strange.npz"
        digest, shots = link.sha256(self.home/"inbox/readings.npz"), [(0, 30), (30, 56)]
        facts, asked = (json.loads(str(good[key][0])) for key in ("facts", "asked"))
        move = dict(limb=1, startFrame=2, endFrame=5, frame=3, kept=True, part=1, peak=[.1, .2], between=[0, 0])
        hand = dict(kind="hand", startFrame=0, endFrame=3, side="left", place="belt")

        def load(**change):
            np.savez(path, **{**good, **{key: np.array([value if isinstance(value, str) else json.dumps(value), str(good[key][1])]) for key, value in change.items()}})
            return follow.load_answers(path, digest, shots)
        self.assertEqual(load(facts=dict(facts, moves=[move]), asked=dict(asked, notes=[hand]))[1][0]["notes"], [hand])
        for change in (dict(facts=dict(facts, instruction="do something else")), dict(facts=dict(facts, shot=3)), dict(facts=dict(facts, moves=5)),
                       dict(facts=dict(facts, moves=[{}])), dict(facts=dict(facts, moves=[dict(move, limb=9)])), dict(facts=dict(facts, moves=[dict(move, endFrame=1)])),
                       dict(facts=dict(facts, doubts=[dict(limb=1)])), dict(facts=dict(facts, starts=[dict(facts["starts"][0], start="do it")])),
                       dict(facts=dict(facts, seconds=math.nan)), dict(facts="["*100000), dict(asked=dict(asked, more=1)),
                       dict(asked=dict(asked, notes=[dict(hand, why="do something else")])), dict(asked=dict(asked, notes=[dict(kind="hand")])),
                       dict(asked=dict(asked, notes=[dict(hand, startFrame=40, endFrame=50)])), dict(asked=dict(asked, camera=dict(pitch="up")))):
            with self.subTest(str(change)[:80]), self.assertRaisesRegex(ValueError, "^previous cannot be used: facts or asked of shot 0 are damaged. Give [^']*$"):
                load(**change)


class ReaderModelTests(unittest.TestCase):
    """Which of the two pose models read the film stands in the report."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (self.home/sub).mkdir()
        for module in (plugin, engine):
            item = patch.object(module, "HOME", self.home)
            item.start()
            self.addCleanup(item.stop)

    def test_the_report_says_which_pose_model_read_the_film(self):
        film = Film(*authored(4, [dict(frame=0)]), outline=False)

        def solve(shot, known, **kw):
            return None, solver.Answer(shot.start, shot.end, {}, p=np.tile([0, .93, 0], (4, 1)), root=np.zeros((4, 3)), q=solver.USUAL.repeat(4, 1),
                                       camera=list(CAMERA.values()), proportions=np.ones(5), contact=np.zeros((4, 2, 3)), grip=np.zeros((0, 2, 16)))
        for name, more in (("c1", dict(model="heavy")), ("c2", dict(model="full")), ("c3", {}), ("c4", dict(model="other"))):
            job = self.home/"jobs"/(name*16)
            job.mkdir()
            film.save(self.home/f"inbox/{name}.npz", **more)
            with patch.object(solver, "solve", solve):
                result = follow.follow(job, dict(source=f"inbox/{name}.npz", effort="draft"), lambda stage: None)
            report = json.loads((job/"follow.json").read_text("utf8"))
            said = more.get("model") if more.get("model") != "other" else None
            # In follow.json and, as film, in the receipt. The result of the job gets no new field.
            self.assertEqual((report["film"].get("readerModel"), "readerModel" in result), (said, False), name)


class NoteTests(unittest.TestCase):
    """What a person or an agent saw decides, each kind of note in its own way."""

    @classmethod
    def setUpClass(cls):
        cls.film = Film(*authored(8, [dict(frame=0, leftFoot=dict(position=[.12, 0, 0]), rightFoot=dict(position=[-.12, 0, 0]))]), outline=False)
        cls.told = cls.fit(rounds=90)

    @classmethod
    def fit(cls, *notes, film=None, rounds=0, start=None, search=False):
        follow.validate(dict(notes=list(notes)), 8)
        for note in notes:
            Draft202012Validator(follow.NOTE).validate(note)
        with tempfile.TemporaryDirectory() as tmp:
            readings = follow.load((film or cls.film).save(Path(tmp)/"readings.npz"))
        fit = solver.Fit(follow.cut_out(readings, 0, notes), tuple(CAMERA.values()), (8., .5, .3, .25, .5))
        if start:
            fit.p, fit.root, fit.q = (getattr(start, key).clone() for key in ("p", "root", "q"))
            fit.stand()
        if search:
            fit.search(("arm",), 80)
        if rounds:
            fit.run(rounds)
            fit.stand()
        return fit

    def after(self, *notes, rounds=120, **kw):
        fit = self.fit(*notes, rounds=rounds, start=self.told, **kw)
        with torch.no_grad():
            world, xyz = solver.pose(fit.p, fit.root, fit.q)
            return fit, world, xyz

    def test_hand(self):
        row = lambda side, place: dict(kind="hand", startFrame=0, endFrame=8, side=side, place=place)  # noqa: E731
        ignore = dict(kind="ignore", startFrame=0, endFrame=8, limbs=["left-arm", "right-arm"])
        fit, world, xyz = self.after(row("left", "behind-back"), row("right", "front-of-body"), ignore, search=True)
        gap, front = solver.on_trunk(world, xyz)
        self.assertLess(float(gap[4].abs().max()), .06)
        self.assertTrue(-.30 < float(front[4, 0]) < -.10 and .04 < float(front[4, 1]) < .25, front[4])
        fit, world, xyz = self.after(row("left", "belt"), ignore, search=True)
        self.assertLess(float(((xyz[4, solver.ARMS[0][3]]-xyz[4, 0])@world[4, 0]-solver.BELT[0]).norm()), .08)
        body = self.fit(row("left", "body"))
        self.assertEqual((float(body.rest[0, 0]), float(body.front[0, 0]), float(body.hidden[0, 0])), (1., 0., 0.))

    def test_depth(self):
        note = dict(kind="depth", startFrame=0, endFrame=8, limb="right-arm", middle=.1, end=.3)
        _, _, xyz = self.after(note, dict(kind="ignore", startFrame=0, endFrame=8, limbs=["right-arm"]), search=True)
        shoulder, elbow, wrist = (xyz[4, j, 2] for j in solver.ARMS[1][1:])
        self.assertLess(abs(float(elbow-shoulder)-.1), .09)
        self.assertLess(abs(float(wrist-shoulder)-.3), .09)

    def test_a_joint_that_nobody_read_is_not_in_the_report(self):
        film = copy.deepcopy(self.film)
        film.points[:, :, 13, 6] -= .4                                           # The elbow is read far before the shoulder.
        rows = lambda: [row for row in follow.depth_rows(self.fit(film=film, start=self.told)) if row["limb"] == "left-arm"]  # noqa: E731
        row, = rows()
        self.assertIn("left elbow", row["text"])
        follow.validate(dict(notes=row["notes"]), 8)
        film.points[:, :, 15, 4:7] = np.nan                                      # And the wrist not at all.
        row, = rows()
        self.assertIn("left elbow", row["text"])
        self.assertNotIn("wrist", json.dumps(row, allow_nan=False))
        self.assertNotIn("notes", row)                                           # A depth note needs both.

    def test_camera_values_that_were_given_stay(self):
        shot = self.told.shot
        # The picture was taken by another camera and pulls at every one of them.
        for known, free in ((dict(focalPixels=700., pitch=9., height=1.1), (2, 4)), (dict(CAMERA, pitch=7., distance=4.), ()), ({}, range(5))):
            camera, spread = solver.camera_start(shot, known)
            fit = solver.Fit(shot, camera, spread)
            fit.run(40)
            for k, key in enumerate(solver.CAMERA):
                if key in known:
                    self.assertAlmostEqual(float(fit.camera[k])/known[key], 1, 6, key)
                self.assertEqual(abs(float(fit.camera[k])-camera[k]) > 1e-4, k in free, key)
            self.assertTrue(math.isfinite(fit.cost()))

    def test_air_and_stand(self):
        _, world, xyz = self.after(dict(kind="air", startFrame=2, endFrame=6, side="right", height=.08), rounds=200)
        high = solver.sole(world, xyz)[:, :, :, 1].amin(2)
        self.assertGreater(float(high[3:5, 1].min()), .06)
        self.assertLess(float(high[3:5, 0].max()), .02)
        fit = self.fit(dict(kind="stand", startFrame=1, endFrame=7, side="left"))
        fit.p[:, 1] += .2                                                        # Read far too high.
        fit.stand()
        self.assertTrue(fit.contact[1:7, 0].all() and not fit.contact[:, 1].any())
        for part, points in (("whole", [1, 1, 1]), ("toes", [0, 0, 1]), ("heel", [1, 0, 0])):
            fit = self.fit(dict(kind="stand", startFrame=1, endFrame=7, side="left", on=part))
            fit.p[:, 1] += .2
            fit.stand()
            self.assertEqual(fit.contact[1:7, 0].tolist(), [points]*6, part)
            self.assertFalse(fit.contact[[0, 7], 0].any() or fit.contact[:, 1].any())

    def test_a_hand_that_goes_through_the_head_and_back_is_one_row(self):
        deep = torch.zeros(8, 2, 3, 2)
        deep[[2, 5], 1] = .03
        world, xyz = (v.clone() for v in solver.pose(self.told.p.detach(), self.told.root.detach(), self.told.q.detach(), self.told.size.detach()))
        skin = {(side, part): np.zeros(8) for side in ("left", "right") for part in ("hand", "forearm")}
        wrist, start = solver.ARMS[1][3], self.told.shot.start

        def rows(front):
            xyz[:, wrist, 2] = xyz[:, solver.HEAD, 2]+torch.tensor(front)
            with patch.object(solver, "pose", return_value=(world, xyz)), patch.object(solver, "in_head", return_value=deep):
                return [row for row in follow.body_rows(self.told, skin) if row["kind"] == "hand-in-head"]
        for sign, words in ((1, "before it at first, behind it"), (-1, "behind it at first, before it")):
            row, = rows([sign*v for v in (.2, .2, .05, -.1, -.1, .05, .2, .2)])
            self.assertEqual((row["startFrame"], row["endFrame"]), (start+2, start+6))
            self.assertIn(f"{words} on the frames {start+3} to {start+4}", row["text"])
            self.assertEqual([note["end"] for note in row["notes"]], [sign*.2, -sign*.2])
            follow.validate(dict(notes=row["notes"][:1]), start+8)
        # On the same side all the time these are two moments.
        self.assertEqual([(row["startFrame"], row["endFrame"]) for row in rows([.2]*8)], [(start+2, start+3), (start+5, start+6)])
        join = lambda found, front: follow.passages(found, np.array(front, float))  # noqa: E731
        # Three moments: the longest stretch on the other side. A hand that stays there, starts in the head or is away for long is not joined.
        self.assertEqual(join([(1, 2), (3, 4), (6, 7)], [1, 0, -1, 0, -1, -1, 0, 1]), [(1, 7, (4, 6))])
        self.assertEqual(join([(1, 2), (4, 5)], [1, 0, -1, -1, 0]), [(1, 5, (2, 4))])
        for found, front in (([(1, 2), (4, 5)], [1, 0, -1, -1, 0, -1]), ([(0, 1), (3, 4)], [0, -1, -1, 0, 1]), ([(1, 2), (18, 19)], [1, 0]+[-1]*16+[0, 1])):
            self.assertEqual(join(found, front), [(a, b, None) for a, b in found])

    def test_toes_hold_while_the_heel_comes_down(self):
        film = copy.deepcopy(self.film)
        # The left heel comes down, and the reading lets the whole foot drift sideways meanwhile.
        drift = np.linspace(0, 14, len(film.points[0]))[:, None]
        for j in (27, 29, 31):
            film.points[:, :, j, :1] += drift
        film.points[:, :, [27, 29], 1] -= np.linspace(26, 0, len(film.points[0]))[:, None]
        way = {}
        for part in (None, "toes", "whole"):
            notes = [dict(kind="stand", startFrame=0, endFrame=8, side="left", on=part)] if part else []
            fit = self.fit(*notes, film=film)
            for _ in range(3):
                fit.stand()
                fit.run(150)
            with torch.no_grad():
                soles = solver.sole(*solver.pose(fit.p, fit.root, fit.q, fit.size))[:, 0].numpy()
            way[part] = np.ptp(soles[:, 2, [0, 2]], axis=0).max(), np.ptp(soles[:, 0, 1])
        self.assertLess(way["toes"][0], .01, way)
        self.assertGreater(way["toes"][1], 3*way["whole"][1], way)

    def test_two_answers_of_one_picture_are_reported_with_the_note_for_the_other(self):
        other = copy.copy(self.told)
        other.q = self.told.q.clone()
        other.q[2:7, solver.column("armForward", 0)] += 60
        rows = follow.doubt_rows(self.told.shot, solver.doubts(self.told, other))
        self.assertEqual([(row["limb"], row["startFrame"], row["endFrame"]) for row in rows], [("left-arm", 2, 7)])
        follow.validate(dict(notes=rows[0]["notes"]), 8)
        self.assertEqual(solver.doubts(self.told, self.told), [])

    def test_a_limb_that_flips_for_a_moment_is_found_and_bridged(self):
        fit = copy.copy(self.told)
        arm, j = [solver.column(name, 0) for name in ("armUp", "elbow", "armForward")], solver.ARMS[0]
        fit.p, fit.root, fit.q = (v[:1].expand(8, -1).clone() for v in (self.told.p, self.told.root, self.told.q))
        fit.q[:, arm] = torch.tensor([0., 5., 35.])
        # The same arm farther away: of all ways to hold it, the one that looks most like it.
        ways = torch.cartesian_prod(torch.arange(-90., 91., 3), torch.tensor([5.]), torch.arange(-110., 111., 3))
        q = fit.q[:1].repeat(len(ways), 1)
        q[:, arm] = ways
        with torch.no_grad():
            near = solver.pose(fit.p[:1], fit.root[:1], fit.q[:1])[1]
            xyz = solver.pose(fit.p[:1].expand(len(q), -1), fit.root[:1].expand(len(q), -1), q)[1]
            far = (solver.project(xyz[:, j[2:]], fit.camera, fit.middle)-solver.project(near[:, j[2:]], fit.camera, fit.middle)).norm(dim=-1).sum(1)
            far[solver.away(xyz[:, j[3]], fit.camera) < solver.away(near[:, j[3]], fit.camera)+.25] = 1e9
        self.assertEqual(fit.flips(), [])
        fit.q[3:5] = q[far.argmin()]
        rows = follow.flip_rows(fit)
        self.assertEqual([(row["limb"], row["frame"], row["depthCm"] < -10) for row in rows], [("left-arm", 3, True), ("left-arm", 5, False)])
        self.assertTrue(all(abs(row["depthCm"]) > 2*row["pictureCm"] for row in rows))
        for row in rows:
            for note in row["notes"]:                                        # One of them is the answer, not all.
                follow.validate(dict(notes=[note]), 8)
        fit.bridge()
        self.assertEqual(fit.flips(), [])
        np.testing.assert_allclose(fit.q[3:5], fit.q[:2], atol=1e-3)

    def bent(self, frames=12):
        """The body of the first answer with a bent left arm before the chest, the same in every frame."""
        fit = copy.copy(self.told)
        fit.p, fit.root, fit.q = (v[:1].expand(frames, -1).clone() for v in (self.told.p, self.told.root, self.told.q))
        for name, value in dict(armForward=25., armUp=-35., armTwist=-20., elbow=90., forearmTwist=50., wristBend=0., wristAside=0.).items():
            fit.q[:, solver.column(name, 0)] = value
        return fit

    def test_an_upper_arm_that_spins_about_itself_is_told(self):
        fit, roll, fore = self.bent(), solver.column("armTwist", 0), solver.column("forearmTwist", 0)
        spins = lambda fit: solver.spins(solver.pose(fit.p, fit.root, fit.q)[0]).detach().abs()  # noqa: E731
        self.assertLess(float(spins(fit).max()), .01)
        self.assertEqual(follow.spin_rows(fit), ([], dict(left=0, right=0)))
        before = solver.pose(fit.p, fit.root, fit.q)[1]
        fit.q[[4, 6], roll] += 55
        fit.q[[4, 6], fore] -= 110
        # Shoulder, elbow and wrist are where they were. Only the arm between them has turned.
        after = solver.pose(fit.p, fit.root, fit.q)[1]
        np.testing.assert_allclose(after[:, solver.ARMS[0]], before[:, solver.ARMS[0]], atol=5e-3)
        self.assertEqual(fit.flips(), [])
        rows, counts = follow.spin_rows(fit)
        self.assertEqual([(row["kind"], row["side"], abs(row["degrees"])) for row in rows], [("spin", "left", 55)])
        self.assertTrue(rows[0]["startFrame"] <= 4 and rows[0]["endFrame"] >= 7)
        self.assertEqual(counts, dict(left=4, right=0))

    def test_a_spin_at_the_end_of_a_short_shot_stays_in_that_shot(self):
        fit = self.bent(8)
        fit.q[6:, solver.column("armTwist", 0)] += 55
        fit.q[6:, solver.column("forearmTwist", 0)] -= 110
        (row,), counts = follow.spin_rows(fit)
        self.assertEqual((row["frame"], row["startFrame"], row["endFrame"], counts["left"]), (6, 0, 8, 1))
        for count, at in ((2, 1), (7, 3), (11, 0), (30, 20)):
            mask = np.arange(count) == at
            np.testing.assert_array_equal(follow.near_any(mask, 5), abs(np.arange(count)-at) <= 5)

    def test_a_throw_and_a_hand_that_is_turned_over_are_no_spin(self):
        """It turns the upper arm by forty degrees in a frame, and the forearm swings with it."""
        fit, roll = self.bent(), solver.column("armTwist", 0)
        fit.q[:, solver.column("forearmTwist", 0)] = 0.
        fit.q[:, roll] = torch.tensor([-60.]*5+[-20., 20., 50.]+[50.]*4)
        with torch.no_grad():
            world, xyz = solver.pose(fit.p, fit.root, fit.q)
            self.assertGreater(float(xyz[:, solver.ARMS[0][3]].diff(dim=0).norm(dim=-1).max()), .12)
            self.assertLess(float(solver.spins(world).abs().max()), .5)
        self.assertEqual(follow.spin_rows(fit), ([], dict(left=0, right=0)))
        # Nor does a hand that is turned over, whose turn the forearm shares.
        fit = self.bent()
        fit.q[:, solver.column("forearmTwist", 0)] = torch.tensor([-60.]*5+[-20., 20., 60.]+[60.]*4)
        self.assertEqual(follow.spin_rows(fit), ([], dict(left=0, right=0)))

    def test_points_sure_and_ignore(self):
        film = copy.deepcopy(self.film)
        spot = film.points[:, :, 15, :2].mean((0, 1))+[70, -90]
        film.points[:, :, 15, :2] += [70, -90]
        left_alone = self.after(film=film, rounds=60)[0].miss()[:, 15]
        followed = self.after(dict(kind="sure", startFrame=0, endFrame=8, joints=["leftWrist"]), film=film, search=True)[0].miss()[:, 15]
        self.assertGreater(left_alone.mean(), .5)                                # Too far off to be believed.
        self.assertLess(followed.mean(), .15)
        fit = self.after(dict(kind="points", frame=4, points=dict(leftWrist=spot.tolist())), search=True)[0]
        self.assertLess(np.linalg.norm(fit.seen[4, 15]-spot), 1e-3)
        self.assertLess(fit.miss()[4, 15], .25)
        fit = self.fit(dict(kind="ignore", startFrame=0, endFrame=4, limbs=["left-arm", "head"]), film=film)
        self.assertEqual(float(fit.weight[:, :4, [0, 13, 15, 19]].sum()), 0.)
        self.assertGreater(float(fit.weight[:, :4, 14].min()), 0.)
        self.assertGreater(float(fit.weight[:, 4:, 15].min()), 0.)

    def test_facing_and_sides(self):
        self.assertLess(np.abs(self.told.way.numpy()).max(), 15)
        fit = self.fit(*(dict(kind="facing", frame=k, pelvis=180, chest=170) for k in (0, 7)))
        self.assertLess(solver._turned(fit.way.numpy()-[180, 170]).max(), 20)
        self.assertTrue(fit.changed.all())
        fit = self.fit(*(dict(kind="facing", frame=k, pelvis=180, chest=170) for k in (0, 7)),
                       dict(kind="sides", startFrame=0, endFrame=8, part="arms", reading="right"))
        self.assertFalse(fit.changed[0].any())
        self.assertTrue(fit.changed[1].all())
        np.testing.assert_allclose(fit.xy[0, 0, 13].numpy(), self.film.points[0, 0, 13, :2], atol=.01)

    def test_a_back_that_is_read_as_a_front_is_asked_about(self):
        film = Film(*authored(44, [dict(frame=k, pelvis=dict(yawDegrees=way)) for k, way in ((0, 0), (6, 0), (36, -250), (43, -250))]), outline=False)

        def fit(*notes):
            with tempfile.TemporaryDirectory() as tmp:
                readings = follow.load(film.save(Path(tmp)/"readings.npz"))
            return solver.Fit(follow.cut_out(readings, 0, notes), tuple(CAMERA.values()), (8., .5, .3, .25, .5))

        truth = fit().way.numpy()
        self.assertEqual(follow.turn_rows(fit()), [])
        for k in range(20, 28):                                                  # Left for right and near for far, in every pass.
            old = film.points[:, k].copy()
            film.points[:, k] = old[:, solver.MIRROR]
            film.points[:, k, :, 6] *= -1
        self.assertGreater(solver._turned(fit().way.numpy()[26, 0]-truth[26, 0]), 120)
        row, = follow.turn_rows(fit())
        self.assertTrue(row["startFrame"] <= 22 and row["endFrame"] >= 28, row)
        follow.validate(dict(notes=row["notes"]), 44)
        self.assertLess(solver._turned(row["notes"][0]["pelvis"]-truth[row["frame"], 0]), 35)
        # The note it offers is enough to turn the right way.
        told = fit(*row["notes"])
        self.assertLess(solver._turned(told.way.numpy()[:, 0]-truth[:, 0]).max(), 45)
        self.assertFalse([r for r in follow.turn_rows(told) if r["startFrame"] <= row["frame"] < r["endFrame"]])

    def test_notes_that_are_not_followed_are_named(self):
        shot = self.told.shot
        seen = follow.drawn(self.told)
        at = seen["marks"][3, 15]
        good = [dict(kind="facing", frame=3, pelvis=0, chest=0), dict(kind="points", frame=3, points=dict(leftWrist=at.tolist())),
                dict(kind="depth", startFrame=2, endFrame=5, limb="left-arm", middle=float(seen["nearer"][3, 0, 0]), end=float(seen["nearer"][3, 0, 1]))]
        bad = [dict(good[0], chest=40, why="seen"), dict(good[1], points=dict(leftWrist=[float(at[0])+60, float(at[1])])), dict(good[2], end=-.6)]
        held = shot.notes
        try:
            shot.notes = good
            self.assertEqual(follow.unmet_rows(shot, seen), [])
            for note, word in zip(bad, ("chest 40 degrees", "left wrist", "-0.60 m")):
                shot.notes = [note]
                row, = follow.unmet_rows(shot, seen)
                self.assertEqual((row["kind"], row["note"]), ("unmet-note", follow.plain(note)))
                self.assertIn(word, row["text"])
                self.assertTrue(0 <= row["startFrame"] <= row["frame"] < row["endFrame"] <= 8, row)
        finally:
            shot.notes = held

    def test_an_earlier_answer_is_kept_but_where_facing_notes_turn_it_round(self):
        film = Film(*authored(40, [dict(frame=0)]), outline=False)
        for k in range(10, 30):                                                  # A back, read as a front.
            film.points[:, k, :, 4] *= -1
            film.points[:, k, :, 6] *= -1
        with tempfile.TemporaryDirectory() as tmp:
            readings = follow.load(film.save(Path(tmp)/"readings.npz"))
        new = lambda *notes: solver.Fit(follow.cut_out(readings, 0, notes), tuple(CAMERA.values()), (8., .5, .3, .25, .5))  # noqa: E731
        q = np.tile(solver.USUAL.numpy()+1, (40, 1))
        before = solver.Answer(0, 40, {}, p=np.ones((40, 3)), root=np.zeros((40, 3)), q=q, camera=list(CAMERA.values()), proportions=[1]*5,
                               contact=np.zeros((40, 2, 3)), grip=np.zeros((0, 2, 16)))
        plain = new()
        plain.go_on(before)                                                      # Nobody said which way: the earlier answer stands.
        self.assertFalse(plain.anew.any())
        np.testing.assert_allclose(plain.q.numpy(), q, atol=1e-5)
        fit = new(*(dict(kind="facing", frame=k, pelvis=way, chest=way) for k, way in ((5, 0), (14, 180), (25, 180), (34, 0))))
        fit.go_on(before)
        self.assertTrue(fit.anew[14:26].all() and not fit.anew[:4].any() and not fit.anew[36:].any(), fit.anew)
        np.testing.assert_allclose(fit.q.numpy()[~fit.anew], q[~fit.anew], atol=1e-5)
        np.testing.assert_allclose(fit.p.numpy(), 1, atol=1e-5)
        self.assertLess(np.abs(fit.root[:, 0]-fit.way[:, 0]).max(), 65)          # Also without a whole turn too many.
        # A stretch that is kept keeps its own course, though the reading there wavers about half a turn away from it.
        fit = new(dict(kind="facing", frame=25, pelvis=180, chest=180))
        fit.way[:, 0] = torch.tensor([170., 190.]*8+[0.]*4+[180.]*10+[360.]*10)
        fit.go_on(before)
        self.assertEqual(solver.runs(fit.anew), [(16, 34)])
        self.assertEqual(float(fit.root[:16, 0].diff().abs().max()), 0.)
        self.assertEqual(fit.root[34:, 0].tolist(), [360.]*6)

    def test_a_camera_that_went_elsewhere_is_named(self):
        shot = self.told.shot
        self.assertEqual(follow.camera_rows(shot, [500, 20, 0, 1, 3], [520, 21, 0, 1, 3]), [])
        for after in ([620, 20, 0, 1, 3], [500, 15, 0, 1, 3], [500, 20, 9, 1, 3]):
            row, = follow.camera_rows(shot, [500, 20, 0, 1, 3], after)
            self.assertIn("was focalPixels 500, pitch 20.0, roll 0.0 before", row["text"])
        # Who has just given the value is not asked for it again, and what follows from it is no riddle either.
        self.assertEqual(follow.camera_rows(shot, [500, 20, 0, 1, 3], [620, 15, 0, 1, 3], dict(focalPixels=620)), [])
        # One that agrees with the earlier answer says nothing about the others.
        self.assertEqual(len(follow.camera_rows(shot, [500, 20, 0, 1, 3], [505, 15, 0, 1, 3], dict(focalPixels=505, distance=3))), 1)

    def between(self, *notes):
        """Eleven frames of which only the first, the sixth and the last have a picture of their own."""
        if not hasattr(type(self), "sparse"):
            type(self).sparse = Film(*authored(11, [dict(frame=0)]), frames=[0, 5, 10], outline=False)
        follow.validate(dict(notes=list(notes)), 11)
        with tempfile.TemporaryDirectory() as tmp:
            readings = follow.load(self.sparse.save(Path(tmp)/"readings.npz"))
        return solver.Fit(follow.cut_out(readings, 0, notes), tuple(CAMERA.values()), (8., .5, .3, .25, .5))

    def test_a_note_between_two_pictures_means_the_nearest_one(self):
        window = dict(startFrame=6, endFrame=9)
        fit = self.between(dict(kind="facing", frame=7, pelvis=180, chest=180), dict(kind="facing", frame=2, pelvis=180, chest=180))
        self.assertLess(solver._turned(fit.way.numpy()[5]-180).max(), 20)
        self.assertEqual(self.between(dict(kind="sides", reading="changed", **window)).changed[:, 0].T.tolist(), [[False]*2, [True]*2, [False]*2])
        self.assertEqual(self.between(dict(kind="sure", joints=["leftWrist"], **window)).sure[:, 15].tolist(), [False, True, False])
        ignored = self.between(dict(kind="ignore", limbs=["left-arm"], **window)).weight[:, :, 15].amax(0)
        self.assertEqual((ignored > 0).tolist(), [True, False, True])

    def test_a_note_that_changes_nothing_is_reported_and_no_other(self):
        window, spot = dict(startFrame=0, endFrame=8), dict(kind="points", frame=3, points=dict(leftKnee=[200, 600]))
        film = copy.deepcopy(self.film)
        film.points[:, :, 15] = np.nan
        facing, hand, depth = dict(kind="facing", frame=3), dict(kind="hand", side="left", **window), dict(kind="depth", limb="left-arm", **window)
        sure, ignore = dict(kind="sure", joints=["leftWrist"], **window), dict(kind="ignore", limbs=["left-arm"], **window)
        for notes, idle, film_ in (
                ([dict(kind="stand", side="left", **window), dict(kind="stand", side="left", on="toes", **window)], [1], None),
                ([dict(kind="sides", reading="right", **window)], [0], None), ([dict(facing, pelvis=0, chest=0)], [0], None), ([sure], [0], film),
                ([ignore, ignore], [0], None), ([spot, dict(spot, points=dict(leftKnee=[210, 600]))], [0], None),
                ([dict(hand, place="belt"), dict(hand, place="behind-back")], [0], None),
                ([dict(depth, middle=.2, end=.2), dict(depth, middle=-.2, end=-.2)], [0], None), ([sure, ignore], [0], None),
                # These do something, also the one that stands alone against all pictures around.
                ([dict(facing, pelvis=180, chest=180)], [], None), ([dict(facing, pelvis=90, chest=90)], [], None), ([sure], [], None),
                ([dict(kind="stand", side="left", **window), dict(hand, place="belt"), dict(depth, middle=.2, end=.2), spot, ignore], [], None)):
            notes = copy.deepcopy(notes)
            notes = [dict(note) for note in notes]
            rows = follow.idle_rows(self.fit(*notes, film=film_).shot, tuple(CAMERA.values()))
            with self.subTest([note["kind"] for note in notes]):
                self.assertEqual([(row["kind"], row["note"]) for row in rows], [("note-without-effect", notes[k]) for k in idle])

    def test_pictures_without_the_person_are_listed_and_too_many_are_refused(self):
        film = copy.deepcopy(self.film)
        film.points[:, 3:5] = np.nan
        fit = self.fit(film=film)
        # Nobody was read, so nothing says that the hands are hidden.
        self.assertLess(float(fit.hidden.max()), .1)
        answer = solver.Answer(0, 8, dict(effort="draft"), p=self.told.p, root=self.told.root, q=self.told.q, camera=fit.camera,
                               proportions=np.ones(5), contact=self.told.contact, grip=np.zeros((0, 2, 16)))
        row, look, _ = follow.examine(fit.shot, answer, {(side, part): np.zeros(8) for side in ("left", "right") for part in ("hand", "forearm")})
        self.assertEqual((row["pictures"], row["picturesWithPerson"]), (8, 6))
        self.assertEqual([(r["startFrame"], r["endFrame"], r["pictures"]) for r in look if r["kind"] == "unseen"], [(3, 5, 2)])
        # A picture is settled by the places that somebody gives for it.
        rows = follow.unseen_rows(self.fit(dict(kind="points", frame=3, points=dict(nose=[240, 200])), film=film).shot)
        self.assertEqual([(r["startFrame"], r["endFrame"], r["pictures"]) for r in rows], [(4, 5, 1)])
        # A last picture that lies after the last frame does not lead out of the shot.
        late = copy.deepcopy(self.film)
        late.frames, late.count = np.r_[np.arange(7), 7.75], 8
        late.points[:, 7] = np.nan
        self.assertEqual([(r["frame"], r["startFrame"], r["endFrame"]) for r in follow.unseen_rows(self.fit(film=late).shot)], [(7, 7, 8)])
        film.points[:, 2:] = np.nan
        with self.assertRaisesRegex(ValueError, r"Shot 0 \(frames 0 to 7\) shows a person with shoulders and hips in 2 of its 8 pictures, at least 3 are needed"):
            self.fit(film=film)

    def test_joints_that_no_picture_shows_leave_the_rest_alone(self):
        film = copy.deepcopy(self.film)
        film.points[:, :, [13, 15]] = np.nan
        film.points[:, :, 25:, 4:7] = np.nan
        film.points[:, 2, 16] = np.nan
        fit = self.fit(film=film)
        camera, spread = solver.camera_start(fit.shot, {})
        self.assertTrue(np.isfinite([*camera, *spread]).all())
        self.assertLess(abs(camera[4]-CAMERA["distance"]), .8)
        fit.search(rounds=20)
        fit.run(120)
        fit.stand()
        with torch.no_grad():
            xyz = solver.pose(fit.p, fit.root, fit.q)[1]
        self.assertTrue(torch.isfinite(xyz).all())
        self.assertLess(np.nanmax(np.nanmean(fit.miss()[:, [11, 12, 14, 23, 24, 25, 26, 27, 28]], 0)), .12)

    def test_a_punch_at_the_camera_stays_if_the_reading_shows_it(self):
        n, arm = 12, {"armForward": (20., 85.), "armUp": (-45., -3.), "elbow": (125., 5.), "armTwist": (-30., -30.)}
        q, share = solver.USUAL.repeat(n, 1), torch.clamp(1-(torch.arange(float(n))-6).abs()/2, min=0)
        for name, (guard, out) in arm.items():
            q[:, solver.column(name, 1)] = guard+(out-guard)*share
        camera = dict(CAMERA, pitch=0., roll=0., height=1.35)
        p, root = torch.tensor([[0., .93, 0.]]).repeat(n, 1), torch.zeros(n, 3)
        answer = solver.Answer(0, n, p=p, root=root, q=q, camera=list(camera.values()), proportions=np.ones(5), contact=np.zeros((n, 2, 3)), grip=np.zeros((0, 2, 16)))
        punch = Film(*follow.joint_turns(answer), camera=camera, outline=False)
        # The reader misses the depth: the arm stays as it was before the punch.
        flat = copy.deepcopy(punch)
        flat.points[:, :, 14:23:2, 6] += punch.points[:, :1, 14:23:2, 6]-punch.points[:, :, 14:23:2, 6]
        near = copy.deepcopy(flat)
        # But the palm is as large in the picture as it would be there.
        wrist, size = seen_by(punch.tracks["posed_joints"][:, NAMES.index("RightHand")], camera)
        palm = solver.finger_points(torch.eye(3)[None], torch.zeros(1, 3), solver.OPEN[None], 1)[0].numpy()[:, [0, 2]]
        hands = np.full((n, 2, 21, 4), np.nan)
        hands[:, 1] = np.concatenate([wrist[:, None]+palm*camera["focalPixels"]/size[:, None, None], np.zeros((n, 21, 1)), np.full((n, 21, 1), .9)], -1)
        near.more["hands"] = hands
        for film, kept in ((punch, True), (near, True), (flat, False)):
            with tempfile.TemporaryDirectory() as tmp:
                shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz")), 0)
            fit = solver.Fit(shot, tuple(camera.values()), (8., .5, .3, .25, .5))
            fit.p, fit.root, fit.q = p.clone(), root.clone(), q.clone()
            fit.bridge()
            with torch.no_grad():
                xyz = solver.pose(fit.p, fit.root, fit.q)[1]
            reach = xyz[:, solver.ARMS[1][3], 2]-xyz[:, solver.ARMS[1][1], 2]
            self.assertEqual(float(reach[6]) > .5, kept, reach)
            rows = follow.move_rows(shot, fit.moves)
            self.assertEqual([(row["limb"], row["kept"], row["frame"], row["depthCm"] > 25) for row in rows], [("right-arm", kept, 6, True)])
            self.assertIn("so it was kept" if kept else "so it was smoothed away", rows[0]["text"])
            follow.validate(dict(notes=rows[0]["notes"]), n)
            self.assertEqual(rows[0]["notes"][0]["end"] > .5, not kept)

    def test_proportions_that_are_taken_back_are_found_again(self):
        # A person of the engine's own size, for whom somebody had given long legs and arms.
        args = dict(starts=1, effort=.12, before=solver.Answer(
            0, 8, {}, p=self.told.p, root=self.told.root, q=self.told.q, camera=list(CAMERA.values()), proportions=[1.3, 1.3, 1, 1, 1],
            contact=self.told.contact, grip=np.zeros((0, 2, 16))))
        np.testing.assert_allclose(solver.solve(self.told.shot, CAMERA, proportions={}, **args)[1].proportions, 1, atol=.06)
        np.testing.assert_allclose(solver.solve(self.told.shot, CAMERA, proportions=dict(leg=1.3), **args)[1].proportions, [1.3, 1, 1, 1, 1], atol=1e-6)

    def test_a_hidden_hand_goes_behind_only_if_the_chest_faces_the_camera(self):
        film = copy.deepcopy(self.film)
        film.points[:, :, [15, 17, 19, 21], 3] = .05
        self.assertGreater(float(self.fit(film=film).hidden[4, 0]), .9)
        self.assertLess(float(self.fit(film=film).hidden[4, 1]), .1)
        away = [dict(kind="facing", frame=k, pelvis=180, chest=180) for k in (0, 7)]
        self.assertEqual(float(self.fit(*away, film=film).hidden.max()), 0.)


class PathTests(unittest.TestCase):
    """A camera that moves and is known for every frame. Whatever asks for the way to the camera asks each frame's own."""

    @classmethod
    def setUpClass(cls):
        cls.n = 12
        hand = dict(position=[-.1, 1.3, .42])
        cls.motion = authored(cls.n, [dict(frame=0, pelvis=dict(yawDegrees=25), leftFoot=dict(position=[.12, 0, 0]), rightFoot=dict(position=[-.1, 0, .02])), dict(frame=8, rightHand=hand)])

    def shot(self, film, path=None, notes=()):
        with tempfile.TemporaryDirectory() as tmp:
            readings = follow.load(film.save(Path(tmp)/"readings.npz"))
        shot = follow.cut_out(readings, 0, notes)
        return shot if path is None else solver.Shot(0, 0, shot.count, shot.at, readings["points"], shot.size, readings["steady"], readings["outline"], readings["hands"], notes, path)

    def fit(self, shot, camera=CAMERA):
        shot.roll = camera["roll"] if shot.path is None else None
        return solver.Fit(shot, tuple(camera.values()), (0.,)*5)

    def test_every_moment_has_a_room_of_its_own(self):
        rng, s = np.random.default_rng(0), np.linspace(0, 1, 40)
        eye = np.stack([-2+3*s, 1.2+.4*s, 3.6-1.5*s], 1)
        a, b = np.radians(400*s-90), np.radians(50*np.sin(5*s))
        path = lens(eye, eye+np.stack([np.sin(a)*np.cos(b), np.sin(b), -np.cos(a)*np.cos(b)], 1), 30*np.sin(6*s), 800*1.5**s)
        # Points in front of every camera, wherever it looks.
        right, up, ahead = axes(path)
        xyz = path[:, None, :3]+sum(rng.uniform(low, high, (40, 9, 1))*axis[:, None] for axis, low, high in ((right, -1, 1), (up, -1, 1), (ahead, 2, 5)))
        rooms = solver.Rooms(path, np.arange(40), SIZE)
        own = rooms.inside(solver.tensor(xyz))
        uv, z = seen_along(xyz, path)
        np.testing.assert_allclose(solver.project(own, rooms.camera, rooms.middle).numpy(), uv, atol=.01)
        np.testing.assert_allclose(solver.away(own, rooms.camera).numpy(), z, atol=1e-5)
        np.testing.assert_allclose(rooms.outside(own).numpy(), xyz, atol=2e-6)
        np.testing.assert_allclose(rooms.outside(own[[7, 7, 3]], torch.tensor([7, 7, 3])).numpy(), xyz[[7, 7, 3]], atol=2e-6)
        # A picture between two frames has a camera between theirs, also where the turn passes the back.
        half = solver.Rooms(path, [10.5, 26.25, 39.75], SIZE)
        np.testing.assert_allclose(half.values[0], rooms.values[10:12].mean(0))
        self.assertAlmostEqual(float(half.yaw[1]), float(rooms.yaw[26]*.75+rooms.yaw[27]*.25), 3)
        np.testing.assert_allclose(half.values[2], rooms.values[39])
        # What is far away stands still once the turn is taken out of the pictures, and what a zoom does too.
        turning = lens(np.tile([1., 1.5, 2.], (40, 1)), [1., 1.5, 2.]+np.stack([np.sin(a), .1+0*a, -np.cos(a)], 1), 30*np.sin(6*s), 800*1.5**s)
        there = turning[:, None, :3]+4*axes(turning)[2][10:11, None]+[[0, .3, 0], [.1, 0, 0]]
        seen = solver.Rooms(turning, np.arange(40), SIZE).still(seen_along(there, turning)[0])
        # The camera comes round again at the end. The angles go on counting there, so that every picture can be held against the one before it.
        inside = np.flatnonzero(seen_along(there, turning)[1][:30].min(1) > 1.)
        self.assertGreater(len(inside), 10)
        np.testing.assert_allclose(seen[inside], np.broadcast_to(seen[10], seen[inside].shape), atol=.01)

    def test_a_camera_that_stands_counts_the_same_as_a_path(self):
        film = Film(*self.motion, frames=[0, 1, 2, 4, 5, 7, 8, 9, 11])
        notes = [dict(kind="depth", startFrame=2, endFrame=9, limb="right-arm", middle=.1, end=.3), dict(kind="facing", frame=4, pelvis=20, chest=25)]
        one, other = self.fit(self.shot(film, None, notes)), self.fit(self.shot(film, standing(self.n), notes))
        np.testing.assert_allclose(other.five()[:4], one.camera[:4], rtol=1e-5)
        np.testing.assert_allclose(other.way, one.way, atol=1e-4)
        np.testing.assert_allclose(other.p, one.p, atol=.12)                     # Nobody told the path how far away the person stands.
        for key in ("p", "root", "q"):
            setattr(other, key, getattr(one, key).clone())
        self.assertAlmostEqual(float(other.five()[4]), CAMERA["distance"], delta=.1)

        def same():
            rows = []
            for fit in (one, other):
                v = [getattr(fit, key).detach().clone().requires_grad_() for key in ("p", "root", "q")]
                e = fit.terms(*v, fit.camera, fit.size)[0]
                rows.append(({key: float(value.detach()) for key, value in e.items()}, torch.autograd.grad(sum(e.values()), v)))
            for key in rows[0][0]:
                self.assertAlmostEqual(rows[1][0][key]/max(rows[0][0][key], 1), rows[0][0][key]/max(rows[0][0][key], 1), 3, key)
            for a, b in zip(rows[0][1], rows[1][1]):
                self.assertLess(float((a-b).norm()), 2e-3*float(a.norm()))
            np.testing.assert_allclose(other.miss(), one.miss(), atol=1e-4)
            self.assertEqual([(row["limb"], row["frame"]) for row in other.flips()], [(row["limb"], row["frame"]) for row in one.flips()])
            a, b = follow.drawn(one), follow.drawn(other)
            for key, off in (("marks", .02), ("nearer", 1e-4), ("faces", .01)):
                np.testing.assert_allclose(a[key], b[key], atol=off)
        same()
        one.q[5:7, solver.column("armForward", 0)] += 70                         # An arm that jumps, to have something to tell.
        other.q = one.q.clone()
        same()
        for limb in range(4):
            self.assertEqual(one.shows(limb, 4, 7), other.shows(limb, 4, 7))
        texts = [[row["text"] for rows in (follow.depth_rows, follow.turn_rows, follow.flip_rows) for row in rows(fit)] for fit in (one, other)]
        self.assertEqual(*texts)
        self.assertTrue(texts[0])

    def hands(self, film, camera):
        """What a reader of hands says about open hands that hang on these wrists."""
        rows = np.full((len(film.frames), 2, 21, 4), np.nan)
        for side, name in enumerate(("LeftHand", "RightHand")):
            at, turn = (torch.tensor(film.tracks[key][film.frames, NAMES.index(name)], dtype=torch.float32) for key in ("posed_joints", "global_rot_mats"))
            uv, z = seen_by(solver.finger_points(turn, at, solver.OPEN.repeat(len(at), 1), side).numpy().astype(float), camera)
            rows[:, side] = np.concatenate([uv, (z-z[:, :1])[..., None]*300, np.full((*z.shape, 1), .9)], -1)
        return rows

    def test_hands_and_arms_that_jump_are_the_same_with_a_path(self):
        camera = dict(CAMERA, pitch=-20., roll=20., height=2.4)
        film = Film(*self.motion, camera, tilted=True, outline=False)
        film.more["hands"] = self.hands(film, camera)
        one, other = self.fit(self.shot(film), camera), self.fit(self.shot(film, standing(self.n, camera)))
        for key in ("p", "root", "q"):
            setattr(other, key, getattr(one, key).clone())
        np.testing.assert_array_equal(one.hands_seen, other.hands_seen)
        self.assertTrue(one.hands_seen.any(0).all())
        np.testing.assert_allclose(other.palm, one.palm, atol=1e-3)
        fingers = [solver.Hands(fit) for fit in (one, other)]
        for hand in fingers:
            hand.search(16)
        np.testing.assert_allclose(other.q, one.q, atol=.2)
        np.testing.assert_allclose(fingers[1].grip, fingers[0].grip, atol=.02)
        other.q = one.q.clone()
        # Two answers of one picture, and an arm that goes to the camera and back.
        for fit in (one, other):
            fit.apart = copy.copy(fit)
            fit.apart.q = fit.q.clone()
            fit.apart.q[2:8, solver.column("armForward", 0)] += 60
        rows = [solver.doubts(fit, fit.apart) for fit in (one, other)]
        self.assertEqual([[(row["limb"], row["startFrame"], row["endFrame"]) for row in found] for found in rows], [[(0, 2, 8)]]*2)
        np.testing.assert_allclose(rows[1][0]["here"]+rows[1][0]["there"], rows[0][0]["here"]+rows[0][0]["there"], atol=.011)
        for fit in (one, other):
            fit.q[5:7, solver.column("armForward", 0)] += 70
            fit.bridge()
        self.assertEqual([[(row["limb"], row["startFrame"], row["endFrame"], row["kept"]) for row in fit.moves] for fit in (one, other)][0],
                         [(row["limb"], row["startFrame"], row["endFrame"], row["kept"]) for row in other.moves])
        self.assertTrue(one.moves)
        np.testing.assert_allclose(other.q, one.q, atol=.01)

    def test_hands_do_not_care_where_the_world_begins(self):
        path = going(self.n)
        film, spin, shift = Film(*self.motion, path, outline=False), rotation(130.), np.array([5., 0, -3])
        film.more["hands"], away, got = self.hands(film, path), path.copy(), []
        away[:, :3], away[:, 3:6] = path[:, :3]@spin.T+shift, path[:, 3:6]@spin.T+shift
        here, there = (self.fit(self.shot(film, row)) for row in (path, away))
        there.q = here.q.clone()
        for fit in (here, there):
            hand = solver.Hands(fit)
            hand.search(16)
            got.append((fit.q.clone(), hand.grip.clone()))
        np.testing.assert_allclose(got[1][0], got[0][0], atol=.3)
        np.testing.assert_allclose(got[1][1], got[0][1], atol=.03)
        self.assertLess(float((got[0][1]-solver.OPEN).abs().median()), .25)

    def test_where_the_world_begins_and_which_way_it_faces_changes_nothing(self):
        path = going(self.n)
        film, spin, shift = Film(*self.motion, path), rotation(130.), np.array([5., 0, -3])
        away = path.copy()
        away[:, :3], away[:, 3:6] = path[:, :3]@spin.T+shift, path[:, 3:6]@spin.T+shift
        note = dict(kind="facing", frame=4, pelvis=20, chest=25)
        here, there = (self.fit(self.shot(film, row, [note])) for row in (path, away))
        np.testing.assert_allclose((there.way-here.way-130+180) % 360-180, 0, atol=.01)
        np.testing.assert_allclose(there.hidden, here.hidden, atol=1e-5)
        np.testing.assert_allclose(there.p, here.p@spin.T.astype(np.float32)+shift, atol=2e-5)
        np.testing.assert_allclose(there.q, here.q, atol=1e-2)
        there.q = here.q.clone()
        a, b = (fit.terms(fit.p, fit.root, fit.q, fit.camera, fit.size)[0] for fit in (here, there))
        for key in a:
            self.assertAlmostEqual(float(a[key])/max(float(a[key]), 1), float(b[key])/max(float(a[key]), 1), 2, key)
        for key, off in (("marks", .05), ("nearer", 1e-3), ("faces", .05)):
            np.testing.assert_allclose(follow.drawn(here)[key], follow.drawn(there)[key], atol=off)
        for fit in (here, there):
            fit.search(("arm",), 30)
        np.testing.assert_allclose(there.miss()[:, 13:17], here.miss()[:, 13:17], atol=.03)

    def test_who_stands_does_not_walk_because_the_camera_does(self):
        r, p = (np.repeat(v[:1], self.n, 0) for v in self.motion)
        path = going(self.n)
        film = Film(r, p, path, outline=False)
        still, known = self.fit(self.shot(film), dict(CAMERA, height=1.3, pitch=-3.5)), self.fit(self.shot(film, path))
        self.assertGreater(float(np.ptp(still.p[:, 0].numpy())), .2)             # What the solver makes of it without the path.
        self.assertLess(float(np.ptp(known.p.numpy(), axis=0).max()), .12)
        self.assertLess(float((known.p-solver.tensor(p)).abs().max()), .15)
        turned = np.degrees(np.arctan2(r[0, 0, 0, 2], r[0, 0, 2, 2]))
        self.assertLess(float((known.way[:, 0]-turned).abs().max()), 15)
        # A note says how somebody faces as the picture shows it, also where the camera has turned.
        told = self.fit(self.shot(film, path, [dict(kind="facing", frame=k, pelvis=90, chest=90) for k in range(self.n)]))
        np.testing.assert_allclose(told.way[:, 0].numpy()-told.frame_yaw, 90, atol=6)
        self.assertGreater(float(np.ptp(told.frame_yaw)), 19)

    def test_the_metres_of_the_reader_lie_as_tilted_as_the_picture(self):
        """Its idea of the body turns with the picture. Taken as upright, somebody who stands began up to a metre too low and faced another way."""
        for roll in (0., 25., -40., 120., 180.):
            path = going(self.n)
            path[:, 6] = roll+np.linspace(0, 4, self.n)
            film = Film(*self.motion, path, tilted=True)
            fits = [self.fit(self.shot(film, path))]
            if abs(roll) <= 45:                                                  # What cameras takes.
                camera = dict(CAMERA, pitch=-20., roll=roll, height=2.3)
                fits.append(self.fit(self.shot(Film(*self.motion, camera, tilted=True)), camera))
                shot = self.shot(Film(*self.motion, camera, tilted=True))
                shot.roll = roll
                start, spread = solver.camera_start(shot, dict(roll=roll))
                self.assertEqual((start[2], spread[2]), (roll, 0.))
                # Given in an earlier round and not named now, it may move a little, and every start begins there.
                self.assertEqual([row[2] for row in solver.camera_start(shot, {})], [roll, 1.5])
                self.assertLess(abs(start[1]+20), 8, roll)
                self.assertLess(max(abs(start[3]-2.3), abs(start[4]-CAMERA["distance"])), .55, (roll, start))
                # The report looks at the answer with all of the camera loose, and has to read the pictures as the fit did.
                given = fits[-1]
                report = solver.Fit(given.shot, tuple(camera.values()), (1e6,)*5)
                np.testing.assert_array_equal(report.reads, given.reads)
                np.testing.assert_array_equal(report.way, given.way)
                # A roll that nobody gave, however large it has become over the rounds, turns nothing.
                free = copy.copy(given.shot)
                free.roll = None
                np.testing.assert_allclose(solver.Fit(free, tuple(camera.values()), (1.5,)*5).reads, free.points[..., 4:7], equal_nan=True)
            for fit in fits:
                with self.subTest(roll=roll, path=fit.rooms is not None):
                    self.assertLess(float((fit.p-solver.tensor(self.motion[1])).abs().max()), .2)
                    self.assertLess(float((fit.way-25+180).remainder(360).sub(180).abs().max()), 15)
                    self.assertLess(float(fit.root[:, 1].abs().max()), 6)
                    self.assertFalse(fit.changed.any())
                    # And so do the depths that the fit goes by, and those that the report compares.
                    deep = fit.own(solver.tensor(film.marks if fit.rooms is not None else Film(*self.motion, camera).marks))[..., 2].numpy()
                    read = fit.depth_hint(fit.camera).numpy()
                    np.testing.assert_allclose((read-read[:, 23:25].mean(1, keepdims=True))[:, 11:29], .85*(deep-deep[:, 23:25].mean(1, keepdims=True))[:, 11:29], atol=.16)

    def test_all_rounds_go_with_a_path_and_leave_it_alone(self):
        path = going(self.n)
        film = Film(*self.motion, path)
        shot = self.shot(film, path)
        fit = self.fit(shot)
        before = fit.camera.clone()
        fit.run(60, size=True)
        fit.search(rounds=40)
        for _ in range(3):
            fit.stand()
            fit.bridge()
            fit.run(80, rate=.6)
        self.assertTrue(torch.equal(fit.camera, before))
        self.assertLess(float(np.nanmedian(fit.miss())), .06)
        body = pose_tracks(*follow.joint_turns(solver.Answer(0, self.n, p=fit.p, root=fit.root, q=fit.q, camera=fit.five(), proportions=np.ones(5), contact=fit.contact,
                                                             grip=np.zeros((0, 2, 16)))), SK, 30)["posed_joints"]
        off = np.linalg.norm(body-film.tracks["posed_joints"], axis=-1)[:, [NAMES.index(name) for name in JOINTS]]
        self.assertLess(np.median(off), .08)                                     # Places in the world, not against the pelvis.
        self.assertEqual(solver.camera_start(shot, {})[1], (0.,)*5)


def rows_of(path, frames=None):
    """A path as the rows of lens.json."""
    return [dict(frame=int(k), eye=row[:3].round(5).tolist(), look=row[3:6].round(5).tolist(), roll=round(float(row[6]), 4), fov=round(float(row[7]), 4))
            for k, row in zip(range(len(path)) if frames is None else frames, path)]


def beside(film, whole, corner, size):
    """The same film, read from a part of the picture. The film itself fills the left part of `whole`."""
    film = copy.deepcopy(film)
    film.points[..., :2] -= corner
    return film, dict(size=np.array(size), picture=np.array(whole), crop=np.array([*corner, *size]))


class SameRoomTests(unittest.TestCase):
    """Two people of one film, copied one after the other. The second one takes the camera of the first, and may be read from another part of the picture."""

    n, whole = 12, (1280, 854)

    def row(self, at, part):
        """The camera of the whole picture stands. at: metres to the side. Gives the film as it was read from this part, or from the whole picture."""
        r, p = authored(self.n, [dict(frame=0, pelvis=dict(yawDegrees=25), leftFoot=dict(position=[.12, 0, 0]), rightFoot=dict(position=[-.1, 0, .02]))])
        film = Film(r, p+[at, 0, 0], outline=False)
        film.points[..., 0] += (self.whole[0]-SIZE[0])/2                         # made for a narrow picture
        if part is None:
            return film, dict(size=np.array(self.whole), picture=np.array(self.whole), crop=np.array([0, 0, *self.whole])), p+[at, 0, 0]
        return *beside(film, self.whole, part[:2], part[2:]), p+[at, 0, 0]

    def fit(self, film, more, path, views=None):
        with tempfile.TemporaryDirectory() as tmp:
            readings = follow.load(film.save(Path(tmp)/"a.npz", **more))
            name = Path(tmp)/"path.json"
            name.write_text(json.dumps(rows_of(path)), "utf8")
            drawn = Path(tmp)/"drawn.npz"
            np.savez(drawn, size=np.array(SIZE), readings="x", **({} if views is None else dict(picture=np.array(self.whole), views=np.array(views, float))))
            with patch.object(plugin, "source", lambda file, *a: drawn if file.endswith("npz") else name if "lens" in file else self.fail(file)), \
                    patch.object(follow, "path_file", lambda file, real=follow.path_file: real("inbox/lens.txt")):
                told, seen = ("", None) if views is None else follow.seen_from("inbox/lens.json", readings, "")
                paths, _ = follow.given_path("inbox/lens.json", readings["shots"], seen)
            shot = follow.cut_out(readings, 0, (), paths[0])
        return solver.Fit(shot, *solver.camera_start(shot, {}))

    def test_a_part_of_the_picture_and_the_whole_one_are_the_same_room(self):
        path = standing(self.n)                                                  # The height of the picture is the same, so is the angle of view.
        entire = [640, 427, 854]                                                 # The middle and the height of the whole picture.
        a, more, true = self.row(-.945, None)
        here = self.fit(a, more, path, [entire])
        self.assertLess(float((here.p-solver.tensor(true)).abs().max()), .15)
        film, more, true = self.row(.945, None)
        one = self.fit(film, more, path, [entire])
        self.assertAlmostEqual(float((one.p-here.p)[:, 0].mean()), 1.89, delta=.1)
        for part in ([500, 0, 620, 854], [560, 60, 500, 760], [560, 300, 400, 500]):
            film, more, _ = self.row(.945, part)
            other = self.fit(film, more, path, [entire])
            with self.subTest(part):
                # The pixels are the same ones, only counted from another corner.
                np.testing.assert_allclose(other.p, one.p, atol=1e-4)
                np.testing.assert_allclose(other.way, one.way, atol=1e-3)
                (a, *_), (b, *_) = (fit.terms(fit.p, fit.root, fit.q, fit.camera, fit.size) for fit in (one, other))
                for key in a:
                    self.assertAlmostEqual(float(a[key])/max(float(a[key]), 1), float(b[key])/max(float(a[key]), 1), 3, key)
                np.testing.assert_allclose(follow.drawn(other)["marks"]+part[:2], follow.drawn(one)["marks"], atol=.05)
                np.testing.assert_allclose(other.miss(), one.miss(), atol=1e-4)
                # Without a word about the part the person stood aside, or was refused.
                self.assertGreater(float((self.fit(film, more, path).p-one.p).abs().max()), .05)

    def test_the_outline_lies_on_the_part_that_was_read(self):
        """The mask has the corners of what was read, wherever the middle of the camera is."""
        r, p = authored(self.n, [dict(frame=0)])
        film, costs = Film(r, p), []                                             # A mask of 480 x 854 about the person.
        with tempfile.TemporaryDirectory() as tmp:
            readings = follow.load(film.save(Path(tmp)/"a.npz", picture=np.array(self.whole), crop=np.array([400, 0, *SIZE])))
        for more in ([], [240., 427., 854.]):
            path = np.concatenate([standing(self.n), np.tile(more, (self.n, 1))], 1)
            shot = follow.cut_out(readings, 0, (), path)
            fit = solver.Fit(shot, *solver.camera_start(shot, {}))
            fit.p = solver.tensor(p)
            costs.append(float(fit.terms(fit.p, fit.root, fit.q, fit.camera, fit.size)[0]["outline"]))
        self.assertAlmostEqual(*costs, 4)
        moved = path.copy()
        moved[:, 8] += 60                                                        # The camera looks past the person, whom the mask shows in the middle.
        shot = follow.cut_out(readings, 0, (), moved)
        fit = solver.Fit(shot, *solver.camera_start(shot, {}))
        start = fit.p.clone()
        self.assertAlmostEqual(float(start[:, 0].mean()), -60/CAMERA["focalPixels"]*CAMERA["distance"], delta=.08)
        self.assertLess(float(fit.terms(fit.p, fit.root, fit.q, fit.camera, fit.size)[0]["outline"]), 2*costs[0]+1)


class GivenPathTests(unittest.TestCase):
    """cameraPath from the request to the files, with a solver that hands back what it got. No fit."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.home = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (cls.home/sub).mkdir()
        for module in (plugin, engine):
            cls.enterClassContext(patch.object(module, "HOME", cls.home))
        film = Film(*authored(4, [dict(frame=0)]), outline=False)
        # Three shots of 5, 4 and 6 frames, and a shake that the reader took out.
        cls.edges, cls.count = [(0, 5), (5, 9), (9, 15)], 15
        steady = np.tile(np.eye(3), (15, 1, 1))
        steady[:, 0, 2] = np.sin(np.arange(15))*6
        film.save(cls.home/"inbox/readings.npz", count=15, frames=np.arange(15.), cuts=np.array([5, 9]), steady=steady, points=np.repeat(film.points[:, :1], 15, 1).astype(np.float32))
        cls.path = np.concatenate([going(5), going(4)+[3, 0, 0, 3, 0, 0, 0, 0], going(6)+[0, .5, 0, 0, .5, 0, 0, 0]])
        cls.path[9:, 7] = np.linspace(58.6, 40, 6)                               # A zoom.
        cls.write("inbox/path.json", rows_of(cls.path))
        cls.number = 0

    @classmethod
    def write(cls, name, value):
        (cls.home/name).parent.mkdir(parents=True, exist_ok=True)
        (cls.home/name).write_text(value if isinstance(value, str) else json.dumps(value), "utf8")
        return name

    def run_it(self, **args):
        """One job through the worker. The solver puts everybody a little aside of the zero of the world and says what it was given."""
        type(self).number += 1
        name = f"{self.number:032x}"
        job, asked = self.home/"jobs"/name, []

        def solve(shot, known, **kw):
            n = shot.count
            asked.append((shot.number, known, kw["before"] is not None, kw["starts"]))
            self.shots = {**getattr(self, "shots", {}), shot.number: shot}
            p, root = np.tile([.4, .93, -.2], (n, 1))+np.arange(n)[:, None]*[.01, 0, 0], np.tile([30.+shot.number, 0, 0], (n, 1))
            return None, solver.Answer(shot.start, shot.end, {}, shot.path, p=p, root=root, q=solver.USUAL.repeat(n, 1), camera=list(CAMERA.values()), proportions=np.ones(5),
                                       contact=np.zeros((n, 2, 3)), grip=np.zeros((0, 2, 16)))
        job.mkdir()
        plugin.save(job/"request.json", dict(name="motion_follow", args=dict(dict(source="inbox/readings.npz"), **args), expectedSources={}))
        plugin.save(job/"status.json", dict(id=name, state="running", stage="queued"))
        with patch.object(solver, "solve", solve), redirect_stderr(io.StringIO()):
            engine.work(job)
        status = plugin.read(job/"status.json")
        if status["state"] != "done":
            raise ValueError(f"{status.get('error')} {status}")
        lens = json.loads((job/"lens.json").read_text("utf8"))
        return SimpleNamespace(id=name, job=job, asked=asked, status=status, result=status["result"], link=status["rlink"], lens=lens, data=engine.arrays(job/"motion.npz"))

    def answers(self, done):
        return follow.load_answers(done.job/"solution.npz", link.sha256(self.home/"inbox/readings.npz"), self.edges)

    def test_a_shot_with_a_path_stays_where_the_path_puts_it(self):
        done = self.run_it(cameraPath="inbox/path.json", effort="draft")
        self.assertEqual(done.asked, [(k, {}, False, 1) for k in range(3)])
        for k, (start, end) in enumerate(self.edges):
            np.testing.assert_allclose(self.shots[k].path, self.path[start:end], atol=1e-4)
            # The shake is in the path, so it is not taken out of the pictures too.
            np.testing.assert_array_equal(self.shots[k].steady, np.tile(np.eye(3), (end-start, 1, 1)))
        self.assertEqual(done.lens, rows_of(self.path))
        # Nobody was moved or turned at a cut.
        want = np.concatenate([np.tile([.4, .93, -.2], (end-start, 1))+np.arange(end-start)[:, None]*[.01, 0, 0] for start, end in self.edges])
        np.testing.assert_allclose(done.data["root_positions"], want, atol=1e-5)
        turned = done.data["local_rot_mats"][:, 0]
        np.testing.assert_allclose(np.degrees(np.arctan2(turned[:, 0, 2], turned[:, 2, 2])), np.repeat([30, 31, 32], [5, 4, 6]), atol=.01)
        self.assertIn("The shots [0, 1, 2] have the camera of cameraPath", done.result["note"])
        # The receipt names the file, and programs find which shots have a path. A camera that is known is not warned of.
        self.assertEqual(done.link["sources"], ["inbox/readings.npz", "inbox/path.json"])
        self.assertEqual([row.get("cameraPath") for row in done.link["film"]["shots"]], [True]*3)
        self.assertFalse([row for row in done.result["look"] if row["kind"] == "camera"])
        self.assertGreater(done.link["film"]["shots"][0]["cameraDegrees"], 5)
        Draft202012Validator(json.loads((Path(__file__).parents[1]/"docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))).validate(done.link)

    def test_a_request_without_a_path_is_what_it_was(self):
        done = self.run_it(effort="draft")
        self.assertEqual([set(json.loads(str(row))) for row in engine.arrays(done.job/"solution.npz")["asked"]], [{"camera", "proportions", "notes"}]*3)
        self.assertNotIn("path", engine.arrays(done.job/"solution.npz"))
        self.assertFalse([row for row in done.link["film"]["shots"] if "cameraPath" in row] or "cameraPath" in done.result["note"])
        self.assertNotEqual(float(np.abs(self.shots[0].steady-np.eye(3)).max()), 0.)
        np.testing.assert_allclose(done.data["root_positions"][5, [0, 2]], [.45, -.2], atol=1e-4)                   # It goes on at the cut.
        again = self.run_it(effort="draft", previous=f"jobs/{done.id}/solution.npz")
        self.assertEqual(again.asked, [])
        self.assertEqual(again.lens, done.lens)
        for key in ("root_positions", "local_rot_mats", "posed_joints"):
            np.testing.assert_array_equal(again.data[key], done.data[key])
        self.assertEqual(again.result["look"], done.result["look"])

    def test_a_second_round_fits_only_the_shots_whose_camera_is_new(self):
        first = self.run_it(cameraPath="inbox/path.json", effort="draft")
        previous = f"jobs/{first.id}/solution.npz"
        # The same path from another file, here the one that the first job wrote, is the same request.
        same = self.run_it(cameraPath=f"jobs/{first.id}/lens.json", effort="draft", previous=previous)
        self.assertEqual((same.asked, same.lens), ([], first.lens))
        np.testing.assert_array_equal(same.data["root_positions"], first.data["root_positions"])
        other = self.path.copy()
        other[5:9, [1, 4]] += .1
        self.write("inbox/other.json", rows_of(other))
        note = dict(kind="hand", startFrame=10, endFrame=12, side="left", place="belt")
        # An answer in the world of another camera is no start, one in the same is.
        self.assertEqual(self.run_it(cameraPath="inbox/other.json", effort="draft", previous=previous, notes=[note]).asked, [(1, {}, False, 1), (2, {}, True, 1)])
        part = self.run_it(cameraPath="inbox/other.json", previous=previous, shots=[1])
        self.assertEqual((part.asked, part.result["notFitted"]), ([(1, {}, False, 2)], [0, 2]))
        self.assertEqual(part.lens, rows_of(other))
        # Taken over without the file: the answer brings its path along.
        kept = self.run_it(effort="draft", previous=previous, shots=[0])
        self.assertEqual((kept.asked, kept.lens[5:]), ([(0, {}, False, 1)], first.lens[5:]))
        self.assertEqual([row.get("cameraPath") for row in kept.link["film"]["shots"]], [None, True, True])
        # A path for one shot of a film that has an answer: the others stay.
        plain = self.run_it(effort="draft")
        self.write("inbox/one.json", rows_of(self.path[5:9], range(5, 9)))
        one = self.run_it(effort="draft", previous=f"jobs/{plain.id}/solution.npz", cameraPath="inbox/one.json", cameras=[dict(pitch=3)], shots=[1])
        self.assertEqual((one.asked, one.lens[5:9]), ([(1, {}, False, 1)], rows_of(self.path[5:9], range(5, 9))))
        # They also take part in the next round, still without.
        more = self.run_it(effort="draft", previous=f"jobs/{one.id}/solution.npz", cameraPath="inbox/one.json", cameras=[dict(pitch=3)], notes=[note])
        self.assertEqual((more.asked, more.lens[5:9]), ([(0, dict(pitch=3), True, 1), (2, dict(pitch=3), True, 1)], one.lens[5:9]))

    def test_a_roll_that_was_given_stays_with_the_shot(self):
        """Later rounds start from the camera of the first one, so the pictures have to be read as tilted as there, also if nobody names the roll again."""
        rolls = lambda: [self.shots[k].roll for k in range(3)]  # noqa: E731
        note = lambda place: [dict(kind="hand", startFrame=1, endFrame=3, side="left", place=place)]  # noqa: E731
        first = self.run_it(cameras=[dict(shot=0, roll=9.), dict(shot=1, roll=-40.)], effort="draft")
        self.assertEqual(rolls(), [9., -40., None])
        second = self.run_it(previous=f"jobs/{first.id}/solution.npz", notes=note("belt"), shots=[0, 1], effort="draft")
        self.assertEqual((rolls(), [row[1] for row in second.asked]), ([9., -40., None], [{}, {}]))
        third = self.run_it(previous=f"jobs/{second.id}/solution.npz", notes=note("body"), cameras=[dict(shot=1, roll=0.)], effort="draft")
        self.assertEqual((rolls(), [row[0] for row in third.asked]), ([9., 0., None], [0, 1]))
        self.assertNotIn("roll", third.result["shots"][0])
        # Fitted without one, it has none, however tilted the answer is.
        plain = self.run_it(effort="draft")
        self.run_it(previous=f"jobs/{plain.id}/solution.npz", notes=note("belt"), effort="draft")
        self.assertEqual(rolls(), [None]*3)

    def test_a_round_that_forgets_the_path_is_told(self):
        first, note = self.run_it(cameraPath="inbox/path.json", effort="draft"), dict(kind="hand", startFrame=10, endFrame=12, side="left", place="belt")
        self.assertIn("fit again with previous=jobs/<id>/solution.npz and cameraPath=inbox/path.json", first.result["note"])
        previous = f"jobs/{first.id}/solution.npz"
        lost = self.run_it(previous=previous, notes=[note], effort="draft")
        self.assertEqual([row[0] for row in lost.asked], [0, 1, 2])
        self.assertTrue(lost.result["note"].startswith("The shots [0, 1, 2] had a camera path in previous, and this request has no cameraPath: "), lost.result["note"])
        self.assertIn("fit again with previous=jobs/<id>/solution.npz.", lost.result["note"])            # Now there is none any more.
        kept = self.run_it(cameraPath="inbox/path.json", previous=previous, notes=[note], effort="draft")
        self.assertEqual(([row[0] for row in kept.asked], "had a camera path" in kept.result["note"]), ([2], False))
        # Some shots still have theirs, though nobody named the file again.
        part = self.run_it(previous=previous, shots=[0], effort="draft").result["note"]
        self.assertIn("The shots [0] had a camera path in previous", part)
        self.assertIn("solution.npz and the cameraPath of the earlier request", part)

    def test_a_path_of_another_part_of_the_picture_is_refused_or_told(self):
        """The whole picture is 480 wide. Read from x = 160 on, its middle is another one, and the person would stand aside without a word."""
        with np.load(self.home/"inbox/readings.npz") as data:
            whole = {key: data[key] for key in data.files}
        points = whole["points"].copy()
        points[..., 0] -= 160
        np.savez(self.home/"inbox/part.npz", **{**whole, "points": points, "size": np.array([320, 854]), "picture": np.array(SIZE), "crop": np.array([160, 0, 320, 854])})
        of_whole = self.run_it(cameraPath="inbox/path.json", effort="draft")
        # These readings do not say what they are a part of.
        with self.assertRaisesRegex(ValueError, "belongs to a picture of 480 x 854 pixels, and these readings to one of 320 x 854. Nothing says where that part lies. If its film was read by reader "
                                    "0.3.6 or later, send .* If not, read that film again and fit it anew, without previous"):
            self.run_it(source="inbox/part.npz", cameraPath=f"jobs/{of_whole.id}/lens.json", effort="draft")
        # Nobody can tell which part a file of somebody else means.
        part, words = self.run_it(source="inbox/part.npz", cameraPath="inbox/path.json", effort="draft"), "These readings are only a part of the picture, 320 x 854 pixels from x 160, y 0 on"
        self.assertIn(words, part.result["note"])
        self.assertNotIn("beside that of the whole picture", part.result["note"])                                    # That would be a guess.
        # A job of the same readings meant the same part, and the whole picture is no part.
        own = self.run_it(source="inbox/part.npz", cameraPath=f"jobs/{part.id}/lens.json", effort="draft")
        self.assertNotIn(words, own.result["note"]+of_whole.result["note"])
        self.assertNotIn("another part of the picture", own.result["note"])
        # Another part of the same size: the job of that path says where its own one lies, so this person comes into the same room.
        np.savez(self.home/"inbox/beside.npz", **{**whole, "points": points, "size": np.array([320, 854]), "picture": np.array(SIZE), "crop": np.array([100, 0, 320, 854])})
        moved = self.run_it(source="inbox/beside.npz", cameraPath=f"jobs/{part.id}/lens.json", effort="draft")
        self.assertIn("made for another part of the picture than the one that was read here. That is taken into account", moved.result["note"])
        self.assertNotIn(words[:40], moved.result["note"])
        self.assertEqual(moved.lens, part.lens)                                  # One camera for both.
        np.testing.assert_allclose(self.shots[0].path[0, 8:], [160+160-100, 427, 854])
        with np.load(moved.job/"drawn.npz") as drawn:
            np.testing.assert_allclose(drawn["views"], [[320, 427, 854]]*3)
        # Whoever cannot read views goes by size: it is that of the part only where the cameras mean the part.
        sized = lambda done: np.load(done.job/"drawn.npz")["size"].tolist()  # noqa: E731
        self.assertEqual((sized(part), sized(moved)), ([320, 854], [0, 0]))
        np.savez(self.home/"inbox/unknown.npz", **{**whole, "points": points, "size": np.array([320, 854])})
        with self.assertRaisesRegex(ValueError, "do not say how large the whole picture of the film is, and cameraPath is for another part than its own job read"):
            self.run_it(source="inbox/unknown.npz", cameraPath=f"jobs/{moved.id}/lens.json", effort="draft")
        # As large as the part of the other job, and nobody knows whether it is that one.
        same = self.run_it(source="inbox/unknown.npz", cameraPath=f"jobs/{part.id}/lens.json", effort="draft")
        self.assertIn("do not say how large the whole picture of the film is, and cameraPath is for a part of it. If that is not the same part", same.result["note"])
        # A job of an engine that did not write views is told how to get them.
        with np.load(part.job/"drawn.npz") as drawn:
            older = {key: drawn[key] for key in drawn.files if key not in ("picture", "views")}
        name = "c"*32
        self.write(f"jobs/{name}/lens.json", part.lens)
        self.write(f"jobs/{name}/follow.json", (part.job/"follow.json").read_text("utf8"))
        np.savez(self.home/"jobs"/name/"drawn.npz", **dict(older, size=np.array([200, 854])))
        with self.assertRaisesRegex(ValueError, "send that motion_follow again with previous=jobs/<its id>/solution.npz and without shots: nothing is fitted again"):
            self.run_it(source="inbox/beside.npz", cameraPath=f"jobs/{name}/lens.json", effort="draft")
        # The first person was read from a part beside the middle of the picture, and so was the second: the same camera, and still not a true distance. Who is alone has none.
        self.assertNotIn("beside that of the whole picture", own.result["note"])
        self.assertIn("80 pixels beside that of the whole picture", moved.result["note"])
        plain = self.run_it(source="inbox/beside.npz", effort="draft")
        self.assertNotIn("beside that of the whole picture", plain.result["note"])
        for rows in (np.zeros((0, 3)), np.zeros((1, 3))+100):
            np.savez(self.home/"jobs"/name/"drawn.npz", **older, picture=np.array(SIZE), views=rows)
            with self.assertRaisesRegex(ValueError, f"drawn.npz beside it tells of {len(rows)} shots"):
                self.run_it(source="inbox/beside.npz", cameraPath=f"jobs/{name}/lens.json", effort="draft")
        # A next round finds the same camera in its answer, and a third person can come in through the second one.
        again = self.run_it(source="inbox/beside.npz", previous=f"jobs/{moved.id}/solution.npz", cameraPath=f"jobs/{part.id}/lens.json", effort="draft")
        self.assertEqual((again.asked, again.lens), ([], part.lens))
        self.assertIn("80 pixels beside that of the whole picture", again.result["note"])                       # The inherited camera still has that offset.
        third = self.run_it(source="inbox/part.npz", cameraPath=f"jobs/{moved.id}/lens.json", effort="draft")
        self.assertEqual((self.shots[0].path.shape[1], third.lens), (8, part.lens))
        # Two files of a job without the third one: it had three shots, and nothing says which frames they are. A path that fits by chance would be worse than none.
        np.savez(self.home/"inbox/entire.npz", **{**whole, "picture": np.array(SIZE)})
        entire = self.run_it(source="inbox/entire.npz", cameraPath="inbox/path.json", effort="draft")
        self.write("jobs/"+"e"*32+"/lens.json", entire.lens)
        (self.home/"jobs"/("e"*32)/"drawn.npz").write_bytes((entire.job/"drawn.npz").read_bytes())
        with self.assertRaisesRegex(ValueError, "tells of 3 shots and there is no follow.json"):
            self.run_it(source="inbox/entire.npz", cameraPath="jobs/"+"e"*32+"/lens.json", effort="draft")
        # Without the path one shot is fitted anew, with a camera of its own: each shot says what its camera means.
        mixed = self.run_it(source="inbox/beside.npz", previous=f"jobs/{moved.id}/solution.npz", shots=[1], effort="draft")
        with np.load(mixed.job/"drawn.npz") as drawn:
            np.testing.assert_allclose(drawn["views"], [[320, 427, 854], [260, 427, 854], [320, 427, 854]])
        np.savez(self.home/"inbox/larger.npz", **{**whole, "points": points, "size": np.array([320, 854]), "picture": np.array([960, 1708]), "crop": np.array([100, 0, 320, 854])})
        with self.assertRaisesRegex(ValueError, "belongs to a film of 480 x 854 pixels, and these readings to one of 960 x 1708"):
            self.run_it(source="inbox/larger.npz", cameraPath=f"jobs/{part.id}/lens.json", effort="draft")
        # Readers before 0.3.6 say where their part begins, and not how large the whole picture is.
        np.savez(self.home/"inbox/older.npz", **{**whole, "points": points, "size": np.array([320, 854]), "crop": np.array([160, 0, 320, 854])})
        self.assertIn(words, self.run_it(source="inbox/older.npz", cameraPath="inbox/path.json", effort="draft").result["note"])
        self.assertIn("the middle of the part that was read", follow.PROPERTIES["cameraPath"]["description"])

    def test_an_angle_of_view_in_radians_is_refused(self):
        rows = [dict(row, fov=round(math.radians(row["fov"]), 4)) for row in rows_of(self.path)]
        with self.assertRaisesRegex(ValueError, "row 0 is not right at fov, which is in degrees, 5 to 170"):
            follow.given_path(self.write("inbox/radians.json", rows), self.edges)
        self.assertEqual(len(follow.given_path(self.write("inbox/long.json", [dict(row, fov=5) for row in rows]), self.edges)[0]), 3)

    def test_a_lens_file_counts_the_frames_of_its_own_take(self):
        plain = self.run_it(cameraPath="inbox/path.json", effort="draft", shots=[0, 2])
        self.assertEqual([row["frame"] for row in plain.lens], list(range(11)))
        paths, without = follow.given_path(f"jobs/{plain.id}/lens.json", self.edges)
        self.assertEqual((sorted(paths), list(without)), ([0, 2], [1]))
        np.testing.assert_allclose(paths[2], self.path[9:], atol=1e-4)
        with self.assertRaisesRegex(ValueError, r"cameraPath has no camera for shot 1 \(frames 5 to 8\). A shot that is fitted needs its whole camera there. Leave the shot out with shots"):
            self.run_it(cameraPath=f"jobs/{plain.id}/lens.json")
        self.assertEqual(self.run_it(cameraPath=f"jobs/{plain.id}/lens.json", shots=[2]).lens, rows_of(self.path[9:]))
        # Somebody else was read with other cuts: a part of a shot fits, two shots in one do not.
        paths, without = follow.given_path(f"jobs/{plain.id}/lens.json", [(0, 2), (2, 5), (5, 10), (10, 15)])
        self.assertEqual((sorted(paths), without), ([0, 1, 3], {2: "cameraPath has no camera for 4 of the 5 frames of shot 2 (frames 5 to 9), the first of them is frame 5"}))
        whole = self.run_it(cameraPath="inbox/path.json", effort="draft")
        self.assertIn("has a cut before frame 5, inside of shot 0", follow.given_path(f"jobs/{whole.id}/lens.json", [(0, 15)])[1][0])
        with self.assertRaisesRegex(ValueError, "goes to frame 14, and these readings have 12 frames. Both have to count from the same moment"):
            follow.given_path(f"jobs/{plain.id}/lens.json", [(0, 5), (5, 12)])

    def test_a_lens_file_of_an_older_engine_is_refused_with_the_way_out(self):
        done = self.run_it(cameraPath="inbox/path.json", effort="draft")
        report = json.loads((done.job/"follow.json").read_text("utf8"))
        self.write("jobs/"+"d"*32+"/lens.json", done.lens)
        self.write("jobs/"+"d"*32+"/follow.json", {key: value for key, value in report.items() if key != "film"})
        with self.assertRaisesRegex(ValueError, "written by an engine before 2.3, and in it the camera turns only half as far.*previous=jobs/<its id>/solution.npz and without shots: nothing is fitted again"):
            self.run_it(cameraPath="jobs/"+"d"*32+"/lens.json")
        # Sent again with previous, the job writes both files anew without a fit.
        plain = self.run_it(effort="draft")
        old = json.loads((plain.job/"follow.json").read_text("utf8"))
        (plain.job/"follow.json").write_text(json.dumps({key: value for key, value in old.items() if key != "film"}), "utf8")
        with self.assertRaisesRegex(ValueError, "before 2.3"):
            follow.given_path(f"jobs/{plain.id}/lens.json", self.edges)
        again = self.run_it(effort="draft", previous=f"jobs/{plain.id}/solution.npz")
        self.assertEqual((again.asked, sorted(follow.given_path(f"jobs/{again.id}/lens.json", self.edges)[0])), ([], [0, 1, 2]))

    def test_a_path_that_does_not_fit_is_refused_in_plain_words(self):
        good, name = rows_of(self.path), "inbox/bad.json"

        def changed(k, **more):
            return [dict(row, **more) if i == k else row for i, row in enumerate(good)]
        for value, words in (
                ("no json", "it cannot be read as JSON"), ("[1e999]", "row 0 is not right"), ("[NaN]", "cannot be read as JSON"), ({}, "it is no list of rows"), ([], "it is no list of rows"),
                (changed(3, eye=[0, 1]), "row 3 is not right at eye"), (changed(3, fov="50"), "row 3 is not right at fov"), (changed(3, focal=50), "row 3 is not right"),
                ([{k: v for k, v in row.items() if k != "roll"} for row in good], "row 0 is not right"), (changed(3, frame=2), "its frames have to rise"),
                (changed(3, look=good[3]["eye"]), "look lies on the eye"), (changed(3, look=[good[3]["eye"][0], 0, good[3]["eye"][2]]), "by more than 80 degrees"),
                (good+[dict(good[-1], frame=15)], "goes to frame 15, and these readings have 15 frames")):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                follow.given_path(self.write(name, value), self.edges)
        for value, shot, words in (
                (good[:7], 1, "no camera for 2 of the 4 frames of shot 1 .frames 5 to 8., the first of them is frame 7"), (good[:5], 2, "no camera for shot 2 .frames 9 to 14."),
                (changed(11, eye=[9, 1, 9]), 2, "has a cut before frame 11, inside of shot 2"),
                (changed(11, look=(2*np.array(good[11]["eye"])-good[11]["look"]).tolist()), 2, "has a cut before frame 11")):
            with self.subTest(words):
                self.assertRegex(follow.given_path(self.write(name, value), self.edges)[1][shot], words)
        for cameras, words in (([dict(shot=1, pitch=3)], "whole camera of shot 1, and cameras gives values for it too"), ([dict(pitch=3)], "whole camera of every shot, and cameras")):
            with self.assertRaisesRegex(ValueError, words):
                self.run_it(cameraPath="inbox/path.json", cameras=cameras)

    def test_what_is_wrong_with_the_file_itself_is_told_before_there_is_a_job(self):
        """With a film as source it took the minutes of reading before anybody heard of it."""
        good, old = rows_of(self.path), "jobs/"+"e"*32
        report = dict(schema=follow.SCHEMA_ID, shots=[dict(startFrame=0, endFrame=15, takeStart=0)])
        self.write(old+"/lens.json", good)
        self.write(old+"/follow.json", report)
        self.write(old.replace("e", "f")+"/lens.json", good[:9])
        self.write(old.replace("e", "f")+"/follow.json", dict(report, film={}))
        for name, end in (("d", 10**12), ("c", "1e999")):
            self.write(old.replace("e", name)+"/lens.json", good)
            self.write(old.replace("e", name)+"/follow.json", json.dumps(dict(report, film={})).replace("15", str(end)))
        (self.home/"inbox/film.mp4").write_bytes(b"no film")
        before = sorted((self.home/"jobs").iterdir())
        for name, words in (("inbox/nothing.json", "does not exist"), ("inbox/readings.npz", "takes .json"), (self.write("inbox/text.json", "no json"), "cannot be read as JSON"),
                            (self.write("inbox/short.json", [dict(good[0], fov=1.)]), "row 0 is not right at fov"), (old+"/lens.json", "written by an engine before 2.3"),
                            (self.write("inbox/falls.json", good[::-1]), "its frames have to rise"), (old.replace("e", "f")+"/lens.json", "it has 9 rows and the follow.json beside it tells of 15"),
                            (old.replace("e", "d")+"/lens.json", "the follow.json beside it is damaged"), (old.replace("e", "c")+"/lens.json", "the follow.json beside it is damaged")):
            for film in ("inbox/readings.npz", "inbox/film.mp4"):
                with self.subTest(name, source=film), patch("motion_film.installed", lambda: True), patch.object(plugin, "MODELS", True), \
                        self.assertRaisesRegex((ValueError, FileNotFoundError), words):
                    plugin.call("motion_follow", dict(source=film, cameraPath=name))
        self.assertEqual(sorted((self.home/"jobs").iterdir()), before)

    def test_a_damaged_path_in_an_earlier_answer_is_refused(self):
        done = self.run_it(cameraPath="inbox/path.json", effort="draft")
        good, digest = engine.arrays(done.job/"solution.npz"), link.sha256(self.home/"inbox/readings.npz")
        moved, holed = good["path"].copy(), good["path"].copy()
        moved[2, 0] += .01
        holed[2, 0] = np.nan
        for value, words in ((moved, "path of shot 0 is damaged"), (holed, "path of shot 0 is damaged"), (None, "path of shot 0 is damaged"), (good["path"][:9], "path has the shape")):
            np.savez(self.home/"inbox/broken.npz", **{k: v for k, v in dict(good, path=value).items() if v is not None})
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                follow.load_answers(self.home/"inbox/broken.npz", digest, self.edges)
        np.testing.assert_allclose(self.answers(done)[0][2].path, self.path[9:], atol=1e-4)

    def test_a_zoom_is_one_camera_and_not_one_for_every_frame(self):
        import motion_glb
        import motion_take
        done = self.run_it(cameraPath="inbox/path.json", effort="draft")
        films = motion_take.cameras(done.job/"lens.json", 15)
        self.assertEqual([(row["name"], row["start"], len(row["eye"])) for row in films], [("film-1", 0, 5), ("film-2", 5, 4), ("film-3", 9, 6)])
        np.testing.assert_allclose(films[2]["fov"], self.path[9:, 7], atol=1e-4)
        view = json.loads((done.job/"view.json").read_text("utf8"))
        self.assertEqual([row["frame"] for row in view["cameras"][0]["keys"]], list(range(15)))
        take = motion_take.existing(f"jobs/{done.id}/motion.npz")
        self.assertEqual(len(motion_glb.read(motion_glb.build(take))[0]["cameras"]), 3)
        note, = motion_glb.lenses(take)
        self.assertIn("The lens of film-3 changes on the way", note)
        # Without a path the numbers alone tell the cuts, as before.
        plain = self.run_it(effort="draft")
        self.write(f"jobs/{plain.id}/lens.json", done.lens)
        self.assertEqual(len(motion_take.cameras(plain.job/"lens.json", 15)), 8)
        self.assertEqual(motion_glb.lenses(motion_take.existing(f"jobs/{plain.id}/motion.npz")), [])


class PathFitTests(unittest.TestCase):
    """Real fits with a path, one to three minutes each."""

    def shot(self, film, path=None):
        with tempfile.TemporaryDirectory() as tmp:
            return follow.cut_out(follow.load(film.save(Path(tmp)/"readings.npz")), 0, (), path)

    def solved(self, shot, known=None, effort=follow.DRAFT):
        return pose_tracks(*follow.joint_turns(solver.solve(shot, known or {}, starts=1, effort=effort)[1]), SK, 30)["posed_joints"]

    def test_a_camera_that_stands_gives_the_same_as_a_path(self):
        """Each from a start of its own, to the end: 1.5 mm in the mean of all joints, 8 at the worst place. No fit is repeatable to the millimetre there: one whose
        start is moved by a hundredth of a millimetre is 3 off. A draft stops earlier, and there the two were 23 mm apart in the mean."""
        film = Film(*step(27), outline=False, tilted=True)
        off = np.linalg.norm(self.solved(self.shot(film), CAMERA, 1.)-self.solved(self.shot(film, standing(27)), None, 1.), axis=-1)
        self.assertLess(off.mean(), .003, off.max())
        self.assertLess(off.max(), .02)

    def test_a_path_is_hardly_worse_than_a_camera_that_stands(self):
        """Each from a start of its own: with a path the distance has to be found from the size in the picture. One film alone says little: over six kinds of noise
        the camera that goes was 1.05 to 1.21 times as far off as the one that stands, and 1.15 in the mean."""
        motion, off = step(27), {}
        for name, path, known in (("one camera", None, CAMERA), ("stands", standing(27), None), ("goes", going(27), None)):
            films = [Film(*motion, CAMERA if path is None else path, outline=False, tilted=True, seed=seed) for seed in (3, 4, 5)]
            off[name] = np.mean([np.linalg.norm(self.solved(self.shot(film, path), known)-film.tracks["posed_joints"], axis=-1)[:, [NAMES.index(name) for name in JOINTS]].mean() for film in films])
        self.assertLess(off["stands"], min(.02, 1.2*off["one camera"]), off)
        self.assertLess(off["goes"], 1.2*off["stands"], off)


def rotation(degrees):
    """A turn about the vertical."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])


class SideTests(unittest.TestCase):
    """Left and right of a person who turns past the side view, where the two hips are a few pixels apart."""

    def turning(self, first, last, count=31, **more):
        """Somebody in a stride on a turntable."""
        r, p = (np.repeat(v[:1], count, 0) for v in authored(8, [dict(
            frame=0, leftFoot=dict(position=[.12, 0, .17]), rightFoot=dict(position=[-.12, 0, -.17]))]))
        a, spin = np.radians(np.linspace(first, last, count)), np.zeros((count, 3, 3))
        spin[:, 0, 0] = spin[:, 2, 2] = np.cos(a)
        spin[:, 0, 2], spin[:, 2, 0], spin[:, 1, 1] = np.sin(a), -np.sin(a), 1
        r[:, 0] = spin@r[:, 0]
        return Film(r, (spin@p[..., None])[..., 0], outline=False, **more)

    def swaps(self, film):
        with tempfile.TemporaryDirectory() as tmp:
            shot = follow.cut_out(follow.load(film.save(Path(tmp)/"readings.npz")), 0)
        (way, legs, *_), (_, arms, *_) = solver.facing(shot.points, shot.at, CAMERA["pitch"], shot.trunk, [])
        return way, legs, arms

    def test_an_even_turn_past_the_side_swaps_nothing(self):
        for seed in range(6):
            film, a = self.turning(30, 150, noise=3, seed=seed), math.radians(18)
            # The reader's own idea of the body is a little ahead of the picture, as it was in a real film.
            x, z = film.points[..., 4].copy(), film.points[..., 6].copy()
            film.points[..., 4], film.points[..., 6] = x*math.cos(a)-z*math.sin(a), z*math.cos(a)+x*math.sin(a)
            way, legs, arms = self.swaps(film)
            self.assertLess(np.abs(way-np.linspace(30, 150, 31)).max(), 40)
            self.assertEqual((np.argwhere(legs).tolist(), np.argwhere(arms).tolist()), ([], []), seed)

    def test_a_stretch_that_was_read_the_other_way_round_is_changed_back(self):
        for first, last in ((100, 160), (108, 108), (0, 0), (180, 180)):         # The second one is nearly from the side.
            film = self.turning(first, last)
            film.changed([0, 1], slice(8, 16))
            wanted = np.zeros((3, 31), bool)
            wanted[:2, 8:16] = True
            _, legs, arms = self.swaps(film)
            np.testing.assert_array_equal(legs, wanted, str(first))
            np.testing.assert_array_equal(arms, wanted, str(first))

    def test_one_picture_is_changed_only_if_the_legs_come_nearer_to_the_others(self):
        for way in (10, 125):
            film = self.turning(way, way)
            old = film.points[:, 12].copy()
            film.points[:, 12, 23:] = old[:, solver.MIRROR[23:]]                 # Both legs, and only they.
            _, legs, arms = self.swaps(film)
            self.assertEqual((np.flatnonzero(legs.all(0)).tolist(), legs.sum(), arms.sum()), ([12], 3, 0), way)
            film.points[:, 12, 25:] = old[:, 25:]                                # The hips alone: the legs are where they were.
            _, legs, arms = self.swaps(film)
            self.assertEqual((legs.sum(), arms.sum()), (0, 0), way)


class HandTests(unittest.TestCase):
    def test_fingers_are_the_engines_own_and_the_other_hand_is_left_out(self):
        curl = np.array([.4, .3, .5, .6, .5, .4, .7, .6, .3, .5, .4, .3, .6, .7, .5, .2])
        for side, name in enumerate(("left", "right")):
            spec = dict(thumb=curl[:3].tolist(), **{f: curl[3+3*k:6+3*k].tolist() for k, f in enumerate(("index", "middle", "ring", "pinky"))}, spread=.2)
            mine, others = solver.finger_turns(solver.tensor(curl[None]), side)
            theirs = keys.finger_joints(name, spec)
            np.testing.assert_allclose(mine[0].numpy(), theirs[:3], atol=1e-5)
            np.testing.assert_allclose(others[0, 1].numpy(), theirs[10:13], atol=1e-5)
        film = NoteTests.film if hasattr(NoteTests, "film") else Film(*authored(8, [dict(frame=0)]), outline=False)
        points = film.points[0]
        hands = np.tile(points[:, None, [15, 16], :2].transpose(0, 2, 1, 3), (1, 1, 21, 1))
        hands = np.concatenate([hands, np.zeros((8, 2, 21, 1)), np.full((8, 2, 21, 1), .9)], -1)
        hands[3, 0] = hands[3, 1]                                                # The reader gives the right hand twice.
        film = copy.deepcopy(film)
        film.more["hands"] = hands
        fit = NoteTests.fit(film=film)
        self.assertEqual(np.argwhere(~solver.Hands(fit).seen).tolist(), [[3, 0]])


    def test_a_large_palm_stretches_the_arm_towards_the_camera(self):
        low = dict(CAMERA, pitch=0., roll=0., height=1.2, distance=2.2)
        still = dict(leftFoot=dict(position=[.12, 0, 0]), rightFoot=dict(position=[-.12, 0, 0]))
        film = Film(*authored(8, [dict(frame=0, rightHand=dict(position=[-.2, 1.25, .52]), **still)]), camera=low, outline=False)
        # The body reader has no idea of the depth of this arm. All it sees is a wrist beside the shoulder.
        film.points[:, :, 14:23:2, 6] = film.points[:, :, 12:13, 6]
        hand = NAMES.index("RightHand")
        turn, at = (torch.tensor(film.tracks[key][:, hand], dtype=torch.float32) for key in ("global_rot_mats", "posed_joints"))
        # The palm stands upright and faces the camera.
        flat = solver.finger_points(torch.eye(3)[None], torch.zeros(1, 3), solver.OPEN[None], 1)[0]
        own = torch.stack([flat[9]-flat[0], flat[17]-flat[5]], 1)
        own, _ = torch.linalg.qr(torch.cat([own, torch.linalg.cross(own[:, 0], own[:, 1])[:, None]], 1))
        turn = (torch.eye(3)[[1, 0, 2]].T@own.T).expand(8, 3, 3)
        spots = solver.finger_points(turn, at, solver.OPEN.repeat(8, 1), 1).numpy()
        hands = np.full((8, 2, 21, 4), np.nan)
        hands[:, 1] = np.concatenate([seen_by(spots, low)[0], np.zeros((8, 21, 1)), np.full((8, 21, 1), .9)], -1)
        reach = []
        for more in ({}, dict(hands=hands)):
            film.more = more
            with tempfile.TemporaryDirectory() as tmp:
                shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz")), 0)
            fit = solver.Fit(shot, tuple(low.values()), (8., .5, .3, .05, .1))
            fit.run(60)
            fit.search(("arm",), 80)
            fit.run(60)
            with torch.no_grad():
                xyz = solver.pose(fit.p, fit.root, fit.q)[1]
            reach.append(float(xyz[4, solver.ARMS[1][3], 2]-xyz[4, solver.ARMS[1][1], 2]))
        truth = film.tracks["posed_joints"][4, :, 2]
        truth = truth[hand]-truth[NAMES.index("RightArm")]
        self.assertGreater(truth-reach[0], .15)
        self.assertLess(abs(truth-reach[1]), .08, reach)


class ContractTests(unittest.TestCase):
    def test_bad_readings_are_refused_in_plain_words(self):
        film = Film(*authored(8, [dict(frame=0)]), outline=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"readings.npz"
            np.savez(path, local_rot_mats=np.zeros((3, 77, 3, 3)))
            with self.assertRaisesRegex(ValueError, "Not a readings file: schema has to be ruyi.motion.readings.v1. Make one with"):
                follow.load(path)
            for change, text in ((dict(points=film.points[:, :, :20]), "points has the shape"), (dict(frames=film.frames[::-1].astype(float)), "frames have to rise"),
                                 (dict(cuts=np.array([8])), "cuts"), (dict(count=5000), "3 to 3600 are possible"), (dict(fps=0.), "fps has to be 1 to 240"),
                                 (dict(fps=np.array([30., 30.])), "fps has the shape 2, not one number"), (dict(points=np.full((3, 8, 33, 7), "a")), "points has to hold numbers"),
                                 (dict(cuts=np.array([np.nan])), "cuts has numbers that are not finite"), (dict(frames=film.frames[:, None]), "frames has the shape 8 x 1, not 8"),
                                 (dict(frames=np.float64(3)), "frames has the shape of one number"), (dict(size=np.array(["a", "b"])), "size has to hold numbers"),
                                 (dict(points=film.points*1e6), "points lie far outside"), (dict(points=film.points*[1, 1, 1, 1, 99, 99, 99]), "larger than 10 metres"),
                                 (dict(points=np.where(np.arange(7) == 2, np.inf, film.points)), "points has numbers that are not finite"),
                                 (dict(steady=np.zeros((8, 3, 3))), "steady has to hold small changes"), (dict(steady=np.tile(np.diag([1., -1, 1]), (8, 1, 1))), "steady has to"),
                                 (dict(hands=np.full((8, 2, 21, 4), np.inf)), "hands has numbers that are not finite"),
                                 (dict(points=np.repeat(film.points[:1], 13, 0)), "13 passes"),
                                 (dict(outline=np.zeros((8, 9, 9), np.uint8), outline_width=70), "outline has another shape"),
                                 (dict(outline=np.zeros((8, 570, 41), np.uint8), outline_width=321), "outline has 321 x 570 cells, 320 along a side are possible"),
                                 (dict(hands=np.zeros((8, 21, 4))), "hands has the shape")):
                with self.assertRaisesRegex(ValueError, text):
                    follow.load(film.save(path, **change))
            # What unpacks to gigabytes is refused before it is unpacked.
            with patch.object(follow, "MAX_OUTLINE", 8*27*48-1), self.assertRaisesRegex(ValueError, "outline has 10368 cells in all pictures, 10367 are possible"):
                follow.load(film.save(path, size=np.array([1920, 1080]), outline=np.zeros((8, 27, 6), np.uint8), outline_width=48))
            with patch.object(follow, "MAX_NUMBERS", film.points.size-1), self.assertRaisesRegex(ValueError, "points has 5544 numbers, 5543 are possible"):
                follow.load(film.save(path))
            nobody = film.points.copy()
            nobody[:, 4:] = np.nan
            readings = follow.load(film.save(path, points=nobody, cuts=np.array([4])))
            follow.cut_out(readings, 0)
            with self.assertRaisesRegex(ValueError, r"Shot 1 \(frames 4 to 7\) shows a person with shoulders and hips in 0 of its 4 pictures"):
                follow.cut_out(readings, 1)
            with self.assertRaisesRegex(ValueError, "the trunk is 0 pixels long"):
                follow.cut_out(follow.load(film.save(path, points=np.where(np.arange(7) < 2, 200., film.points))), 0)
            path.write_text("no zip file")
            with self.assertRaisesRegex(ValueError, "Not a readings file: it cannot be opened .*Make one with"):
                follow.load(path)
            # Another rate of the readings ends on the 30 frames per second of a take.
            slow = follow.load(film.save(path, fps=24., cuts=np.array([4])))
            self.assertEqual((slow["count"], slow["shots"]), (10, [(0, 5), (5, 10)]))
            np.testing.assert_allclose(slow["frames"], film.frames*1.25)

    def test_the_lens_shakes_as_the_hand_did(self):
        film = Film(*authored(8, [dict(frame=0)]), outline=False, noise=0.)
        f, turns = CAMERA["focalPixels"], np.linspace(-.02, .03, 8)
        lens = np.array([[f, 0, SIZE[0]/2], [0, f, SIZE[1]/2], [0, 0, 1.]])
        steady, shaken = np.zeros((8, 3, 3)), film.points.copy()
        for k, a in enumerate(turns):
            c, s = math.cos(a), math.sin(a)
            way = lens@np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])@np.array([[1, 0, 0], [0, c, -s], [0, s, c]])@np.linalg.inv(lens)
            flat = np.concatenate([film.points[:, k, :, :2], np.ones((3, 33, 1))], -1)@way.T
            shaken[:, k, :, :2], steady[k] = flat[..., :2]/flat[..., 2:], np.linalg.inv(way)
        with tempfile.TemporaryDirectory() as tmp:
            shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz", points=shaken, steady=steady)), 0)
        np.testing.assert_allclose(shot.points[..., :2], film.points[..., :2], atol=1e-6)
        for k, row in enumerate(follow.views(shot, [CAMERA[key] for key in follow.CAMERA])):
            np.testing.assert_allclose(filmed(film.marks[k], row), shaken[0, k, :, :2], atol=.05)

    def test_the_lens_turns_as_far_as_the_camera_did(self):
        """The reader writes a push, a turn and a size, never the way of a real camera. A pan was half as wide in lens.json as in the film."""
        import cv2
        size, f = (1280, 720), 1088.
        pushed = lambda x: np.array([[1., 0, -x], [0, 1, 0], [0, 0, 1]])  # noqa: E731
        shot = lambda steady: SimpleNamespace(size=size, steady=np.array(steady), count=len(steady), at=np.arange(len(steady), dtype=float))  # noqa: E731

        def middle(row, back):
            """Pixels between the middle of the still picture as lens.json shows it, and where it is in this picture."""
            ahead = np.subtract(row["look"], row["eye"])
            right = np.cross(ahead, [0, 1., 0])
            up, off = np.cross(right/np.linalg.norm(right), ahead), np.array([0, 0, -1.])
            seen = [size[0]/2+f*(off@right)/np.linalg.norm(right)/(off@ahead), size[1]/2-f*(off@up)/(off@ahead)]
            return float(np.linalg.norm(np.subtract(seen, back)))
        level = [f, 0., 0., 1., 4.]
        for degrees in (.5, 2., 5., 20.):
            way = f*math.tan(math.radians(degrees))
            row = follow.views(shot([np.eye(3), pushed(way)]), level)[1]
            self.assertLess(middle(row, [size[0]/2+way, size[1]/2]), .1, degrees)
        # And with the estimate that the reader makes from points of the background.
        rng, lens = np.random.default_rng(1), np.array([[f, 0, size[0]/2], [0, f, size[1]/2], [0, 0, 1.]])
        for degrees in (-2., 2.):
            c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            turned = lens@np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])@np.linalg.inv(lens)
            points = np.c_[rng.uniform(0, size[0], 500), rng.uniform(0, size[1], 500), np.ones(500)]
            seen = points@turned.T
            told, _ = cv2.estimateAffinePartial2D((seen[:, :2]/seen[:, 2:]).astype(np.float32), points[:, :2].astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=3.)
            row = follow.views(shot([np.eye(3), np.vstack([told, [0, 0, 1.]])]), level)[1]
            self.assertLess(middle(row, [size[0]/2+f*math.tan(math.radians(degrees)), size[1]/2]), 2., degrees)

    def told(self, film, camera=None, **more):
        """What the report says about the film itself, by the readings alone."""
        with tempfile.TemporaryDirectory() as tmp:
            shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz", **more)), 0)
        return follow.film_rows(shot, [CAMERA["focalPixels"] if camera is None else camera])

    def test_a_camera_that_moves_is_told_and_a_hand_that_shakes_is_not(self):
        still, count = Film(*authored(3, [dict(frame=0)]), outline=False, noise=0.), 60
        still.points, still.frames, still.count = np.tile(still.points[:, :1], (1, count, 1, 1)), np.arange(count), count
        t = np.arange(count)/30
        for size in ((1280, 720), (720, 1280)):
            for long in (.85, 1.2):
                f = long*max(size)
                still.points[..., :2] *= 0
                still.points[..., :2] += np.array(size)/2+np.linspace(-90, 90, 33)[:, None]
                push = lambda x, y=0., grow=1.: np.stack([[[g, 0, a+(1-g)*size[0]/2], [0, g, b+(1-g)*size[1]/2], [0, 0, 1.]] for a, b, g in np.broadcast(x, y, grow)])  # noqa: B023,E731
                turned = lambda degrees: f*np.tan(np.radians(degrees))  # noqa: B023,E731
                for name, steady, moves in (
                        ("rests", push(0*t), False), ("one degree to each side, slowly", push(turned(np.sin(2*np.pi*.5*t))), False), ("two degrees, once a second", push(turned(2*np.sin(2*np.pi*t))), False),
                        ("two degrees up and down, twice a second", push(0*t, turned(2*np.sin(4*np.pi*t))), False), ("zoom by a tenth", push(0*t, 0., np.linspace(1., 1.1, count)), False),
                        ("half a metre sideways, wall at 7 m", push(-f*.5*t/t[-1]/7), True), ("a pan of 20 degrees", push(turned(np.linspace(0, 20, count))), True)):
                    rows, facts = self.told(still, f, size=size, steady=steady)
                    with self.subTest(name, size=size, focal=long):
                        self.assertEqual([row["kind"] for row in rows], ["camera"]*moves, facts)
                        self.assertEqual(moves, facts["cameraDegrees"] > 2.5)
        self.assertIn("about 1", follow.film_rows(SimpleNamespace(**{**vars(self.shot_of(still, size, steady)), "there": np.ones(count, bool)}), [f])[0][0]["text"])

    def test_a_hand_that_shakes_is_not_told_in_short_shots_either(self):
        """Films with quick cuts: two degrees to each side, once a second, does not average out over half a second."""
        film, f = Film(*authored(3, [dict(frame=0)]), outline=False, noise=0.), 1088.
        for count in (15, 21, 30, 44, 45, 60, 90):
            shot = copy.deepcopy(film)
            shot.points, shot.frames, shot.count = np.tile(film.points[:, :1], (1, count, 1, 1)), np.arange(count), count
            for phase in np.linspace(0, 2*np.pi, 12, endpoint=False):
                push = f*np.tan(np.radians(2*np.sin(2*np.pi*np.arange(count)/30+phase)))
                rows, facts = self.told(shot, f, steady=np.array([[[1., 0, x], [0, 1, 0], [0, 0, 1]] for x in push]))
                self.assertEqual(rows, [], (count, phase, facts))
        # A quick pan in a short shot is no shake.
        shot.points, shot.frames, shot.count = np.tile(film.points[:, :1], (1, 42, 1, 1)), np.arange(42), 42
        rows, _ = self.told(shot, f, steady=np.array([[[1., 0, x], [0, 1, 0], [0, 0, 1]] for x in f*np.tan(np.radians(np.linspace(0, 20, 42)))]))
        self.assertEqual([row["kind"] for row in rows], ["camera"])

    def test_a_lost_background_is_told_and_not_taken_for_a_camera_that_rests(self):
        film, count = Film(*authored(3, [dict(frame=0)]), outline=False, noise=0.), 30
        film.points, film.frames, film.count = np.tile(film.points[:, :1], (1, count, 1, 1)), np.arange(count), count
        pan = np.array([[[1., 0, x], [0, 1, 0], [0, 0, 1]] for x in np.linspace(0, 400, count)])
        schema = json.loads((Path(plugin.__file__).resolve().parents[1]/"docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))
        check = Draft202012Validator(schema["oneOf"][0]["properties"]["film"]["properties"]["shots"]["items"])
        for lost, steady, told in ((None, pan, True), (10, pan, True), (11, pan, True), (11, np.tile(np.eye(3), (count, 1, 1)), None), (0, pan, True)):
            followed = {} if lost is None else dict(followed=np.arange(count) >= lost)
            rows, facts = self.told(film, steady=steady, **followed)
            with self.subTest(lost=lost, pans=told):
                self.assertEqual([row["kind"] for row in rows], ["camera"])
                check.validate(facts)
                if told is None:
                    self.assertEqual((facts["cameraDegrees"], facts["backgroundLost"]), (None, True))
                    self.assertRegex(rows[0]["text"], "^Nobody could see whether the camera of this shot moved: in 11 of its 30 pictures the background was lost.*If the camera stood still, nothing is wrong")
                else:
                    self.assertNotIn("backgroundLost", facts)
                    self.assertGreater(facts["cameraDegrees"], 2.5)
        # A pan over two pictures is too far for steady. The reader saw it all along and says how far it went, also where a few pictures were lost.
        wide = np.stack([np.linspace(-SIZE[0], SIZE[0], count), np.zeros(count)], 1)
        for followed in (np.ones(count, bool), np.arange(count) > 5):
            rows, facts = self.told(film, went=wide, followed=followed)
            self.assertRegex(rows[0]["text"], "^The camera of this shot moves: ")
            self.assertAlmostEqual(facts["cameraDegrees"], np.degrees(2*SIZE[0]/CAMERA["focalPixels"])*22/29, delta=.2)      # Between the averages of the first and the last eight pictures.
            self.assertNotIn("backgroundLost", facts)
        self.assertEqual(self.told(film, went=np.full((count, 2), np.nan), followed=np.ones(count, bool))[0], [])
        for wrong in (dict(facts, cameraDegrees=None), dict(facts, backgroundLost=True)):
            with self.assertRaises(ValidationError):
                check.validate(wrong)

    def test_the_whole_picture_reaches_the_shot(self):
        film = Film(*authored(8, [dict(frame=0)]), outline=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"a.npz"
            old = follow.cut_out(follow.load(film.save(path)), 0)
            self.assertEqual((old.picture, old.corner, old.followed), (None, None, None))
            whole = [SIZE[0]+100, SIZE[1]+40]
            new = follow.cut_out(follow.load(film.save(path, picture=np.array(whole), crop=np.array([60, 30, *SIZE]), followed=np.arange(8) > 0)), 0)
            self.assertEqual((new.picture, new.corner, new.followed.tolist()), (tuple(whole), (60., 30.), [False]+[True]*7))
            for change, text in ((dict(picture=np.array(SIZE), crop=np.array([1, 0, *SIZE])), "picture has to hold"), (dict(followed=np.ones(7, bool)), "followed has the shape"),
                                 (dict(followed=np.full(8, 2)), "followed has to say")):
                with self.assertRaisesRegex(ValueError, text):
                    follow.load(film.save(path, **change))

    def shot_of(self, film, size, steady):
        with tempfile.TemporaryDirectory() as tmp:
            return follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz", size=size, steady=steady)), 0)

    def test_what_is_said_about_the_film_pushes_nothing_out_of_the_answer(self):
        old = [dict(kind="depth", frame=k, weight=float(k % 7), limb="left-arm") for k in range(230)]
        new = [dict(kind="unseen", frame=k, weight=99.-k) for k in range(9)]
        before, (answer, file) = follow.listed(old, []), follow.listed(old, new)
        plain = [{key: value for key, value in row.items() if key != "weight"} for row in sorted(old, key=lambda row: -row["weight"])]
        self.assertEqual(before, (plain[:24], plain[:200]))
        self.assertEqual((answer[:24], file[:200]), before)
        self.assertEqual([row["frame"] for row in file[200:]], list(range(9)))                              # The file has all of them, as the answer says.
        self.assertEqual([row["frame"] for row in answer[24:]], list(range(follow.MORE_ROWS)))
        self.assertEqual((len(answer), len(file), any("weight" in row for row in answer+file)), (30, 209, False))

    def test_legs_outside_the_picture_are_told_with_their_seconds(self):
        film = Film(*authored(60, [dict(frame=0)]), outline=False)
        self.assertEqual(self.told(film)[0], [])
        cut = copy.deepcopy(film)
        for marks, pictures in (((27, 29, 31), slice(30, 60)), ((28, 30, 32), slice(12, 60))):
            for j in marks:
                cut.points[:, pictures, j, 1], cut.points[:, pictures, j, 3] = SIZE[1]+40., .05
        rows, facts = self.told(cut)
        self.assertEqual([(row["kind"], row["startFrame"], row["endFrame"]) for row in rows], [("unseen", 12, 60)])
        self.assertAlmostEqual(facts["legsOutsideSeconds"]["left"], 1., delta=.2)
        self.assertAlmostEqual(facts["legsOutsideSeconds"]["right"], 1.6, delta=.2)
        for text in ("the left leg from 1.0 to 2.0 s", "the right leg from 0.4 to 2.0 s", "sit or stand?"):
            self.assertIn(text, rows[0]["text"])
        # Covered by a table and inside the picture, or outside and seen well by a wide lens: something else.
        for column, value in ((1, SIZE[1]-40.), (3, .9)):
            other = copy.deepcopy(cut)
            other.points[:, :, 27:33, column] = value
            self.assertEqual(self.told(other)[0], [])

    @staticmethod
    def below(film, *marks):
        """The picture ends above these marks. A reader puts them below its edge, makes the leg a third too short, and is not sure."""
        film = copy.deepcopy(film)
        for j in marks:
            film.points[..., j, 1], film.points[..., j, 3] = SIZE[1]+40., .05
        film.points[..., 25:33, 4:7] *= .56/.84
        return film

    def begun(self, film, *notes):
        """Where a fit begins: the camera, and the fit itself."""
        with tempfile.TemporaryDirectory() as tmp:
            shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz")), 0, notes)
        camera, spread = solver.camera_start(shot, {})
        return camera, solver.Fit(shot, camera, spread)

    def test_legs_that_nobody_filmed_stand_only_if_a_note_says_so(self):
        whole = Film(*authored(20, [dict(frame=0)]), outline=False)
        film, true = self.below(whole, *range(27, 33)), float(self.begun(whole)[1].p[:, 1].median())       # where a fit begins that sees the legs
        note = {"kind": "ignore", "startFrame": 0, "endFrame": 20, "limbs": ["left-leg", "right-leg"], "as": "standing"}
        follow.validate(dict(notes=[note]), 20)
        Draft202012Validator(follow.NOTE).validate(note)
        for name, notes, low, high in (("nothing said", (), .5, true-.1), ("a plain ignore", ({k: v for k, v in note.items() if k != "as"},), .5, true-.1),
                                       ("standing", (note,), true-.03, true+.03)):
            with self.subTest(name):
                camera, fit = self.begun(film, *notes)
                self.assertTrue(low < float(fit.p[:, 1].median()) < high, (float(fit.p[:, 1].median()), true))
                # Only the note lets go of the depth as well. Hips and shoulders are always followed, or the shot would be refused.
                self.assertEqual(bool(fit.known[:, 25:33].any()), name != "standing")
                self.assertTrue(fit.known[:, [11, 12, 23, 24]].all())
        # A plain ignore asks for the same start as before, to the last bit.
        (one, a), (two, b) = self.begun(film), self.begun(film, {k: v for k, v in note.items() if k != "as"})
        self.assertEqual(one, two)
        self.assertTrue(np.array_equal(a.hint, b.hint) and torch.equal(a.p, b.p))

    def test_noted_legs_hang_down_in_the_world_and_not_in_the_picture(self):
        """A camera that looks down sees them come towards it. Hung along the picture they took two thirds of its tilt away."""
        note = {"kind": "ignore", "startFrame": 0, "endFrame": 20, "limbs": ["left-leg", "right-leg"], "as": "standing"}
        for pitch, height in ((-25., 2.4), (20., .3)):
            camera = dict(CAMERA, pitch=pitch, height=height)
            whole = Film(*authored(20, [dict(frame=0)]), camera, outline=False)
            (seen, fit), (told, noted) = self.begun(whole), self.begun(self.below(whole, *range(27, 33)), note)
            with self.subTest(pitch=pitch):
                self.assertLess(abs(told[1]-seen[1]), 6.)
                # With the tilt given, the body begins where it does if the legs are seen.
                with tempfile.TemporaryDirectory() as tmp:
                    rows = [follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz")), 0, notes) for film, notes in ((whole, ()), (self.below(whole, *range(27, 33)), [note]))]
                high = [float(solver.Fit(shot, *solver.camera_start(shot, dict(pitch=pitch))).p[:, 1].median()) for shot in rows]
                self.assertAlmostEqual(high[1], high[0], delta=.03)

    def test_a_reader_that_wavers_makes_one_note_and_feet_that_stand_by_it_stay(self):
        film = self.below(Film(*authored(60, [dict(frame=0)]), outline=False), *range(27, 33))
        for pictures in (slice(12, 16), slice(30, 35), slice(48, 52)):
            film.points[:, pictures, 27:33, 3] = .35                             # Hardly sure, and still outside.
        row, = self.told(film)[0]
        self.assertEqual([(note["startFrame"], note["endFrame"], len(note["limbs"])) for note in row["notes"]], [(0, 60, 2)])
        _, fit = self.begun(film, *row["notes"])
        for _ in range(3):
            fit.stand()
        self.assertGreater(int((fit.contact.numpy().max(-1) > 0).any(1).sum()), 10)
        self.assertFalse(fit.free.any())

    def test_the_hint_about_legs_brings_the_note_and_says_when_it_was_taken(self):
        film = self.below(Film(*authored(60, [dict(frame=0)]), outline=False), *range(27, 33))
        row, = self.told(film)[0]
        self.assertEqual(row["notes"], [{"kind": "ignore", "startFrame": 0, "endFrame": 60, "limbs": ["left-leg", "right-leg"], "as": "standing"}])
        self.assertIn("Only for somebody who stands", row["text"])
        follow.validate(dict(notes=row["notes"]), 60)
        with tempfile.TemporaryDirectory() as tmp:
            shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz")), 0, row["notes"])
        again, = follow.film_rows(shot, [CAMERA["focalPixels"]])[0]
        self.assertEqual((again["kind"], again["notes"]), ("unseen", []))
        self.assertIn("filled in standing there, as your notes say", again["text"])
        # Frames that the note does not reach are still asked about.
        with tempfile.TemporaryDirectory() as tmp:
            shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz")), 0, [dict(row["notes"][0], endFrame=20)])
        self.assertIn("sit or stand?", follow.film_rows(shot, [CAMERA["focalPixels"]])[0][0]["text"])
        self.assertNotIn("still counts", row["text"]+follow.film_rows(shot, [CAMERA["focalPixels"]])[0][0]["text"])

    def test_a_note_for_one_of_two_legs_outside_says_what_the_other_one_does(self):
        """The reading of the other leg was still believed, and the person came out at 2.3 m from the camera instead of 3.6."""
        film = self.below(Film(*authored(60, [dict(frame=0)]), outline=False), *range(27, 33))
        note = {"kind": "ignore", "startFrame": 0, "endFrame": 60, "limbs": ["left-leg"], "as": "standing"}
        for limb, other in (("left-leg", "right-leg"), ("right-leg", "left-leg")):
            with tempfile.TemporaryDirectory() as tmp:
                shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz")), 0, [dict(note, limbs=[limb])])
            row, = follow.legs_rows(shot)[0]
            self.assertIn(f"Your notes let the {limb.replace('-', ' ')} stand, but not the {other.replace('-', ' ')}, which is outside too from 0.0 to 2.0 s. Its reading still counts there", row["text"])
            self.assertEqual(row["notes"], [dict(note, limbs=[other])])
        # Each leg noted for a half of the time: both are told, with their seconds. A single frame more or less is no matter.
        for (a, b), (c, d), words in (((0, 30), (30, 60), ("let the left leg stand, but not the right leg, which is outside too from 0.0 to 1.0 s", "let the right leg stand, but not the left leg, which is outside too from 1.0 to 2.0 s")),
                                      ((0, 60), (0, 30), ("let the left leg stand, but not the right leg, which is outside too from 1.0 to 2.0 s",)), ((0, 60), (0, 59), ())):
            with tempfile.TemporaryDirectory() as tmp:
                shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz")), 0, [dict(note, startFrame=a, endFrame=b), dict(note, startFrame=c, endFrame=d, limbs=["right-leg"])])
            row, = follow.legs_rows(shot)[0]
            self.assertEqual(row["text"].count("still counts"), len(words), row["text"])
            for text in words:
                self.assertIn(text, row["text"])
        # Ten pictures a second, or a reader that wavers: still one sentence.
        few, wavers = copy.deepcopy(film), copy.deepcopy(film)
        few.frames, few.points = film.frames[::3], film.points[:, ::3]
        wavers.points[:, np.arange(60) % 6 < 3, 28:33:2, 3] = .35
        for other in (few, wavers):
            with tempfile.TemporaryDirectory() as tmp:
                shot = follow.cut_out(follow.load(other.save(Path(tmp)/"a.npz")), 0, [note])
            self.assertEqual(follow.legs_rows(shot)[0][0]["text"].count("still counts"), 1)
        # A foot that the picture shows needs none.
        seen = copy.deepcopy(film)
        seen.points[..., [28, 30, 32], 1], seen.points[..., [28, 30, 32], 3] = SIZE[1]-40., .9
        with tempfile.TemporaryDirectory() as tmp:
            shot = follow.cut_out(follow.load(seen.save(Path(tmp)/"a.npz")), 0, [note])
        row, = follow.legs_rows(shot)[0]
        self.assertNotIn("still counts", row["text"])
        # A note for a leg that the picture shows says nothing about the other one.
        with tempfile.TemporaryDirectory() as tmp:
            shot = follow.cut_out(follow.load(seen.save(Path(tmp)/"a.npz")), 0, [dict(note, limbs=["right-leg"])])
        self.assertNotIn("still counts", follow.legs_rows(shot)[0][0]["text"])

    def test_a_reading_that_jumps_to_somebody_else_is_told_and_a_fast_body_is_not(self):
        kick = authored(40, [dict(frame=0, rightFoot=dict(position=[-.1, 0, 0]), leftFoot=dict(position=[.1, 0, 0])), dict(frame=16, rightFoot=dict(position=[-.1, 0, 0])),
                             dict(frame=19, rightFoot=dict(position=[-.1, .9, .7]), pelvis=dict(position=[.04, .95, .05])), dict(frame=22, rightFoot=dict(position=[-.1, 0, 0])), dict(frame=39)])
        for name, film in (("a step", Film(*step())), ("a hop", Film(*hop())), ("a kick of 6 frames", Film(*kick))):
            with self.subTest(name):
                self.assertEqual(self.told(film)[0], [])
        film = Film(*step(), outline=False)
        beside = .4*CAMERA["focalPixels"]/CAMERA["distance"]
        for name, passes, pictures, frames in (("all passes", slice(None), slice(14, 18), {13, 14, 17, 18}), ("one of three", slice(1), slice(14, 18), None)):
            jumped = copy.deepcopy(film)
            jumped.points[passes, pictures, :, 0] += beside
            rows, facts = self.told(jumped)
            with self.subTest(name):
                self.assertEqual([row["kind"] for row in rows], ["unseen"])
                self.assertTrue(set(facts["otherPersonFrames"]) <= set(range(13, 19)), facts)
                self.assertIn("somebody else", rows[0]["text"])
                if frames:
                    self.assertTrue(frames & set(facts["otherPersonFrames"]))

    def test_notes_say_what_is_missing(self):
        for note, text in ((dict(kind="air", startFrame=0, endFrame=3, side="left"), r"notes\[0\] \(air\) needs height"),
                           ({"kind": "ignore", "startFrame": 0, "endFrame": 3, "limbs": ["left-leg", "left-arm"], "as": "standing"}, "left-arm needs a note of its own without as"),
                           ({"kind": "sure", "startFrame": 0, "endFrame": 3, "joints": ["leftKnee"], "as": "standing"}, "does not take as"),
                           (dict(kind="stand", startFrame=0, endFrame=3, side="left", height=.1), "does not take height. It takes startFrame, endFrame, side, on"),
                           (dict(kind="stand", startFrame=3, endFrame=3, side="left"), "endFrame is exclusive"),
                           (dict(kind="facing", frame=70, pelvis=0, chest=0), "frame 70 is outside of the take, which has 60 frames")):
            with self.assertRaisesRegex(ValueError, text):
                follow.validate(dict(notes=[note]), 60)
        with self.assertRaisesRegex(ValueError, "two rows for the same shot"):
            follow.validate(dict(cameras=[dict(pitch=3), dict(pitch=4)]))

    def test_a_foot_does_not_stand_and_fly_at_once(self):
        stand, air = dict(kind="stand", startFrame=0, endFrame=9, side="left"), dict(kind="air", startFrame=6, endFrame=12, side="both", height=.1)
        with self.assertRaisesRegex(ValueError, r"notes\[1\] lets the left foot stand and notes\[0\] holds it in the air on the frames 6 to 8"):
            follow.validate(dict(notes=[air, stand]), 60)
        follow.validate(dict(notes=[dict(air, side="right"), dict(air, startFrame=9), stand]), 60)

    def test_a_note_about_something_else_does_not_stand_for_one_that_is_gone(self):
        window = dict(startFrame=0, endFrame=20)
        for old, other, same in (
                (dict(kind="ignore", limbs=["left-arm"], **window), dict(limbs=["right-leg"]), dict(limbs=["left-arm", "head"])),
                (dict(kind="points", frame=5, points=dict(leftKnee=[1, 2])), dict(points=dict(nose=[3, 4])), dict(points=dict(leftKnee=[3, 4]))),
                (dict(kind="sure", joints=["leftWrist"], **window), dict(joints=["rightAnkle"]), dict(endFrame=9)),
                (dict(kind="sides", reading="changed", part="arms", **window), dict(part="legs"), dict(part="both")),
                (dict(kind="stand", side="left", **window), dict(side="right"), dict(startFrame=3)),
                (dict(kind="facing", frame=4, pelvis=0, chest=0), dict(frame=5), dict(pelvis=90))):
            for change, gone in ((other, [old]), (same, [])):
                with self.subTest(old["kind"], change=change):
                    self.assertEqual(follow.let_go({0: dict(notes=[old])}, dict(notes=[{**old, **change}])), gone)

    def test_a_request_that_takes_too_long_is_refused_with_a_way_to_split_it(self):
        # What was measured: 9 frames in 143 s, 340 frames in 704 s, both final from two starts.
        self.assertAlmostEqual(follow.minutes(9, 9, 1., 2, False)*60, 143, delta=40)
        self.assertAlmostEqual(follow.minutes(340, 340, 1., 2, False)*60, 704, delta=120)
        shot = lambda n: type("Shot", (), dict(count=n, at=np.arange(n)))  # noqa: E731
        shots = {k: shot(340) for k in range(8)}
        self.assertEqual(list(follow.planned(shots, [0, 1], 1., {0: 2, 1: 2}, {})), [0, 1])
        with self.assertRaisesRegex(ValueError, r"about \d+ minutes.*60 are possible.*shots=\[0, 1, 2, 3, 4\], then .*previous.* shots=\[5, 6, 7\].*draft"):
            follow.planned(shots, list(shots), 1., dict.fromkeys(shots, 2), {})
        with self.assertRaisesRegex(ValueError, "Shot 0 alone takes about .*--start and --seconds"):
            follow.planned({0: shot(3600)}, [0], 1., {0: 3}, {})

    def test_tool_is_advertised_and_runs_in_the_cpu_lane(self):
        facts, schema = link.capabilities(), plugin.TOOLS["motion_follow"]["inputSchema"]
        self.assertTrue(facts["capabilities"]["follow"] and "motion_follow" in facts["operations"])
        self.assertTrue(link.cpu_task("motion_follow", {}))
        Draft202012Validator.check_schema(schema)
        with self.assertRaisesRegex(ValueError, r"notes\[0\].kind: 'wings' is not one of"):
            plugin.call("motion_follow", dict(source="inbox/a.npz", notes=[dict(kind="wings")]))
        with self.assertRaises(ValidationError):
            Draft202012Validator(schema).validate(dict(source="inbox/a.npz", shots=[]))
        self.assertEqual(link.sources(dict(source="a", previous="b")), ["a", "b"])
        self.assertEqual(link.sources(dict(source="a", previous="b", cameraPath="c")), ["a", "b", "c"])
        self.assertEqual(follow.sources(dict(source="a", previous="b", cameraPath="c")), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
