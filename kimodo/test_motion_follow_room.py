"""Several people of one invented film in one room: who a reading lies on, who covers whom, how large somebody is and where that puts the person. The first person is known, so
nothing is fitted here; test_motion_follow_room_fit does that."""
from contextlib import redirect_stderr
import copy
import io
import json
import math
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator
import numpy as np

import compose
import engine
import motion_follow as follow
import motion_follow_room as near
import motion_follow_solve as solver
import motion_hyperlink as link
import plugin
from test_motion_follow import SIZE, Film, authored, going, hop, lens, rows_of, seen_by, step

WHOLE = 1280, 854                             # the picture of the film. The made-up films are 480 wide and stand in its middle
FOCAL = 900.
SK = compose.skeleton(77)


def stands(frames, eye=(.945, 1.1, 4.4), look=(.945, .95, 0.)):
    """A camera on a stand, as the rows of lens.json have it."""
    return lens(np.tile(eye, (frames, 1)), np.tile(look, (frames, 1)), 0., FOCAL)


def turned(motion, degrees=0., at=(0., 0., 0.)):
    """The same motion somewhere else in the room and facing another way."""
    (r, p), c, s = motion, math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    r, way = r.copy(), np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])
    r[:, 0] = way@r[:, 0]
    return r, p@way.T+at


def walk(frames=40, stride=.35):
    """Goes forward, a step in eight frames, and passes the middle in the middle."""
    n = (frames-1)//8
    at = lambda i: stride*(i-n/2)  # noqa: E731
    feet = {"left": at(-.5), "right": at(-.5)}
    poses, contacts = [], []
    for i in range(n+1):
        if i:
            feet[("left", "right")[i % 2]] = at(i+.5)
            contacts.append(dict(joint=("right", "left")[i % 2]+"-foot", startFrame=8*(i-1), endFrame=8*i+1))
        poses.append(dict(frame=8*i, pelvis=dict(position=[0, .92, at(i)]), leftFoot=dict(position=[.1, 0, feet["left"]]), rightFoot=dict(position=[-.1, 0, feet["right"]])))
    return authored(frames, poses, contacts=contacts)


def filmed(motion, path, size=1., seed=5, noise=1.5, outline=False):
    """The readings of somebody of this size in the whole picture. The reader does not know the size: his metres are always those of the same body."""
    film = Film(*motion, path, outline=outline, seed=seed, noise=noise)
    if size != 1:
        feet = motion[1].mean(0)*[1, 0, 1]
        film.marks = feet+(film.marks-feet)*size
        film.points[..., :2] += seen_by(film.marks, path)[0]-seen_by((film.marks-feet)/size+feet, path)[0]
    film.points[..., 0] += (WHOLE[0]-SIZE[0])/2
    return film


class Studio:
    """A studio with jobs of people whose copies are known to be true."""

    def __init__(self, home):
        self.home, self.number = home, 0
        for sub in ("jobs", "inbox", "motions"):
            (home/sub).mkdir(exist_ok=True)

    def write(self, name, value):
        (self.home/name).parent.mkdir(parents=True, exist_ok=True)
        (self.home/name).write_text(json.dumps(value), "utf8")
        return name

    def read(self, film, part=None, cuts=(), **more):
        """The readings file of a film, from the whole picture or from a part of it: x, y, width, height."""
        self.number += 1
        name, (x, y, w, h) = f"inbox/{self.number}.npz", part or (0, 0, *WHOLE)
        points = film.points.copy()
        points[..., :2] -= x, y
        if film.more:
            mask = np.zeros((len(points[0]), SIZE[1]//6, WHOLE[0]//6), np.uint8)
            mask[..., 67:147] = np.unpackbits(film.more["outline"], axis=-1)[..., :80]
            mask = mask[:, y//6:(y+h)//6, x//6:(x+w)//6]
            more = dict(dict(outline=np.packbits(mask, axis=-1), outline_width=mask.shape[-1]), **more)
        film.save(self.home/name, points=points.astype(np.float32), cuts=np.array(cuts, int), size=np.array([w, h]), picture=np.array(WHOLE), crop=np.array([x, y, w, h]), **more)
        return name

    def known(self, film, path, readings, places, cuts=(), camera=None):
        """The job of somebody who was copied before. camera: the cameraPath of that job, if it had one."""
        self.number += 1
        name = f"{self.number:032x}"
        folder, edges = f"jobs/{name}", [0, *cuts, len(path)]
        with np.load(self.home/readings) as data:
            x, y, w, h = data["crop"]
        self.write(f"{folder}/request.json", dict(name="motion_follow", args=dict(source=readings, **({} if camera is None else dict(cameraPath=camera)))))
        self.write(f"{folder}/lens.json", rows_of(path))
        self.write(f"{folder}/follow.json", dict(schema=follow.SCHEMA_ID, film={}, shots=[dict(startFrame=a, endFrame=b, takeStart=a) for a, b in zip(edges, edges[1:])]))
        np.savez(self.home/folder/"motion.npz", root_positions=places)
        marks = seen_by(film.marks, path)[0]+[(WHOLE[0]-SIZE[0])/2-x, -y]
        np.savez(self.home/folder/"drawn.npz", schema=follow.DRAWN, readings=link.sha256(self.home/readings), size=np.array([w, h]), picture=np.array(WHOLE),
                 views=np.tile([x+w/2, y+h/2, h], (len(edges)-1, 1)), frames=film.frames, marks=marks)
        return name

    def room(self, readings, job, whole=None):
        """What the worker finds out about these readings before it fits anything."""
        path = self.home/readings
        data, digest, name = follow.load(path), link.sha256(path), f"jobs/{job}/lens.json"
        part, views = follow.seen_from(name, data, digest)
        assert not part
        return near.Room(name, data, digest, follow.given_path(name, data["shots"], views)[0], whole)


class RoomCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.studio = Studio(Path(tmp.name).resolve())
        for module in (plugin, engine):
            cls.enterClassContext(patch.object(module, "HOME", cls.studio.home))


class SizeTests(RoomCase):
    """The first person stands at the zero of the room, the other one somewhere else, and is larger, smaller, lifted or cut off by the picture."""

    n = 30

    def room(self, motion, size=1., eye=(.945, 1.1, 4.4), whole=None, part=None, change=None):
        path, a = stands(len(motion[1]), eye), turned(step(len(motion[1])))
        readings = self.studio.read(filmed(a, path, seed=3))
        job = self.studio.known(filmed(a, path, seed=3), path, readings, a[1])
        film = filmed(motion, path, size)
        if change:
            change(film.points)
        return self.studio.room(self.studio.read(film, part), job, whole)

    def test_the_feet_tell_how_large_somebody_is(self):
        """Within three percent, from the front and from the side, near and far, whoever stands, walks or hops. The reader gives everybody the same metres."""
        for name, motion, sizes in (("stands", step(self.n), (1., 1.1, .9, .7)), ("is turned away", turned(step(self.n), 180), (1.1,)), ("walks", walk(), (.9, 1.1)),
                                    ("hops", hop(), (1.,))):
            for size in sizes:
                for eye, at in (((.945, 1.1, 4.4), (1.89, 0, 0)), ((2.2, 1.5, 4.), (1.2, 0, -1.5))):
                    room = self.room(turned(motion, 0, at), size, eye)
                    with self.subTest(name, size=size, eye=eye):
                        self.assertEqual((room.by[0], room.seen[0].off), ("floor", []))
                        self.assertAlmostEqual(room.size[0]/size, 1, delta=.03)

    def test_who_is_above_the_floor_is_not_taken_for_a_giant(self):
        """Somebody carries the person, or there is a table: the size stays that of the first one, and the height is told."""
        for up in (.45, .9):
            room = self.room(turned(step(self.n), 0, (1.89, up, 0)))
            with self.subTest(up):
                self.assertEqual((room.size[0], room.by[0], room.seen[0].off), (1., "size", [(0, self.n-1)]))
                np.testing.assert_allclose(room.seen[0].lifted, step(self.n)[1][:, 1]-.08+up, atol=.06)      # The marks of the hips are under the pelvis.
                np.testing.assert_allclose(room.seen[0].high, up, atol=.06)
        # First on the own feet, then carried. The first part says how large the person is, and only the second one is lifted.
        r, p = turned(step(40), 0, (1.89, 0, 0))
        room = self.room((r, p+(np.arange(40) >= 10)[:, None]*[0, .8, 0]), 1.08)
        self.assertEqual(room.by[0], "floor")
        self.assertAlmostEqual(room.size[0], 1.08, delta=.03)
        self.assertEqual(room.seen[0].off, [(10, 39)])
        self.assertTrue(np.isnan(room.seen[0].lifted[:10]).all())

    def test_a_camera_that_moves(self):
        """It goes to the right and turns meanwhile, as a path that somebody knows. The size and the height are the same as with one that stands."""
        n = 30
        path = going(n)
        path[:, [0, 3]] += .9
        a = turned(step(n), 0, (.4, 0, 0))
        first = filmed(a, path, seed=3)
        readings = self.studio.read(first)
        for camera in (None, "inbox/path.json"):
            job = self.studio.known(first, path, readings, a[1], camera=camera)
            for size in (.9, 1.1):
                room = self.studio.room(self.studio.read(filmed(turned(step(n), 0, (1.4, 0, -.8)), path, size)), job)
                self.assertEqual((room.by[0], room.seen[0].off, room.solved), ("floor", [], camera is None))
                self.assertAlmostEqual(room.size[0]/size, 1, delta=.04)

    def test_a_first_person_whose_job_is_gone_leaves_no_floor(self):
        """The second one is there, and the camera came from a job that somebody has cleared away."""
        path, a = stands(self.n), step(self.n)
        film = filmed(a, path, seed=3)
        job = self.studio.known(film, path, self.studio.read(film), a[1], camera=f"jobs/{'e'*32}/lens.json")
        room = self.studio.room(self.studio.read(filmed(turned(a, 0, (1.89, 0, 0)), path, 1.1)), job)
        self.assertEqual((room.by[0], room.seen[0].floor, len(room.people)), ("size", False, 1))

    def test_a_hop_is_not_lifted(self):
        room = self.room(turned(hop(), 0, (1.89, 0, 0)))
        self.assertGreater(float(np.nanmax(room.seen[0].high)), .12)
        self.assertEqual(room.seen[0].off, [])

    def test_without_feet_the_size_of_the_first_person_is_taken(self):
        def cut_off(points):
            points[:, :, 25:, 3] = .05                                          # Covered by a table.
        room = self.room(turned(step(self.n), 0, (1.89, 0, 0)), 1.1, change=cut_off)
        self.assertEqual((room.size[0], room.by[0], room.seen[0].off), (1., "size", []))
        self.assertTrue(np.isnan(room.seen[0].high).all())
        # The same if the picture ends above the knees.
        room = self.room(turned(step(self.n), 0, (1.89, 0, 0)), 1.1, part=(700, 100, 320, 420))
        self.assertEqual((room.size[0], room.by[0]), (1., "size"))
        # Somebody knows it.
        room = self.room(turned(step(self.n), 0, (1.89, 0, 0)), 1.1, change=cut_off, whole=1.1)
        self.assertEqual((room.size[0], room.by[0]), (1.1, "given"))

    def test_a_first_person_whose_feet_nobody_saw_gives_no_floor(self):
        path, a = stands(self.n), step(self.n)
        film = filmed(a, path, seed=3)
        film.points[:, :, 25:, 3] = .05
        readings = self.studio.read(film)
        job = self.studio.known(film, path, readings, a[1])
        other = self.studio.read(filmed(turned(a, 0, (1.89, 0, 0)), path, 1.1))
        room = self.studio.room(other, job)
        self.assertEqual((room.size[0], room.by[0], room.seen[0].floor), (1., "size", False))
        # Readings that are gone say nothing either, and where the person stands is known all the same.
        (self.studio.home/readings).unlink()
        room = self.studio.room(other, job)
        self.assertEqual((room.by[0], room.seen[0].floor, len(room.people)), ("size", False, 1))
        np.testing.assert_allclose(room.people[0].place, a[1])

    def test_one_person_has_one_size_in_all_shots(self):
        """The feet are on the floor in the first shot, on a step in the second and covered in the third."""
        n, cuts = 45, (15, 30)
        path = np.concatenate([stands(15), stands(15, (2.2, 1.5, 4.)), stands(15)])
        a = tuple(np.concatenate([v[:15]]*3) for v in step(self.n))
        b = turned(a, 0, (1.89, 0, 0))
        b[1][15:30, 1] += .3
        film = filmed(b, path, 1.1)
        film.points[:, 30:, 25:, 3] = .05
        first = filmed(a, path, seed=3)
        readings = self.studio.read(first, cuts=cuts)
        room = self.studio.room(self.studio.read(film, cuts=cuts), self.studio.known(first, path, readings, a[1], cuts))
        self.assertEqual([room.by[k] for k in range(3)], ["floor", "size", "size"])
        np.testing.assert_allclose([room.size[k] for k in range(3)], 1.1, atol=.03)
        self.assertEqual([room.seen[k].off for k in range(3)], [[], [(0, 14)], []])
        self.assertEqual(len(path), n)


class PassingTests(RoomCase):
    """Two people walk past each other, one to the right and one to the left, and the reader goes astray in every way that it can."""

    n = 40

    def setUp(self):
        self.path = stands(self.n)
        self.a, self.b = turned(walk(self.n), 90, (.945, 0, .5)), turned(walk(self.n), -90, (.945, 0, -.6))
        self.first, self.second = filmed(self.a, self.path, seed=3, outline=True), filmed(self.b, self.path)

    def look(self, second, first=None, copied=None, part=None, **more):
        """What is found in the only shot. copied: the film that the copy of the first person follows, if it is not the reading."""
        first = first or self.first
        readings = self.studio.read(first)
        job = self.studio.known(copied or first, self.path, readings, self.a[1])
        room = self.studio.room(self.studio.read(second, part, **more), job)
        return room, room.seen[0], job

    def mixed(self, one, other, pictures, passes=slice(None)):
        film = copy.deepcopy(one)
        film.points[passes, pictures] = other.points[passes, pictures]+np.random.default_rng(1).normal(0, 1.5, other.points[passes, pictures].shape)*[1, 1, 0, 0, .01, .01, .01]
        return film

    def test_two_people_who_only_pass_each_other_are_two_people(self):
        for name, at in (("behind", (.945, 0, -.6)), ("close behind", (.945, 0, .1)), ("in front", (.945, 0, 1.2))):
            _, found, job = self.look(filmed(turned(walk(self.n), -90, at), self.path))
            with self.subTest(name):
                self.assertEqual((found.same, int(found.gone.sum()), len(found.passes[job])), ({}, 0, 1))
                first, last, changed = found.passes[job][0]
                self.assertTrue(first < 20 < last+4 and not changed, (first, last, changed))

    def test_a_reading_that_jumps_onto_the_other_person_is_left_out(self):
        room, found, job = self.look(self.mixed(self.second, self.first, slice(24, None)), hands=np.zeros((self.n, 2, 21, 4), np.float32), part=(300, 0, 700, 854))
        np.testing.assert_array_equal(np.flatnonzero(found.gone), np.arange(24, 40))
        points = room.readings["points"]
        self.assertTrue(np.isnan(points[:, 24:]).all() and np.isfinite(points[:, :24]).all())
        self.assertTrue(np.isnan(room.readings["hands"][24:]).all() and np.isfinite(room.readings["hands"][:24]).all())
        room.refuse(0)                                                           # Most of the shot is the right person.
        # One pass of three: the others go on, and the outline is that of the first pass.
        for k in (0, 1):
            film = self.mixed(self.second, self.first, slice(24, 30), k)
            film.more = self.first.more
            room, found, job = self.look(film)
            self.assertEqual((found.same[job].sum(1).tolist(), int(found.gone.sum())), ([6*(k == i) for i in range(3)], 0))
            self.assertEqual(int(room.readings["outline"][24:30].any((1, 2)).sum()), 0 if k == 0 else 6)
            self.assertTrue(room.readings["outline"][:24].any((1, 2)).all())

    def test_the_same_person_once_more_is_refused(self):
        again = filmed(self.a, self.path, seed=8)
        room, found, job = self.look(again, part=(300, 0, 700, 854))
        self.assertTrue(found.gone.all())
        with self.assertRaisesRegex(ValueError, rf"Shot 0 \(frames 0 to 39\): these readings lie on the person of jobs/{job} in 40 of the 40 pictures, .*read.crop around the other one, with the same start"):
            room.refuse(0)
        room, *_ = self.look(self.mixed(self.second, self.first, slice(10, None)))
        with self.assertRaisesRegex(ValueError, "in 30 of the 40 pictures"):
            room.refuse(0)

    def test_the_right_reading_stays_where_the_other_copy_did_not_follow_its_own(self):
        """The reading of the first person was on this one for a while, and that copy went on alone."""
        astray = self.mixed(self.first, self.second, slice(24, 32))
        _, found, _ = self.look(self.second, astray, copied=self.first)
        self.assertEqual((found.same, int(found.gone.sum())), ({}, 0))
        # A copy that went along leaves its own way, and this one goes on. So nothing is left out here, and the other copy is told.
        for name, pictures in (("for a while", slice(24, 32)), ("for good", slice(20, None)), ("from the start", slice(0, 12))):
            astray = self.mixed(self.first, self.second, pictures)
            astray.marks[pictures] = self.second.marks[pictures]
            _, found, job = self.look(self.second, astray)
            with self.subTest(name):
                self.assertEqual((found.same, int(found.gone.sum())), ({}, 0))
                np.testing.assert_array_equal(np.flatnonzero(found.astray[job]), np.arange(self.n)[pictures])
        # With all of the shot on one body nobody can tell, and the copy that is there already counts.
        self.assertTrue(self.look(self.second, filmed(self.b, self.path, seed=9))[1].gone.all())

    def test_two_readings_that_change_over_are_asked_about(self):
        """Nobody is where the other one is, and all the same both are wrong from there on."""
        first, second = self.mixed(self.first, self.second, slice(20, None)), self.mixed(self.second, self.first, slice(20, None))
        _, found, job = self.look(second, first)
        self.assertEqual(int(found.gone.sum()), 0)
        (first, last, changed), = found.passes[job]
        self.assertTrue(changed and first < 20 < last+4)

    def test_who_is_covered_counts_little_and_is_refused_if_it_is_most_of_the_shot(self):
        room, found, job = self.look(self.second)
        half = np.flatnonzero(found.half)
        self.assertTrue(2 <= len(half) <= 6 and set(half) <= set(range(11, 23)), half)
        self.assertLess(float(room.readings["points"][:, half][..., 3].min()), .11)
        self.assertEqual(float(room.readings["points"][:, :7, :, 3].min()), np.float32(.95))
        room.refuse(0)
        # Whoever is in front is not covered.
        front = filmed(turned(walk(self.n), -90, (.945, 0, 1.2)), self.path)
        self.assertEqual(self.look(front)[1].covers, {})
        # Both stand, one behind the other, a little aside.
        self.a = turned(step(self.n), 0, (.945, 0, .5))
        self.first = filmed(self.a, self.path, seed=3, outline=True)
        room, found, job = self.look(filmed(turned(step(self.n), 180, (.93, 0, -.6)), self.path))
        self.assertGreater(int(found.half.sum()), 30)
        with self.assertRaisesRegex(ValueError, rf"half of this person or more is covered by the one of jobs/{job} in \d+ of the 40 pictures"):
            room.refuse(0)
        # Something that nobody copied stands before the person, and the reader says so.
        film = filmed(turned(step(self.n), 0, (2.4, 0, 0)), self.path)
        film.points[:, 5:, 11:27, 3] = .1
        with self.assertRaisesRegex(ValueError, "half of this person or more is covered in 35 of the 40 pictures"):
            self.look(film)[0].refuse(0)

    def test_everybody_in_the_room_is_known(self):
        """The third one gets the lens.json of the second and is compared with the first too. Earlier rounds of the same person are nobody else."""
        path, readings = self.path, self.studio.read(self.first)
        one = self.studio.known(self.first, path, readings, self.a[1])
        second = self.studio.read(self.second)
        two = self.studio.known(self.second, path, second, self.b[1], camera=f"jobs/{one}/lens.json")
        once_more = self.studio.known(self.second, path, second, self.b[1], camera=f"jobs/{two}/lens.json")
        third = self.mixed(filmed(turned(step(self.n), 0, (3., 0, -1)), path), self.first, slice(30, None))
        room = self.studio.room(self.studio.read(third), once_more)
        self.assertEqual([other.job for other in room.people], [once_more, one])
        self.assertEqual((list(room.seen[0].same), np.flatnonzero(room.seen[0].gone).tolist()), ([one], list(range(30, 40))))
        self.assertEqual([other.job for other in self.studio.room(second, once_more).people], [one])


class WorkerTests(RoomCase):
    """From the request to the files. The solver hands back the start of the fit: the standing body where the picture shows it, with both feet on the floor."""

    n, cut = 16, 8

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.path = np.concatenate([stands(cls.cut), stands(cls.n-cls.cut, (2.2, 1.5, 4.))])
        cls.still = authored(cls.n, [dict(frame=0)])
        film = filmed(cls.still, cls.path, seed=3, noise=.5, outline=True)
        cls.readings = cls.studio.read(film, cuts=[cls.cut])
        cls.first = cls.studio.known(film, cls.path, cls.readings, cls.still[1], [cls.cut])

    def second(self, at=(1.89, 0, 0), size=1., part=(560, 0, 720, 854), change=None):
        film = filmed(turned(self.still, 0, at), self.path, size, noise=.5)
        if change:
            change(film.points)
        return self.studio.read(film, part, cuts=[self.cut])

    def run_it(self, source, first=None, **args):
        self.studio.number += 1
        name = f"{self.studio.number:032x}"
        job, asked = self.studio.home/"jobs"/name, []

        def solve(shot, known, **more):
            asked.append(SimpleNamespace(shot=shot, before=more["before"], proportions=more["proportions"]))
            fit = solver.Fit(shot, *solver.camera_start(shot, known))
            if more["before"]:
                fit.go_on(more["before"])
            fit.q, fit.root[:, 1:] = solver.USUAL.repeat(shot.count, 1), 0.
            contact = np.zeros((shot.count, 2, 3))
            if shot.lifted is None:                                              # On the floor, as the solver has it.
                fit.p[:, 1] -= solver.sole(*solver.pose(fit.p, fit.root, fit.q))[..., 1].amin((1, 2))
                contact += 1
            return fit, solver.Answer(shot.start, shot.end, {}, shot.path, p=fit.p, root=fit.root, q=fit.q, camera=fit.five(), proportions=np.ones(5), contact=contact, grip=np.zeros((0, 2, 16)))
        job.mkdir()
        plugin.save(job/"request.json", dict(name="motion_follow", args=dict(dict(source=source, cameraPath=f"jobs/{first or self.first}/lens.json", effort="draft"), **args), expectedSources={}))
        plugin.save(job/"status.json", dict(id=name, state="running", stage="queued"))
        with patch.object(solver, "solve", solve), redirect_stderr(io.StringIO()):
            engine.work(job)
        status = plugin.read(job/"status.json")
        if status["state"] != "done":
            raise ValueError(status.get("error"))
        report = plugin.read(job/"follow.json")
        return SimpleNamespace(id=name, job=job, asked=asked, note=status["result"]["note"], look=report["look"], result=status["result"], link=status["rlink"], film=status["rlink"]["film"], places=engine.arrays(job/"motion.npz")["root_positions"],
                               rooms=[row.get("room") for row in report["film"]["shots"]])

    def apart(self, done):
        return np.linalg.norm((done.places-self.still[1])[:, [0, 2]], axis=1)

    def test_people_of_every_size_stand_where_they_stood(self):
        """1.89 m beside the first person, in both shots with their own cameras, at most 5 cm off. Before, a tenth in size was 0.4 m."""
        for size in (1., 1.1, .9, .7):
            done = self.run_it(self.second(size=size))
            with self.subTest(size):
                np.testing.assert_allclose(self.apart(done), 1.89, atol=.05)
                self.assertEqual([(row["placedBy"], row["trusted"]) for row in done.rooms], [("floor", True)]*2)
                np.testing.assert_allclose([row["size"] for row in done.rooms], size, atol=.03*size)
                self.assertEqual([row["people"][0]["job"] for row in done.rooms], [self.first]*2)
                np.testing.assert_allclose([row["people"][0]["apartMetres"] for row in done.rooms], 1.89, atol=.05)
                self.assertRegex(done.note, rf"From pelvis to pelvis along the floor it is 1\.\d\d m in shot 0, 1\.\d\d m in shot 1 to the person of jobs/{self.first}\. ")
                self.assertNotIn("not to be trusted", done.note)
                self.assertEqual([row for row in done.look if row["kind"] in ("camera", "unseen")], [])
                # The camera is that of the first person, and the report says how far this one is from it.
                self.assertEqual(plugin.read(done.job/"lens.json"), plugin.read(self.studio.home/"jobs"/self.first/"lens.json"))
                self.assertAlmostEqual(done.rooms[0]["awayMetres"], np.hypot(1.89-.945, 4.4), delta=.1)
                self.assertEqual(done.film["shots"][0]["room"], done.rooms[0])
        self.assertFalse({"size", "placedBy", "moved"} & done.result["shots"][0].keys())
        Draft202012Validator(json.loads((Path(__file__).parents[1]/"docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))).validate(done.link)

    def test_a_scene_keeps_the_distance(self):
        """What the guide says: both takes as source, and no place."""
        one, two = self.run_it(self.second()), self.run_it(self.second((-.8, 0, 0), part=None))
        name = "f"*32
        job = self.studio.home/"jobs"/name
        job.mkdir()
        plugin.save(job/"request.json", dict(name="motion_scene", args=dict(frames=self.n, performers={key: dict(source=f"jobs/{done.id}/motion.npz") for key, done in (("one", one), ("two", two))}), expectedSources={}))
        plugin.save(job/"status.json", dict(id=name, state="running", stage="queued"))
        with redirect_stderr(io.StringIO()):
            engine.work(job)
        self.assertEqual(plugin.read(job/"status.json")["state"], "done")
        for number, done in (("01", one), ("02", two)):
            np.testing.assert_allclose(engine.arrays(job/number/"motion.npz")["root_positions"], done.places, atol=1e-4)

    def test_the_file_of_the_answer_brings_the_place_back(self):
        source = self.second(size=1.1)
        one = self.run_it(source)
        self.assertEqual(len(one.asked), 2)
        again = self.run_it(source, previous=f"jobs/{one.id}/solution.npz")
        self.assertEqual(again.asked, [])
        np.testing.assert_array_equal(again.places, one.places)
        self.assertEqual(again.rooms, one.rooms)
        # Also without the room: the answer remembers its own place.
        other = self.run_it(source, previous=f"jobs/{one.id}/solution.npz", shots=[0], cameraPath=f"jobs/{one.id}/lens.json", notes=[dict(kind="hand", side="left", place="belt", startFrame=1, endFrame=5)])
        self.assertEqual([(row.shot.number, row.before is not None) for row in other.asked], [(0, True)])
        np.testing.assert_array_equal(other.places[self.cut:], one.places[self.cut:])
        np.testing.assert_allclose(other.places[:self.cut], one.places[:self.cut], atol=.02)
        # Another size is another room, and the earlier answer is no start for it.
        larger = self.run_it(source, previous=f"jobs/{one.id}/solution.npz", proportions=dict(whole=1.))
        self.assertEqual([(row.before, row.proportions) for row in larger.asked], [(None, {})]*2)

    def test_an_answer_that_never_asked_for_the_size_is_told(self):
        """As the engine 2.3.2 left them: the same request, and no word about the size."""
        for size, trusted in ((1., True), (.9, False)):
            source = self.second(size=size)
            one = self.run_it(source)
            with np.load(one.job/"solution.npz") as data:
                kept = {key: data[key] for key in data.files}
            facts = [{key: value for key, value in json.loads(str(row)).items() if key not in ("size", "placedBy", "moved")} for row in kept["facts"]]
            np.savez(self.studio.home/"inbox/old.npz", **dict(kept, facts=np.array(list(map(json.dumps, facts)))))
            again = self.run_it(source, previous="inbox/old.npz")
            texts = [row["text"] for row in again.look if "did not ask" in row["text"]]
            with self.subTest(size):
                self.assertEqual((again.asked, [row["trusted"] for row in again.rooms], len(texts)), ([], [trusted]*2, 0 if trusted else 2))
                self.assertTrue(trusted or re.search(r"did not ask how large the person is, and the feet say (9|10|11) % smaller than the first person\. .* shots=\[0\]", texts[0]), texts)
            self.assertEqual([row.before is None for row in self.run_it(source, previous="inbox/old.npz", shots=[0]).asked], [not trusted])

    def test_a_distance_that_only_the_size_tells_is_not_trusted(self):
        def cut_off(points):
            points[:, :, 25:, 3] = .05
        done = self.run_it(self.second(size=.9, change=cut_off))
        self.assertEqual([(row["size"], row["placedBy"], row["trusted"]) for row in done.rooms], [(1., "size", False)]*2)
        rows = [row for row in done.look if row["kind"] == "camera"]
        self.assertEqual([row["shot"] for row in rows], [0, 1])
        self.assertRegex(rows[0]["text"], r"not sure in this shot: the feet are outside the picture or covered\. Only the size in the picture tells it, \d\.\d m from the camera for somebody who is as large as the first person\. "
                         r"One camera cannot tell somebody small from somebody far away: a person 10 % smaller than that is 0\.\d\d m nearer\. .* proportions=\{\"whole\":x\}: x times as large as the first person\.")
        self.assertIn("The distances in the shots [0, 1] are not to be trusted, the rows of look say why.", done.note)
        self.assertGreater(abs(self.apart(done)-1.89).max(), .05)                # It is wrong, and that is why.
        # Somebody who knows the size says it.
        told = self.run_it(self.second(size=.9, change=cut_off), proportions=dict(whole=.9))
        self.assertEqual([(row["placedBy"], row["trusted"]) for row in told.rooms], [("given", True)]*2)
        np.testing.assert_allclose(self.apart(told), 1.89, atol=.07)
        self.assertEqual(told.asked[0].proportions, {})

    def test_somebody_on_a_step_is_asked_about(self):
        done = self.run_it(self.second((1.89, .16, 0)))
        row = next(row for row in done.look if row["kind"] == "camera")
        self.assertRegex(row["text"], r"stands where the feet are seen on the floor, 5\.\d m from the camera, and has to be 1\d % larger than the first person for that\. .*with the feet 1\d cm above the floor.*proportions=\{\"whole\":1\}\.")
        self.assertFalse(done.rooms[0]["trusted"])
        higher = self.run_it(self.second((1.89, .16, 0)), proportions=dict(whole=1))
        np.testing.assert_allclose(self.apart(higher), 1.89, atol=.07)
        self.assertEqual(([row for row in higher.look if row["kind"] == "camera"], higher.rooms[0]["trusted"]), ([], True))      # Somebody has looked.

    def test_somebody_who_is_carried_is_placed_by_size_and_told(self):
        done = self.run_it(self.second((.35, .8, 0), part=None))
        np.testing.assert_allclose(self.apart(done), .35, atol=.08)
        np.testing.assert_allclose(done.places[:, 1], self.still[1][:, 1]-.08+.8, atol=.06)
        self.assertEqual([(row["offFloorFrames"], row["trusted"]) for row in done.rooms], [([[0, 8]], False), ([[8, 16]], False)])
        row = next(row for row in done.look if row["kind"] == "camera")
        self.assertRegex(row["text"], rf"about 0\.8 m above the floor of this room at the frames 0 to 7, .*somebody carries this person.* The one of jobs/{self.first} is 0\.\d m beside\. ")

    def test_readings_that_go_astray_are_told_on_the_right_side(self):
        """In the first shot the reading of one of the two is on the other one, for three pictures."""
        a, b = filmed(self.still, self.path, seed=3, noise=.5), filmed(turned(self.still, 0, (1.89, 0, 0)), self.path, noise=.5)
        wrong = copy.deepcopy(b)
        wrong.points[:, 4:7] = a.points[:, 4:7]+.3
        done = self.run_it(self.studio.read(wrong, cuts=[self.cut]))
        self.assertEqual(done.rooms[0]["people"][0]["sameReadingFrames"], [4, 5, 6])
        row = next(row for row in done.look if row["kind"] == "unseen")
        self.assertRegex(row["text"], rf"^The reading lies on the person of jobs/{self.first} at the frames 4 to 6: .*so the movement there is made up from the pictures around\. ")
        self.assertFalse(any("Nobody was read" in row["text"] for row in done.look))
        self.assertIn(f"In the shots [0] some of the readings lie on the person of jobs/{self.first} and were left out, see look.", done.note)
        np.testing.assert_allclose(self.apart(done), 1.89, atol=.05)
        # And the other way round: the copy that is there already was on this person.
        astray, places = copy.deepcopy(a), self.still[1].copy()
        astray.points[:, 4:7], astray.marks[4:7], places[4:7, 0] = b.points[:, 4:7]+.3, b.marks[4:7], 1.89
        readings = self.studio.read(astray, cuts=[self.cut])
        first = self.studio.known(astray, self.path, readings, places, [self.cut])
        done = self.run_it(self.studio.read(b, cuts=[self.cut]), first)
        one = done.rooms[0]["people"][0]
        self.assertEqual((one["otherAstrayFrames"], "sameReadingFrames" in one), ([4, 5, 6], False))
        np.testing.assert_allclose(one["apartMetres"], 1.89, atol=.05)           # Without those frames.
        self.assertTrue(any(re.search(rf"At the frames 4 to 6 the reading of the person of jobs/{first} lies on this one: that copy went over", row["text"]) for row in done.look))
        np.testing.assert_allclose(self.apart(done), 1.89, atol=.05)

    def test_two_bodies_in_one_place_are_told(self):
        done = self.run_it(self.studio.read(filmed(turned(self.still, 180, (.08, 0, 0)), self.path, noise=.5), cuts=[self.cut]))
        self.assertTrue(any("the two bodies are in one another" in row["text"] for row in done.look), done.look)
        self.assertFalse(done.rooms[0]["trusted"])

    def test_metres_towards_the_camera_need_the_lens(self):
        """Nobody gave the focal length of the first person. The camera of this film is the true one, but nothing says that."""
        done = self.run_it(self.second((.6, 0, -1.6)))
        text = next(row["text"] for row in done.look if row["kind"] == "camera")
        self.assertRegex(text, rf"stands 1\.\d m farther from the camera than the one of jobs/{self.first}\. These metres depend on the focal length and how far the camera looks up or down, .* may be 0\.[23] m off\..*copy the first person again with "
                         "focalPixels and pitch in cameras")
        self.assertFalse(done.rooms[0]["trusted"])
        request = self.studio.home/"jobs"/self.first/"request.json"
        kept = request.read_text("utf8")
        self.addCleanup(request.write_text, kept, "utf8")
        for rows, trusted in (([dict(focalPixels=900, pitch=-2)], [True, True]), ([dict(shot=1, focalPixels=900, pitch=-8)], [False, True]), ([dict(pitch=-2)], [False, False]), ([dict(focalPixels=900)], [False, False])):
            request.write_text(json.dumps(dict(name="motion_follow", args=dict(source=self.readings, cameras=rows))), "utf8")
            self.assertEqual([row["trusted"] for row in self.run_it(self.second((.6, 0, -1.6))).rooms], trusted, rows)

    def test_a_first_person_with_a_camera_from_elsewhere_is_measured_too(self):
        """There the floor is given, and the first person may be of any size: placed by size, the two would not fit together."""
        film = filmed(self.still, self.path, 1.1, seed=3, noise=.5)
        readings = self.studio.read(film, cuts=[self.cut])
        first = self.studio.known(film, self.path, readings, self.still[1], [self.cut], camera="inbox/path.json")
        done = self.run_it(self.second(), first)
        text = next(row["text"] for row in done.look if row["kind"] == "camera")
        self.assertRegex(text, rf"The feet of the first person, jobs/{first}, say (9|10|11) % larger than the body of the engine .*Copy the first person again with the same cameraPath and proportions=\{{\"whole\":1\.(09|1\d)\}}")
        self.assertFalse(done.rooms[0]["trusted"])

    def test_the_same_person_and_a_covered_one_are_refused_before_anything_is_fitted(self):
        again = self.studio.read(filmed(self.still, self.path, seed=9, noise=.5), (380, 0, 500, 854), cuts=[self.cut])
        with self.assertRaisesRegex(ValueError, rf"Shot 0 .* lie on the person of jobs/{self.first} in 8 of the 8 pictures"):
            self.run_it(again)
        # A shot that is left out is nobody's business.
        half = self.second(change=lambda points: points.__setitem__((slice(None), slice(0, self.cut), slice(11, 29), 3), .1))
        with self.assertRaisesRegex(ValueError, "half of this person or more is covered in 8 of the 8 pictures"):
            self.run_it(half)
        self.assertEqual([row["shot"] for row in self.run_it(half, shots=[1]).film["shots"]], [1])

    def test_a_person_who_jumps_at_a_cut_is_told(self):
        """In the second shot the room is turned about the first person: that one faced another way than the copy says."""
        r, p = turned(self.still, 0, (1.89, 0, 0))
        p[self.cut:] = [1.89*math.cos(.5), 0, -1.89*math.sin(.5)]+p[self.cut:]*[0, 1, 0]
        film = filmed((r, p), self.path, noise=.5)
        done = self.run_it(self.studio.read(film, cuts=[self.cut]))
        row = next(row for row in done.look if row["startFrame"] == self.cut and "At the cut" in row["text"])
        self.assertRegex(row["text"], r"At the cut before frame 8 this person comes to stand 0\.9 m beside the last place")
        np.testing.assert_allclose(self.apart(done), 1.89, atol=.05)

    def test_a_path_that_belongs_to_nobody_changes_nothing(self):
        """A camera from another program, or the one of an earlier round of the same person: no room, no size, and everything as it was."""
        source = self.second(size=1.1)
        self.studio.write("inbox/path.json", rows_of(self.path))
        done = self.run_it(source, cameraPath="inbox/path.json")
        self.assertEqual(done.rooms, [None, None])
        self.assertNotIn("From pelvis", done.note)
        self.assertEqual([row.shot.path.shape for row in done.asked], [(8, 8)]*2)
        with np.load(done.job/"solution.npz") as data:
            self.assertFalse({"size", "placedBy", "moved"} & json.loads(str(data["facts"][0])).keys())
        own = self.run_it(source, done.id)
        self.assertEqual(own.rooms, [None, None])
        np.testing.assert_array_equal(own.places, done.places)
        # Only somebody who says the size gets another one.
        self.assertGreater(float(abs(self.run_it(source, cameraPath="inbox/path.json", proportions=dict(whole=1.1)).places-done.places).max()), .2)
        with self.assertRaisesRegex(ValueError, "proportions.whole says how many times as large .* no room without cameraPath"):
            follow.validate(dict(source=source, proportions=dict(whole=1.1)))


if __name__ == "__main__":
    unittest.main()
