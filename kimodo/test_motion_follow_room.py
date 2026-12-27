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

import engine
import motion_follow as follow
import motion_follow_room as near
import motion_follow_solve as solver
import motion_hyperlink as link
import plugin
from test_motion_follow import NAMES, SIZE, Film, authored, going, hop, lens, rows_of, seen_by, step

WHOLE = 1280, 854                             # the picture of the film. The made-up films are 480 wide and stand in its middle
FOCAL = 900.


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


def leap(rises, tuck=0.):
    """Stands, and is off the floor by so many metres in some frames, with the feet drawn up by tuck metres in the middle of it."""
    r, p = authored(len(rises), [dict(frame=k, pelvis=dict(position=[0, .92+up, 0]), **{side+"Foot": dict(position=[x, up+tuck*(up > .05), 0]) for side, x in (("left", .1), ("right", -.1))}) for k, up in enumerate(rises)])
    return r, p


def flight(frames, t, height=None):
    """A jump that lasts so many frames in the middle of a shot, as high as it has to be. With height somebody lifts the person to that and holds it there."""
    rises, first = np.zeros(frames), (frames-t)//2
    x = np.arange(1, t)/t
    rises[first+1:first+t] = 9.81*(t/30)**2/2*x*(1-x) if height is None else height*np.clip(np.minimum(x, 1-x)*t/4, 0, 1)
    return rises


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

    def known(self, film, path, readings, places, cuts=(), camera=None, **more):
        """The job of somebody who was copied before. camera: the cameraPath of that job, if it had one."""
        self.number += 1
        name = f"{self.number:032x}"
        folder, edges = f"jobs/{name}", [0, *cuts, len(path)]
        with np.load(self.home/readings) as data:
            x, y, w, h = data["crop"]
        self.write(f"{folder}/request.json", dict(name="motion_follow", args=dict(source=readings, **more, **({} if camera is None else dict(cameraPath=camera)))))
        self.write(f"{folder}/lens.json", rows_of(path))
        self.write(f"{folder}/follow.json", dict(schema=follow.SCHEMA_ID, film={}, shots=[dict(startFrame=a, endFrame=b, takeStart=a) for a, b in zip(edges, edges[1:])]))
        np.savez(self.home/folder/"motion.npz", root_positions=places)
        marks = seen_by(film.marks, path)[0]+[(WHOLE[0]-SIZE[0])/2-x, -y]
        np.savez(self.home/folder/"drawn.npz", schema=follow.DRAWN, readings=link.sha256(self.home/readings), size=np.array([w, h]), picture=np.array(WHOLE),
                 views=np.tile([x+w/2, y+h/2, h], (len(edges)-1, 1)), frames=film.frames, marks=marks)
        return name

    def room(self, readings, job, whole=None, same=None):
        """What the worker finds out about these readings before it fits anything."""
        path = self.home/readings
        data, digest, name = follow.load(path), link.sha256(path), f"jobs/{job}/lens.json"
        part, views = follow.seen_from(name, data, digest)
        assert not part
        return near.Room(name, data, digest, follow.given_path(name, data["shots"], views)[0], whole, same)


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
                self.assertEqual((room.by[0], room.seen[0].off, room.solved[0]), ("floor", [], camera is None))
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

    def test_a_lift_is_none_the_less_one_if_it_is_short(self):
        """Nobody jumps 0.8 m high in two thirds of a second. Before, everything shorter than 0.8 s was a jump."""
        for t, height, size in ((20, .8, 1.), (14, .6, 1.), (20, .8, .8)):
            room = self.room(turned(leap(flight(44, t, height)), 0, (1.89, 0, 0)), size)
            with self.subTest(t, height=height, size=size):
                (a, b), = room.seen[0].off
                self.assertTrue(abs(a-(44-t)//2) <= 3 and abs(b-(44+t)//2) <= 3, (a, b))
                self.assertEqual(room.by[0], "floor")
                np.testing.assert_allclose(room.seen[0].lifted[a+4:b-3], (.92-.08)*size+height*size, atol=.1)

    def test_a_jump_is_none_even_if_it_is_a_good_one(self):
        """As high as the time in the air says, with straight legs or with the knees drawn up."""
        for t in (14, 18, 22):
            for tuck in (0., .3):
                for size in (1., .8):
                    r, p = leap(flight(44, t), tuck)
                    room = self.room(turned((r, p), 0, (1.89, 0, 0)), size)
                    with self.subTest(t, tuck=tuck, size=size):
                        self.assertGreater(float(np.nanmax(room.seen[0].high)), .12)
                        self.assertEqual(room.seen[0].off, [])

    def test_a_small_child_is_named_and_not_called_somebody_without_feet(self):
        room = self.room(turned(step(self.n), 0, (1.4, 0, 0)), .45)
        self.assertEqual((room.size[0], room.by[0]), (1., "size"))               # Nobody is made that small without a word.
        self.assertAlmostEqual(room.feet[0], .45, delta=.02)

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

    def test_a_person_read_anew_is_one_person_if_somebody_says_so(self):
        """The refusal says how. Whoever comes later finds that person once, and the last copy counts."""
        path, readings = self.path, self.studio.read(self.first)
        one = self.studio.known(self.first, path, readings, self.a[1])
        again = self.studio.read(filmed(self.a, path, seed=8, noise=3.))
        room = self.studio.room(again, one)
        with self.assertRaisesRegex(ValueError, rf'If this is meant to be the same person, read anew, say so with samePersonAs="{one}"\.'):
            room.refuse(0)
        room = self.studio.room(again, one, same=one)
        room.refuse(0)
        self.assertEqual((room.people, room.seen), ([], {}))
        anew = self.studio.known(filmed(self.a, path, seed=8, noise=3.), path, again, self.a[1], camera=f"jobs/{one}/lens.json", samePersonAs=one)
        room = self.studio.room(self.studio.read(self.second), anew)
        self.assertEqual(([other.job for other in room.people], room.first[0].job), ([anew], one))
        self.assertEqual(self.studio.room(again, anew).people, [])               # The next round of the new readings.
        # A job that is no part of the room, and a camera that belongs to nobody.
        with self.assertRaisesRegex(ValueError, f"samePersonAs names the job {'e'*32}, and cameraPath did not go through it. Copied in this room are {one}. Name the one of them"):
            self.studio.room(again, one, same="e"*32)

    def test_hips_and_legs_behind_a_desk_are_no_reason_to_refuse(self):
        """Shoulders and arms are free. The person is placed by the size in the picture, and that is told."""
        film = filmed(turned(step(self.n), 0, (2.4, 0, 0)), self.path)
        film.points[..., 23:, 3] = .1
        film.points[:, ::3, 15, 3] = .1                                          # Now and then a hand is behind it too.
        room, found, _ = self.look(film)
        room.refuse(0)
        self.assertEqual((int(found.half.sum()), int(found.blind.sum()), room.by[0]), (self.n, 0, "size"))
        film.points[..., 11:15, 3] = .1
        with self.assertRaisesRegex(ValueError, "half of this person or more is covered in 40 of the 40 pictures"):
            self.look(film)[0].refuse(0)


class HangingTests(unittest.TestCase):
    """The fit of a person of another size sees a room of another size, and what hangs in the air there has to come down to where it was."""

    def answer(self, p, size, **q):
        n = len(p)
        pose = solver.USUAL.repeat(n, 1)
        for name, value in q.items():
            pose[:, solver.column(name)] = value
        return solver.Answer(0, n, dict(size=size), np.zeros((n, 8)), p=np.float32(p), root=np.zeros((n, 3), np.float32), q=pose.numpy(), camera=np.zeros(5), proportions=np.ones(5), contact=np.ones((n, 2, 3)), grip=np.zeros((0, 2, 16)))

    def feet(self, answer):
        import torch
        return solver.sole(*solver.pose(*(torch.tensor(getattr(answer, key)) for key in ("p", "root", "q"))))[..., 1].amin((1, 2)).numpy()

    def test_it_hangs_as_high_as_it_was_and_whoever_stands_stays_put(self):
        ground = -self.feet(self.answer(np.zeros((1, 3)), 1.))[0]
        up = np.clip((np.arange(60)-20)/12, 0, 1)*1.5
        for size in (.6, .9, 1.1):
            answer = self.answer(np.stack([0*up, up+ground, 0*up], 1), size)
            more = near.hanging(answer)
            with self.subTest(size):
                np.testing.assert_array_equal(more[:20], 0)                      # On the floor.
                np.testing.assert_allclose((up+more)[48:], size*1.5, atol=.012)
                self.assertGreaterEqual(float((up+more).min()), -1e-6)
                self.assertLess(float(abs(np.diff(more, 2)).max()), .012)        # No jerk where it is lifted: less than a third of what the weight of a body does in a frame.
        self.assertIsNone(near.hanging(self.answer(np.stack([0*up, up+ground, 0*up], 1), 1.)))
        self.assertIsNone(near.hanging(self.answer(np.tile([0, ground, 0], (60, 1)), .7)))

    def test_whose_hands_carry_the_body_does_not_sink(self):
        """Upside down on the hands: the feet are high up, and nothing hangs."""
        answer = self.answer(np.tile([0, 1.35, 0], (30, 1)), .8)
        answer.root[:, 1] = 180.
        import torch
        _, xyz = solver.pose(*(torch.tensor(getattr(answer, key)) for key in ("p", "root", "q")))
        answer.p[:, 1] += .08-float(xyz[..., 1].min())
        self.assertGreater(float(self.feet(answer).min()), 1.)
        self.assertIsNone(near.hanging(answer))


class ReportTests(unittest.TestCase):
    @patch.object(near, "leaning", return_value=0.)
    def test_collision_warning_is_shown(self, _):
        room, other, answer, places = self.pair(6)
        rows, report = room.told(0, answer, places)
        shown, written = follow.listed([], [dict(kind="unseen", weight=12., text="legs")]*210+rows)
        self.assertEqual((len(shown), len(written)), (6, 211))
        self.assertIn("two bodies", shown[0]["text"])
        cut = follow.end_rows([(0, 6)], "cut short")
        shown, _ = follow.listed([], rows*8+cut)
        self.assertEqual(shown[0]["text"], "cut short")

    def test_explicit_correction(self):
        room, other, answer, places = self.pair(6)
        room.size[0], answer.facts["size"] = .61, .60
        continued = room.goes_on(0, answer)
        self.assertEqual((continued, room.size[0]), (False, .61))

    @patch.object(near, "leaning", return_value=0.)
    def test_shot_overrides_default(self, _):
        room, other, answer, places = self.pair(6)
        places[:, 0], places[:, 2] = 2.7, -1.
        args = dict(cameras=[dict(focalPixels=500, pitch=0), dict(shot=0, roll=0)])
        room.first[0] = near.Other("first", args, other.place, other.path, other.drawn, "first")
        self.assertEqual(follow.asked_for(args, 0, (0, 6))["camera"], dict(roll=0))
        rows, report = room.told(0, answer, places)
        self.assertFalse(report["trusted"], report)

    @patch.object(near, "leaning", return_value=0.)
    def test_collision_below_closest(self, _):
        room, other, answer, places = self.pair(6)
        places[:, 0] = 1.
        places[:2, :2] = [[.05, .60], [.11, .40]]
        rows, report = room.told(0, answer, places)
        self.assertFalse(report["trusted"], report)
        self.assertEqual(rows[0]["frame"], 1)

    @patch.object(near, "leaning", return_value=0.)
    def test_desks(self, _):
        room, other, answer, places = self.pair(30)
        places[:, 0] = 1.
        found = room.seen[0]
        found.half[[0, 1, 28, 29]] = True
        found.blind = np.zeros(30, bool)
        for hidden, expected in ((False, [(0, 2), (28, 30)]), (True, [(0, 2)])):
            found.blind[28:] = hidden
            rows, report = room.told(0, answer, places)
            self.assertEqual([(n["startFrame"], n["endFrame"]) for row in rows for n in row["notes"]], expected)

    @patch.object(near, "leaning", return_value=0.)
    def test_missing_positions_do_not_count_as_observations(self, _):
        room, other, answer, places = self.pair(12)
        places[:, 0] = 1.
        other.place[:4] = np.nan
        _, report = room.told(0, answer, places)
        self.assertEqual(report["people"][0]["madeUpFrames"], [[0, 4]])

    @patch.object(near, "leaning", return_value=0.)
    def test_camera_offset_and_trust_agree(self, _):
        room, _, answer, places = self.pair(6)
        places[:, 0] = 1.
        room.readings.update(size=(640, 720), corner=(120, 0), picture=(1280, 720))
        rows, report = room.told(0, answer, places)
        self.assertFalse(report["trusted"])
        self.assertIn("crop", rows[0]["text"])

    def test_short_answer(self):
        people = [dict(job=f"{k:032x}", apartMetres=[.6, 1.22, 2.09], unsureMetres=.24) for k in range(16)]
        films = [dict(shot=k, room=dict(people=people, trusted=False)) for k in range(64)]
        note = near.sentence(films)
        self.assertLess(len(note), 650)
        self.assertIn("follow.json", note)
        self.assertIn("not to be trusted", note)
        films[0]["room"] = dict(people=[dict(people[0], unsureMetres=.03)], trusted=True, firstPersonMetres=near.TALL)
        note = near.sentence(films)
        self.assertIn("0.03 m", note)
        self.assertIn("1.76 m", note)

    def test_long_summary_keeps_the_scale_and_the_next_step(self):
        person = dict(job="a"*32, apartMetres=[1., 1., 1.], unsureMetres=.12)
        films = [dict(shot=k, room=dict(people=[person], trusted=True, firstPersonMetres=near.TALL)) for k in range(40)]
        note = near.sentence(films)
        self.assertLessEqual(len(note), 176)
        for word in ("1.76 m", "0.12 m", "follow.json"):
            self.assertIn(word, note)

    @patch.object(near, "leaning", return_value=0.)
    def test_partial_camera(self, _):
        room, other, answer, places = self.pair(12)
        places[:, 0] = 1.
        other.place[0] = np.nan
        other.path[1:, 0] += 1
        rows, report = room.told(0, answer, places)
        self.assertFalse(report["trusted"], report)
        self.assertNotIn("apartMetres", report["people"][0])

    def test_earlier_name_of_same_person(self):
        a = near.Other("A", {}, None, None, None, "one")
        b = near.Other("B", dict(samePersonAs="A"), None, None, None, "two")
        self.assertEqual([p.job for p in near.others([b, a], "three", "A")], [])
        self.assertEqual(near.others([b, a], "one", None), [])
        self.assertEqual(near.others([b, a], "three", None), [b])

    def test_only_heels_and_toes_covered(self):
        room, other, answer, places = self.pair(8)
        found = room.seen[0]
        points = np.ones((1, 8, 33, 7))
        points[:, :, near.FEET, :2] = 75
        room.readings.update(points=points, size=(100, 100))
        mask = np.zeros((8, 2, 2), bool)
        mask[:, 1, 1] = True
        found.mine, found.there, found.gone = found.at, found.known, ~found.known
        found.theirs = {other.job: (mask, np.zeros(2), (100, 100))}
        found.sizes = SimpleNamespace(near=np.full(8, 7.), unseen=np.zeros((8, 33), bool))
        covered = room._cover(0, found)
        self.assertEqual(room.readings["points"][0, 0, near.FEET, 3].tolist(), [.1]*4)
        self.assertTrue(covered)
        self.assertFalse(np.isfinite(found.sizes.larger).any())

    def pair(self, n):
        path = stands(n, (0., 1.2, 5.), (0., 1., 0.))
        other = near.Other("first", {}, np.zeros((n, 3)), path.copy(), (np.arange(n), None), "first")
        other.observed = np.ones(n, bool)
        room = near.Room("", dict(count=n, shots=[(0, n)]), "second", {0: path}, whole=1.)
        room.first[0], room.nearby[0], room.solved[0] = other, [other], True
        empty = np.zeros(n, bool)
        room.seen[0] = SimpleNamespace(start=0, end=n, at=np.arange(n), changed=False, known=~empty, read={}, astray={}, same={}, passes={}, half=empty, notes=None,
                                       blind=empty, covers={}, off=[], first=1.)
        return room, other, SimpleNamespace(path=path, facts=dict(size=1., placedBy="given")), np.zeros((n, 3))

    @patch.object(near, "leaning", return_value=0.)
    def test_walk_past(self, _):
        room, other, answer, places = self.pair(121)
        places[:, 0], places[:, 2] = .6, np.linspace(-2, 2, len(places))
        rows, report = room.told(0, answer, places)
        one = report["people"][0]
        self.assertEqual(one["fartherMetres"], 0.)
        self.assertGreater(one["unsureMetres"], .2, report)
        self.assertFalse(report["trusted"])
        self.assertTrue(rows)


class WorkerTests(RoomCase):
    """From the request to the files. The solver hands back the start of the fit: the standing body where the picture shows it, with both feet on the floor."""

    n, cut = 16, 8

    def test_foot_notes_control_the_floor_and_final_position(self):
        film = filmed(turned(self.still, at=(1.89, 0, 0)), self.path, noise=.5)
        clean = self.run_it(self.studio.read(film, cuts=[self.cut]))
        notes = [dict(kind="points", frame=i, points={name: film.points[0, i, j, :2].tolist()
                      for name, j in solver.POINTS.items() if j in near.FEET}) for i in range(self.n)]
        for error in ((20, 0), (0, 25)):
            with self.subTest(error):
                wrong = copy.deepcopy(film)
                wrong.points[:, :, near.FEET, :2] += error
                fixed = self.run_it(self.studio.read(wrong, cuts=[self.cut]), notes=notes)
                np.testing.assert_allclose(fixed.places, clean.places, atol=.03)
                self.assertEqual([row["placedBy"] for row in fixed.rooms], ["floor"]*2)
        ignored = self.run_it(clean.source, notes=[dict(kind="ignore", startFrame=0, endFrame=self.cut, limbs=["left-leg", "right-leg"])])
        self.assertEqual([row["placedBy"] for row in ignored.rooms], ["size", "floor"])

    def test_retained_shot_keeps_its_camera_chain(self):
        first = filmed(self.still, self.path, noise=.5)
        source = self.studio.read(first, cuts=[self.cut])
        a = self.studio.known(first, self.path, source, self.still[1], [self.cut])
        report = self.studio.home/"jobs"/a/"follow.json"
        data = plugin.read(report)
        data["film"]["shots"] = [dict(shot=0, cameraDegrees=17.)]
        plugin.save(report, data)
        b = self.run_it(self.second(size=.8, part=None), a, proportions=dict(whole=.8))
        edit = self.run_it(b.source, cameraPath=None, previous=f"jobs/{b.id}/solution.npz", shots=[1])
        c = self.run_it(self.second((.95, 0, 0), part=None), edit.id, proportions=dict(whole=1.))
        np.testing.assert_allclose(c.asked[0].shot.path[:, :6], self.path[:self.cut, :6], atol=1e-6)
        self.assertEqual([[one["job"] for one in row["people"]] for row in c.rooms], [[edit.id, a], [edit.id]])
        self.assertEqual(c.rooms[0]["firstPersonMetres"], 1.76)
        self.assertFalse(c.rooms[0]["trusted"])
        self.assertTrue(any(a in row["text"] and "moving camera" in row["text"] for row in c.look))

    def test_first_fit_ignored_legs_do_not_set_the_floor(self):
        ignore = dict(kind="ignore", startFrame=0, endFrame=self.cut, limbs=["left-leg", "right-leg"])
        one = self.run_it(self.readings, cameraPath=None, notes=[ignore])
        edit = self.run_it(self.readings, cameraPath=None, previous=f"jobs/{one.id}/solution.npz", shots=[1])
        room = self.studio.room(self.second(), edit.id)
        self.assertIsNone(room.seen[0].first)
        self.assertFalse(room.seen[0].floor)

    def test_retained_shot_keeps_its_identity(self):
        b = self.run_it(self.second(part=None), samePersonAs=self.first)
        edit = self.run_it(b.source, previous=f"jobs/{b.id}/solution.npz", shots=[1])
        c = self.run_it(self.second((.95, 0, 0), part=None), edit.id)
        self.assertEqual([[one["job"] for one in row["people"]] for row in c.rooms], [[edit.id], [edit.id, self.first]])

    def test_a_solution_without_camera_job_uses_the_original_request(self):
        first = self.run_it(self.second(part=None))
        path = first.job/"solution.npz"
        saved = engine.arrays(path)
        saved.pop("cameraJob", None)
        np.savez(path, **saved)
        edit = self.run_it(first.source, cameraPath=None, previous=f"jobs/{first.id}/solution.npz", shots=[1])
        later = self.studio.room(self.second((.95, 0, 0), part=None), edit.id)
        self.assertEqual(later.first[0].job, self.first)
        self.assertEqual(later.first[1].job, edit.id)

    def test_a_retained_shot_without_saved_sources_uses_the_request_that_fitted_it(self):
        first = self.run_it(self.second(part=None), samePersonAs=self.first)
        edit = self.run_it(first.source, previous=f"jobs/{first.id}/solution.npz", cameraPath=None, shots=[1])
        for file in ("solution.npz", "drawn.npz"):
            saved = engine.arrays(edit.job/file)
            np.savez(edit.job/file, **{key: value for key, value in saved.items() if key not in ("cameraJob", "samePersonAs")})
        rewrite = self.run_it(first.source, previous=f"jobs/{edit.id}/solution.npz", cameraPath=None, shots=[1])
        for job in (edit.id, rewrite.id):
            with self.subTest(job):
                later = self.studio.room(self.second((.95, 0, 0), part=None), job)
                self.assertEqual(later.first[0].job, self.first)
                self.assertEqual([one.job for one in later.nearby[0]], [job])

    def test_scaled_shot_reopens_far_from_the_origin(self):
        for x in (380., 450.):
            with self.subTest(x):
                path = self.path.copy()
                path[:, [0, 3]] += x
                camera = self.studio.write("inbox/far.json", rows_of(path))
                args = dict(cameraPath=camera, proportions=dict(whole=.4))
                one = self.run_it(self.readings, **args)
                again = self.run_it(self.readings, previous=f"jobs/{one.id}/solution.npz", **args)
                self.assertFalse(again.asked)
                np.testing.assert_array_equal(again.places, one.places)

    def test_scaled_shot_rejects_a_position_outside_the_room(self):
        camera = self.studio.write("inbox/near.json", rows_of(self.path))
        one = self.run_it(self.readings, cameraPath=camera, proportions=dict(whole=.4))
        path = one.job/"solution.npz"
        saved = engine.arrays(path)
        saved["p"][:, 0] = 999
        saved["facts"] = [json.dumps(dict(json.loads(row), moved=[10., 0.])) for row in saved["facts"]]
        np.savez(path, **saved)
        with self.assertRaisesRegex(ValueError, "previous cannot be used"):
            follow.load_answers(path, str(saved["readings"]), [(0, self.cut), (self.cut, self.n)])

    def test_a_slower_reading_still_identifies_the_same_person(self):
        first = filmed(self.still, self.path, noise=.5)
        first.frames, first.points = first.frames[::2], first.points[:, ::2]
        camera = self.studio.write("inbox/sparse.json", rows_of(self.path))
        one = self.run_it(self.studio.read(first, cuts=[self.cut]), cameraPath=camera)
        with self.assertRaisesRegex(ValueError, "samePersonAs"):
            self.run_it(self.readings, one.id)

    def test_previous_keeps_original_camera_settings(self):
        # Change the default but refit only the second shot.
        one = self.run_it(self.readings, cameraPath=None, cameras=[dict(focalPixels=900, pitch=0), dict(shot=0, roll=0)])
        two = self.run_it(self.readings, cameraPath=None, cameras=[dict(focalPixels=900, pitch=0)],
                          shots=[1], previous=f"jobs/{one.id}/solution.npz")
        other = near._other(f"jobs/{two.id}/lens.json", self.n)
        self.assertEqual(other.fixed, [(0, 8, set()), (8, 16, {"focalPixels", "pitch"})])

    def test_first_camera_can_be_estimated_in_only_one_shot(self):
        self.studio.write("inbox/known.json", rows_of(self.path))
        one = self.run_it(self.readings, cameraPath=None)
        two = self.run_it(self.readings, cameraPath="inbox/known.json", previous=f"jobs/{one.id}/solution.npz", shots=[1])
        later = self.run_it(self.second(), two.id)
        self.assertEqual([row.get("firstPersonMetres") for row in later.rooms], [1.76, None])
        self.assertIn("1.76 m", later.note)

    def test_confirmed_picture_survives_a_third_copy(self):
        source = self.second(part=None, change=lambda points: points.__setitem__((slice(None), slice(3, 6)), np.nan))
        two = self.run_it(source, notes=[dict(kind="points", frame=4, points=dict(leftHip=[800, 400]))])
        three = self.studio.room(self.second((.95, 0, 0), part=None), two.id)
        self.assertEqual(three.seen[0].read[two.id][3:6].tolist(), [False, True, False])

    def test_camera_movement_only_matters_when_assumed_still(self):
        film = filmed(self.still, self.path)
        moved = np.column_stack([np.linspace(0, 1000, self.n), np.zeros(self.n)])
        source = self.studio.read(film, cuts=[self.cut], went=moved)
        one = self.run_it(source, cameraPath=None)
        self.assertGreater(one.film["shots"][0]["cameraDegrees"], 10)
        self.assertTrue(near._other(f"jobs/{one.id}/lens.json", self.n).warnings)
        self.studio.write("inbox/moving.json", rows_of(self.path))
        external = self.run_it(source, cameraPath="inbox/moving.json")
        self.assertFalse(near._other(f"jobs/{external.id}/lens.json", self.n).warnings)

    def test_external_scale(self):
        film = filmed(self.still, self.path, size=1.2)
        first = self.studio.known(film, self.path, self.studio.read(film), self.still[1], [self.cut],
                                  camera="inbox/path.json", proportions=dict(whole=1.2))
        room = self.studio.room(self.second(size=1.2), first, whole=1.)
        self.assertEqual(room.size[0], 1.2)
        done = self.run_it(self.second(size=1.2), first, proportions=dict(whole=1.))
        self.assertEqual(done.rooms[0]["size"], 1.)
        np.testing.assert_allclose(done.asked[0].shot.path[:, :6], self.path[:self.cut, :6]/1.2, atol=1e-6)

    def test_read_start(self):
        film = filmed(self.still, self.path)
        first = self.studio.known(film, self.path, self.studio.read(film, start=0.), self.still[1], [self.cut])
        second = filmed(turned(self.still, 0, (1.89, 0, 0)), self.path)
        later = self.studio.read(second, cuts=[self.cut], start=5.)
        self.assertTrue(self.studio.room(later, self.first).people)
        self.assertTrue(self.studio.room(self.second(), first).people)
        with self.assertRaisesRegex(ValueError, "5.*read.start.*0"):
            self.studio.room(later, first)

    def test_keep_crop_warning(self):
        first = filmed(self.still, self.path)
        read = self.studio.read(first, (120, 0, 640, 720), cuts=[self.cut])
        job = self.studio.known(first, self.path, read, self.still[1], [self.cut])
        done = self.run_it(self.second(), job)
        self.assertIn("200 pixels", done.note)
        again = self.run_it(done.source, job, previous=f"jobs/{done.id}/solution.npz")
        self.assertFalse(again.asked)
        self.assertIn("200 pixels", again.note)
        self.assertFalse(any(room["trusted"] for room in again.rooms))

    def test_equal_crops_after_rewrite(self):
        crop = (120, 0, 640, 720)
        film = filmed(self.still, self.path, noise=.5)
        read = self.studio.read(film, crop, cuts=[self.cut])
        one = self.run_it(read, cameraPath=None)
        file = one.job/"drawn.npz"
        with np.load(file) as data:
            old = {k: data[k] for k in ("schema", "readings", "frames", "marks", "size")}
        np.savez(file, **old)
        film.points[..., 0] += 1
        again = self.studio.read(film, crop, cuts=[self.cut])
        self.assertIn("only a part", self.run_it(again, one.id).note)
        rewrite = self.run_it(read, cameraPath=None, previous=f"jobs/{one.id}/solution.npz")
        self.assertFalse(rewrite.asked)
        np.testing.assert_array_equal(rewrite.places, one.places)
        with self.assertRaisesRegex(ValueError, "samePersonAs"):
            self.run_it(again, rewrite.id)
        self.assertEqual(self.run_it(again, rewrite.id, samePersonAs=rewrite.id).rooms, [None, None])

    def test_third_sees_only_kept_pictures(self):
        a = filmed(self.still, self.path, seed=3, noise=.5)
        b = filmed(turned(self.still, 0, (1.89, 0, 0)), self.path, noise=.5, outline=True)
        b.points[:, 3:6] = a.points[:, 3:6]
        two = self.run_it(self.studio.read(b, cuts=[self.cut]))
        self.assertEqual(two.rooms[0]["people"][0]["sameReadingFrames"], [3, 4, 5])
        three = self.studio.room(self.second((.95, 0, 0), part=None), two.id)
        found = three.seen[0]
        self.assertEqual(found.read[two.id].tolist(), [True]*3+[False]*3+[True]*2)
        self.assertFalse(found.theirs[two.id][0][3:6].any())

    def test_each_observation_mask_uses_its_own_picture_times(self):
        first = filmed(self.still, self.path, noise=.5)
        first.points[:, 3] = np.nan
        self.studio.write("inbox/path.json", rows_of(self.path))
        one = self.run_it(self.studio.read(first, cuts=[self.cut]), cameraPath="inbox/path.json")
        second = filmed(turned(self.still, 0, (1.89, 0, 0)), self.path, noise=.5)
        second.frames, second.points = second.frames[::2], second.points[:, ::2]
        two = self.run_it(self.studio.read(second, cuts=[self.cut]), one.id)
        self.assertEqual(two.rooms[0]["people"][0].get("madeUpFrames"), [[3, 4]])
        self.assertNotIn("madeUpFrames", two.rooms[1]["people"][0])

    def test_missing_source_does_not_confirm_every_frame_of_an_old_job(self):
        film = filmed(self.still, self.path, noise=.5)
        source = self.studio.read(film, cuts=[self.cut])
        one = self.studio.known(film, self.path, source, self.still[1], [self.cut])
        (self.studio.home/source).write_bytes(b"replaced in another window")
        two = self.run_it(self.second(), one, proportions=dict(whole=1.))
        self.assertFalse(any(row["trusted"] for row in two.rooms))
        self.assertNotIn("apartMetres", two.rooms[0]["people"][0])
        self.assertTrue(any(one in row["text"] and "readings" in row["text"] for row in two.look))

    def test_split_doubts(self):
        film = filmed(self.still, self.path)
        first = self.studio.known(film, self.path, self.studio.read(film), self.still[1])
        file = self.studio.home/"jobs"/first/"follow.json"
        data = plugin.read(file)
        data["film"]["shots"] = [dict(shot=0, room=dict(trusted=False))]
        plugin.save(file, data)
        done = self.run_it(self.second(), first)
        self.assertEqual([row["trusted"] for row in done.rooms], [False, False])

    def test_inherited_camera(self):
        for warning in (dict(cameraDegrees=16.6), dict(cameraDegrees=None, backgroundLost=True)):
            film = filmed(self.still, self.path)
            first = self.studio.known(film, self.path, self.studio.read(film), self.still[1])
            file = self.studio.home/"jobs"/first/"follow.json"
            data = plugin.read(file)
            data["film"]["shots"] = [dict(shot=0, **warning)]
            plugin.save(file, data)
            with self.subTest(warning):
                done = self.run_it(self.second(), first)
                self.assertEqual([row["trusted"] for row in done.rooms], [False, False])
                self.assertTrue(any(first in row["text"] and "shot 0" in row["text"] for row in done.look))

    def test_previous_knows_the_people(self):
        source = self.second()
        two = self.run_it(source)
        film = filmed(self.still, self.path, seed=7)
        other = self.studio.known(film, self.path, self.studio.read(film), self.still[1], [self.cut])
        for args in (dict(samePersonAs=self.first), dict(first=other)):
            with self.subTest(args):
                again = self.run_it(source, previous=f"jobs/{two.id}/solution.npz", **args)
                self.assertEqual([one.shot.number for one in again.asked], [0, 1])
        # The same camera numbers, but now there is a first person to measure against.
        self.studio.write("inbox/path.json", rows_of(self.path))
        source = self.second(part=None, size=.9)
        plain = self.run_it(source, cameraPath="inbox/path.json")
        shared = self.run_it(source, previous=f"jobs/{plain.id}/solution.npz")
        self.assertEqual([one.shot.number for one in shared.asked], [0, 1])
        self.assertEqual([room["placedBy"] for room in shared.rooms], ["floor", "floor"])

    def test_kept_shot_is_not_filtered_by_a_new_identity(self):
        film = filmed(turned(self.still, 0, (1.89, 0, 0)), self.path, noise=.5)
        film.points[:, self.cut:] = filmed(self.still, self.path, seed=6, noise=.5).points[:, self.cut:]
        source = self.studio.read(film, cuts=[self.cut])
        one = self.run_it(source, samePersonAs=self.first)
        two = self.run_it(source, previous=f"jobs/{one.id}/solution.npz", shots=[0])
        self.assertEqual(two.result["notFitted"], [1])
        np.testing.assert_array_equal(two.places[self.cut:], one.places[self.cut:])
        self.assertFalse(two.rooms[1]["trusted"])
        self.assertNotIn("apartMetres", two.rooms[1]["people"][0])
        self.assertTrue(engine.arrays(two.job/"drawn.npz")["observed"].all())

    def test_kept_shot_keeps_discarded_passes_without_camera_path(self):
        film = filmed(turned(self.still, 0, (1.89, 0, 0)), self.path, noise=.5)
        first = filmed(self.still, self.path, seed=3, noise=.5)
        film.points[:, 3:6] = first.points[:, 3:6]
        film.points[0, 2] = first.points[0, 2]
        source = self.studio.read(film, cuts=[self.cut])
        one = self.run_it(source)
        two = self.run_it(source, previous=f"jobs/{one.id}/solution.npz", cameraPath=None, shots=[1])
        self.assertEqual(two.result["shots"][0]["picturesWithPerson"], 5)
        for key in ("observed", "discarded"):
            np.testing.assert_array_equal(engine.arrays(two.job/"drawn.npz")[key], engine.arrays(one.job/"drawn.npz")[key])

    def plain_solution(self, source):
        """A plain eight-column camera with no room metadata."""
        self.studio.write("inbox/plain.json", rows_of(self.path))
        one = self.run_it(source, cameraPath="inbox/plain.json")
        file = one.job/"solution.npz"
        saved = engine.arrays(file)
        saved.pop("people", None)
        np.savez(file, **saved)
        return one

    def test_old_full_frame_solution_can_be_rewritten_and_read_back(self):
        source = self.studio.read(filmed(self.still, self.path, seed=6, noise=.5), cuts=[self.cut])
        one = self.plain_solution(source)
        two = self.run_it(source, previous=f"jobs/{one.id}/solution.npz")
        self.assertFalse(two.asked)
        np.testing.assert_array_equal(two.places, one.places)
        self.assertFalse(any(row["trusted"] for row in two.rooms))
        old, new = (engine.arrays(done.job/"solution.npz") for done in (one, two))
        self.assertEqual(old["path"].shape[1], 8)
        np.testing.assert_array_equal(old["path"], new["path"])
        for key in ("asked", "facts"):
            self.assertEqual(list(map(json.loads, old[key])), list(map(json.loads, new[key])))
        repeat = self.run_it(source, previous=f"jobs/{two.id}/solution.npz")
        self.assertEqual((repeat.asked, repeat.rooms), ([], two.rooms))

    def test_external_scale_survives_a_partial_edit(self):
        self.studio.write("inbox/external.json", rows_of(self.path))
        one = self.run_it(self.readings, cameraPath="inbox/external.json", proportions=dict(whole=1.2))
        two = self.run_it(self.readings, cameraPath="inbox/external.json", proportions=dict(whole=1.1),
                          previous=f"jobs/{one.id}/solution.npz", shots=[1])
        other = self.run_it(self.second(), two.id, proportions=dict(whole=1.))
        self.assertEqual([row["size"] for row in other.rooms], [1., 1.])
        for row, scale in zip(other.asked, (1.2, 1.1)):
            np.testing.assert_allclose(row.shot.path[:, :6], self.path[row.shot.start:row.shot.end, :6]/scale, atol=1e-6)

    def test_unfinished_camera_is_not_a_complete_take(self):
        one = self.run_it(self.readings, cameraPath=None, shots=[1])
        for state in ("running", "cancelled", "failed"):
            plugin.save(one.job/"status.json", dict(id=one.id, state=state))
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "kimodo_status"):
                follow.path_file(f"jobs/{one.id}/lens.json")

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
        args = {key: value for key, value in dict(dict(source=source, cameraPath=f"jobs/{first or self.first}/lens.json", effort="draft"), **args).items() if value is not None}
        plugin.save(job/"request.json", dict(name="motion_follow", args=args, expectedSources={}))
        plugin.save(job/"status.json", dict(id=name, state="running", stage="queued"))
        with patch.object(solver, "solve", solve), redirect_stderr(io.StringIO()):
            engine.work(job)
        status = plugin.read(job/"status.json")
        if status["state"] != "done":
            raise ValueError(status.get("error"))
        report = plugin.read(job/"follow.json")
        Draft202012Validator(json.loads((Path(__file__).parents[1]/"docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))).validate(status["rlink"])
        return SimpleNamespace(id=name, source=source, job=job, asked=asked, note=status["result"]["note"], look=report["look"], result=status["result"], link=status["rlink"], film=status["rlink"]["film"], places=engine.arrays(job/"motion.npz")["root_positions"],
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
                self.assertRegex(done.note, rf"From pelvis to pelvis along the floor it is 1\.\d\d m in shot 0, 1\.\d\d m in shot 1 to the person of jobs/{self.first}, give or take 0\.0\d m\. ")
                self.assertTrue(all(.05 < row["people"][0]["unsureMetres"] <= .1 for row in done.rooms))
                self.assertNotIn("not to be trusted", done.note)
                self.assertEqual([row for row in done.look if row["kind"] in ("camera", "unseen")], [])
                # The camera is that of the first person, and the report says how far this one is from it.
                self.assertEqual(plugin.read(done.job/"lens.json"), plugin.read(self.studio.home/"jobs"/self.first/"lens.json"))
                self.assertAlmostEqual(done.rooms[0]["awayMetres"], np.hypot(1.89-.945, 4.4), delta=.1)
                self.assertEqual(done.film["shots"][0]["room"], done.rooms[0])
        self.assertFalse({"size", "placedBy", "moved"} & done.result["shots"][0].keys())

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
        np.testing.assert_array_equal(engine.arrays(again.job/"drawn.npz")["marks"], engine.arrays(one.job/"drawn.npz")["marks"])
        # Also without the room: the answer remembers its own place.
        other = self.run_it(source, previous=f"jobs/{one.id}/solution.npz", shots=[0], cameraPath=f"jobs/{one.id}/lens.json", notes=[dict(kind="hand", side="left", place="belt", startFrame=1, endFrame=5)])
        self.assertEqual([(row.shot.number, row.before is not None) for row in other.asked], [(0, True)])
        np.testing.assert_array_equal(other.places[self.cut:], one.places[self.cut:])
        np.testing.assert_allclose(other.places[:self.cut], one.places[:self.cut], atol=.02)
        # Another size is another room, and the earlier answer is no start for it.
        larger = self.run_it(source, previous=f"jobs/{one.id}/solution.npz", proportions=dict(whole=1.))
        self.assertEqual([(row.before, row.proportions) for row in larger.asked], [(None, {})]*2)

    def test_an_answer_that_never_asked_for_the_size_is_told(self):
        """An eight-column path and a fit that used only the camera."""
        for size, trusted in ((1., True), (.9, False)):
            source = self.second(size=size, part=None)
            one = self.plain_solution(source)
            previous = f"jobs/{one.id}/solution.npz"
            again = self.run_it(source, previous=previous)
            np.testing.assert_array_equal(one.places, again.places)
            texts = [row["text"] for row in again.look if "did not ask" in row["text"]]
            with self.subTest(size):
                self.assertEqual((again.asked, [row["trusted"] for row in again.rooms], len(texts)), ([], [trusted]*2, 0 if trusted else 2))
                self.assertTrue(trusted or re.search(r"did not ask how large the person is, and the feet say (9|10|11) % smaller than the first person\. .* shots=\[0\]", texts[0]), texts)
            self.assertEqual([row.before is None for row in self.run_it(source, previous=previous, shots=[0]).asked], [not trusted])

    def test_whose_own_place_is_doubtful_is_at_no_sure_distance_from_a_third_one(self):
        def cut_off(points):
            points[:, :self.cut, 25:, 3] = .05
        two = self.run_it(self.second((-.9, 0, 0), part=None, change=cut_off))
        self.assertEqual([row["trusted"] for row in two.rooms], [False, True])
        three = self.run_it(self.second((.95, 0, 0), part=None), two.id)
        self.assertEqual([row["trusted"] for row in three.rooms], [False, True])
        row, = (row for row in three.look if row["kind"] == "camera")
        self.assertTrue(row["shot"] == 0 and row["text"].startswith(f"The report on the person of jobs/{two.id} does not trust the place"), row["text"])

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

    def test_the_metres_go_by_the_first_person_and_that_is_said(self):
        """Both are a tenth smaller than the engine's body. The camera is found around a body of its size, so this room is larger than the real one, and nothing in the film tells."""
        from motion_skin import body
        self.assertAlmostEqual(near.TALL, float(np.ptp(body()["points"][:, 1])), delta=.005)
        path = near.smaller(self.path, .9)                                       # As it is found.
        film = filmed(self.still, path, seed=3, noise=.5)
        first = self.studio.known(film, path, self.studio.read(film, cuts=[self.cut]), self.still[1], [self.cut])
        done = self.run_it(self.studio.read(filmed(turned(self.still, 0, (1.89/.9, 0, 0)), path, noise=.5), cuts=[self.cut]), first)
        np.testing.assert_allclose(self.apart(done)*.9, 1.89, atol=.05)
        self.assertRegex(done.note, r"From pelvis to pelvis .* These metres count as if the first person were 1\.76 m tall, like the engine's body: for somebody of 1\.60 m take 0\.91 of them\. ")
        self.assertEqual([row["firstPersonMetres"] for row in done.rooms], [1.76]*2)
        # A camera that somebody measured has metres of its own.
        film = filmed(self.still, self.path, seed=3, noise=.5)
        first = self.studio.known(film, self.path, self.studio.read(film, cuts=[self.cut]), self.still[1], [self.cut], camera="inbox/path.json")
        done = self.run_it(self.second(), first)
        self.assertNotIn("These metres count", done.note)
        self.assertNotIn("firstPersonMetres", done.rooms[0])

    def test_frames_without_one_of_the_two_are_not_counted(self):
        """The first person walks out of the picture, then the second one. Where nobody was read the place is made up."""
        for gone, told in ((3, 5), (2, 6)):
            film, places = filmed(self.still, self.path, seed=3, noise=.5), self.still[1].copy()
            film.points[:, gone:self.cut] = np.nan
            places[gone:self.cut, 0] -= np.arange(1, self.cut-gone+1)*.2         # The copy went on somewhere.
            first = self.studio.known(film, self.path, self.studio.read(film, cuts=[self.cut]), places, [self.cut])
            done = self.run_it(self.second(), first)
            room, one = done.rooms[0], done.rooms[0]["people"][0]
            row, = (row for row in done.look if row["kind"] == "unseen")
            with self.subTest(gone):
                self.assertEqual(one["madeUpFrames"], [[gone, self.cut]])
                self.assertRegex(row["text"], rf"^The person of jobs/{first} was not read at the frames {gone} to 7, so the place there is made up\. ")
                self.assertEqual((room["trusted"], "apartMetres" in one, "fartherMetres" in one), ((True,)*3, (False,)*3)[gone == 2])
                if gone == 3:
                    np.testing.assert_allclose(one["apartMetres"], 1.89, atol=.05)
                    self.assertNotIn("not to be trusted", done.note)
                else:                                                            # Two frames of eight.
                    self.assertIn("Only at 2 of the 8 frames of this shot it is known where both people are, so no distance between the two is told.", row["text"])
                    self.assertNotIn("m in shot 0", done.note)
                    self.assertIn("The distances in the shots [0] are not to be trusted", done.note)
                self.assertNotIn("madeUpFrames", done.rooms[1]["people"][0])
        # And this one: it moves on, and what the copy does without readings is no distance.
        r, p = turned(self.still, 0, (1.89, 0, 0))
        p[:self.cut, 0] += np.arange(self.cut)*.1
        film = filmed((r, p), self.path, noise=.5)
        film.points[:, 4:self.cut] = np.nan
        done = self.run_it(self.studio.read(film, cuts=[self.cut]))
        one = done.rooms[0]["people"][0]
        self.assertEqual(one["madeUpFrames"], [[4, 8]])
        np.testing.assert_allclose(one["apartMetres"], [1.89, 2.04, 2.19], atol=.06)
        # Somebody looked and says where the joints are: then these frames count.
        marks = film.marks[5]
        spot = {name: (seen_by(marks[None], self.path[5:6])[0][0, j]+[400, 0]).round(1).tolist() for name, j in (("leftShoulder", 11), ("rightShoulder", 12), ("leftHip", 23), ("rightHip", 24))}
        told = self.run_it(self.studio.read(film, cuts=[self.cut]), notes=[dict(kind="points", frame=5, points=spot)])
        self.assertEqual(told.rooms[0]["people"][0]["madeUpFrames"], [[4, 5], [6, 8]])

    def other_room(self, degrees=40.):
        """The first person copied anew: the same film, but in the second shot the camera came out turned round that person."""
        spin = lambda p: turned((self.still[0][:1], p), degrees)[1]  # noqa: E731
        path, places = self.path.copy(), self.still[1].copy()
        path[self.cut:, :3], path[self.cut:, 3:6], places[self.cut:] = map(spin, (path[self.cut:, :3], path[self.cut:, 3:6], places[self.cut:]))
        return self.studio.known(filmed(self.still, self.path, seed=3, noise=.5, outline=True), path, self.readings, places, [self.cut])

    def test_a_shot_of_an_earlier_camera_stands_in_another_room(self):
        """The first person was copied again, and only one shot of the second one is fitted anew. The other stood 0.7 m aside in the new room, and was trusted."""
        source, again = self.second(), self.other_room()
        one = self.run_it(source)
        two = self.run_it(source, again, previous=f"jobs/{one.id}/solution.npz", shots=[0])
        self.assertEqual([row.shot.number for row in two.asked], [0])
        self.assertEqual([(row["trusted"], "apartMetres" in row["people"][0], "fartherMetres" in row["people"][0]) for row in two.rooms], [(True,)*3, (False,)*3])
        self.assertAlmostEqual(two.rooms[1]["awayMetres"], one.rooms[1]["awayMetres"], delta=.02)          # From the camera of its own room.
        row, = (row for row in two.look if row["kind"] == "camera")
        self.assertRegex(row["text"], r"does not stand in the room of this cameraPath, but in that of an earlier one\. .* no distance is told\. Fit it again: name it in shots, shots=\[1\]")
        self.assertNotIn("in shot 1 ", two.note)
        # A third copy follows the new camera for shot 0 and the original camera for shot 1.
        three = self.run_it(self.second((-.9, 0, 0), part=None), two.id)
        for row, first in zip(three.rooms, (again, self.first)):
            self.assertEqual([one["job"] for one in row["people"]], [two.id, first])
            self.assertAlmostEqual(row["people"][0]["apartMetres"][1], 1.89+.9, delta=.06)
            self.assertAlmostEqual(row["people"][1]["apartMetres"][1], .9, delta=.06)
        self.assertEqual([row["trusted"] for row in three.rooms], [True, False])
        # All of it anew is right.
        all_of_it = self.run_it(source, again, previous=f"jobs/{one.id}/solution.npz")
        np.testing.assert_allclose([row["people"][0]["apartMetres"] for row in all_of_it.rooms], 1.89, atol=.05)
        # The same if the earlier answer had a camera of its own and no path at all.
        alone = self.run_it(source, cameraPath=None)
        mixed = self.run_it(source, previous=f"jobs/{alone.id}/solution.npz", shots=[0])
        self.assertEqual([row["trusted"] for row in mixed.rooms], [True, False])
        self.assertTrue(any("but where its own camera saw it" in row["text"] for row in mixed.look))

    def test_somebody_on_a_step_is_asked_about(self):
        done = self.run_it(self.second((1.89, .16, 0)))
        row = next(row for row in done.look if row["kind"] == "camera")
        self.assertRegex(row["text"], r"stands where the feet are seen on the floor, 5\.\d m from the camera, and has to be 1\d % larger than the first person for that\. .*with the feet 1\d cm above the floor.*proportions=\{\"whole\":1\}\.")
        self.assertFalse(done.rooms[0]["trusted"])
        higher = self.run_it(self.second((1.89, .16, 0)), proportions=dict(whole=1))
        np.testing.assert_allclose(self.apart(higher), 1.89, atol=.07)
        # Somebody has looked, so the distance counts. That the feet are in the air is told all the same.
        self.assertEqual([row["trusted"] for row in higher.rooms], [True, True])
        self.assertTrue(all(re.search(r"about 0\.[12] m above the floor of this room at the frames \d+ to \d+, and no jump explains that\. .* The place comes from the size that was given", row["text"])
                            for row in higher.look if row["kind"] == "camera"))
        self.assertEqual([row["offFloorFrames"] for row in higher.rooms], [[[0, 8]], [[8, 16]]])

    def test_a_child_on_the_arms_hangs_where_it_was(self):
        """0.6 times as large, the feet 0.9 m above the floor. The size is needed for the place, and with it the feet hung at 1.5 m and nothing was told."""
        r, p = turned(self.still, 0, (.35, 0, 0))
        film = filmed((r, p), self.path, .6, noise=.5)
        film.points[..., :2] += seen_by(film.marks+[0, .9, 0], self.path)[0]-seen_by(film.marks, self.path)[0]
        done = self.run_it(self.studio.read(film, cuts=[self.cut]), proportions=dict(whole=.6))
        feet = engine.arrays(done.job/"motion.npz")["posed_joints"][:, [NAMES.index(name) for name in ("LeftToeBase", "RightToeBase")], 1]
        np.testing.assert_allclose(feet, .92, atol=.05)
        np.testing.assert_allclose(self.apart(done), .35, atol=.06)
        self.assertEqual([(row["trusted"], row["offFloorFrames"]) for row in done.rooms], [(True, [[0, 8]]), (True, [[8, 16]])])
        texts = [row["text"] for row in done.look if row["kind"] == "camera"]
        self.assertEqual(len(texts), 2)
        self.assertRegex(texts[0], rf"about 0\.9 m above the floor .*somebody carries this person.* The one of jobs/{self.first} is 0\.[34] m beside\. The feet of the take are as high as in the film, and its hips 0\.4 m higher")
        # The next round and a scene get the same place.
        again = self.run_it(done.source, previous=f"jobs/{done.id}/solution.npz", proportions=dict(whole=.6))
        self.assertEqual(again.asked, [])
        np.testing.assert_array_equal(again.places, done.places)

    def test_a_size_that_is_not_believed_is_named(self):
        done = self.run_it(self.second((1.4, 0, 0), .45, part=None))
        text = next(row["text"] for row in done.look if row["kind"] == "camera")
        self.assertRegex(text, r"not sure in this shot: by the feet this person would be 0\.4\d times as large as the first person, and nobody is taken for smaller than half without a word\. .* "
                         r"If that is right, send the request again with proportions=\{\"whole\":0\.4\d\}\.$")
        self.assertFalse(done.rooms[0]["trusted"])
        told = self.run_it(done.source, proportions=dict(whole=.45))
        np.testing.assert_allclose(self.apart(told), 1.4, atol=.05)
        self.assertEqual(([row for row in told.look if row["kind"] == "camera"], told.rooms[0]["trusted"]), ([], True))

    def test_who_stands_behind_a_desk_gets_a_note_for_the_legs(self):
        """In a real fit the made up feet slid 18 cm, and 0 with this note."""
        done = self.run_it(self.second(change=lambda points: points.__setitem__((..., slice(23, None), 3), .1)))
        row = next(row for row in done.look if "Half of this person" in row["text"])
        self.assertIn("if this person stands behind something, the note of this row keeps the legs still and upright", row["text"])
        self.assertEqual(row["notes"], [{"kind": "ignore", "startFrame": 0, "endFrame": 8, "limbs": ["left-leg", "right-leg"], "as": "standing"}])
        again = self.run_it(done.source, notes=row["notes"])
        self.assertTrue(again.asked[0].shot.noted("ignore"))

    def test_feet_that_do_not_reach_their_place_are_told(self):
        """The fit went wrong there, and the feet are given up. That is another reason than none being seen."""
        real = near.seen_beside
        with patch.object(near, "seen_beside", lambda *args: (real(*args)[0], np.array([.3, .4]))):
            done = self.run_it(self.second())
            given = self.run_it(done.source, proportions=dict(whole=1.))
        for one, by in ((done, "size"), (given, "given")):
            texts = [row["text"] for row in one.look if row["kind"] == "camera"]
            self.assertEqual(([(row["placedBy"], row["trusted"]) for row in one.rooms], len(texts)), ([(by, False)]*2, 2))
            self.assertRegex(texts[0], "in the copy the feet that stand came to 0.5 m beside the place where they are seen on the floor")
        # The answer remembers it.
        again = self.run_it(done.source, previous=f"jobs/{done.id}/solution.npz")
        self.assertEqual((again.asked, again.rooms), ([], done.rooms))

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
        lens = "copy the first person again with"
        for rows, asked in (([dict(focalPixels=900, pitch=-2)], [0, 0]), ([dict(shot=1, focalPixels=900, pitch=-8)], [1, 0]), ([dict(pitch=-2)], [1, 1]), ([dict(focalPixels=900)], [1, 1])):
            request.write_text(json.dumps(dict(name="motion_follow", args=dict(source=self.readings, cameras=rows))), "utf8")
            done = self.run_it(self.second((.6, 0, -1.6)))
            texts = [[row["text"] for row in done.look if row["kind"] == "camera" and row["shot"] == k] for k in (0, 1)]
            self.assertEqual([len(row) for row in texts], [1, 1], rows)
            self.assertEqual([lens in row[0] for row in texts], [bool(v) for v in asked], rows)
        # With the camera known the marks of the reader are left, and a number instead of a promise.
        request.write_text(json.dumps(dict(name="motion_follow", args=dict(source=self.readings, cameras=[dict(focalPixels=900, pitch=-2)]))), "utf8")
        done = self.run_it(self.second((.6, 0, -1.6)))
        text = next(row["text"] for row in done.look if row["kind"] == "camera")
        self.assertRegex(text, r"stands 1\.\d m farther from the camera than .*, and 6\.\d m from the camera\. .* about 0\.2 m beside it on the floor, .* about 1\.7 m, give or take 0\.2 m\. Nothing in the request makes that better")
        self.assertEqual((done.rooms[0]["trusted"], round(done.rooms[0]["people"][0]["unsureMetres"], 1)), (False, .2))
        self.assertRegex(done.note, r"give or take 0\.2\d m\. ")
        # Without the feet it is the size that may be read wrong.
        done = self.run_it(self.second((.6, 0, -1.6)), proportions=dict(whole=1.))
        self.assertTrue(any("A body that is read 4 % too large or too small stands about 0.2 m beside its place, towards the camera" in row["text"] for row in done.look), done.look)

    def test_a_body_that_leans_to_reach_its_place_is_told(self):
        """The feet are where they are seen and the size in the picture asks for another place: then the hips are off by what the readings tell. The solver of these tests always stands upright."""
        for ahead, words in ((.35, "farther from"), (-.35, "nearer to")):
            done = self.run_it(self.second(change=lambda points: points.__setitem__((..., [27, 28], 6), points[..., [27, 28], 6]+ahead)))
            text = next((row["text"] for row in done.look if "against its feet" in row["text"]), "")
            with self.subTest(ahead):
                self.assertRegex(text, rf"^The hips of the copy are 0\.[34] m {words} the camera, against its feet, than the reader has them")
                whole = float(re.search(r'proportions=\{"whole":(\d\.\d\d)\}', text)[1])
                self.assertAlmostEqual(whole/done.rooms[0]["size"]-1, -.066*np.sign(ahead), delta=.02)             # 0.3 m of 4.6.
                self.assertEqual([row["trusted"] for row in done.rooms], [False, False])
        self.assertGreater(done.rooms[1]["people"][0]["unsureMetres"], .12)       # The second camera looks along the way between the two by a third.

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
        # The same person, read anew, if somebody says so: everything as with a camera that belongs to nobody, and as the engine 2.3.2 did it.
        self.studio.write("inbox/path.json", rows_of(self.path))
        source = self.studio.read(filmed(self.still, self.path, seed=9, noise=.5), cuts=[self.cut])
        same, plain = self.run_it(source, samePersonAs=self.first), self.run_it(source, cameraPath="inbox/path.json")
        np.testing.assert_array_equal(same.places, plain.places)
        self.assertEqual((same.rooms, [row["text"] for row in same.look]), ([None, None], [row["text"] for row in plain.look]))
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
        with self.assertRaisesRegex(ValueError, "samePersonAs names an earlier copy of this person in a room, and there is no room without cameraPath"):
            follow.validate(dict(source=source, samePersonAs="e"*32))
        with self.assertRaisesRegex(ValueError, "samePersonAs names the job e+, and cameraPath did not go through it. Leave it out: nobody else is known in this room"):
            self.run_it(source, cameraPath="inbox/path.json", samePersonAs="e"*32)

    def test_only_who_is_not_alone_hears_about_the_distance_of_two(self):
        """The camera of an own earlier round, made from a part beside the middle of the picture."""
        source = self.second((.945, 0, 0), part=(560, 0, 480, 854))
        self.studio.write("inbox/path.json", rows_of(self.path))
        film = filmed(turned(self.still, 0, (.945, 0, 0)), self.path, noise=.5)
        alone = self.studio.known(film, self.path, source, self.still[1], [self.cut])
        self.assertNotIn("pixels off centre", self.run_it(source, alone).note)
        self.assertIn("pixels off centre. Distances may be wrong", self.run_it(self.second((-.4, 0, 0), part=None), alone).note)


if __name__ == "__main__":
    unittest.main()
