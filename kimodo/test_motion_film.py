"""A film as the source of motion_follow, from the inbox to the frames worth a look, without a command line.

Nothing here is fitted, and nothing but the last class needs MediaPipe: a small program stands in for the reader. Its films are lists of what it has to do."""
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
from jsonschema import Draft202012Validator
import numpy as np

import engine
import motion_film as film
import motion_follow as follow
import motion_follow_solve as solver
import motion_hyperlink as link
import plugin
import test_motion_follow as made

READER = '''
import json, os, shutil, sys, time
word, name, target, *options = sys.argv[1:]
todo = json.load(open(name, encoding="utf8"))
with open(todo["heard"], "w") as out:
    json.dump(dict(word=word, options=options, pid=os.getpid()), out)
for line in todo.get("says", ()):
    print(line, file=sys.stderr, flush=True)
time.sleep(todo.get("waits", 0))
if "refuses" in todo:
    sys.exit(todo["refuses"])
if "ends" in todo:
    os._exit(todo["ends"])
if "breaks" in todo:
    raise RuntimeError(todo["breaks"]+name)
shutil.copyfile(todo["readings"], target)
'''
NOISE = ["INFO: Created TensorFlow Lite XNNPACK delegate for CPU.", "W0000 00:00:1798175862.904835   15904 inference_feedback_manager.cc:114] Feedback manager requires"]
real = film.command


def fitted(shot, known, **kw):
    """An answer without a fit: somebody who stands."""
    n = shot.end-shot.start
    return None, solver.Answer(shot.start, shot.end, {}, p=np.tile([0, .93, 0], (n, 1)), root=np.zeros((n, 3)), q=solver.USUAL.repeat(n, 1), camera=list(made.CAMERA.values()),
                               proportions=np.ones(5), contact=np.zeros((n, 2, 3)), grip=np.zeros((0, 2, 16)))


class Studio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(tmp.cleanup)
        cls.home = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (cls.home/sub).mkdir()
        for module in (plugin, engine):
            cls.enterClassContext(patch.object(module, "HOME", cls.home))
        (cls.home/"reader.py").write_text(READER, "utf8")
        made.Film(*made.authored(6, [dict(frame=0)]), outline=False).save(cls.home/"kept.npz")

    def setUp(self):
        self.stages, call = [], engine.JobProgress.__call__

        def said(progress, stage):
            self.stages.append(stage)
            call(progress, stage)
        for owner, name, value in ((film, "installed", lambda: True), (film, "length", lambda path: 2.), (solver, "solve", fitted), (engine.JobProgress, "__call__", said),
                                   (film, "command", lambda *args: [sys.executable, "-I", str(self.home/"reader.py"), *real(*args)[6:]])):
            self.enterContext(patch.object(owner, name, value))

    def film(self, name="film.mp4", **todo):
        (self.home/"inbox"/name).write_text(json.dumps(dict(todo, heard=str(self.home/"heard.json"), readings=str(self.home/"kept.npz"))), "utf8")
        return "inbox/"+name

    def heard(self):
        return json.loads((self.home/"heard.json").read_text())

    def ask(self, **args):
        """Send a request and work it off in this process, as a worker does."""
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())):
            self.job = self.home/"jobs"/plugin.call("motion_follow", args)["id"]
        self.log = io.StringIO()
        with redirect_stderr(self.log):
            engine.work(self.job)
        return plugin.call("kimodo_status", dict(id=self.job.name))

    def refused(self, sentence, **args):
        before = set((self.home/"jobs").iterdir())
        with patch.object(plugin.subprocess, "Popen", side_effect=AssertionError("a job was started")), self.assertRaisesRegex(ValueError, sentence) as told:
            plugin.call("motion_follow", args)
        self.assertEqual(set((self.home/"jobs").iterdir()), before)
        return str(told.exception)


class FilmTests(Studio):
    def test_one_request_goes_from_the_film_to_the_frames_worth_a_look(self):
        name = self.film(says=[*NOISE, "50 pictures, 1.0 s"], waits=1.5)
        done = self.ask(source=name, effort="draft")
        self.assertEqual(done["state"], "done", done)
        self.assertEqual(self.heard()["options"], [])
        self.assertIsInstance(done["result"]["look"], list)
        # The person sees that the film is read, how far that is and that the fit comes after it.
        self.assertIn("reading the film. This takes some minutes, the fit comes after it", self.stages)
        self.assertIn("reading the film: 1 of 2 s, about 1 min left. Then the fit begins", self.stages)
        self.assertLess(self.stages.index("reading the film: 1 of 2 s, about 1 min left. Then the fit begins"), self.stages.index("reading the pictures' readings"))
        # The film is the source. The readings are no result that a workbench hands out.
        path = f"jobs/{self.job.name}/readings.npz"
        items = {Path(item["path"]).name: item for item in done["rlink"]["artifacts"]}
        self.assertEqual(set(items), {"motion.npz", "follow.json", "lens.json", "solution.npz", "drawn.npz", "readings.npz"} | ({"view.json"} if link.viewer() else set()))
        self.assertEqual((items["readings.npz"]["type"], items["readings.npz"]["role"], "fidelity" in items["readings.npz"]), ("metadata", "metadata", False))
        self.assertEqual((done["rlink"]["sources"], done["rlink"]["sourceHashes"]), ([name], {name: link.sha256(self.home/name)}))
        self.assertIn("give source="+path, done["result"]["note"])
        self.assertEqual([item.name for item in self.job.iterdir() if item.is_dir()], [])
        # A request without the new field is stored as it was sent, and what a shot depends on has not grown.
        self.assertEqual(plugin.read(self.job/"request.json")["args"], dict(source=name, effort="draft"))
        _, asked = follow.load_answers(self.job/"solution.npz", link.sha256(self.job/"readings.npz"), [(0, 6)])
        self.assertEqual(asked, {0: dict(camera={}, proportions={}, notes=[])})
        # The next round takes the readings. Nothing is read twice.
        with patch.object(film, "read", side_effect=AssertionError("read again")):
            again = self.ask(source=path, previous=f"jobs/{self.job.name}/solution.npz", effort="draft")
        self.assertEqual((again["state"], again["rlink"]["sources"][0]), ("done", path), again)
        self.assertNotIn("from now on", again["result"]["note"])
        self.assertNotIn("readings.npz", [Path(item["path"]).name for item in again["rlink"]["artifacts"]])

    def test_the_fields_of_read_are_the_options_of_the_command_line(self):
        for asked, options in ((dict(start=3, seconds=20.5, cuts=[4.25, 7], crop=[0, 10, 320, 480]), ["--start=3", "--seconds=20.5", "--cuts=4.25,7", "--crop=0,10,320,480"]),
                               (dict(cuts=[]), ["--cuts="]), ({}, [])):
            with self.subTest(asked):
                self.assertEqual(self.ask(source=self.film(), effort="draft", read=asked)["state"], "done")
                self.assertEqual(self.heard()["options"], options)
        self.assertEqual(real("a.mp4", "b.npz", {})[1:], ["-I", "-X", "utf8", "-m", "ruyi_motion_reference", "read", "a.mp4", "b.npz"])

    def test_what_was_read_outlives_a_fit_that_fails(self):
        def broken(*args, **kw):
            raise ValueError("The fit has lost its way")
        for change, said in ((patch.object(solver, "solve", broken), "^The fit has lost its way. The film is read already"),
                             (patch.object(follow, "MAX_MINUTES", .01), r"^This would take about .*Read a shorter part of the video with read.start and read.seconds.*The film is read already")):
            with self.subTest(said):
                with change:
                    failed = self.ask(source=self.film(), effort="draft")
                path = f"jobs/{self.job.name}/readings.npz"
                self.assertEqual((failed["state"], failed["ready"]), ("failed", [dict(path=path)]))
                self.assertRegex(failed["error"], said)
                self.assertIn(f"source={path} instead of the film", failed["error"])
                with patch.object(film, "read", side_effect=AssertionError("read again")):
                    self.assertEqual(self.ask(source=path, effort="draft")["state"], "done")

    def test_cancelling_the_fit_leaves_the_readings(self):
        def cancelled(*args, tick, **kw):
            (self.job/"cancel").touch()
            tick()
        with patch.object(solver, "solve", cancelled):
            status = self.ask(source=self.film(), effort="draft")
        path = f"jobs/{self.job.name}/readings.npz"
        self.assertEqual((status["state"], status["ready"]), ("cancelled", [dict(path=path)]))
        self.assertIn(f"source={path} instead of the film", status["message"])
        self.assertEqual(self.ask(source=path, effort="draft")["state"], "done")

    def test_cancelling_ends_the_reader(self):
        import psutil
        call = engine.JobProgress.__call__

        def cancel(progress, stage):
            call(progress, stage)
            if stage.startswith("reading the film: "):
                (progress.job/"cancel").touch()
        began = time.monotonic()
        with patch.object(engine.JobProgress, "__call__", cancel):
            status = self.ask(source=self.film(says=["50 pictures, 0.5 s"], waits=60))
        self.assertEqual((status["state"], "ready" in status, "message" in status), ("cancelled", False, False))
        self.assertLess(time.monotonic()-began, 40)
        self.assertFalse(psutil.pid_exists(self.heard()["pid"]))
        self.assertEqual([path.name for path in self.job.iterdir() if path.is_dir() or path.suffix == ".npz"], [])

    def test_a_worker_that_vanished_tells_where_the_readings_are(self):
        job = self.home/"jobs"/("9"*32)
        job.mkdir()
        plugin.save(job/"request.json", dict(name="motion_follow", args=dict(source="inbox/film.mp4")))
        self.assertIn("Send the next request with source=jobs/a/readings.npz", plugin.stopped(job, [dict(path="jobs/a/readings.npz")]))

    def test_the_reader_refuses_in_the_words_of_the_request(self):
        nobody = ("Nobody was found in any picture of this part of the video. The whole person has to be visible; read another part with --start and --seconds, "
                  "or cut out the film with --crop")
        for todo, said in ((dict(refuses=nobody, says=NOISE), "^Nobody was found .* with read.start and read.seconds, or cut out the film with read.crop$"),
                           (dict(breaks="Insufficient memory at "), "^The program that reads the film broke off"), (dict(ends=3, says=[*NOISE, "50 pictures, 1.0 s"]), "broke off")):
            with self.subTest(said):
                failed = self.ask(source=self.film(**todo))
                self.assertEqual((failed["state"], "ready" in failed), ("failed", False))
                self.assertRegex(failed["error"], said)
                self.assertNotIn(str(self.home), failed["error"])
        # The libraries of the reader go on talking after its last word.
        self.assertEqual(film.refusal("No picture in this part of the video\n[mov,mp4,m4a @ 000001d0] moov atom not found\n"), "No picture in this part of the video")
        self.ask(source=self.film(breaks="Insufficient memory at "))
        self.assertIn("RuntimeError: Insufficient memory", self.log.getvalue())

    def test_a_long_film_is_refused_before_it_is_read(self):
        with patch.object(film, "length", lambda path: 300.):
            with patch.object(film, "command", side_effect=AssertionError("read")):
                failed = self.ask(source=self.film(), read=dict(start=20))
            self.assertRegex(failed["error"], r'about 280 seconds, and 120 can be read at once.*"read": \{"start": 20, "seconds": 20\}')
            self.assertEqual(self.ask(source=self.film(), read=dict(start=20, seconds=30), effort="draft")["state"], "done")

    def test_the_report_names_what_the_caller_can_write(self):
        row = dict(kind="unseen", frame=0, startFrame=0, endFrame=1, weight=1., shot=0, text="Read the film again with --crop around the right person.", notes=[])
        with patch.object(follow, "film_rows", lambda shot, camera: ([dict(row)], dict(shot=0))):
            look = lambda **args: [line["text"] for line in self.ask(effort="draft", **args)["result"]["look"] if "Read the film again" in line["text"]]  # noqa: E731
            self.assertEqual(look(source=self.film()), ["Read the film again with read.crop around the right person."])
            path = f"jobs/{self.job.name}/readings.npz"
            self.assertIn("read.crop", (self.job/"follow.json").read_text("utf8"))
            self.assertEqual(look(source=path), ["Read the film again with read.crop around the right person."])
            # Whoever read the film at a command line goes on there.
            (self.home/"inbox/own.npz").write_bytes((self.home/"kept.npz").read_bytes())
            self.assertEqual(look(source="inbox/own.npz"), [row["text"]])


class AdmissionTests(Studio):
    def test_a_film_that_is_too_large_makes_no_job(self):
        self.film()
        for size, name in ((129*1024**2, "large.mp4"), (128*1024**2+1, "little-too-large.mov")):
            with (self.home/"inbox"/name).open("wb") as out:
                out.truncate(size)
            said = self.refused("has 129 MiB, and a film may have 128", source="inbox/"+name)
            self.assertIn("Cut it to the part that you need", said)
            self.assertIn("python -m ruyi_motion_reference read film.mp4 readings.npz", said)
            (self.home/"inbox"/name).unlink()

    def test_an_installation_that_cannot_read_a_film_says_so_first(self):
        name = self.film()
        with patch.object(plugin, "MODELS", []):
            self.refused("not installed. This is the installation without models.*Install.cmd.*takes the readings of a film", source=name)
        with patch.object(film, "installed", lambda: False):
            self.refused("not installed. Run Install.cmd of the public package again. .*takes the readings of a film", source=name)

    def test_what_does_not_go_together(self):
        name, readings = self.film(), "inbox/own.npz"
        (self.home/readings).write_bytes((self.home/"kept.npz").read_bytes())
        self.refused("source is no film.*leave read out", source=readings, read=dict(start=1))
        self.refused("source is no film", source=readings, read={})
        self.refused("16 pixels or more", source=name, read=dict(crop=[0, 0, 8, 400]))
        self.refused("read.seconds: 121 is greater than the maximum of 120|seconds", source=name, read=dict(seconds=121))
        self.refused("'speed' was unexpected|speed", source=name, read=dict(speed=2))
        (self.home/"inbox/film.avi").write_bytes(b"x")
        self.refused(r"is a \.avi file\. This input takes \.mkv, \.mov, \.mp4, \.npz, \.webm", source="inbox/film.avi")
        # An earlier answer goes with its own readings. The film would be read anew for minutes and then not fit to it.
        for number, given in (("7", name), ("8", readings)):
            job = self.home/"jobs"/(number*32)
            job.mkdir()
            plugin.save(job/"request.json", dict(name="motion_follow", args=dict(source=given)))
            (job/"solution.npz").write_bytes(b"x")
            there = given if given == readings else f"jobs/{job.name}/readings.npz"
            self.refused(f"Give source={there} instead of the film", source=name, previous=f"jobs/{job.name}/solution.npz")

    def test_phones_write_capital_letters(self):
        self.assertEqual(self.ask(source=self.film("IMG_0001.MOV"), effort="draft")["state"], "done")

    def test_the_contract(self):
        tool = plugin.TOOLS["motion_follow"]
        Draft202012Validator.check_schema(tool["inputSchema"])
        self.assertEqual(set(tool["inputSchema"]["properties"]["read"]["properties"]), {"start", "seconds", "cuts", "crop"})
        # The released versions of Ruyi show a model so much of the description and no more.
        self.assertIn("source: the film itself (mp4, mov, mkv, webm) or its readings. CPU, minutes per shot.", tool["description"][:147])
        self.assertIn("counted from the beginning of the film", json.dumps(tool["inputSchema"]["properties"]["read"]))
        self.assertIn("cuts are seconds from the beginning of the film", plugin.shorter().shown["motion_follow"]["inputSchema"]["properties"]["read"]["description"])


def drawn(path, frames):
    """A film of the engine's own body that lifts a hand before a wall. Every triangle is painted, the far ones first, so nothing but OpenCV is needed. The reader finds a person."""
    import cv2
    import motion_skin
    feet = dict(leftFoot=dict(position=[.12, 0, 0]), rightFoot=dict(position=[-.12, 0, 0]))
    tracks = made.pose_tracks(*made.authored(frames, [dict(frame=0, **feet), dict(frame=frames-1, rightHand=dict(position=[-.35, 1.5, .3]), **feet)]), made.SK, 30)
    body, (w, h) = motion_skin.body(), made.SIZE
    part = np.array([name.split("-")[-1] for name in motion_skin.PARTS])[body["part"]][body["faces"][:, 0]]
    paint = np.select([np.isin(part, ("head", "hand"))[:, None], np.isin(part, ("leg", "foot"))[:, None]], [np.array([150, 180, 225]), np.array([110, 70, 40])], np.array([60, 60, 190]))
    wall = cv2.resize(np.random.default_rng(4).integers(120, 210, (h//40, w//40, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30., (w, h))
    for points in motion_skin.vertices(tracks["global_rot_mats"], tracks["posed_joints"]):
        (uv, z), corners, image = made.seen_by(points, made.CAMERA), points[body["faces"]], wall.copy()
        way = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
        way /= np.linalg.norm(way, axis=1, keepdims=True)+1e-12
        colours, front = paint*(.45+.55*np.clip(way@[.3, .5, .81], 0, 1))[:, None], np.flatnonzero(way[:, 2] > -.2)
        for k in front[np.argsort(-z[body["faces"][front]].mean(1))]:
            cv2.fillConvexPoly(image, np.round(uv[body["faces"][k]]*16).astype(np.int32), tuple(map(int, colours[k])), cv2.LINE_AA, 4)
        out.write(image)
    out.release()


@unittest.skipUnless(film.installed(), "The program that reads films is not installed here (MediaPipe, ruyi_motion_reference)")
class ReaderTests(Studio):
    """The real reader. Only the fit is left out."""

    def setUp(self):
        self.enterContext(patch.object(solver, "solve", fitted))

    def test_a_drawn_person_goes_from_the_inbox_to_the_frames_worth_a_look(self):
        drawn(self.home/"inbox/person.mp4", 8)
        done = self.ask(source="inbox/person.mp4", effort="draft", read=dict(crop=[0, 27, 480, 800], cuts=[]))
        self.assertEqual((done["state"], done["result"]["frames"]), ("done", 8), self.log.getvalue()[-2000:])
        # The answer is somebody who stands without moving, so there has to be something to look at.
        self.assertTrue(done["result"]["look"])
        self.assertGreaterEqual(done["result"]["shots"][0]["picturesWithPerson"], 5)
        self.assertEqual(follow.load(self.job/"readings.npz")["size"], (480., 800.))

    def test_files_that_are_no_film_to_read(self):
        import subprocess
        import imageio_ffmpeg
        from ruyi_motion_reference import readings
        make = lambda *args: subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *args], check=True)  # noqa: E731
        inbox = self.home/"inbox"
        make("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=0.5", "-pix_fmt", "yuv420p", str(inbox/"plain.mp4"))
        make("-f", "lavfi", "-i", "sine=duration=1", str(inbox/"sound.mp4"))
        make("-display_rotation", "90", "-i", str(inbox/"plain.mp4"), "-c", "copy", str(inbox/"phone.mov"))
        (inbox/"letter.mp4").write_text("Dear all, "*2000)
        (inbox/"half.mp4").write_bytes((inbox/"plain.mp4").read_bytes()[:2000])
        self.assertAlmostEqual(film.length(inbox/"plain.mp4"), .5, delta=.05)
        for name in ("sound.mp4", "letter.mp4", "half.mp4"):
            with self.subTest(name):
                failed = self.ask(source="inbox/"+name)
                self.assertEqual((failed["state"], "ready" in failed), ("failed", False))
                self.assertRegex(failed["error"], "^This file cannot be opened as a film. .*only sound and no pictures")
        # A phone notes how it was held. The reader follows the note to the same side as a player does.
        make("-display_rotation", "-90", "-i", str(inbox/"plain.mp4"), "-c", "copy", str(inbox/"other.mov"))
        for name in ("phone.mov", "other.mov"):
            with self.subTest(name):
                make("-i", str(inbox/name), "-frames:v", "1", str(inbox/"shown.png"))
                reader, _ = readings.video(inbox/name)
                seen, shown = reader.read()[1], cv2.imdecode(np.fromfile(inbox/"shown.png", np.uint8), cv2.IMREAD_COLOR)
                reader.release()
                self.assertEqual(seen.shape[:2], (320, 240))
                self.assertLess(np.abs(seen.astype(int)-shown).mean(), 6.)
                self.assertGreater(np.abs(seen[::-1, ::-1].astype(int)-shown).mean(), 30.)
                self.assertTrue(film.length(inbox/name))
        # A build of OpenCV that cannot do it does not get to read a person who lies on the side.
        blind = SimpleNamespace(get=lambda key: {cv2.CAP_PROP_FRAME_COUNT: 60., cv2.CAP_PROP_ORIENTATION_META: 90.}.get(key, 0.), release=lambda: None)
        with patch.object(readings, "video", return_value=(blind, 30.)), self.assertRaisesRegex(ValueError, "pictures lie turned by 90 degrees in the file.*save it as a new film"):
            film.length(inbox/"phone.mov")


if __name__ == "__main__":
    unittest.main()
