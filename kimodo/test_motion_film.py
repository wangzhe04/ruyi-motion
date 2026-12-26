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
with open(todo["heard"]+".new", "w") as out:
    json.dump(dict(word=word, options=options, pid=os.getpid()), out)
os.replace(todo["heard"]+".new", todo["heard"])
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
# What starts a worker of its own: this process with a stand-in for the reader and for the fit, on the studio of the test.
WORKER = '''
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import engine, motion_film, motion_follow_solve, plugin
home = plugin.HOME = engine.HOME = Path(sys.argv[2])
real = motion_film.command
motion_film.facts = lambda path: (2., 30., (480, 854))
motion_film.command = lambda *args: [sys.executable, "-I", str(home/"reader.py"), *real(*args)[6:]]
motion_follow_solve.solve = lambda *args, **kw: time.sleep(120)
engine.work(home/"jobs"/sys.argv[3])
'''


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
        # The readings of two seconds, with pictures at their beginning only.
        cls.readings = made.Film(*made.authored(6, [dict(frame=0)]), outline=False)
        cls.readings.save(cls.home/"kept.npz", count=60)

    def setUp(self):
        self.stages, call = [], engine.JobProgress.__call__

        def said(progress, stage):
            self.stages.append(stage)
            call(progress, stage)
        for owner, name, value in ((film, "installed", lambda: True), (film, "facts", lambda path: (2., 30., (480, 854))), (solver, "solve", fitted), (engine.JobProgress, "__call__", said),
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
        # The reader always gets an end. Without one it refuses a film that is too long after all its work.
        self.assertEqual(self.heard()["options"], ["--seconds=120"])
        self.assertNotIn("could be read", str(done["result"]))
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
        frame = done["result"]["look"][0]["frame"]
        for text in (f'e.g. for frame {frame}: {{"source": "{name}", "start": {max(0, frame//30-1)}, "seconds": 2, "frames": [{frame}]}}',
                     f"python -m ruyi_motion_reference pictures {name} {path} look.jpg --frames {frame} --fitted jobs/{self.job.name}/drawn.npz"):
            self.assertIn(text, done["result"]["note"])
        self.assertEqual([item.name for item in self.job.iterdir() if item.is_dir()], [])
        # A request without the new field is stored as it was sent, and what a shot depends on has not grown.
        self.assertEqual(plugin.read(self.job/"request.json")["args"], dict(source=name, effort="draft"))
        _, asked = follow.load_answers(self.job/"solution.npz", link.sha256(self.job/"readings.npz"), [(0, 60)])
        self.assertEqual(asked, {0: dict(camera={}, proportions={}, notes=[])})
        # The next round takes the readings. Nothing is read twice.
        with patch.object(film, "read", side_effect=AssertionError("read again")):
            again = self.ask(source=path, previous=f"jobs/{self.job.name}/solution.npz", effort="draft")
        self.assertEqual((again["state"], again["rlink"]["sources"][0]), ("done", path), again)
        self.assertNotIn("from now on", again["result"]["note"])
        self.assertIn(f'"source": "{name}"', again["result"]["note"])
        self.assertNotIn("readings.npz", [Path(item["path"]).name for item in again["rlink"]["artifacts"]])

    def test_the_fields_of_read_are_the_options_of_the_command_line(self):
        for asked, options in ((dict(start=1, seconds=20.5, cuts=[4.25, 7], crop=[0, 10, 320, 480]), ["--start=1", "--seconds=20.5", "--cuts=4.25,7", "--crop=0,10,320,480"]),
                               (dict(cuts=[]), ["--seconds=120", "--cuts="]), ({}, ["--seconds=120"]), (dict(start=1), ["--start=1", "--seconds=120"])):
            with self.subTest(asked):
                self.assertEqual(self.ask(source=self.film(), effort="draft", read=asked)["state"], "done")
                self.assertEqual(self.heard()["options"], options)
        self.assertEqual(real("a.mp4", "b.npz", {})[1:], ["-I", "-X", "utf8", "-m", "ruyi_motion_reference", "read", "a.mp4", "b.npz"])

    def test_what_was_read_outlives_a_fit_that_fails(self):
        def broken(*args, **kw):
            raise ValueError("The fit has lost its way")
        # With shots nobody can tell before the reading how long the fit takes.
        for change, more, said in ((patch.object(solver, "solve", broken), {}, "^The fit has lost its way. The film is read already"), (patch.object(follow, "MAX_MINUTES", .01), dict(shots=[0]),
                                    "^This would take about .*Read a shorter part of the video with read.start and read.seconds.*already: for other shots, notes or another effort give source=.*Name the film itself only to read another part")):
            with self.subTest(said):
                with change:
                    failed = self.ask(source=self.film(), effort="draft", **more)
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

    def killed(self, name, when):
        """What the status says of a worker that is killed as soon as this is true of its job."""
        import psutil
        workers, start = [], plugin.subprocess.Popen

        def launch(command, **kw):
            workers.append(start([sys.executable, "-B", "-X", "utf8", "-c", WORKER, str(Path(plugin.__file__).parent), str(self.home), command[-1]], **kw))
            return workers[0]
        (self.home/"heard.json").unlink(missing_ok=True)
        with patch.object(plugin.subprocess, "Popen", launch):
            job = self.home/"jobs"/plugin.call("motion_follow", dict(source=name, effort="draft"))["id"]
        try:
            end = time.monotonic()+200
            while not when(job) and time.monotonic() < end and workers[0].poll() is None:
                time.sleep(.2)
            self.assertTrue(when(job), (job/"log.txt").read_text("utf8", errors="replace")[-1500:])
        finally:
            workers[0].kill()
            workers[0].wait()
        status, end = plugin.call("kimodo_status", dict(id=job.name)), time.monotonic()+20
        while psutil.pid_exists(self.heard()["pid"]) and time.monotonic() < end:
            time.sleep(.2)
        self.assertFalse(psutil.pid_exists(self.heard()["pid"]))
        self.assertEqual((status["state"], status["code"]), ("failed", "motion.worker_stopped"))
        return job, status

    def test_a_worker_that_is_killed_while_it_reads_takes_the_reader_along(self):
        _, status = self.killed(self.film(waits=120), lambda job: (self.home/"heard.json").is_file())
        self.assertIn("Nothing was delivered. Send the request again", status["error"])
        self.assertNotIn("ready", status)

    def test_a_worker_that_is_killed_while_it_fits_tells_where_the_readings_are(self):
        job, status = self.killed(self.film(), lambda job: "to fit" in plugin.read(job/"status.json").get("stage", ""))
        path = f"jobs/{job.name}/readings.npz"
        self.assertEqual(status["ready"], [dict(path=path)])
        self.assertIn(f"give source={path} instead of the film", status["error"])
        self.assertEqual(self.ask(source=path, effort="draft")["state"], "done")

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
        self.assertEqual(film.refusal("The pose model is missing from this installation\n[mov,mp4,m4a @ 000001d0] moov atom not found\n"), "The pose model is missing from this installation")
        self.ask(source=self.film(breaks="Insufficient memory at "))
        self.assertIn("RuntimeError: Insufficient memory", self.log.getvalue())

    def test_a_full_drive_is_told_as_one(self):
        for name, todo, free in (("the drive is full", dict(breaks="Cannot write "), 3 << 20), ("the reader says so", dict(breaks="[Errno 28] No space left on device: "), 900 << 20)):
            with self.subTest(name), patch.object(plugin.shutil, "disk_usage", lambda path: SimpleNamespace(free=free)):  # noqa: B023
                error = self.ask(source=self.film(**todo))["error"]
                self.assertIn(f"The drive of the studio has {free >> 20} MB left, so it could write nothing more. Free some space", error)
                self.assertNotIn("MP4", error)

    def unread(self, about, **args):
        """What a film with these facts is told before anybody reads it."""
        with patch.object(film, "facts", lambda path: about), patch.object(film, "command", side_effect=AssertionError("read")):
            failed = self.ask(source=self.film(), **args)
        self.assertEqual((failed["state"], "ready" in failed), ("failed", False))
        self.assertNotIn("--", failed["error"])
        return failed["error"]

    def test_a_long_film_is_refused_before_it_is_read(self):
        size = (480, 854)
        self.assertRegex(self.unread((300., 30., size), read=dict(start=20)), r'about 280.0 seconds, and 120 can be read at once.*"read": \{"start": 20, "seconds": 20\}')
        # One frame more than a take can hold is too much already.
        self.assertIn("about 120.0 seconds, and 120 can be read", self.unread((120+1/30, 30., size), effort="draft"))
        for seconds in (120., 119.9):
            with patch.object(film, "facts", lambda path: (seconds, 30., size)):  # noqa: B023
                self.assertEqual(self.ask(source=self.film(), effort="draft")["state"], "done")
        with patch.object(film, "facts", lambda path: (300., 30., size)):
            self.assertEqual(self.ask(source=self.film(), read=dict(start=20, seconds=2), effort="draft")["state"], "done")

    def test_a_fit_that_would_take_too_long_is_refused_before_the_film_is_read(self):
        said = self.unread((90., 30., (480, 854)))
        self.assertRegex(said, r"To fit 90 seconds of film takes about 71 minutes or more.* 60 are possible in one job. Nothing was read yet. What works: effort draft, which takes about 15 minutes; ")
        shorter = json.loads(said.split('"read": ')[1].split("}")[0]+"}")
        self.assertIn("one shot after the other, first shots=[0]", said)
        # Each of the three goes through. A film with 60 pictures per second is read as one with 30.
        for change, about in ((dict(effort="draft"), 30.), (dict(read=shorter), 30.), (dict(shots=[0]), 30.), (dict(read=shorter), 60.)):
            with self.subTest(change), patch.object(film, "facts", lambda path: (90., about, (480, 854))):  # noqa: B023
                self.assertNotIn("Nothing was read yet", self.ask(source=self.film(), **change).get("error", ""))
                self.assertTrue((self.job/"readings.npz").is_file())
        self.assertIn("Nothing was read yet", self.unread((78., 30., (480, 854))))

    def test_a_place_outside_of_the_film_is_told_with_its_length_and_size(self):
        about = (20., 30., (480, 854))
        self.assertRegex(self.unread(about, read=dict(start=30)), "^read.start is 30, and the film has only about 20.0 seconds. Begin earlier")
        self.assertRegex(self.unread(about, read=dict(crop=[100, 0, 400, 854])), "goes to 500 x 854, but the picture of this film has 480 x 854 pixels. Keep x . width up to 480")
        # Where only the reader finds out.
        failed = self.ask(source=self.film(refuses="No picture in this part of the video"), read=dict(start=1.5))
        self.assertRegex(failed["error"], "^No picture could be read from second 1.5 on. The file says that the film has about 2.0 seconds. Begin earlier with read.start. .*cut off or damaged")

    def test_a_film_that_ends_before_its_time_is_told(self):
        for about, asked, said in ((20., {}, "Only 2.0 of 20.0 seconds of the film could be read, and the take ends there: the file is cut off or damaged"), (20., dict(seconds=5), "Only 2.0 of 5.0 seconds"),
                                   (2.27, {}, None), (20., dict(seconds=2), None), (None, {}, None), (None, dict(seconds=5), None), (1.8, {}, None)):
            with self.subTest(about=about, asked=asked), patch.object(film, "facts", lambda path: (about, 30., (480, 854))):  # noqa: B023
                result = self.ask(source=self.film(), effort="draft", read=asked)["result"]
                rows = [row for row in result["look"] if "could be read" in row["text"]]
                self.assertEqual((len(rows), "could be read" in result["note"]), (bool(said), bool(said)))
                if said:
                    self.assertTrue(result["note"].startswith(said) and rows[0]["text"].startswith(said))
                    self.assertEqual((rows[0]["kind"], rows[0]["shot"], rows[0]["startFrame"], rows[0]["endFrame"]), ("unseen", 0, 59, 60))
                    self.assertIn(said, (self.job/"follow.json").read_text("utf8"))
        # The sentence is not lost with a fit that fails.
        with patch.object(film, "facts", lambda path: (20., 30., (480, 854))), patch.object(solver, "solve", side_effect=ValueError("lost")):
            self.assertRegex(self.ask(source=self.film(), effort="draft")["error"], "^lost. Only 2.0 of 20.0 seconds .*The film is read already")

    def test_a_film_that_does_not_say_its_length_is_read_as_far_as_possible(self):
        self.readings.save(self.home/"kept.npz", count=3600)
        self.addCleanup(self.readings.save, self.home/"kept.npz", count=60)
        with patch.object(film, "facts", lambda path: (None, 30., (480, 854))):
            result = self.ask(source=self.film(), effort="draft", read=dict(start=7))["result"]
        self.assertEqual(self.heard()["options"], ["--start=7", "--seconds=120"])
        self.assertRegex(result["note"], "^Only 120 seconds of the film were read, because the file does not say how long it is. .*read.start 127")
        self.assertEqual([row["text"] for row in result["look"] if "120 seconds" in row["text"]], [result["note"].split(" The notes of a row")[0]])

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

    def test_whatever_can_be_copied_can_be_looked_at(self):
        """kimodo_review shows the frames that the report names. Its worker knows two endings and looks into the file for what it is."""
        seen = []

        def run(command, **kw):
            folder = Path(json.loads(kw["input"])["directory"])
            seen.append((plugin.read(folder/"request.json")["source"], [path.read_bytes() for path in folder.glob("input.*")]))
            return SimpleNamespace(returncode=1, stdout=b"far enough")
        for name, inside in (("IMG_0002.MOV", "input.mp4"), ("a.mkv", "input.mp4"), ("a.mp4", "input.mp4"), ("a.webm", "input.webm")):
            with self.subTest(name):
                self.film(name)
                with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())):
                    job = self.home/"jobs"/plugin.call("kimodo_review", dict(source="inbox/"+name, start=1, seconds=2, frames=[45]))["id"]
                with patch.object(engine.subprocess, "run", run), redirect_stderr(io.StringIO()):
                    engine.work(job)
                self.assertEqual(seen.pop(), (inside, [(self.home/"inbox"/name).read_bytes()]))
                with patch.object(plugin, "MODELS", []), self.assertRaisesRegex(ValueError, "The component that reads a film is not installed"):
                    plugin.call("kimodo_review", dict(source="inbox/"+name))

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


def ffmpeg(*args):
    import imageio_ffmpeg
    import subprocess
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *args], check=True, stdin=subprocess.DEVNULL)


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
        # The same person for two seconds, in a file that was not copied to its end. Its index stands in front, so it still opens.
        whole = self.home/"inbox/whole.mp4"
        ffmpeg("-stream_loop", "7", "-i", str(self.home/"inbox/person.mp4"), "-frames:v", "60", "-g", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(whole))
        (self.home/"inbox/part.mp4").write_bytes(whole.read_bytes()[:whole.stat().st_size//3])
        done = self.ask(source="inbox/part.mp4", effort="draft", read=dict(cuts=[]))
        self.assertEqual(done["state"], "done", done)
        self.assertLess(done["result"]["frames"], 45)
        self.assertRegex(done["result"]["note"], r"^Only [01]\.\d of 2.0 seconds of the film could be read")

    def test_files_that_are_no_film_to_read(self):
        from ruyi_motion_reference import readings
        make, inbox = ffmpeg, self.home/"inbox"
        make("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=0.5", "-pix_fmt", "yuv420p", str(inbox/"plain.mp4"))
        make("-f", "lavfi", "-i", "sine=duration=1", str(inbox/"sound.mp4"))
        make("-display_rotation", "90", "-i", str(inbox/"plain.mp4"), "-c", "copy", str(inbox/"phone.mov"))
        (inbox/"letter.mp4").write_text("Dear all, "*2000)
        (inbox/"half.mp4").write_bytes((inbox/"plain.mp4").read_bytes()[:2000])
        self.assertAlmostEqual(film.facts(inbox/"plain.mp4")[0], .5, delta=.05)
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
                seconds, _, size = film.facts(inbox/name)
                self.assertEqual((round(seconds, 1), size), (.5, (240, 320)))
        # A build of OpenCV that cannot do it does not get to read a person who lies on the side.
        blind = SimpleNamespace(get=lambda key: {cv2.CAP_PROP_FRAME_COUNT: 60., cv2.CAP_PROP_ORIENTATION_META: 90.}.get(key, 0.), release=lambda: None)
        with patch.object(readings, "video", return_value=(blind, 30.)), self.assertRaisesRegex(ValueError, "pictures lie turned by 90 degrees in the file.*save it as a new film"):
            film.facts(inbox/"phone.mov")


if __name__ == "__main__":
    unittest.main()
