"""The worker that loads before a job comes."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import motion_warm
import plugin

# Takes its line like a real worker, says what it got, and ends.
STUB = """import os, sys
from pathlib import Path
here = Path(__file__).parent
(here/f"up-{os.getpid()}").touch()
line = sys.stdin.readline().strip()
if line:
    (here/("job-"+line)).write_text(str(os.getpid()))
"""


class ReadyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.script = self.root/"stub.py"
        self.script.write_text(STUB, "utf8")
        room = patch.object(motion_warm, "_room", return_value=True)
        self.room = room.start()
        self.addCleanup(room.stop)
        self.ready = motion_warm.Ready(self.script, lambda: dict(os.environ), lambda: True)
        self.addCleanup(self.end)

    def end(self):
        waiting = self.ready.waiting
        self.ready.close()
        if waiting:
            waiting.wait(20)

    def until(self, found, what):
        deadline = time.monotonic()+30
        while not (value := found()):
            self.assertLess(time.monotonic(), deadline, what)
            time.sleep(.02)
        return value

    def test_one_worker_takes_one_job_and_the_next_gets_ready(self):
        self.assertIsNone(self.ready.take("a"))                      # Nobody is there yet, so the caller starts one.
        self.ready.prepare()
        first = self.ready.waiting
        self.ready.prepare()
        self.assertIs(self.ready.waiting, first)
        self.assertIs(self.ready.take("a"), first)
        self.ready.follow(first)
        self.assertEqual(first.wait(20), 0)
        self.assertEqual(len(list(self.root.glob("job-*"))), 1)
        second = self.until(lambda: self.ready.waiting, "a second worker")
        self.assertNotEqual(second.pid, first.pid)
        self.assertIs(self.ready.take("b"), second)
        self.ready.follow(second)
        self.assertEqual(second.wait(20), 0)
        self.until(lambda: self.ready.waiting, "a third worker")

    def test_none_gets_ready_while_a_job_runs(self):
        job, end = Mock(), threading.Event()
        job.wait.side_effect = end.wait
        self.ready.follow(job)
        self.ready.prepare()                                          # The call that brought the job asks for the next one.
        self.assertIsNone(self.ready.waiting)
        end.set()
        self.until(lambda: self.ready.waiting, "a worker after the job")

    def test_a_worker_with_old_code_gets_no_job(self):
        self.ready.prepare()
        old = self.ready.waiting
        os.utime(self.script, (time.time()+60,)*2)
        self.assertIsNone(self.ready.take("a"))
        self.assertEqual(old.wait(20), 0)
        self.assertFalse((self.root/"job-a").exists())

    def test_every_change_of_the_engine_counts(self):
        (self.root/"guide").mkdir()
        old, data = self.root/"old.py", self.root/"guide"/"topic.json"
        old.write_text("a = 1", "utf8")
        data.write_text("{}", "utf8")
        os.utime(old, (1000, 1000))
        seen = {motion_warm.code_stamp(self.root)}

        def changed(what):
            stamp = motion_warm.code_stamp(self.root)
            self.assertNotIn(stamp, seen, what)
            seen.add(stamp)
        old.write_text("a = 2", "utf8")
        os.utime(old, (900, 900))
        changed("an older file came back")
        data.write_text("[1]", "utf8")
        changed("a guide")
        old.unlink()
        changed("a file is gone")
        self.assertEqual(motion_warm.code_stamp(self.root), motion_warm.code_stamp(self.root))

    def test_a_worker_that_is_gone_gets_no_job(self):
        self.ready.prepare()
        self.ready.waiting.kill()
        self.ready.waiting.wait(20)
        self.assertIsNone(self.ready.take("a"))

    def test_it_ends_with_the_server(self):
        self.ready.prepare()
        worker = self.ready.waiting
        self.ready.close()
        self.assertEqual(worker.wait(20), 0)
        self.ready.prepare()                                          # The thread that follows a job may be late.
        self.assertIsNone(self.ready.waiting)

    def test_none_without_room_or_when_it_is_switched_off(self):
        self.room.return_value = False
        self.ready.prepare()
        self.assertIsNone(self.ready.waiting)
        self.room.return_value = True
        for value in ({}, dict(RUYI_MOTION_WARM="0")):                  # Off unless somebody asks for it.
            with patch.dict(os.environ, value):
                value or os.environ.pop("RUYI_MOTION_WARM", None)
                off = motion_warm.Ready(self.script, lambda: dict(os.environ))
                off.prepare()
                self.assertIsNone(off.waiting)


class RoomTests(unittest.TestCase):
    def test_free_ram_is_not_enough(self):
        """Windows refuses memory once all that is promised exceeds RAM and page file. Then the next job of anybody fails to load."""
        for ram, promised, room in ((20, 30, True), (2, 30, False), (20, 4, False), (20, None, True)):
            with self.subTest(ram=ram, promised=promised), patch.object(motion_warm, "_free", return_value=(ram, promised)):
                self.assertEqual(motion_warm._room(), room)
        ram, promised = motion_warm._free()
        self.assertGreater(ram, 0)
        self.assertEqual(promised is not None, os.name == "nt")


class ServerTests(unittest.TestCase):
    def test_the_server_prepares_one_after_a_motion_call_and_survives_nonsense(self):
        calls = ("x", [1], 7, None, {}, dict(name=3), dict(name="kimodo_info"), dict(name="motion_guide", arguments={}))
        lines = [dict(id=i, method="tools/call", params=p) for i, p in enumerate(calls)]
        data = io.BytesIO(b"".join(json.dumps(x).encode()+b"\n" for x in lines))
        ready = Mock()
        with patch.object(plugin, "READY", ready), patch.object(plugin.sys, "stdin", SimpleNamespace(buffer=data)), redirect_stdout(io.StringIO()) as out:
            plugin.serve()
        self.assertEqual(len(out.getvalue().splitlines()), len(calls))
        ready.prepare.assert_called_once_with()

    def test_a_short_job_goes_to_the_worker_that_waits(self):
        text = Path(plugin.__file__).read_text("utf8")
        self.assertIn("READY.take(job.name) if READY and rlink.cpu_task(name, args) else None", text)
        self.assertIsNone(plugin.READY)                               # A program that only imports the server starts none.


class WorkerTests(unittest.TestCase):
    def wait(self, line):
        """The worker's side in a process of its own, with a job folder to go to."""
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)/"jobs"/"abc"
            job.mkdir(parents=True)
            code = ("import sys, os; sys.path.insert(0, sys.argv[1]); import motion_warm, engine\n"
                    "sys.modules['motion_keys_solve'] = None                    # Loading is not what this is about.\n"
                    "motion_warm.IDLE = 20\n"
                    "job = motion_warm.wait_for_job(sys.argv[2], lambda name: name == 'abc')\n"
                    "print('in', os.path.basename(os.getcwd()), repr(sys.stdin.read()), flush=True); os.system('echo child')")
            done = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", code, str(Path(__file__).parent), tmp], input=line, capture_output=True, timeout=110)
            log = job/"log.txt"
            return done, log.read_text("utf8") if log.exists() else None

    def test_its_output_goes_to_the_log_of_the_job(self):
        done, log = self.wait(b"abc\n")
        self.assertEqual((done.returncode, done.stdout), (0, b""), done.stderr[-500:])
        self.assertEqual(log.split(), ["in", "abc", "''", "child"])

    def test_it_ends_after_a_while_without_a_job(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import motion_warm; sys.modules['motion_keys_solve'] = None\n"
                "motion_warm.IDLE = .5; motion_warm.wait_for_job('.', lambda name: True); print('went on')")
        worker = subprocess.Popen([sys.executable, "-I", "-c", code, str(Path(__file__).parent)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.addCleanup(worker.stdout.close)
        self.addCleanup(worker.stdin.close)
        self.assertEqual(worker.wait(90), 0)                          # Its pipe is still open: nobody told it to go.
        self.assertEqual(worker.stdout.read(), b"")

    def test_without_a_job_it_ends_quietly_and_a_wrong_name_is_refused(self):
        done, log = self.wait(b"")
        self.assertEqual((done.returncode, done.stdout, log), (0, b"", None))
        done, log = self.wait(b"../abc\n")
        self.assertNotEqual(done.returncode, 0)
        self.assertIsNone(log)


if __name__ == "__main__":
    unittest.main()
