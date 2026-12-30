"""Same studio, several CPU jobs. A legacy owner still excludes every slot."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from filelock import FileLock

import motion_cpu_slots as slots
import motion_queue as queue


def request(name="motion_analyze", **args):
    return dict(name=name, args=args)


class Policy(unittest.TestCase):
    def test_resource_admission(self):
        for requested, cores, free, accepted in ((4, 10, 12, 4), (4, 10, 11, 3), (4, 10, 8, 2),
                                                  (4, 10, 7, 1), (4, 4, 20, 2), (4, 0, 20, 1), (2, 10, 20, 2)):
            with self.subTest(requested=requested, cores=cores, free=free):
                self.assertEqual(slots._capacity(requested, cores, free << 30), accepted)

    def test_only_private_outputs(self):
        for job in (request(), request("motion_keyframe", glb=True), request("kimodo_review", quick=True)):
            self.assertTrue(slots._eligible(job))
        for job in (request("motion_fit"), request("unknown"), request("motion_keyframe", blender=True),
                    request("motion_keyframe", unreal=True), request("kimodo_review", viewOnly=True),
                    request("motion_analyze", output="elsewhere")):
            self.assertFalse(slots._eligible(job))


@unittest.skipUnless(os.name == "nt", "Windows native byte locks")
class WindowsSlots(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.home/"cpu.lock"
        self.jobs = self.home/"jobs"
        self.jobs.mkdir()
        self.enterContext(patch.dict(os.environ, RUYI_MOTION_CPU_PARALLEL="1", RUYI_MOTION_CPU_SLOTS="4"))
        self.enterContext(patch.object(slots, "_available", return_value=16 << 30))
        self.enterContext(patch.object(slots, "_cores", return_value=10))

    def candidate(self, k):
        job = self.jobs/f"{k:032x}"
        job.mkdir(exist_ok=True)
        return slots.candidate(self.home, request(), Mock(job=job))

    def child(self, kind):
        program = """
from contextlib import ExitStack
from pathlib import Path
import os, sys
from filelock import FileLock, Timeout
import motion_cpu_slots as spaces
path = Path(sys.argv[1])
with ExitStack() as stack:
    if sys.argv[2] == "legacy":
        try:
            stack.enter_context(FileLock(path, timeout=0))
        except Timeout:
            result = False
        else:
            result = True
    else:
        spaces._available = lambda: 16 << 30
        result = spaces._Admission(path, 4, 33, 10).acquire(stack)
    print(result, flush=True)
    if sys.argv[2] == "crash":
        os._exit(0)
"""
        r = subprocess.run([sys.executable, "-B", "-c", program, str(self.path), kind], check=True,
                           cwd=Path(__file__).parent, creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True, text=True, timeout=20)
        return r.stdout.strip()

    def test_windows_legacy_and_shared_exclude_each_other_both_ways(self):
        with FileLock(self.path):
            self.assertEqual(self.child("shared"), "False")
        with ExitStack() as held:
            self.assertIs(self.candidate(1).acquire(held), True)
            self.assertEqual(self.child("legacy"), "False")
            self.assertEqual(self.child("shared"), "True")
        self.assertEqual(self.child("crash"), "True")
        with FileLock(self.path, timeout=2):
            pass

    def test_lower_caps_and_duplicate_jobs_bind_other_workers(self):
        with ExitStack() as held:
            with patch.dict(os.environ, RUYI_MOTION_CPU_SLOTS="2"):
                self.assertIs(self.candidate(1).acquire(held), True)
            self.assertIs(self.candidate(1).acquire(held), False)
            self.assertIs(self.candidate(2).acquire(held), True)
            self.assertIs(self.candidate(3).acquire(held), False)
        with ExitStack() as held:
            self.assertEqual([self.candidate(k).acquire(held) for k in range(1, 6)], [True, True, True, True, False])

    def test_disabled_or_uncertain_uses_the_old_lock(self):
        for value in ("1", "0", "8", "", "unknown"):
            with patch.dict(os.environ, RUYI_MOTION_CPU_SLOTS=value):
                self.assertIsNone(self.candidate(1))
        with patch.dict(os.environ, RUYI_MOTION_CPU_PARALLEL="0"):
            self.assertIsNone(self.candidate(1))
        with patch.object(slots, "_local", return_value=False):
            self.assertIsNone(self.candidate(1))
        self.assertIsNone(slots.candidate(self.home, request(), Mock(job=self.home)))
        with patch.object(slots, "_available", return_value=7 << 30), ExitStack() as held:
            progress = Mock(job=self.jobs/f"{1:032x}")
            self.assertIsNone(queue.acquire(self.home, "cpu.lock", "normal", held, progress, request=request()))
            self.assertEqual(self.child("shared"), "False")

    def test_priority_and_cancel_while_every_slot_is_taken(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        cancel, order = Event(), []
        root = self.home/".queue-v1-cpu"

        def wait_for(n):
            deadline = time.monotonic()+5
            while len(list(root.glob("*.wait"))) != n:
                if time.monotonic() >= deadline:
                    self.fail("queue did not register all waiters")
                time.sleep(.01)

        def contender(k, priority):
            def check():
                if k == 5 and cancel.is_set():
                    raise InterruptedError()
            job = self.jobs/f"{k:032x}"
            job.mkdir()
            progress = Mock(job=job, check_cancel=check)
            with ExitStack() as stack:
                accepted = queue.acquire(self.home, "cpu.lock", priority, stack, progress, request=request())
                self.assertIs(accepted, True)
                order.append(k)

        with patch.dict(os.environ, RUYI_MOTION_CPU_SLOTS="2"), ThreadPoolExecutor(3) as workers, ExitStack() as held, ExitStack() as other:
            self.assertIs(self.candidate(1).acquire(held), True)
            self.assertIs(self.candidate(2).acquire(other), True)
            first = workers.submit(contender, 3, "background")
            wait_for(1)
            second = workers.submit(contender, 4, "interactive")
            wait_for(2)
            last = workers.submit(contender, 5, "normal")
            wait_for(3)
            cancel.set()
            with self.assertRaises(InterruptedError):
                last.result(timeout=5)
            wait_for(2)
            held.close()
            first.result(timeout=5)
            second.result(timeout=5)
        self.assertEqual(order, [4, 3])
        self.assertFalse(list(root.glob("*.wait")))


if __name__ == "__main__":
    unittest.main()
