"""Waiting priorities retain the existing process locks, admission rules and job IDs."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from filelock import FileLock
from jsonschema import ValidationError

import engine
import motion_queue as queue
import plugin


_CHILD = """import sys
from contextlib import ExitStack
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import motion_queue as queue

class Progress:
    def check_cancel(self):
        if Path("cancel-" + sys.argv[2]).exists():
            raise InterruptedError()
    def __call__(self, _):
        self.check_cancel()

with ExitStack() as locks:
    try:
        queue.acquire(Path.cwd(), "worker.lock", sys.argv[2], locks, Progress())
    except InterruptedError:
        sys.exit(0)
    with open("order", "a", encoding="ascii") as out:
        out.write(sys.argv[2]+"\\n")
"""


class PriorityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        self.registry = self.home / ".queue-v1-worker"
        self.enterContext(patch.object(engine, "HOME", self.home))
        self.enterContext(patch.object(plugin, "HOME", self.home))

    def start(self, priority):
        before = set(self.registry.glob("*.wait"))
        child = subprocess.Popen([sys.executable, "-I", "-B", "-c", _CHILD,
                                  str(Path(__file__).resolve().parent), priority], cwd=self.home,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

        def cleanup():
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
        self.addCleanup(cleanup)
        deadline = time.monotonic()+12
        while time.monotonic() < deadline:
            self.assertIsNone(child.poll())
            if set(self.registry.glob("*.wait")) - before:
                return child
            time.sleep(.02)
        self.fail("No registration")

    def test_new_priority_only_affects_waiters_and_respects_legacy_owner(self):
        with FileLock(str(self.home / "worker.lock")):
            children = [self.start(p) for p in reversed(queue.LEVELS)]
            self.assertFalse((self.home / "order").exists())
        for child in children:
            self.assertEqual(child.wait(timeout=10), 0)
        self.assertEqual((self.home / "order").read_text("ascii").splitlines(), list(queue.LEVELS))
        self.assertFalse(list(self.registry.glob("*.wait")))

    def test_cancelled_and_crashed_waiters_leave_the_lane_available(self):
        with FileLock(str(self.home / "worker.lock")):
            first = self.start("interactive")
            second = self.start("normal")
            third = self.start("background")
            (self.home / "cancel-normal").touch()
            self.assertEqual(second.wait(timeout=10), 0)
            first.kill()
            first.wait(timeout=10)
        self.assertEqual(third.wait(timeout=10), 0)
        self.assertEqual((self.home / "order").read_text("ascii").splitlines(), ["background"])
        self.assertFalse(list(self.registry.glob("*.wait")))

    def test_finite_advantage_and_fifo_ties(self):
        def key(ns, level):
            return queue._rank(f"{ns:020d}-{level}-{'e'*24}.wait")
        self.assertLess(key(1, 1), key(2, 1))
        self.assertLess(key(1, 2), key(1+2*queue.BIAS_NS, 0))
        self.assertGreater(key(1, 2), key(2*queue.BIAS_NS, 0))
        self.assertLess(key(1, 1), key(1+queue.BIAS_NS, 0))

    def test_same_tick_arrivals_keep_order_and_stale_entries_do_not_shift_stamps(self):
        # Windows' monotonic clock can return the same value for back-to-back arrivals.
        self.registry.mkdir()
        stale = self.registry / f"{10**19:020d}-1-{'a'*24}.wait"  # unlocked: its owner is gone
        stale.touch()
        with patch.object(queue.time, "monotonic_ns", return_value=5000), ExitStack() as held:
            names = [held.enter_context(queue._waiting_ticket(self.registry, "normal", Mock())) for _ in range(3)]
        self.assertFalse(stale.exists())
        self.assertEqual([int(n[:20]) for n in names], [5000, 5001, 5002])
        self.assertEqual(sorted(names, key=queue._rank), names)

    def test_jobs_run_in_the_order_in_which_they_were_sent(self):
        """Three reviews sent one after another ran in the order in which their workers happened to be up."""
        self.registry.mkdir()
        now = 10**12
        sent = lambda ago: SimpleNamespace(start=now, totals=dict(startupMs=ago), check_cancel=lambda: None)  # noqa: E731
        with patch.object(queue.time, "monotonic_ns", return_value=now), patch.object(queue.time, "perf_counter_ns", return_value=now), ExitStack() as held:
            # The worker of the first one took longest to start, so it comes to the line last.
            names = {ago: held.enter_context(queue._waiting_ticket(self.registry, "normal", sent(ago*10**9))) for ago in (1, 2, 3)}
            self.assertEqual(sorted(names, key=lambda ago: queue._rank(names[ago])), [3, 2, 1])
            # The clock of the machine was set back: nobody jumps the line by hours.
            late = held.enter_context(queue._waiting_ticket(self.registry, "normal", sent(10**15)))
        self.assertGreaterEqual(int(late[:20]), now-60*10**9)

    def test_entry_pending_deletion_is_skipped_not_fatal(self):
        # Opening a file whose deletion is pending raises PermissionError on Windows.
        self.registry.mkdir()
        with ExitStack() as held:
            first = held.enter_context(queue._waiting_ticket(self.registry, "normal", Mock()))
            second = held.enter_context(queue._waiting_ticket(self.registry, "normal", Mock()))
            real = queue.compute._open

            def opening(path, **kw):
                if path.name == first:
                    raise PermissionError(13, "delete pending")
                return real(path, **kw)
            with patch.object(queue.compute, "_open", side_effect=opening):
                self.assertEqual(list(queue._live(self.registry, queue._registered(self.registry))), [second])
            self.assertTrue((self.registry / first).exists())

    def test_busy_registry_and_stray_files_delay_but_never_fail(self):
        self.registry.mkdir()
        for i in range(queue.MAX_WAITERS*4+10):
            (self.registry / f"note-{i}.txt").touch()
        real, calls = queue.compute._gate, []

        def gate(root, timeout=1.0):
            calls.append(timeout)
            if len(calls) <= 2:
                raise TimeoutError("GPU queue registry busy")
            return real(root, timeout)
        progress = Mock()
        with patch.object(queue.compute, "_gate", side_effect=gate), ExitStack() as locks:
            queue.acquire(self.home, "worker.lock", "normal", locks, progress)
        progress.assert_any_call("queued")
        self.assertGreater(len(calls), 2)
        self.assertFalse(list(self.registry.glob("*.wait")))

    def test_a_waiting_job_tells_how_many_are_ahead(self):
        said = []

        class Progress:
            def check_cancel(self):
                if len(said) > 1:
                    raise InterruptedError
            def __call__(self, stage):
                said.append(stage)
        with FileLock(str(self.home / "worker.lock")), queue._waiting_ticket(self.registry, queue.LEVELS[0], Mock()), ExitStack() as locks:
            self.assertRaises(InterruptedError, queue.acquire, self.home, "worker.lock", "normal", locks, Progress())
        self.assertEqual(said, ["queued (2 ahead)"]*2)

    def test_invalid_priority_is_rejected_before_it_is_reported(self):
        progress = engine.JobProgress(self.home)
        for value in (None, 3, "urgent"):
            with self.subTest(value=value), ExitStack() as locks, self.assertRaises(ValueError):
                engine.acquire_worker(locks, progress, dict(name="motion_analyze", args={}, priority=value))
            self.assertEqual(progress.snapshot()["priority"], "normal")

    def test_registry_cap_never_preempts_a_waiting_owner(self):
        with FileLock(str(self.home / "worker.lock")):
            first = self.start("normal")
            with patch.object(queue, "MAX_WAITERS", 1), ExitStack() as locks:
                with self.assertRaisesRegex(TimeoutError, "already wait here"):
                    queue.acquire(self.home, "worker.lock", "interactive", locks, Mock())
        self.assertEqual(first.wait(timeout=10), 0)
        self.assertEqual((self.home / "order").read_text("ascii").splitlines(), ["normal"])

    def test_priority_in_timing_on_the_cpu_and_serial_paths(self):
        for headroom in (True, False):
            progress = engine.JobProgress(self.home)
            with patch.object(engine, "cpu_headroom", return_value=headroom), ExitStack() as locks:
                engine.acquire_worker(locks, progress, dict(name="motion_analyze", args={}, priority="background"))
                timing = progress.snapshot()
                self.assertEqual(timing["priority"], "background")
                self.assertEqual(timing["lane"], "cpu" if headroom else "serial")
            self.assertFalse(list(self.home.glob(".queue-v1-*/*.wait")))

    def test_schema_replay_never_changes_existing_priority_or_inputs(self):
        path = self.home / "inbox" / "source.npz"
        (self.home / "jobs").mkdir()
        path.parent.mkdir()
        path.write_bytes(b"test")
        raw = dict(source="inbox/source.npz", idempotencyKey="c"*32)
        for key in plugin.rlink.SUBMIT:
            if key in plugin.TOOLS:
                self.assertEqual(plugin.TOOLS[key]["inputSchema"]["properties"]["priority"]["enum"],
                                 list(queue.LEVELS))
        with self.assertRaises(ValidationError):
            plugin.call("motion_analyze", dict(raw, priority="override"))
        with self.assertRaises(ValidationError):
            plugin.call("kimodo_info", dict(priority="interactive"))
        with patch.object(plugin.subprocess, "Popen", return_value=Mock(pid=os.getpid())) as launch:
            a = plugin.call("motion_analyze", dict(raw, priority="background"))
            b = plugin.call("motion_analyze", dict(raw, priority="interactive"))
            c = plugin.call("motion_analyze", raw)
            self.assertEqual(a, b)
            self.assertEqual(a, c)
            self.assertEqual(launch.call_count, 1)
            request = plugin.read(self.home / "jobs" / a["id"] / "request.json")
            self.assertEqual(request["priority"], "background")
            self.assertEqual(request["args"], {"source": raw["source"]})
            with self.assertRaisesRegex(ValueError, "conflicts"):
                plugin.call("motion_analyze", dict(raw, startFrame=1, priority="interactive"))

    def test_cancellation_before_start_is_independent_of_request_availability(self):
        for i, request in enumerate((None, [], {"priority": "background"}, "malformed")):
            job = self.home / "jobs" / (str(i)*32)
            job.mkdir(parents=True)
            if request == "malformed":
                (job / "request.json").write_text("{", encoding="ascii")
            elif request is not None:
                plugin.save(job / "request.json", request)
            (job / "cancel").touch()
            engine.work(job)
            row = plugin.read(job / "status.json")
            self.assertEqual(row["state"], "cancelled")
            self.assertEqual(row["timing"]["priority"], "background" if i == 2 else "normal")
            self.assertEqual(row["timing"]["modelLoadMs"], 0)

