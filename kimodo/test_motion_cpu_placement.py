"""All scheduler writes in these tests target a fake current-thread API."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import motion_cpu_placement as placement

Windows = placement._Windows
# Deliberately noncontiguous CPU set IDs. Only index and core describe the processor topology.
ROWS = [(200+index*7, index, index//2 if index < 12 else index, int(index < 12), 0) for index in range(16)]
BUSY = [10, 0]*6+[90]*4
REQUEST = {"name": "motion_keyframe", "args": {}}


class Api:
    def __init__(self):
        self.calls, self.selection, self.rows, self.current = [], (), ROWS, BUSY
        self.samples = []
        self.index = 0

    def processor(self):
        return self.index

    def topology(self):
        return self.rows

    def load(self, first):
        self.samples.append(first)
        return self.current

    def selected(self):
        return self.selection

    def apply(self, ids):
        self.calls.append(ids)
        self.selection = ids


class PlacementTests(TestCase):
    def setUp(self):
        self.api = Api()
        self.progress = SimpleNamespace(lane="cpu", priority="normal", placement=None)
        self.fake_os = SimpleNamespace(name="nt", environ={"RUYI_MOTION_CPU_PLACEMENT": "auto"})
        self.enterContext(mock.patch.object(placement, "os", self.fake_os))
        self.open = self.enterContext(mock.patch.object(placement, "_Windows", return_value=self.api))

    @contextmanager
    def work(self, request=REQUEST):
        with placement.worker(request, self.progress):
            yield self.progress.placement
        self.assertIsNone(self.progress.placement)

    def test_system_is_default_and_bad_settings_do_nothing(self):
        for value in ("", "system", "off", "yes", "AUTO"):
            self.fake_os.environ["RUYI_MOTION_CPU_PLACEMENT"] = value
            with self.work() as hint:
                self.assertIsNone(hint)
        self.fake_os.environ.clear()
        with self.work() as hint:
            self.assertIsNone(hint)
        self.fake_os.name = "posix"
        self.fake_os.environ["RUYI_MOTION_CPU_PLACEMENT"] = "auto"
        with self.work() as hint:
            self.assertIsNone(hint)
        self.open.assert_not_called()

    def test_background_host_unknown_and_model_jobs_skip(self):
        for lane, priority in (("worker", "normal"), ("cpu", "background"), ("serial", "interactive")):
            self.progress.lane, self.progress.priority = lane, priority
            with self.work() as hint:
                self.assertIsNone(hint)
        self.progress.lane, self.progress.priority = "cpu", "interactive"
        for request in (dict(name="kimodo_generate", args={}), dict(name="motion_keyframe", args={"unreal": True}),
                        dict(name="motion_keyframe", args={"blender": True}), dict(name="kimodo_review", args={})):
            with self.work(request) as hint:
                self.assertIsNone(hint)
        self.open.assert_not_called()
        for request in (dict(name="kimodo_review", args={"quick": True}), dict(name="motion_analyze", args={})):
            with self.work(request) as hint:
                self.assertIsNotNone(hint)

    def test_spare_cores_unparked_siblings_pressure_and_shape(self):
        chosen = placement._choose(ROWS, BUSY)
        self.assertEqual(chosen, (207, 221, 235, 249))
        self.assertEqual(placement._choose(ROWS, [20]*16), ())
        self.assertEqual(placement._choose(ROWS, [70]*8+BUSY[8:]), ())
        self.assertEqual(placement._choose(ROWS, BUSY[:-1]), ())
        self.assertEqual(placement._choose(ROWS, [float("nan")]+BUSY[1:]), ())
        self.assertEqual(placement._choose(ROWS[:12], BUSY[:12]), ())
        self.assertEqual(placement._choose([ROWS[1], *ROWS[1:]], BUSY), ())
        for flag in (1, 2, 4, 8, 16):
            rows = [(*r[:-1], flag) for r in ROWS]
            self.assertEqual(placement._choose(rows, BUSY), ())
        rows = [(*r[:-1], r[1] % 2) if r[1] < 12 else r for r in ROWS]
        self.assertEqual(placement._choose(rows, BUSY), (200, 214, 228, 242))

    def test_selection_tracks_pressure_and_is_bounded(self):
        with self.work() as hint, mock.patch.object(placement, "_INTERVAL", 0):
            hint()
            first = self.api.selection
            self.assertEqual(len(first), 4)
            hint()
            self.assertEqual(len(self.api.calls), 1)
            self.api.current = [100]*4+BUSY[4:]
            hint()
            self.assertEqual(len(self.api.selection), 3)
            self.assertNotIn(first[0], self.api.selection)
            self.api.current = [0]*16
            hint()
            self.assertEqual(self.api.selection, ())
            self.api.current = BUSY
            hint()
            self.assertEqual(self.api.selection, first)
        self.assertEqual(self.api.selection, ())
        self.assertEqual(self.api.samples, [True, False, False, False, False])
        n = len(self.api.calls)
        hint()
        self.assertEqual(len(self.api.calls), n)

    def stalled(self):
        self.api.rows = [(*r[:-1], int(r[1] >= 12)) for r in ROWS]
        self.api.index = 14
        self.now = self.enterContext(mock.patch.object(placement.time, "monotonic", return_value=0.))
        self.ran = self.enterContext(mock.patch.object(placement.time, "thread_time", return_value=0.))

    def test_long_solve_only_retries_after_slow_worker_reports_contention(self):
        self.stalled()
        with self.work() as hint:
            hint()
            self.assertEqual(self.api.samples, [True])
            self.assertFalse(self.api.selection)
            self.now.return_value, self.ran.return_value = .7, .3
            placement.recheck()
            self.assertEqual(self.api.samples, [True])
            self.now.return_value = 1.
            placement.recheck()
            self.assertEqual(self.api.samples, [True, False])
            self.assertEqual(self.api.selection, (207, 221, 235, 249))
            self.api.index = 1
            self.now.return_value, self.ran.return_value = 2., 1.1
            placement.recheck()
            self.assertEqual(self.api.samples, [True, False])
            hint()
            self.assertTrue(self.api.selection)           # short continuation while this worker benefits
            self.now.return_value, self.ran.return_value = 10., 8.
            hint()
            self.assertFalse(self.api.selection)
        self.assertIsNone(placement._WORKER.get())

    def test_claim_of_parked_group_alone_never_selects(self):
        self.stalled()
        for index, use in ((0, .25), (12, .15), (14, .6), (13, .95)):
            self.now.return_value = self.ran.return_value = 0.
            self.api.index = index
            with self.subTest(index=index, use=use), self.work() as hint:
                hint()
                self.now.return_value, self.ran.return_value = 1., use
                placement.recheck()
                hint()
                self.assertFalse(self.api.selection)
        self.assertFalse(self.api.calls)

    def test_extra_poll_still_honours_foreground_and_user_settings(self):
        self.stalled()
        rows = self.api.rows
        self.assertFalse(placement._choose(rows, BUSY[:-1]+[89], starved=True))
        self.assertFalse(placement._choose(rows, [60]*8+BUSY[8:], starved=True))
        for flag in (2, 4, 8, 16):
            self.assertFalse(placement._choose([(*rows[0][:-1], flag), *rows[1:]], BUSY, starved=True))
        fast = [(*r[:-1], 1) if r[1] < 4 else r for r in rows]
        self.assertEqual(placement._choose(fast, BUSY, starved=True), (235, 249, 263))
        with self.work() as hint:
            hint()
            self.api.selection = (207,)
            self.now.return_value, self.ran.return_value = 1., .2
            placement.recheck()
            self.assertTrue(hint.stopped)
        self.assertFalse(self.api.calls)
        self.assertEqual(self.api.selection, (207,))

    def test_worker_observation_does_not_outlive_owner_or_failed_query(self):
        from contextvars import copy_context
        self.stalled()
        with self.work() as hint:
            hint()
            self.now.return_value, self.ran.return_value = 1., .2
            secret = copy_context()
            with ThreadPoolExecutor(1) as pool:
                pool.submit(secret.run, placement.recheck).result()
            self.assertFalse(self.api.calls)
            with mock.patch.object(self.api, "processor", side_effect=OSError("not supported")):
                placement.recheck()
            self.assertTrue(hint.stopped)
        secret.run(placement.recheck)
        self.assertFalse(self.api.calls)

    def test_preexisting_external_selection_never_overwritten(self):
        self.api.selection = (42,)
        with self.work() as hint:
            hint()
        self.assertFalse(self.api.calls)
        self.api.selection = ()
        with self.work() as hint, mock.patch.object(placement, "_INTERVAL", 0):
            hint()
            self.api.selection = (12, 101)
            hint()
        self.assertEqual(self.api.selection, (12, 101))
        self.assertEqual(len(self.api.calls), 1)

    def test_low_level_skips_process_thread_and_group_limits(self):
        # Use only the struct parser, with synthetic handles and fake OS calls.
        api = Windows.__new__(Windows)
        kernel = api.kernel = SimpleNamespace()
        def process_mask(handle, selected, system):
            selected._obj.value = state.process
            system._obj.value = 3
            return True
        def thread_mask(handle, info):
            info._obj.mask, info._obj.group = state.thread, state.group
            return True
        def info(data, n, returned, handle, flags):
            data.raw = b"".join(struct.pack("<IIIHBBBBBBIQ", state.size, 0, 30+i, 0, i, i, 0, 0, i, 0, 0, 0)
                                for i in range(2))
            returned._obj.value = 64
            return True
        kernel.GetProcessAffinityMask = process_mask
        kernel.GetThreadGroupAffinity = thread_mask
        kernel.GetSystemCpuSetInformation = info
        kernel.GetProcessDefaultCpuSets = lambda handle, ids, count, n: True
        for change in ({}, {"process": 1}, {"thread": 1}, {"group": 1}, {"size": 12}):
            state = SimpleNamespace(process=3, thread=3, group=0, size=32)
            vars(state).update(change)
            self.assertEqual(len(api.topology()), 0 if change else 2)
        with mock.patch.object(api, "_sets", return_value=(30,)):
            self.assertFalse(api.topology())

    def test_no_resampling_foreign_thread_or_immediate_repeat(self):
        with self.work() as hint, mock.patch.object(placement, "_INTERVAL", 120):
            with ThreadPoolExecutor(1) as pool:
                pool.submit(hint).result()
            self.assertFalse(self.api.calls)
            hint()
            hint()
            self.assertEqual(self.api.samples, [True])
        self.assertEqual(self.api.selection, ())

    def test_unsupported_device_and_absent_entry_points_skip(self):
        for topology in ((), ROWS[:12]):
            self.api.rows = topology
            with self.work() as hint:
                hint()
        self.assertFalse(self.api.calls)
        self.assertFalse(self.api.samples)
        self.open.side_effect = AttributeError("missing CPU Sets")
        with self.work() as hint:
            self.assertIsNone(hint)

    def test_failed_api_releases_and_disables_without_losing_work(self):
        for name in ("selected", "topology", "load"):
            with self.subTest(name), self.work() as hint, mock.patch.object(placement, "_INTERVAL", 0):
                hint()
                self.assertTrue(self.api.selection)
                with mock.patch.object(self.api, name, side_effect=OSError("observation unavailable")):
                    hint()
                self.assertFalse(self.api.selection)
                hint()
                self.assertFalse(self.api.selection)
        with self.work() as hint, mock.patch.object(self.api, "apply", side_effect=OSError("denied")):
            hint()
            self.assertTrue(hint.stopped)

    def test_cancellation_and_retry_failed_reset(self):
        with self.assertRaises(InterruptedError):
            with self.work() as hint, mock.patch.object(placement, "_INTERVAL", 0):
                hint()
                self.api.current = [0]*16
                with mock.patch.object(self.api, "apply", side_effect=OSError("temporary")):
                    hint()
                self.assertTrue(self.api.selection)
                raise InterruptedError()
        self.assertFalse(self.api.selection)
        self.assertIsNone(self.progress.placement)

    def test_jobprogress_cancels_before_sampling(self):
        import engine
        with TemporaryDirectory() as folder:
            self.progress = engine.JobProgress(Path(folder))
            self.progress.lane = "cpu"
            with self.work():
                (Path(folder)/"cancel").touch()
                with self.assertRaises(InterruptedError):
                    self.progress("loading")
            self.assertFalse(self.api.samples)

    def test_worker_exitstack_releases_after_cancelled_execution(self):
        import engine
        def admit(locks, progress, req):
            self.assertIsNone(progress.placement)
            progress.lane = "cpu"
        with TemporaryDirectory() as folder, mock.patch.object(engine, "os", self.fake_os), \
                mock.patch.object(engine, "acquire_worker", side_effect=admit), mock.patch.object(engine, "read", return_value=REQUEST), \
                mock.patch.object(engine, "save") as save, mock.patch.object(engine, "light_package", side_effect=InterruptedError):
            engine.work(Path(folder))
            self.assertEqual(save.call_args[0][1]["state"], "cancelled")
            self.assertEqual(self.api.samples, [True])
            self.assertFalse(self.api.selection)
