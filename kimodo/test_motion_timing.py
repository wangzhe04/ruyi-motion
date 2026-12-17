"""Isolated worker scheduling, CPU backpressure, timed review and GPU handoff tests."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from filelock import FileLock

import engine
import motion_hyperlink as link
import plugin
import ruyi_compute as compute


class WorkerTiming(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        self.enterContext(patch.object(engine, "HOME", self.home))
        self.enterContext(patch.object(plugin, "HOME", self.home))
        self.enterContext(patch.dict(os.environ, RUYI_COMPUTE_HOME=str(self.home / "compute")))
        self.job = self.home / "jobs" / ("9"*32)
        self.job.mkdir(parents=True)
        self.status = self.job / "status.json"
        plugin.save(self.status, dict(id=self.job.name, state="running", stage="queued"))
        self.req = dict(name="motion_analyze", args=dict(source="inbox/motion.npz"), expectedSources={})
        plugin.save(self.job / "request.json", self.req)

    def test_only_cpu_tasks_can_bypass_busy_worker(self):
        for name in ("motion_compose", "motion_loop"):
            self.assertFalse(link.cpu_task(name, {}))
            self.assertTrue(link.cpu_task(name, dict(blender=False)))
        for name in ("kimodo_generate", "kimodo_score", "kimodo_review", "motion_editor_import",
                     "motion_editor_playback", "kimodo_convert"):
            self.assertFalse(link.cpu_task(name, dict(device="cpu", blender=False)))
        progress = engine.JobProgress(self.job)
        with patch.object(engine, "cpu_headroom", return_value=True):
            with FileLock(str(self.home / "worker.lock")):
                with ThreadPoolExecutor(1) as pool:
                    future = pool.submit(self.try_admit, progress)
                    try:
                        self.assertEqual(future.result(timeout=5), "cpu")
                    finally:
                        (self.job / "cancel").touch()

    def try_admit(self, progress):
        with ExitStack() as locks:
            engine.acquire_worker(locks, progress, self.req)
            return progress.lane

    def test_low_memory_and_cpu_lane_contention_stay_cancellable(self):
        for headroom, busy, lane in ((False, "worker.lock", "serial"), (True, "cpu.lock", "cpu")):
            with self.subTest(busy=busy), patch.object(engine, "cpu_headroom", return_value=headroom):
                (self.job / "cancel").unlink(missing_ok=True)
                plugin.save(self.status, dict(id=self.job.name, state="running", stage="queued"))
                with ThreadPoolExecutor(1) as pool, FileLock(str(self.home / busy)):
                    future = pool.submit(engine.work, self.job)
                    deadline = time.monotonic()+10
                    while time.monotonic() < deadline:
                        state = plugin.read(self.status)
                        if "timing" in state:
                            break
                        time.sleep(.02)
                    self.assertEqual(state["stage"], "queued")
                    self.assertEqual(state["timing"]["lane"], lane)
                    self.assertGreaterEqual(state["timing"]["workerQueueMs"], 450.)
                    self.assertEqual(plugin.call("kimodo_cancel", dict(id=self.job.name))["state"], "cancelling")
                    future.result(timeout=10)
                    cancelled = plugin.read(self.status)
                    self.assertEqual(cancelled["state"], "cancelled")
                    self.assertGreaterEqual(cancelled["timing"]["workerQueueMs"], 450.)
                with FileLock(str(self.home / "cpu.lock"), timeout=.1):
                    pass

    def test_gpu_lease_ends_before_export(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.mem_get_info.return_value = 12000 << 20, 16000 << 20
        self.enterContext(patch.dict(os.environ, RUYI_GPU_RESERVE_MIB="512", RUYI_MOTION_ESTIMATE_MIB="2048",
                                      TEXT_ENCODER_DEVICE="cpu"))
        self.enterContext(patch.dict(sys.modules, torch=Mock(cuda=cuda)))
        progress = engine.JobProgress(self.job)
        def sample(args, callback, device):
            self.assertEqual(device, "cuda")
            self.assertEqual(compute.snapshot()["owner"], "motion")
            return {"batch": []}
        def publish(job, draft, args):
            self.assertEqual(compute.snapshot()["state"], "idle")
            self.assertEqual(draft["compute"]["device"], "cuda")
            return dict(samples=0)
        with patch.object(engine, "_generate", sample), patch.object(engine, "_publish_generated", publish):
            self.assertEqual(engine.generate(self.job, {}, progress), dict(samples=0))
        self.assertGreater(progress.snapshot()["exportMs"], 0.)
        cuda.empty_cache.assert_called_once()

    def test_preview_clock_requires_a_validated_file_and_persists(self):
        (self.home / "inbox").mkdir()
        path = self.home / "inbox/motion.npz"
        path.write_bytes(b"test")
        plugin.save(self.job / "request.json", dict(self.req, name="kimodo_review"))
        def review(job, source, args):
            folder = self.home / "motions" / job.name
            folder.mkdir(parents=True)
            for file in ("review.mp4", "motion.json", "report.json", "animation.blend"):
                (folder / file).write_text("test")
            return dict(frameCount=10, fps=30, sourceSha256=link.sha256(source))
        with patch.object(engine, "review", review):
            engine.work(self.job)
        status = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(status["state"], "done", status)
        clock = status["timing"]
        self.assertEqual(clock, status["rlink"]["timing"])
        self.assertEqual(clock["firstPreviewMs"], clock["totalMs"])
        self.assertGreater(clock["previewMs"], 0.)
        self.assertGreater(clock["validationMs"], 0.)
        self.assertEqual(clock["inferenceMs"], 0.)
        status["timing"]["previewMs"] = 0
        plugin.save(self.status, status)
        self.assertEqual(plugin.call("kimodo_status", dict(id=self.job.name))["state"], "failed")


if __name__ == "__main__":
    unittest.main()
