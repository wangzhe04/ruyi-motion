"""One job, one model, independent prompt clips. Does not load any weights."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

from filelock import FileLock
from jsonschema import ValidationError
import numpy as np

import engine
import motion_hyperlink as link
import plugin
import ruyi_compute as compute


class PromptBatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.enterContext(patch.object(plugin, "HOME", self.home))
        self.enterContext(patch.object(engine, "HOME", self.home))
        self.enterContext(patch.dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                                     RUYI_COMPUTE_HOME=str(self.home / "queue")))
        self.job = self.home / "jobs" / ("a" * 32)
        self.job.mkdir(parents=True)
        self.args = dict(device="cpu", seed=123, steps=12, promptBatch={},
                         segments=[dict(text="private first walk", seconds=1),
                                   dict(text="private second stop", seconds=1.5)])

    def test_admission_is_explicit_bounded_and_idempotent(self):
        caps = link.capabilities()
        self.assertTrue(caps["capabilities"]["promptBatch"])
        self.assertEqual(caps["limits"]["promptBatch"], 8)
        args = dict(self.args, idempotencyKey="1" * 32, review=True, reviewCandidate=2)
        with patch.object(plugin, "ready_models", return_value=[plugin.DEFAULT]), \
                patch.object(plugin.subprocess, "Popen") as launch:
            launch.return_value.pid = os.getpid()
            first = plugin.call("kimodo_generate", args)
            self.assertEqual(first, plugin.call("kimodo_generate", args))
            with self.assertRaisesRegex(ValueError, "conflicts"):
                plugin.call("kimodo_generate", dict(args, segments=args["segments"][::-1]))
            self.assertEqual(launch.call_count, 1)
            self.assertNotIn("private", str(launch.call_args))
        self.assertEqual(plugin.read(self.home / "jobs" / first["id"] / "request.json")["args"]["segments"],
                         self.args["segments"])

    def test_admission_rejects_ambiguous_inputs_before_launch(self):
        s = self.args["segments"]
        invalid = [dict(segments=s[:1]), dict(segments=s * 5), dict(segments=[s[0], dict(text="  ", seconds=1)]),
                   dict(samples=2), dict(transition=4), dict(constraintFile="inbox/a.json"),
                   dict(constraints=[{}]), dict(pins=[dict(source="inbox/a.npz", type="fullbody", frames=[0])]),
                   dict(replaceRange=dict(source="inbox/a.npz", startFrame=0, endFrame=30)),
                   dict(review=True, reviewCandidate=3), dict(quality=dict(maxRootStepMetres=.4, attempts=2)),
                   dict(quality=dict(maxRootStepMetres=.4, mode="per_candidate")),
                   dict(promptBatch=True), dict(promptBatch=dict(maxSeconds=0)),
                   dict(promptBatch=dict(maxSeconds=3601)), dict(promptBatch=dict(keepAlive=True))]
        with patch.object(plugin, "ready_models", return_value=[plugin.DEFAULT]), \
                patch.object(plugin.subprocess, "Popen") as launch:
            for extra in invalid:
                with self.subTest(extra=extra), self.assertRaises((ValueError, ValidationError)):
                    plugin.call("kimodo_generate", dict(self.args, **extra))
            launch.assert_not_called()
        self.assertEqual(list(self.job.parent.iterdir()), [self.job])

    def execute(self, args, on_inference=None):
        import compose
        import torch
        from kimodo.exports.motion_io import complete_motion_dict
        calls = []

        class Network:
            fps = 30
            skeleton = compose.skeleton(77)

            def __call__(self, texts, lengths, *, num_samples, **options):
                calls.append((texts, lengths, num_samples, float(torch.rand(1))))
                if on_inference:
                    on_inference(len(calls))
                list(options["progress_bar"](range(7)))
                n = sum(lengths)
                p = torch.tensor([[0., 1., 0.]]).repeat(n, 1)
                p[1:, 0] = .1 if "second" in texts[0] else .01
                motion = complete_motion_dict(torch.eye(3).repeat(n, 77, 1, 1), p, self.skeleton, 30)
                return {k: np.stack([v.numpy() for _ in range(num_samples)]) for k, v in motion.items()}

        plugin.save(self.job / "request.json", dict(name="kimodo_generate", args=args, expectedSources={}))
        with patch("kimodo.load_model", return_value=Network()) as load, \
                patch.object(engine, "convert", side_effect=lambda src, dest, opts: dest.write_bytes(b"export")), \
                redirect_stderr(io.StringIO()):
            engine.work(self.job)
        self.assertEqual(load.call_count, 1)
        with FileLock(str(self.home / "worker.lock"), timeout=0):
            pass
        return plugin.call("kimodo_status", dict(id=self.job.name)), calls

    def test_single_load_order_and_individual_evidence(self):
        args = dict(self.args, quality=dict(maxRootStepMetres=.5))
        done, calls = self.execute(args)
        self.assertEqual(done["state"], "done", done)
        self.assertEqual([x[:3] for x in calls], [(["private first walk"], [30], 1),
                                                   (["private second stop"], [45], 1)])
        self.assertEqual(calls[0][3], calls[1][3])
        self.assertNotIn("private", json.dumps(done))
        report = done["rlink"]["promptBatch"]
        self.assertEqual(report, dict(count=2, frames=[30, 45], modelLoads=1, reuses=1, maxSeconds=900))
        self.assertEqual(report, done["result"]["promptBatch"])
        self.assertEqual(done["timing"]["lane"], "worker")
        self.assertEqual([(r["seed"], r["samples"]) for r in done["timing"]["rounds"]], [(123, 1), (123, 1)])
        self.assertEqual(done["rlink"]["quality"]["acceptedCount"], 2)
        masters = plugin.call("kimodo_status", dict(id=self.job.name, scope="masters"))["rlink"]["artifacts"]
        self.assertEqual([row["frames"] for row in masters], [30, 45])
        self.assertEqual(len({row["generationFingerprint"] for row in masters}), 2)
        for i, item in enumerate(masters, 1):
            self.assertEqual((item["candidate"], item["seed"]), (i, 123))
            meta = plugin.read(self.job / f"{i:02d}" / "meta.json")
            self.assertNotIn("private", json.dumps(meta))
            self.assertEqual(meta["num_samples"], 1)
            config = meta["generationConfig"]
            self.assertEqual(config["promptIndex"], i)
            self.assertEqual(config["outputSha256"], item["sha256"])
            self.assertEqual(config["segmentFrames"], [item["frames"]])
            self.assertEqual(item["generationFingerprint"], link.delivery_digest(config))
        damaged = dict(done["result"], promptBatch=dict(report, frames=[45, 30]))
        with self.assertRaises(ValueError):
            link.describe(self.job, "kimodo_generate", args, damaged, {})
        first, second = done["result"]["candidates"]
        wrong = dict(first, generationFingerprint=second["generationFingerprint"])
        with self.assertRaises(ValueError):
            link.describe(self.job, "kimodo_generate", args, dict(done["result"], candidates=[wrong, second]), {})

    def test_review_targets_one_clip_and_does_not_publish_prompt_text(self):
        def review(job, source, args):
            self.assertNotIn("private", json.dumps(args))
            self.assertEqual(source, job / "02" / "motion.npz")
            folder = self.home / "motions" / job.name
            folder.mkdir(parents=True)
            for filename in ("animation.blend", "review.mp4", "sheet.png", "motion.json", "report.json"):
                (folder / filename).write_bytes(b"review")
            return dict(frameCount=45, fps=30, sourceSha256=link.sha256(source), sourceStart=0, sourceEnd=45,
                        sourceFps=30, frameAligned=True)

        with patch.object(engine, "review", review):
            done, _ = self.execute(dict(self.args, review=True, reviewCandidate=2))
        self.assertEqual(done["state"], "done", done)
        items = done["rlink"]["artifacts"]
        preview = next(a for a in items if a["role"] == "preview")
        self.assertEqual(preview["candidate"], 2)
        self.assertEqual(preview["sourceSha256"], done["result"]["candidates"][1]["sha256"])

    def test_no_opt_in_keeps_one_continuous_clip(self):
        args = dict(self.args)
        del args["promptBatch"]
        done, calls = self.execute(args)
        self.assertEqual(done["state"], "done", done)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], [30, 45])
        self.assertEqual(done["result"]["frames"], 75)
        self.assertNotIn("promptBatch", done["rlink"])
        self.assertEqual(plugin.read(self.job / "01/meta.json")["texts"], calls[0][0])

    def test_quality_rejects_whole_batch_without_reordering_or_refill(self):
        failed, calls = self.execute(dict(self.args, quality=dict(maxRootStepMetres=.05)))
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["quality"]["attempts"][0]["failedLimits"], [[], ["maxRootStepMetres"]])
        self.assertEqual(failed["quality"]["acceptedCount"], 0)
        self.assertEqual(len(calls), 2)
        self.assertFalse((self.job / "01").exists())
        self.assertFalse((self.job / "delivery.json").exists())

    def test_cancel_during_diffusion_stops_before_second_prompt(self):
        done, calls = self.execute(self.args, lambda i: (self.job / "cancel").touch())
        self.assertEqual(done["state"], "cancelled")
        self.assertEqual(len(calls), 1)
        self.assertFalse((self.job / "delivery.json").exists())

    def test_model_exception_cannot_echo_prompt_in_status(self):
        plugin.save(self.job / "request.json", dict(name="kimodo_generate", args=self.args, expectedSources={}))
        failure = ValueError("Failed to encode private first walk")
        with patch.object(engine, "execute", side_effect=failure), redirect_stderr(io.StringIO()):
            engine.work(self.job)
        failed = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(failed["state"], "failed")
        self.assertNotIn("private", json.dumps(failed))
        self.assertEqual(failed["log"], f"jobs/{self.job.name}/log.txt")

    def test_soft_timeout_covers_worker_queue(self):
        args = dict(self.args, promptBatch=dict(maxSeconds=1))
        plugin.save(self.job / "request.json", dict(name="kimodo_generate", args=args, expectedSources={}))
        with ThreadPoolExecutor(1) as pool, FileLock(str(self.home / "worker.lock")), \
                patch.object(engine, "execute") as execute, redirect_stderr(io.StringIO()):
            worker = pool.submit(engine.work, self.job)
            try:
                worker.result(timeout=10)
            finally:
                (self.job / "cancel").touch()
        execute.assert_not_called()
        failed = plugin.call("kimodo_status", dict(id=self.job.name))
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["code"], "motion.prompt_batch_timeout")
        self.assertGreaterEqual(failed["timing"]["workerQueueMs"], 900)

    def test_live_cli_worker_timeout_and_cancel_while_another_process_owns_queue(self):
        import psutil

        stage = self.home / "stage"
        studio = stage / "studio"
        studio.mkdir(parents=True)
        for name in ("engine.py", "plugin.py", "models.json", "ruyi_compute.py", "motion_hyperlink.py",
                     "motion_quality.py", "motion_prompt_batch.py", "motion_queue.py"):
            shutil.copyfile(Path(__file__).with_name(name), stage / name)
        # Satisfy only the offline discovery check. No process should attempt to read weights.
        marker = stage / "models/hub" / ("models--nvidia--" + plugin.DEFAULT) / "snapshots/test/model.safetensors"
        marker.parent.mkdir(parents=True)
        marker.touch()
        cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(stage / "plugin.py"), "cli", "kimodo_generate"]
        with patch.object(plugin, "HOME", studio), FileLock(str(studio / "worker.lock")):
            for cancel in (False, True):
                args = dict(self.args, promptBatch=dict(maxSeconds=30 if cancel else 1),
                            priority="interactive" if cancel else "background")
                raw = subprocess.check_output(cmd, cwd=stage, timeout=30, input=json.dumps(args).encode(),
                                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                job = json.loads(raw)
                self.assertEqual(job["state"], "running")
                folder = studio / "jobs" / job["id"]
                owner = plugin.read(folder / "process.json")
                if cancel:
                    plugin.call("kimodo_cancel", dict(id=job["id"]))
                try:
                    end = time.monotonic() + 15
                    while job["state"] == "running" and time.monotonic() < end:
                        job = plugin.call("kimodo_status", dict(id=job["id"], wait=1))
                finally:
                    if job["state"] == "running":
                        (folder / "cancel").touch()
                    try:
                        proc = psutil.Process(owner["pid"])
                        if proc.create_time() == owner["created"]:
                            proc.wait(timeout=10)
                    except psutil.NoSuchProcess:
                        pass
                self.assertEqual(job["state"], "cancelled" if cancel else "failed", job)
                if not cancel:
                    self.assertEqual(job["code"], "motion.prompt_batch_timeout")
                self.assertEqual(job["timing"]["modelLoadMs"], 0)
                self.assertEqual(job["timing"]["priority"], args["priority"])
                self.assertFalse(list((studio / ".queue-v1-worker").glob("*.wait")))
                self.assertFalse((folder / "01").exists())
                self.assertFalse((folder / "delivery.json").exists())

    def test_single_gpu_lease_and_deadline_release(self):
        # Real cross-component file tickets, fake CUDA and model. A second
        # component can never overlap this lease, including between prompts.
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.mem_get_info.return_value = 12000 << 20, 16000 << 20
        self.enterContext(patch.dict(os.environ, TEXT_ENCODER_DEVICE="cpu", RUYI_GPU_RESERVE_MIB="512",
                                     RUYI_MOTION_ESTIMATE_MIB="2048"))

        class Model:
            fps = 30

            def fail(self):
                raise ValueError("model failure")

        refs = []
        tickets = []
        held_at_release = []
        original_release = compute.Lease.release

        def release(ticket):
            if ticket.role == "motion":
                held_at_release.append(refs[-1]() is not None)
            return original_release(ticket)

        def load_model(*args, **kwargs):
            instance = Model()
            refs.append(weakref.ref(instance))
            return instance

        def render(args, progress, device, model):
            self.assertEqual(device, "cuda")
            self.assertIs(model, refs[-1]())
            self.assertEqual(compute.snapshot()["owner"], "motion")
            with self.assertRaises(TimeoutError):
                compute.Lease("asr").acquire(0)
            files = list((self.home / "queue").glob("*.gpu"))
            self.assertEqual(len(files), 1)
            self.assertNotIn("private", files[0].name)
            self.assertEqual(files[0].stat().st_size, 0)
            tickets.append(files[0].name)
            if len(refs) == 2:
                progress.deadline = 0
            elif len(refs) == 3:
                try:
                    model.fail()
                except ValueError as exc:
                    raise RuntimeError("inference failed") from exc
            return dict(batch=[{}], meta=dict(texts=["private"]))

        def publish(job, draft, args, **kwargs):
            self.assertEqual(compute.snapshot()["state"], "idle")
            self.assertIsNone(refs[0]())
            return dict(samples=2)

        args = dict(self.args, device="cuda")
        self.enterContext(patch.dict(sys.modules, torch=Mock(cuda=cuda), kimodo=SimpleNamespace(load_model=load_model)))
        self.enterContext(patch.object(engine, "_generate_clip", render))
        self.enterContext(patch.object(engine, "_publish_generated", publish))
        self.enterContext(patch.object(compute.Lease, "release", release))
        self.assertEqual(engine.generate(self.job, args, engine.JobProgress(self.job)), dict(samples=2))
        self.assertEqual(len(refs), 1)
        self.assertEqual(len(tickets), 2)
        self.assertEqual(tickets[0], tickets[1])
        with self.assertRaises(engine.PromptBatchTimeout):
            engine.generate(self.job, args, engine.JobProgress(self.job))
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            engine.generate(self.job, args, engine.JobProgress(self.job))
        self.assertEqual(len(tickets), 4)
        self.assertEqual(compute.snapshot()["state"], "idle")
        self.assertEqual(cuda.empty_cache.call_count, 3)
        self.assertEqual(held_at_release, [False, False, False])


if __name__ == "__main__":
    unittest.main()
