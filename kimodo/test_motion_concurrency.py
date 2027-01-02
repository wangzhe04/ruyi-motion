"""Several sessions on one connection, several jobs on one project, and hosts or workers that disappear."""
from concurrent.futures import ThreadPoolExecutor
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
from unittest.mock import patch

from filelock import FileLock
import psutil

import engine
import motion_child
import motion_editor as editor
import motion_hyperlink as link
import plugin
import ruyi_compute as compute
from test_hyperlink import HyperLinkTests
from test_motion_editor import EditorTests


class ConnectionTests(unittest.TestCase):
    def rpc(self, name, args, *, eof=None, full=False):
        lines = [dict(id=0, method="initialize", params=dict(protocolVersion="2025-11-25")),
                 dict(id=1, method="tools/call", params=dict(name=name, arguments=args))]
        data = io.BytesIO(b"".join(json.dumps(x).encode()+b"\n" for x in lines))
        before = set(threading.enumerate())
        with patch.object(plugin.sys, "stdin", SimpleNamespace(buffer=data)), redirect_stdout(io.StringIO()) as out:
            plugin.serve(full=full)
            if eof is not None:
                eof.set()
            for thread in set(threading.enumerate()) - before:
                thread.join(5)
        return json.loads(out.getvalue().splitlines()[1])["result"]

    def test_failed_poll_keeps_the_unkeyed_submission(self):
        args = dict(clips=[dict(source="inbox/a.npz")], wait=50)
        receipt = dict(id="a"*32, state="running", stage="queued")
        denied = PermissionError(13, "Access denied", "private/status.json")
        for mcp in (False, True):
            with self.subTest(mcp=mcp), patch.object(plugin, "submit", return_value=receipt) as submit, \
                    patch.object(Path, "exists", return_value=True), patch.object(Path, "read_text", side_effect=denied) as reads, \
                    patch.object(plugin, "time", wraps=time) as clock:
                clock.sleep.return_value = None
                if mcp:
                    result = self.rpc("motion_compose", args)
                    self.assertFalse(result.get("isError"), result)
                    answer = result["structuredContent"]
                    self.assertEqual(json.loads(result["content"][0]["text"]), answer)
                else:
                    answer = plugin.call("motion_compose", args)
                submit.assert_called_once()
                self.assertEqual(reads.call_count, 10)
                self.assertEqual({key: answer[key] for key in receipt}, receipt)
                self.assertEqual(answer["pollError"], "Access denied: status.json")
                self.assertIn("kimodo_status", answer["next"])
                self.assertIn(receipt["id"], answer["next"])

    def test_status_failure_without_a_submission_is_still_an_error(self):
        with patch.object(plugin, "read", side_effect=PermissionError(13, "Access denied", "private/status.json")), \
                patch.object(Path, "exists", return_value=True):
            result = self.rpc("kimodo_status", dict(id="a"*32, wait=50))
        self.assertTrue(result["isError"])
        self.assertEqual(result["content"][0]["text"], "Access denied: status.json")

    def test_only_the_default_list_offers_its_contract_tool(self):
        for name, args in (("motion_contract", dict(tool="motion_contract")), ("motion_guide", dict(contract="motion_contract"))):
            with self.subTest(name=name):
                self.assertEqual(self.rpc(name, args)["structuredContent"]["contract"], plugin.motion_short.CONTRACT["inputSchema"])
                self.assertTrue(self.rpc(name, args, full=True)["isError"])

    def test_eof_ends_a_wait_without_cancelling_the_job(self):
        running = dict(id="a"*32, state="running")

        def read(path):
            self.assertTrue(eof.wait(5))
            return running

        for name, args in (("kimodo_status", dict(id=running["id"])), ("motion_compose", dict(clips=[dict(source="inbox/a.npz")]))):
            eof = threading.Event()
            with self.subTest(name=name), patch.object(plugin, "submit", return_value=running), \
                    patch.object(Path, "stat", return_value=SimpleNamespace(st_mode=0, st_mtime=time.time())), \
                    patch.object(plugin, "read", side_effect=read) as reads, patch.object(plugin, "time", wraps=time) as clock:
                clock.monotonic.side_effect = [0, 0, 50]
                clock.sleep.return_value = None
                result = self.rpc(name, dict(args, wait=50), eof=eof)
                self.assertEqual(result["structuredContent"], running)
                self.assertEqual(reads.call_count, 1)

    def test_waiting_calls_do_not_hold_up_the_connection(self):
        release, admitted = threading.Event(), []

        def call(name, args, meta, *, closed=None):
            if name in link.SUBMIT:
                self.assertEqual(args["wait"], 0)
                admitted.append(args["id"])
                return dict(id=args["id"], state="running")
            if name == "kimodo_status":
                self.assertEqual(args["wait"], 15)
                self.assertTrue(release.wait(20))
                return dict(id=args["id"])
            release.set()  # Only an answer ahead of the earlier waits can end them.
            return dict(free=True)
        lines = [dict(id=i, method="tools/call", params=dict(name="motion_compose" if i % 2 else "kimodo_status", arguments=dict(id=str(i), wait=15)))
                 for i in range(plugin.MAX_WAITS)]
        lines.append(dict(id="quick", method="tools/call", params=dict(name="kimodo_cancel")))
        data = io.BytesIO(b"".join(json.dumps(x).encode()+b"\n" for x in lines))
        before = set(threading.enumerate())
        with patch.object(plugin, "call", side_effect=call), redirect_stdout(io.StringIO()) as out, \
                patch.object(plugin.sys, "stdin", SimpleNamespace(buffer=data)):
            plugin.serve()
            for thread in set(threading.enumerate()) - before:
                thread.join(20)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(admitted, [str(i) for i in range(1, plugin.MAX_WAITS, 2)])
        self.assertEqual(len(replies), len(lines))
        for reply in replies:
            result = json.loads(reply["result"]["content"][0]["text"])
            self.assertEqual(result, dict(free=True) if reply["id"] == "quick" else dict(id=str(reply["id"])))

    def test_one_wait_too_many_is_answered_at_once(self):
        release, over, submitted = threading.Event(), [], []

        def call(name, args, meta, *, closed=None):
            if name == "kimodo_status" and args["wait"]:
                self.assertTrue(release.wait(20))
            elif name == "kimodo_status":
                over.append(args["id"])
            elif name == "motion_compose":
                submitted.append(args["wait"])
                return dict(state="running", id="one")
            else:
                release.set()  # The waits end only after this call got through.
            return dict(ok=True)
        lines = [dict(id=i, method="tools/call", params=dict(name="kimodo_status", arguments=dict(id=str(i), wait=15)))
                 for i in range(plugin.MAX_WAITS+3)]
        lines.append(dict(id="submit", method="tools/call", params=dict(name="motion_compose", arguments=dict(wait=50))))
        lines.append(dict(id="quick", method="tools/call", params=dict(name="kimodo_info")))
        data = io.BytesIO(b"".join(json.dumps(x).encode()+b"\n" for x in lines))
        before = set(threading.enumerate())
        with patch.object(plugin, "call", side_effect=call), redirect_stdout(io.StringIO()) as out, \
                patch.object(plugin.sys, "stdin", SimpleNamespace(buffer=data)):
            plugin.serve()
            for thread in set(threading.enumerate()) - before:
                thread.join(20)
        self.assertEqual(len(out.getvalue().splitlines()), len(lines))
        self.assertEqual(over, [str(plugin.MAX_WAITS+i) for i in range(3)])
        self.assertEqual(submitted, [0])
        sent = next(row["result"] for row in map(json.loads, out.getvalue().splitlines()) if row["id"] == "submit")
        self.assertEqual(json.loads(sent["content"][0]["text"]), dict(state="running", id="one"))

    def test_a_busy_gpu_registry_delays_a_ticket_but_never_fails_it(self):
        with tempfile.TemporaryDirectory() as area, patch.dict(os.environ, RUYI_COMPUTE_HOME=area):
            first = compute.Lease("asr").acquire(1)
            self.addCleanup(first.release)
            with ThreadPoolExecutor(1) as pool:
                second = pool.submit(lambda: compute.Lease("motion").acquire(30))
                while compute.snapshot().get("waiting") != 1:
                    time.sleep(.02)
                with compute._gate(Path(area), timeout=10):
                    time.sleep(1.6)
                first.release()
                second.result(20).release()
            # The caller's own limit still ends the wait.
            with compute._gate(Path(area), timeout=10), self.assertRaises(TimeoutError):
                compute.Lease("motion").acquire(.1)
            self.assertEqual(compute.snapshot()["state"], "idle")


class EditorProcessTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows job objects")
    def test_editor_ends_with_its_worker(self):
        editor_code = "import time; time.sleep(60)"
        for helpers in (False, True):
            worker = subprocess.Popen([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import motion_child; "
                                       "motion_child.run([sys.executable, '-c', sys.argv[2]], timeout=60, "
                                       "shared_helpers=sys.argv[3] == 'True')",
                                       str(Path(__file__).resolve().parent), editor_code, str(helpers)])
            try:
                own, deadline = psutil.Process(worker.pid), time.monotonic()+20
                while not (found := [p for p in own.children(recursive=True) if editor_code in p.cmdline()[-1:]]):
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.02)
                # A virtual environment starts Python through a launcher. Stop the process that owns the editor.
                time.sleep(.3)
                found[0].parent().kill()
                gone, alive = psutil.wait_procs(found[:1], timeout=10)
                self.assertFalse(alive)
            finally:
                worker.kill()
                worker.wait(10)

    def test_editor_errors_and_time_limit(self):
        with self.assertRaises(subprocess.CalledProcessError):
            motion_child.run([sys.executable, "-c", "raise SystemExit(3)"], timeout=20)
        with self.assertRaises(subprocess.TimeoutExpired):
            motion_child.run([sys.executable, "-c", "import time; time.sleep(60)"], timeout=.5)
        # The same limits hold for a job that can be cancelled.
        job = SimpleNamespace(check_cancel=lambda: None)
        with self.assertRaises(subprocess.CalledProcessError):
            motion_child.run([sys.executable, "-c", "raise SystemExit(3)"], timeout=20, progress=job)
        with self.assertRaises(subprocess.TimeoutExpired) as caught:
            motion_child.run([sys.executable, "-c", "import time; time.sleep(60)"], timeout=.7, progress=job)
        self.assertEqual(caught.exception.timeout, .7)

    def test_cancellation_ends_the_process(self):
        started = []

        def check():
            # Seen by its own command line, so the process runs before it is cancelled.
            started.extend(p for p in psutil.Process().children(recursive=True) if "time.sleep(59)" in " ".join(p.cmdline()))
            if started:
                raise InterruptedError
        begin = time.monotonic()
        with self.assertRaises(InterruptedError):
            motion_child.run([sys.executable, "-c", "import time; time.sleep(59)"], timeout=60,
                             progress=SimpleNamespace(check_cancel=check))
        self.assertLess(time.monotonic()-begin, 30)
        self.assertFalse(psutil.wait_procs(started, timeout=10)[1])


class AdmissionTests(HyperLinkTests):
    def test_wait_stays_out_of_both_forms_of_a_keyframe_job(self):
        from test_motion_kit import request
        plain = request(idempotencyKey=self.options["idempotencyKey"])
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())) as spawn:
            initial = plugin.call("motion_keyframe", dict(plain, wait=0))
            stored = plugin.read(self.job / "request.json")
            self.assertNotIn("wait", stored["args"])
            self.assertNotIn("wait", stored["authored"])
            self.assertEqual(stored["asked"], link.asked(plain))
            self.assertEqual(stored["request"], link.request_digest("motion_keyframe", plain))
            self.assertEqual(plugin.call("motion_keyframe", plain), initial)
            self.assertEqual(spawn.call_count, 1)

    def test_zero_wait_returns_the_submission_without_polling(self):
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())), \
                patch.object(plugin, "read", wraps=plugin.read) as read:
            result = plugin.call("motion_compose", dict(self.options, wait=0))
        self.assertEqual(result, dict(shortId=self.key[:6], id=self.key, state="running", stage="queued"))
        self.assertNotIn(self.job / "status.json", [args[0] for args, _ in read.call_args_list])

    def test_wait_on_a_retry_checks_the_receipt_outside_admission(self):
        self.submit()
        plugin.save(self.job / "status.json", dict(id=self.key, state="done", files=[]))
        checked = link.checked_status

        def check(*args, **kwargs):
            with FileLock(str(self.root / "submission.lock"), timeout=0):
                return checked(*args, **kwargs)

        with patch.object(link, "checked_status", side_effect=check), patch.object(plugin.subprocess, "Popen") as spawn:
            result = plugin.call("motion_compose", dict(self.options, wait=1))
        self.assertEqual(result["code"], "motion.artifact_changed")
        spawn.assert_not_called()

    def test_job_alias_for_status_and_cancel(self):
        from jsonschema import ValidationError
        initial = self.submit()
        (self.root/"jobs"/("f"*32)).mkdir()
        for name in ("kimodo_status", "kimodo_cancel"):
            with self.assertRaisesRegex(ValidationError, "id or job"):
                plugin.call(name, {})
            for args in (dict(job="invalid"), dict(job=None)):
                with self.subTest(name=name, args=args), self.assertRaises((ValidationError, ValueError)):
                    plugin.call(name, args)
            with self.assertRaisesRegex(ValueError, "disagree"):
                plugin.call(name, dict(id=self.key, job="f"*32))
        self.assertFalse((self.job / "cancel").exists())
        self.assertEqual(plugin.call("kimodo_status", dict(job=self.key, wait=0)), initial)
        self.assertEqual(plugin.call("kimodo_cancel", dict(job=self.key)), dict(shortId=self.key[:6], id=self.key, state="cancelling"))
        self.assertTrue((self.job / "cancel").is_file())
        engine.work(self.job)
        self.assertEqual(plugin.call("kimodo_status", dict(job=self.key, id=self.key))["state"], "cancelled")

    def test_submit_waits_outside_the_lock_and_checks_delivery_on_retry(self):
        def finish(_):
            with FileLock(str(self.root / "submission.lock"), timeout=0):
                engine.work(self.job)

        waited = dict(self.options, wait=50)
        self.assertEqual(link.asked(waited), link.asked(self.options))
        self.assertEqual(link.request_digest("motion_compose", waited), link.request_digest("motion_compose", self.options))
        meta = {plugin.JOB: dict(request=link.request_digest("motion_compose", waited))}
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())) as spawn, \
                patch.object(plugin, "time", wraps=time) as clock:
            clock.sleep.side_effect = finish
            result = plugin.call("motion_compose", waited, meta)
            self.assertEqual(result["state"], "done", result.get("error"))
            self.assertEqual(result, plugin.call("kimodo_status", dict(id=self.key)))
            self.assertEqual(result, plugin.call("kimodo_status", dict(job=self.key, wait=50)))
            self.assertEqual(plugin.call("kimodo_status", dict(job=self.key, scope="masters")),
                             plugin.call("kimodo_status", dict(id=self.key, scope="masters")))
            self.assertNotIn("wait", plugin.read(self.job / "request.json")["args"])
            self.assertEqual(plugin.call("motion_compose", self.options), result)
            (self.job / "motion.npz").write_bytes(b"changed")
            self.assertEqual(plugin.call("motion_compose", dict(self.options, wait=2))["code"], "motion.artifact_changed")
            self.assertEqual(spawn.call_count, 1)

    def test_submit_timeout_cancel_and_invalid_wait(self):
        from jsonschema import ValidationError
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())) as spawn:
            for wait in (True, -1, 1.25, 51, "2", None):
                with self.subTest(wait=wait), self.assertRaises(ValidationError):
                    plugin.call("motion_compose", dict(self.options, wait=wait))
            spawn.assert_not_called()
            initial = plugin.call("motion_compose", dict(self.options, wait=0))
            self.assertEqual(initial, dict(shortId=self.key[:6], id=self.key, state="running", stage="queued"))
            self.assertEqual(plugin.call("motion_compose", dict(self.options, wait=1)), initial)
            def cancel(_):
                self.assertEqual(plugin.call("kimodo_cancel", dict(id=self.key))["state"], "cancelling")
                engine.work(self.job)
            with patch.object(plugin, "time", wraps=time) as clock:
                clock.sleep.side_effect = cancel
                self.assertEqual(plugin.call("motion_compose", dict(self.options, wait=5))["state"], "cancelled")
            self.assertEqual(spawn.call_count, 1)

    def test_request_cut_off_before_its_worker_is_accepted_again(self):
        self.job.mkdir()
        plugin.save(self.job / "request.json", dict(name="motion_compose", args={}, expectedSources={}))
        self.assertEqual(plugin.call("kimodo_status", dict(id=self.key))["state"], "running")
        os.utime(self.job, (1000, 1000))
        with self.assertRaisesRegex(ValueError, "never started"):
            plugin.call("kimodo_status", dict(id=self.key))
        self.assertEqual(self.submit()["state"], "running")
        self.assertEqual(plugin.read(self.job / "request.json")["args"]["expectedFrames"], 28)
        with self.assertRaisesRegex(ValueError, "No job has this ID"):
            plugin.call("kimodo_status", dict(id="f"*32))

    def test_refused_request_says_that_no_job_exists(self):
        def serve(args):
            lines = [dict(id=0, method="initialize", params=dict(protocolVersion="2025-11-25")),
                     dict(id=1, method="tools/call", params=dict(name="motion_compose", arguments=args))]
            data = io.BytesIO(b"".join(json.dumps(x).encode()+b"\n" for x in lines))
            with patch.object(plugin.sys, "stdin", SimpleNamespace(buffer=data)), redirect_stdout(io.StringIO()) as out:
                plugin.serve()
            return json.loads(out.getvalue().splitlines()[1])["result"]
        refused = serve(dict(self.options, unknownField=1))
        self.assertTrue(refused["isError"])
        self.assertEqual((refused["structuredContent"]["code"], refused["structuredContent"]["executed"]),
                         ("motion.refused", False))
        self.submit()
        # The same key now has a job. Its host must look at it.
        self.assertNotIn("structuredContent", serve(dict(self.options, expectedFrames=29)))

    def test_cancel_before_the_worker_starts_counts_once(self):
        self.job.mkdir()
        plugin.save(self.job / "request.json", dict(name="motion_compose", args={}, expectedSources={}))
        self.assertEqual(plugin.call("kimodo_cancel", dict(id=self.key))["state"], "cancelling")
        self.assertTrue((self.job / "cancel").exists())
        self.submit()  # a new attempt with the same key
        self.assertFalse((self.job / "cancel").exists())

    def test_malformed_calls_get_a_tool_error(self):
        lines = [dict(id=0, method="initialize", params=dict(protocolVersion="2025-11-25"))]
        lines += [dict(id=1 + i, method="tools/call", params=p) for i, p in enumerate((
            [], "x", dict(name="motion_compose", arguments=[1]), dict(name="motion_compose", arguments="x")))]
        data = io.BytesIO(b"".join(json.dumps(x).encode()+b"\n" for x in lines))
        with patch.object(plugin.sys, "stdin", SimpleNamespace(buffer=data)), redirect_stdout(io.StringIO()) as out:
            plugin.serve()
        for line in out.getvalue().splitlines()[1:]:
            self.assertTrue(json.loads(line)["result"]["isError"])

    def test_errors_name_a_file_without_its_folder(self):
        with self.assertRaises(OSError) as missing:
            (self.root / "secret" / "take.npz").read_bytes()
        self.assertIn("take.npz", plugin.reason(missing.exception))
        self.assertNotIn("secret", plugin.reason(missing.exception))

    def test_job_without_a_worker_ends_and_a_late_worker_stops(self):
        self.submit()
        (self.job / "process.json").unlink()
        self.assertEqual(plugin.call("kimodo_status", dict(id=self.key))["state"], "running")
        os.utime(self.job / "status.json", (1000, 1000))
        status = plugin.call("kimodo_status", dict(id=self.key))
        self.assertEqual((status["state"], status["code"]), ("failed", "motion.worker_stopped"))
        engine.work(self.job)
        self.assertEqual(plugin.call("kimodo_status", dict(id=self.key))["state"], "cancelled")
        self.assertFalse((self.job / "motion.npz").exists())

    def test_vanished_worker_says_what_to_do(self):
        self.submit()
        plugin.save(self.job / "process.json", dict(pid=os.getpid(), created=1.))
        self.assertIn("as a new job", plugin.call("kimodo_status", dict(id=self.key))["error"])
        # What was finished before that is not thrown away.
        done = dict(take=1, kit="suv", passed=True, verdict="adjusted", path=f"jobs/{self.key}/01/motion.npz")
        plugin.save(self.job / "status.json", dict(id=self.key, state="running", stage="kit 2 of 3", ready=[done]))
        status = plugin.call("kimodo_status", dict(id=self.key))
        self.assertEqual((status["state"], status["ready"]), ("failed", [done]))
        self.assertIn(f"{done['path']} (suv)", status["error"])
        self.assertNotIn("Nothing was delivered", status["error"])
        # A drive without room is no restart, and the same request would fail again.
        with patch.object(plugin.shutil, "disk_usage", return_value=SimpleNamespace(free=3*1024**2)):
            self.assertRegex(plugin.call("kimodo_status", dict(id=self.key))["error"], "has 3 MB left.*Free some space")
        plugin.save(self.job / "request.json", dict(name="motion_editor_import", args={}))
        self.assertIn("motion_editor_inspect with asset Ruyi_" + self.key,
                      plugin.call("kimodo_status", dict(id=self.key))["error"])

    def test_a_job_that_ends_early_names_what_is_finished(self):
        done = dict(take=1, kit="suv", path=f"jobs/{self.key}/01/motion.npz")
        for error, state in ((InterruptedError(), "cancelled"), (RuntimeError("no more"), "failed")):
            def execute(job, name, args, progress, error=error):
                progress.ready.append(done)
                raise error
            self.job.mkdir(exist_ok=True)
            plugin.save(self.job / "request.json", dict(name="motion_fit", args=dict(example="enter-driver-seat-car", kits=[dict(preset="suv")]), expectedSources={}))
            with patch.object(engine, "execute", execute), self.subTest(state):
                engine.work(self.job)
                status = plugin.read(self.job / "status.json")
                self.assertEqual((status["state"], status["ready"]), (state, [done]))

    def test_an_installation_without_models_offers_none(self):
        whole = plugin.info()
        with patch.object(plugin, "MODELS", []), patch.object(plugin, "ready_models", return_value=[]):
            light = plugin.info()
        self.assertEqual((light["default"], light["editor"], light["models"]), (None, None, []))
        for name in ("localRegeneration", "promptBatch", "generationFingerprint", "reviewCandidate"):
            self.assertEqual((whole["rlink"]["capabilities"][name], light["rlink"]["capabilities"][name]), (True, False), name)
        self.assertNotIn("textOrPins", light["rlink"]["agent"]["routes"])
        self.assertEqual(whole["rlink"]["agent"]["routes"].keys()-light["rlink"]["agent"]["routes"].keys(), {"textOrPins"})
        self.assertNotIn("installation", whole)

    def test_busy_admission_names_the_way_out(self):
        class Busy(FileLock):
            def acquire(self, timeout=None, **kwargs):
                return super().acquire(timeout=.05, **kwargs)
        with FileLock(str(self.root / "submission.lock")), patch("filelock.FileLock", Busy):
            with self.assertRaisesRegex(ValueError, "Nothing was submitted.*same idempotencyKey"):
                self.submit()
        self.assertFalse(self.job.exists())


class SharedProjectTests(EditorTests):
    def test_missing_companion_is_refused_before_the_queue(self):
        status = plugin.read(self.src / "status.json")
        status["files"].pop()
        status["rlink"]["artifacts"].pop()
        plugin.save(self.src / "status.json", status)
        plugin.save(self.src / "delivery.json", dict(sha256=link.delivery_digest(status)))
        with patch.object(plugin.subprocess, "Popen") as spawn, self.assertRaisesRegex(ValueError, "blender=true"):
            plugin.call("motion_editor_import", dict(self.args, expectedSources=self.hashes))
        spawn.assert_not_called()

    def test_parallel_imports_from_one_revision_both_arrive(self):
        def native(tmp, request, grant, mode):
            if mode == "create":
                Path(request["output"]).write_bytes(b"native")
            return dict(tracks=22, posesVerified=True)
        jobs = [self.job, *(self.job.with_name(c*32) for c in "cd")]
        with patch.object(editor, "invoke", side_effect=native):
            for job in jobs:
                job.mkdir(exist_ok=True)
                # Admitted on the same revision. The second and third have waited in the queue.
                plugin.save(job / "request.json", dict(name="motion_editor_import", args=self.args,
                                                       expectedSources=self.hashes))
                engine.work(job)
                status = plugin.call("kimodo_status", dict(id=job.name))
                self.assertEqual(status["state"], "done", status.get("error"))
        self.assertEqual(editor.inspect_project("show")["count"], 3)
        # The target is read once, however many deliveries have to be explained.
        with patch.object(editor, "target_revision", wraps=editor.target_revision) as target:
            editor.authorize(self.args, self.hashes, self.home)
        self.assertLessEqual(target.call_count, 2)
        # A new delivery edited by hand is no longer what its record says.
        newest = max(self.asset.parent.glob("Ruyi_*"), key=lambda p: p.stat().st_mtime_ns)
        content, stat = newest.read_bytes(), newest.stat()
        newest.write_bytes(content + b"!")
        with self.assertRaisesRegex(ValueError, "motion_editor_inspect"):
            editor.authorize(self.args, self.hashes, self.home)
        newest.write_bytes(content)
        os.utime(newest, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        # The first delivery changes. Whoever still holds the old revision has to look again.
        self.asset.unlink()
        editor.authorize(self.args, self.hashes, self.home)
        latest = dict(self.args, expectedRevision=editor.inspect_project("show")["revision"])
        self.asset.with_name("Ruyi_" + "c"*32 + ".blend").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "motion_editor_inspect"):
            editor.authorize(latest, self.hashes, self.home)


for shared, parent in ((AdmissionTests, HyperLinkTests), (SharedProjectTests, EditorTests)):
    for inherited in vars(parent):
        if inherited.startswith("test_"):
            setattr(shared, inherited, None)  # Only the fixtures are used here.
del HyperLinkTests, EditorTests


if __name__ == "__main__":
    unittest.main()
