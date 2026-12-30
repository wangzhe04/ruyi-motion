"""A missing helper must never turn an unmeasured body into a clean report."""
import json
import os
import queue
from pathlib import Path
import struct
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

import motion_acceleration as acc
import motion_selfclip as sc


def body(n):
    return dict(turned=np.tile(np.eye(3), (n, 77, 1, 1)), xyz=np.full((n, 77, 3), .2))


class LocalService(unittest.TestCase):
    channel = "b"*32+":"+"3"*64

    def test_only_finite_reference_body_transfers(self):
        for n in (1, 512):
            job = body(n)
            raw = acc._pack(job)
            self.assertEqual(len(raw), 4+n*acc._STRIDE)
            for key, a in acc._unpack(raw).items():
                np.testing.assert_array_equal(a, job[key])
        for raw in (b"", b"\0"*4, b"\1"*5, raw[1:], raw+b"0", raw[:4]+struct.pack("<d", float("nan"))+raw[12:]):
            with self.assertRaises(ValueError):
                acc._unpack(raw)
        for job in (body(0), body(513), dict(body(2), options={})):
            with self.assertRaises(ValueError):
                acc._pack(job)
        for bad in ("", "x", self.channel+"1", self.channel.upper(), self.channel+"\n"):
            with self.assertRaises(ValueError):
                acc._credentials(bad)
        self.assertTrue(acc._credentials(self.channel)[0].startswith(acc._ADDRESS))

    def test_host_is_optional_and_never_imports_a_model(self):
        with patch.dict(os.environ, {acc.ENV: "nonsense"}), patch.object(acc.subprocess, "Popen") as popen:
            host = acc.Host()
            host.prepare("motion_keyframe", {})
            self.assertEqual(host.worker(), {})
            host.close()
            popen.assert_not_called()
        with patch.dict(os.environ, {acc.ENV: "auto", "CUDA_VISIBLE_DEVICES": "-1"}):
            self.assertFalse(acc.Host().worker())
        for op, args in (("motion_keyframe", {"draft": True}), ("motion_keyframe", {"base": "clip"}),
                         ("kimodo_generate", {}), ("motion_analyze", {}), ("kimodo_review", {})):
            self.assertFalse(acc._eligible(op, args))

    def test_no_card_or_insufficient_memory_means_cpu(self):
        with patch("motion_cpu_slots._available", return_value=4*1024**3-1), patch.object(acc, "_room") as gpu:
            self.assertFalse(acc._can_start())
            gpu.assert_not_called()
        with patch("motion_cpu_slots._available", return_value=4*1024**3), patch.object(acc, "_room", return_value=True):
            with patch.object(acc.compute, "snapshot", return_value={"state": "busy"}):
                self.assertFalse(acc._can_start())
            with patch.object(acc.compute, "snapshot", return_value={"state": "idle"}):
                self.assertTrue(acc._can_start())
        with patch.object(acc.compute, "setting", return_value=512):
            for room in (None, 1535, 1536):
                with patch.object(acc.compute, "card_free_mib", return_value=room):
                    self.assertEqual(acc._room(), room == 1536)
        with patch.object(acc.compute, "Lease") as lease, patch.object(acc, "_room", return_value=False):
            called = Mock()
            self.assertIsNone(acc._reserved(called))
            called.assert_not_called()
            lease.return_value.release.assert_called_once()
            lease.return_value.acquire.side_effect = TimeoutError
            self.assertIsNone(acc._reserved(called))
            called.assert_not_called()

    def test_small_or_disabled_jobs_and_bad_rows_use_cpu(self):
        with patch.object(acc, "_exchange") as exchange:
            stats = {}
            self.assertIsNone(acc.dispatch(self.channel, "auto", stats)(body(47)))
            self.assertIsNone(acc.dispatch("", "cuda", stats)(body(48)))
            exchange.assert_not_called()
        for data, key in ((None, "unavailable"), ({"local": True}, "busy"), ({"rows": [{}], "jobs": 2}, "invalid"),
                          ({"rows": [], "jobs": -1}, "invalid"), ({"rows": []}, "invalid"), ({"rows": [], "jobs": True}, "invalid")):
            stats = {}
            with patch.object(acc, "_exchange", lambda *args: args[-1].put_nowait(data)):
                self.assertIsNone(acc.dispatch(self.channel, "auto", stats)(body(48)))
            self.assertEqual(stats[key], 1)
            self.assertNotIn("cudaCalls", stats)

    def test_unsupported_body_does_not_start_or_contact_helper(self):
        op = "motion_keyframe"
        for mode in ("auto", "cuda"):
            for args in (dict(frames=513), dict(poses=[dict(frame=512)]),
                         dict(characterScale=.97, frames=91), dict(base={"source": "take"})):
                self.assertFalse(acc._possible(op, args, mode))
                with patch.dict(os.environ, {acc.ENV: mode, acc._CHANNEL: self.channel}), patch.object(acc, "_can_start") as check:
                    host = acc.Host()
                    host.mode = mode
                    host.prepare(op, args)
                    check.assert_not_called()
                    self.assertIsNone(host.since)
                    before = sc._BACKEND.get()
                    with acc.checking(dict(name=op, args=args), Mock()) as stats:
                        self.assertIs(sc._BACKEND.get(), before)
                        self.assertNotIn(acc._CHANNEL, os.environ)
                        self.assertFalse(stats)
                    host.close()
            for args in ({}, dict(poses=[dict(frame=47)]), dict(frames=512), dict(poses=[dict(frame=511)])):
                self.assertTrue(acc._possible(op, args, mode))
            self.assertEqual(acc._possible(op, dict(frames=47), mode), mode == "cuda")
            self.assertEqual(acc._possible(op, dict(poses=[dict(frame=46)]), mode), mode == "cuda")
            self.assertTrue(acc._possible(op, dict(poses=[dict(frame=0)], frames=200), mode))
            self.assertTrue(acc._possible("kimodo_review", dict(quick=True, frames=[5]), mode))

    def test_auto_memory_reservation_and_disabled_parallel(self):
        for slots, parallel, gib in (("1","1",8), ("2","1",10), ("3","1",12), ("4","1",14),
                                     ("4","0",8), ("9","1",8), ("4x","1",8)):
            cfg = {"RUYI_MOTION_CPU_SLOTS": slots, "RUYI_MOTION_CPU_PARALLEL": parallel}
            with self.subTest(settings=cfg), patch.dict(os.environ, cfg), patch("motion_cpu_slots._available") as room:
                room.return_value = gib*1024**3-1
                self.assertFalse(acc._auto_room())
                room.return_value += 1
                self.assertTrue(acc._auto_room())

    def test_after_low_memory_next_eligible_request_is_considered_immediately(self):
        op, args = "motion_keyframe", dict(frames=80)
        host = acc.Host()
        host.mode = "auto"
        with patch.object(acc, "_auto_room", side_effect=[False, True]) as enough, \
                patch.object(acc, "_can_start", return_value=False) as launch:
            host.prepare(op, args)
            self.assertIsNone(host.since)
            launch.assert_not_called()
            host.prepare(op, args)
            launch.assert_called_once()
            host.prepare(op, args)
            self.assertEqual(enough.call_count, 2)
            launch.assert_called_once()                # keep the usual cooldown after a failed device check
        host.close()

    def test_cold_policy_never_evicts_a_running_helper_or_relaxes_cuda_checks(self):
        op, args = "motion_keyframe", dict(frames=80)
        host = acc.Host()
        host.mode = "auto"
        with patch.object(acc, "_auto_room") as enough, patch.object(acc, "_can_start", return_value=False) as launch:
            child = host.child = Mock()
            child.poll.return_value = None
            host.prepare(op, args)
            self.assertIs(host.child, child)
            child.stdin.close.assert_not_called()
            launch.assert_not_called()
            child.poll.return_value = 0
            host.mode = "cuda"
            host.prepare(op, args)
            child.stdin.close.assert_called_once()
            launch.assert_called_once()
            enough.assert_not_called()
        host.close()

    def test_measured_empty_report_and_scoped_callback(self):
        def send(ch, payload, timeout, reply):
            self.assertEqual(len(acc._unpack(payload)["xyz"]), 48)
            reply.put_nowait({"rows": [], "jobs": 3})
        req = dict(name="motion_keyframe", args={})
        before = sc._BACKEND.get()
        with patch.dict(os.environ, {acc.ENV: "auto", acc._CHANNEL: self.channel}), patch.object(acc, "_exchange", send):
            with acc.checking(req, Mock()) as stats:
                self.assertNotIn(acc._CHANNEL, os.environ)
                self.assertEqual(sc._BACKEND.get()(body(48)), [])
                self.assertEqual(stats["cudaFrames"], 48)
                self.assertEqual(stats["largestBatch"], 3)
                self.assertNotIn(self.channel, json.dumps(stats))
            self.assertIs(sc._BACKEND.get(), before)

    def test_timeout_and_cancellation_release_the_cpu(self):
        with patch.object(acc, "_exchange", lambda *args: None):
            stats = {}
            ask = acc.dispatch(self.channel, "auto", stats, timeout=.01)
            self.assertIsNone(ask(body(72)))
            self.assertIsNone(ask(body(72)))
            self.assertEqual((stats["timeouts"], stats["local"]), (1, 1))
            with self.assertRaises(InterruptedError):
                acc.dispatch(self.channel, "cuda", {}, Mock(side_effect=InterruptedError()))(body(1))

    def test_batch_cap_and_response(self):
        pending = queue.Queue()
        make = lambda: (Mock(), body(512), time.monotonic())
        for _ in range(4):
            pending.put(make())
        group, carry = acc._batch(make(), pending, delay=0)
        self.assertEqual((len(group), pending.qsize()), (3, 1))
        self.assertIsNotNone(carry)
        conn = Mock()
        acc._answer(conn, [], 3)
        self.assertEqual(json.loads(conn.send_bytes.call_args.args[0]), {"rows": [], "jobs": 3})
        conn.close.assert_called_once()
        acc._answer(conn)
        self.assertEqual(json.loads(conn.send_bytes.call_args.args[0]), {"local": True})


class ProgressPublication(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows replacement semantics")
    def test_external_status_reader_cannot_fail_an_otherwise_good_worker(self):
        import engine
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            path = job/"status.json"
            engine.save(path, dict(id=job.name, state="running", stage="old"))
            progress = engine.JobProgress(job)
            with path.open("rb") as reader, patch("plugin.time.sleep"):
                progress("queued")
                self.assertEqual(json.loads(reader.read())["stage"], "old")
                progress.ready = ["first"]
                with self.assertRaises(PermissionError):
                    progress("queued")
                progress.ready = []
                with self.assertRaises(PermissionError):
                    engine.save(path, dict(id=job.name, state="done"))
            progress("still working")
            self.assertEqual(engine.read(path)["stage"], "still working")
            self.assertFalse(list(job.glob("*.tmp")))
            engine.save(path, dict(id=job.name, state="done"))
            with path.open("rb"), patch("plugin.time.sleep"), self.assertRaises(PermissionError):
                progress("over")

    def test_failing_to_stage_a_write_is_never_suppressed(self):
        import engine
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            engine.save(job/"status.json", dict(id=job.name, state="running"))
            with patch("engine.save", side_effect=PermissionError()), self.assertRaises(PermissionError):
                engine.JobProgress(job)("queued")


if __name__ == "__main__":
    unittest.main()
