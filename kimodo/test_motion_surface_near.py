"""The optional pressure path may never mask an invalid, tied or unavailable measurement."""
import json
import os
import queue
import struct
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import cKDTree

import motion_acceleration as acc
import motion_surface as surface
import motion_surface_near as near


def body(n=48, dtype=np.float64):
    rng = np.random.default_rng(5401)
    return dict(turned=np.tile(np.eye(3, dtype=dtype), (n, 77, 1, 1)),
                xyz=rng.normal(0., .06, (n, 77, 3)).astype(dtype))


def message(n=48):
    return dict(ties=0, samples=[0.]*n*16)


class PressureTransfer(unittest.TestCase):
    channel = "c"*32+":"+"d"*64

    def test_flag_never_loosens_existing_shape_or_finite_checks(self):
        item = body()
        raw = acc._pack(item, pressure=True)
        self.assertEqual(len(raw), 4+48*acc._STRIDE)
        with self.assertRaises(ValueError):
            acc._unpack(raw)
        self.assertEqual(acc._unpack(raw, pressure=True).pop("surface"), True)
        ordinary = acc._pack(item)
        self.assertNotIn("surface", acc._unpack(ordinary, pressure=True))
        for wrong in (raw[1:], raw+b"0", raw[:4]+struct.pack("<d", float("nan"))+raw[12:],
                      struct.pack("<I", 0xffffffff)+raw[4:], acc._pack(body(47), pressure=True)):
            with self.assertRaises(ValueError):
                acc._unpack(wrong, pressure=True)

    def test_no_mixed_batch_or_starvation(self):
        first = object(), body(), 0.
        special = object(), dict(body(), surface=True), 0.
        tail = object(), body(), 0.
        pending = queue.Queue()
        pending.put(special)
        pending.put(tail)
        group, carry = acc._batch(first, pending, delay=0)
        self.assertEqual(len(group), 1)
        self.assertIs(carry, special)
        group, carry = acc._batch(special, pending, delay=0)
        self.assertIs(group[0], special)
        self.assertIsNone(carry)
        self.assertIs(pending.get_nowait(), tail)

    def test_invalid_payloads_return_cpu(self):
        good = message()
        self.assertEqual(near._unpack(good, 48).shape, (4, 48, 4))
        for bad in (None, [], {}, dict(good, other=0), dict(good, ties=-1), dict(good, ties=True),
                    dict(good, ties=48*1024+1), dict(good, samples=good["samples"][:-1])):
            self.assertIsNone(near._unpack(bad, 48))
        for i, bad in ((0, False), (0, float("nan")), (2, float("inf")), (2, "0.0"), (0, -.01), (0, 11.), (3, 1006.)):
            row = message()
            row["samples"][i] = bad
            self.assertIsNone(near._unpack(row, 48))

    def test_channel_and_stats_are_separate(self):
        event = SimpleNamespace(check_cancel=Mock())
        req = dict(name="motion_keyframe", args=dict(frames=48))
        env = {acc.ENV: "auto", acc._CHANNEL: self.channel, acc._PRESSURE_ENV: "1", "RUYI_MOTION_SELFCLIP_PREFETCH": "1"}
        def reply(channel, packet, timeout, target):
            self.assertTrue(acc._unpack(packet, pressure=True)["surface"])
            target.put(dict(rows=message(), jobs=1))
        old = surface._PRESSURE.get()
        with patch.dict(os.environ, env), patch.object(acc, "_exchange", reply):
            with acc.checking(req, event) as stats:
                self.assertNotIn(acc._CHANNEL, os.environ)
                reader = surface._PRESSURE.get()
                case = body()
                report = reader(case["turned"], case["xyz"], np.arange(48))
                self.assertEqual(set(report), set(near.PARTS))
                self.assertEqual(stats["surfaceCudaCalls"], 1)
                self.assertNotIn("cudaCalls", stats)
                self.assertNotIn(self.channel, json.dumps(stats))
            self.assertIs(surface._PRESSURE.get(), old)
        event.check_cancel.assert_called()

    def test_opt_in_only(self):
        req = dict(name="motion_keyframe", args=dict(frames=60))
        for surface_flag, early in (("0","1"),("1","0"),("0","0")):
            settings = {acc.ENV:"auto", acc._CHANNEL:self.channel, acc._PRESSURE_ENV:surface_flag,
                        "RUYI_MOTION_SELFCLIP_PREFETCH":early}
            with patch.dict(os.environ, settings), acc.checking(req, SimpleNamespace(check_cancel=Mock())):
                self.assertIsNone(surface._PRESSURE.get())

    def test_refusal_timeout_invalid_and_interrupt(self):
        for answer in (None, dict(local=True), dict(rows=[], jobs=1), dict(rows=message(), jobs=2)):
            def reply(channel, packet, timeout, out):
                out.put(answer)
            with patch.object(acc, "_exchange", reply):
                stats = {}
                self.assertIsNone(acc.dispatch(self.channel, "auto", stats, pressure=True)(body()))
                self.assertNotIn("cudaCalls", stats)
        with patch.object(acc, "_exchange", lambda *a: None):
            stats = {}
            self.assertIsNone(acc.dispatch(self.channel, "auto", stats, pressure=True, timeout=.01)(body()))
            self.assertEqual(stats["timeouts"], 1)
            with self.assertRaises(InterruptedError):
                acc.dispatch(self.channel, "auto", {}, Mock(side_effect=InterruptedError()), pressure=True)(body())

    def test_nonstandard_shapes_and_busy_frames(self):
        callback = Mock(return_value=None)
        with near.routing(callback):
            route = surface._PRESSURE.get()
            for n in (47, 513):
                case = body(n)
                self.assertIsNone(route(case["turned"], case["xyz"], np.arange(n)))
            case = body(64)
            self.assertIsNone(route(case["turned"], case["xyz"], np.arange(47)))
            self.assertIsNone(route(case["turned"], case["xyz"].astype("f4"), np.arange(48)))
            self.assertIsNone(route(case["turned"][:, :-1], case["xyz"], np.arange(48)))
            case["turned"][0,0,0,0] = np.nan
            self.assertIsNone(route(case["turned"], case["xyz"], np.arange(48)))
            callback.assert_not_called()

    def test_replay_preserves_older_rules(self):
        callback = Mock()
        item = body()
        with surface.motion_rules.by(surface.motion_rules.NOW-1), near.routing(callback):
            self.assertIsNone(surface._PRESSURE.get()(item["turned"], item["xyz"], np.arange(48)))
            self.assertIsNone(near.measure(item, callback))
        callback.assert_not_called()

    def test_busy_subset_keeps_frame_indices_and_dtype(self):
        case = body(72, np.float32)
        frames = np.arange(0, 72)[np.arange(72) % 3 != 0]
        def send(job):
            self.assertEqual(job["xyz"].dtype, np.float64)
            np.testing.assert_array_equal(job["xyz"], case["xyz"][frames])
            return np.ones((4, 48, 4))
        with near.routing(send):
            result = surface._PRESSURE.get()(case["turned"], case["xyz"], frames)
        depth, spot = result["right", "forearm"]
        np.testing.assert_array_equal(depth[frames], np.ones(48))
        np.testing.assert_array_equal(spot[::3], np.zeros((24, 3)))

    def test_lost_grant_and_cancellation(self):
        case = body()
        args = case["turned"], case["xyz"], np.arange(48)
        with near.routing(Mock(side_effect=ValueError)):
            self.assertIsNone(surface._PRESSURE.get()(*args))
        for signal in (InterruptedError, TimeoutError):
            with near.routing(Mock(side_effect=signal)), self.assertRaises(signal):
                surface._PRESSURE.get()(*args)
        self.assertIsNone(surface._PRESSURE.get())


class PressureQueue(unittest.TestCase):
    @staticmethod
    def collect(flags, pending, busy):
        stop, server = threading.Event(), Mock()
        conns = []
        def accept():
            conn = Mock()
            conn.recv_bytes.return_value = acc._pack(body(), pressure=flags[len(conns)])
            conns.append(conn)
            if len(conns) == len(flags):
                stop.set()
            return conn
        server.accept.side_effect = accept
        with patch.dict(os.environ, {acc._PRESSURE_ENV: "1"}):
            acc._intake(server, pending, stop, busy)
        return conns

    def test_pressure_never_queues_behind_another_or_waiting_body(self):
        for flags in ((True, True, False), (False, True)):
            pending, busy = queue.Queue(), threading.Event()
            pipes = self.collect(flags, pending, busy)
            self.assertEqual(pending.qsize(), len(flags)-1)
            self.assertEqual(busy.is_set(), flags[0])
            self.assertEqual(json.loads(pipes[1].send_bytes.call_args.args[0]), {"local": True})
            pipes[1].close.assert_called_once()
            pipes[0].send_bytes.assert_not_called()
            self.assertEqual([bool(pending.get()[1].get("surface")) for _ in range(pending.qsize())],
                             [f for i, f in enumerate(flags) if i != 1])

    def test_pressure_admission_failure_releases_the_slot(self):
        busy, pending = threading.Event(), Mock()
        pending.empty.return_value = True
        pending.put_nowait.side_effect = queue.Full
        pipes = self.collect((True,), pending, busy)
        self.assertFalse(busy.is_set())
        self.assertEqual(json.loads(pipes[0].send_bytes.call_args.args[0]), {"local": True})

    def test_slot_released_on_success_stale_or_refusal(self):
        for age, value in ((0., message()), (0., None), (1., None)):
            stop, busy, pending, service = threading.Event(), threading.Event(), queue.Queue(), Mock(error=None)
            busy.set()
            pipe = Mock()
            pipe.close.side_effect = stop.set
            pending.put((pipe, dict(body(), surface=True), time.monotonic()-age))
            service.pressure.return_value = value
            acc._process(service, pending, stop, busy)
            self.assertFalse(busy.is_set())
            self.assertEqual(service.pressure.call_count, int(not age))
            self.assertEqual(bool(json.loads(pipe.send_bytes.call_args.args[0]).get("local")), value is None)

    def test_optional_module_unavailable(self):
        settings = {acc.ENV: "auto", acc._CHANNEL: PressureTransfer.channel, acc._PRESSURE_ENV: "1",
                    "RUYI_MOTION_SELFCLIP_PREFETCH": "1"}
        req = dict(name="motion_keyframe", args=dict(frames=60))
        with patch.dict(os.environ, settings), patch.dict(sys.modules, {"motion_surface_near": None}):
            with acc.checking(req, SimpleNamespace(check_cancel=Mock())):
                self.assertIsNone(surface._PRESSURE.get())


class PressureParity(unittest.TestCase):
    @staticmethod
    def local(frames, query):
        return np.array([cKDTree(f, balanced_tree=False).query(q, k=8)[1] for f, q in zip(frames, query)], dtype=np.int32)

    def test_exact_original_and_forced_tie(self):
        case = body()
        reference = surface.depths(case["turned"], case["xyz"])
        for tied in (False, True):
            observed = []
            def nearest(frames, query):
                if tied:
                    return np.full((*query.shape[:2], 8), -1, dtype=np.int32)
                return self.local(frames, query)
            def send(job):
                payload = near.measure(job, nearest)
                observed.append(payload["ties"] > 0)
                return near._unpack(payload, len(job["xyz"]))
            with near.routing(send):
                actual = surface.depths(case["turned"], case["xyz"])
            self.assertEqual(observed, [tied])
            for key in near.PARTS:
                for arr, expected in zip(actual[key], reference[key]):
                    np.testing.assert_array_equal(arr, expected)

    def test_bad_kernel_results_cannot_claim_clearance(self):
        item = body()
        for reply in (None, np.zeros((1,1,8), dtype=np.int32)):
            self.assertIsNone(near.measure(item, lambda *_: reply))
        for value in (-2, 0, 999999):
            self.assertIsNone(near.measure(item, lambda b,p: np.full((*p.shape[:2],8), value, dtype=np.int32)))
        self.assertIsNone(near.measure(body(47), self.local))


if __name__ == "__main__":
    unittest.main()
