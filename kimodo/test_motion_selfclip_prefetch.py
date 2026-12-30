"""An early reply can only replace the same two standard checks of the very same rig."""
import os
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import motion_acceleration as acc
import motion_rules as rules
import motion_selfclip as sc
from motion_selfclip_prefetch import LEGS, Prefetch

SK = SimpleNamespace(name="somaskel77")
SWITCH = "RUYI_MOTION_SELFCLIP_PREFETCH"
CHANNEL = "0"*32+":"+"0"*64


def rig(n=48):
    return dict(global_rot_mats=np.broadcast_to(np.eye(3), (n, 77, 3, 3)).copy(), posed_joints=np.zeros((n, 77, 3)))


def check(t, **kw):
    return sc.measure(t["global_rot_mats"], t["posed_joints"], **kw)


def result():
    row = dict(part="right-foot", other="left-leg", where="right toes", **{"in": "left shin"},
               startFrame=0, endFrame=5, peakFrame=2, depthMetres=.049, moveMetres=[.05, 0., 0.], at=[.2, .2, .1])
    return [dict(row, part="right-hand", where="right hand", depthMetres=.062), row,
            dict(row, part="left-leg", other="right-leg", where="left thigh", **{"in": "right shin"},
                 startFrame=9, endFrame=15, peakFrame=11, depthMetres=.036)]


def complete(worker):
    for future in worker.pending.values():
        future.result(timeout=5.)


class EarlyCheck(unittest.TestCase):
    def setUp(self):
        self.enterContext(rules.by(21))
        self.local = self.enterContext(patch.object(sc, "_summary", return_value=["local collision"]))
        self.enterContext(patch.object(sc, "Posed"))

    def worker(self, send, cancel=lambda: None):
        worker = Prefetch(lambda job: None, send, {}, cancel)
        self.addCleanup(worker.close)
        self.enterContext(sc.backend(worker))
        return worker

    def test_explicit_switch_and_rules(self):
        with patch.object(acc, "_exchange") as exchange:
            for mode, version, switch, name, args in (
                    ("auto", 21, "", "motion_keyframe", {}), ("auto", 21, "yes", "motion_keyframe", {}),
                    ("cpu", 21, "1", "motion_keyframe", {}), ("auto", 20, "1", "motion_keyframe", {}),
                    ("auto", 21, "1", "motion_keyframe", {"draft": True}),
                    ("auto", 21, "1", "kimodo_review", {"quick": True}),
                    ("cuda", 21, "1", "motion_analyze", {"interaction": {}})):
                with patch.dict(os.environ, {acc.ENV: mode, SWITCH: switch, acc._CHANNEL: CHANNEL}), rules.by(version):
                    with acc.checking(dict(name=name, args=args), Mock()):
                        sc.prefetch(rig(), SK, {})
                        self.assertEqual(check(rig(), pairs=LEGS), ["local collision"])
            exchange.assert_not_called()

    def test_one_exchange_for_a_repeated_clip_both_directions_and_full(self):
        def send(ch, payload, timeout, reply):
            self.assertTrue(sc.valid_job(acc._unpack(payload)))
            reply.put_nowait(dict(rows=result(), jobs=2))
        with patch.dict(os.environ, {acc.ENV: "auto", SWITCH: "1", acc._CHANNEL: CHANNEL}), patch.object(acc, "_exchange", side_effect=send) as pipe:
            with acc.checking(dict(name="motion_keyframe", args={}), Mock()) as stats:
                worker = sc._BACKEND.get()
                sc.prefetch(rig(), SK, {})
                complete(worker)
                sc.prefetch(rig(), SK, {}, published=True)
                returned = check(rig(), pairs=LEGS)
                self.assertEqual(returned, result()[1:])
                returned[0]["at"][0] = 9.
                self.assertEqual(check(rig()), result())
                self.assertEqual(stats["prefetchLegHits"], 1)
                self.assertEqual(stats["prefetchFullHits"], 1)
                self.assertEqual((stats["cudaCalls"], stats["cudaFrames"], stats["largestBatch"]), (1, 48, 2))
                self.assertEqual(pipe.call_count, 1)
            self.assertFalse(worker.pending)
            self.assertIsNone(worker.legs(rig()["global_rot_mats"], rig()["posed_joints"]))

    def test_only_exact_clip_can_consume_result_and_two_submissions_at_most(self):
        a, b, c = rig(), rig(), rig()
        b["posed_joints"][8, 4, 2] += 1.e-9
        c["global_rot_mats"][7, 3, 1, 0] += 1.e-9
        worker = self.worker(lambda job, detail: result() if job["xyz"][8, 4, 2] else [])
        sc.prefetch(a, SK, {})
        complete(worker)
        self.assertEqual(check(b, pairs=LEGS), ["local collision"])
        self.assertEqual(check(c, pairs=LEGS), ["local collision"])
        with rules.by(22):
            self.assertEqual(check(a, pairs=LEGS), ["local collision"])
        sc.prefetch(b, SK, {})
        sc.prefetch(b, SK, {}, published=True)
        complete(worker)
        sc.prefetch(c, SK, {}, published=True)
        self.assertEqual(worker.stats["prefetched"], 2)
        self.assertEqual(check(b, pairs=LEGS), result()[1:])
        self.assertEqual(check(a, pairs=LEGS), [])
        self.assertEqual(check(c, pairs=LEGS), ["local collision"])

    def test_unsupported_measurements_or_missing_evidence_stay_local(self):
        worker = self.worker(lambda job, detail: [])
        t = rig()
        for bad in ({}, dict(posed_joints=t["posed_joints"]), rig(47), rig(513), dict(t, global_rot_mats=None)):
            sc.prefetch(bad, SK, {})
        sc.prefetch(t, SK, dict(characterScale=.9))
        sc.prefetch(t, object(), {})
        self.assertFalse(worker.pending)
        sc.prefetch(t, SK, {})
        complete(worker)
        for kw in (dict(size=.95), dict(least=.03), dict(before=tuple(t.values())), dict(window=(0, 12))):
            self.assertEqual(check(t, pairs=LEGS, **kw), ["local collision"])
            self.assertEqual(check(t, **kw), ["local collision"])

    def test_transport_failure_and_invalid_rows_cannot_hide_local_collision(self):
        for response in (None, [dict(result()[0], peakFrame=99)], TimeoutError(), OSError()):
            def send(job, stats):
                if isinstance(response, Exception):
                    raise response
                return response
            worker = self.worker(send)
            sc.prefetch(rig(), SK, {})
            complete(worker)
            self.assertEqual(check(rig(), pairs=LEGS), ["local collision"])
            self.assertEqual(check(rig()), ["local collision"])

    def test_copy_before_submit_and_no_wait_on_late_reply(self):
        gate = Event()
        def send(job, stats):
            gate.wait(5.)
            return result() if job["xyz"][0, 0, 0] == 0 else []
        worker = self.worker(send)
        t = rig()
        try:
            sc.prefetch(t, SK, {})
            t["posed_joints"][0, 0, 0] = 1.
            sc.prefetch(t, SK, {}, published=True)
            self.assertEqual(worker.stats["prefetched"], 1)
            self.assertEqual(check(rig(), pairs=LEGS), ["local collision"])
            self.assertEqual(check(rig()), ["local collision"])
            self.assertEqual(worker.stats["prefetchLate"], 2)
        finally:
            gate.set()
        complete(worker)
        self.assertEqual(check(rig()), result())
        self.assertEqual(check(t), ["local collision"])

    def test_cancelled_worker_and_cancelled_submission_both_propagate(self):
        send = Mock(return_value=[])
        cancel = Mock(side_effect=InterruptedError())
        worker = self.worker(send, cancel)
        with self.assertRaises(InterruptedError):
            sc.prefetch(rig(), SK, {})
        send.assert_not_called()
        cancel.side_effect = None
        sc.prefetch(rig(), SK, {})
        complete(worker)
        cancel.side_effect = InterruptedError()
        for kw in (dict(pairs=LEGS), {}):
            with self.assertRaises(InterruptedError):
                check(rig(), **kw)
        worker = self.worker(Mock(side_effect=InterruptedError()))
        sc.prefetch(rig(), SK, {})
        with self.assertRaises(InterruptedError):
            complete(worker)
        with self.assertRaises(InterruptedError):
            check(rig(), pairs=LEGS)


if __name__ == "__main__":
    unittest.main()
