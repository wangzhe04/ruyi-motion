"""The CPU remains self-contained. Optional work is scoped, bounded and verified."""
from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import motion_rules
import motion_selfclip as sc
import motion_selfclip_cuda as cuda


def sample(frames=4):
    return dict(turned=np.broadcast_to(np.eye(3), (frames, 77, 3, 3)).copy(), xyz=np.zeros((frames, 77, 3)))


def report():
    return [dict(part="right-hand", other="left-leg", where="right fingers", **{"in": "left thigh"},
                 startFrame=0, endFrame=3, peakFrame=1, depthMetres=.051, moveMetres=[.05, 0., 0.], at=[1., .8, -.1])]


class SelfClipWorker(unittest.TestCase):
    def test_response_rejects_wrong_bounds_parts_and_non_json_numbers(self):
        row = report()[0]
        self.assertTrue(sc.valid_rows(json.loads(json.dumps([row])), 4))
        self.assertTrue(sc.valid_rows([], 1))
        for key, value in (("startFrame", -1), ("endFrame", 5), ("peakFrame", 3), ("part", "left"),
                           ("other", "left thigh"), ("in", "belly"), ("where", "left fingers"), ("peakFrame", True),
                           ("depthMetres", float("nan")), ("moveMetres", [0., 1.]), ("at", [0., 0., float("inf")]),
                           ("depthMetres", np.float64(.021)), ("extra", 1)):
            with self.subTest(key=key):
                self.assertFalse(sc.valid_rows([{**row, key: value}], 4))

    def test_only_the_supported_check_enters_the_queue(self):
        args, calls = sample(), []

        def dispatch(job):
            calls.append(job)
            return report()

        with patch.object(sc, "Posed"), patch.object(sc, "_summary", return_value=["local"]), sc.backend(dispatch):
            with motion_rules.by(11):
                self.assertEqual(sc.measure(**args), ["local"])
            with motion_rules.by(12):
                for change in (dict(size=.9), dict(least=.1), dict(before=(args["turned"], args["xyz"])),
                               dict(window=(0, 2)), dict(pairs=sc.PAIRS[:1])):
                    self.assertEqual(sc.measure(**args, **change), ["local"])
                self.assertEqual(sc.measure(**args), report())
                self.assertTrue(sc.valid_job(calls[0]))
                with sc.backend(None):
                    self.assertEqual(sc.measure(**args), ["local"])
                with ThreadPoolExecutor(1) as pool:
                    self.assertEqual(pool.submit(sc.measure, **args).result(), ["local"])
        self.assertEqual(len(calls), 1)

    def test_queue_failure_does_not_hide_a_collision(self):
        def failed(job):
            raise TimeoutError("busy")
        with motion_rules.by(12), patch.object(sc, "Posed"), patch.object(sc, "_summary", return_value=report()):
            for dispatch in (failed, lambda job: None, lambda job: [dict(report()[0], peakFrame=8)]):
                with sc.backend(dispatch):
                    self.assertEqual(sc.measure(**sample()), report())
            with sc.backend(lambda job: []):
                self.assertEqual(sc.measure(**sample()), [])
            self.assertEqual(sc.measure(**sample()), report())

    def test_cancel_does_not_start_a_local_check(self):
        def cancelled(job):
            raise InterruptedError()
        with motion_rules.by(12), sc.backend(cancelled), patch.object(sc, "Posed") as local, self.assertRaises(InterruptedError):
            sc.measure(**sample())
        local.assert_not_called()

    def test_before_can_have_a_different_length_and_only_added_depth_counts(self):
        def measured(posed, pair):
            n = len(posed.xyz)
            return ([(f, 0.) for f in range(n)], np.full(n, .14 if n >= 4 else .01),
                    np.zeros((n, 3)), np.full((n, 3), .5), ["RightHand"]*n)

        with patch.object(sc, "Posed", side_effect=lambda t, x: SimpleNamespace(xyz=x)), patch.object(sc, "depths", measured), \
                patch.object(sc, "_name", return_value="belly"):
            for rule in (9, 11, 12):
                with motion_rules.by(rule):
                    def compare(n):
                        old = sample(n)
                        return sc.measure(**sample(4), pairs=(("right-hand", "torso"),), before=(old["turned"], old["xyz"]))
                    self.assertEqual(compare(7), [])
                    self.assertEqual(compare(2)[0]["endFrame"], 4)

    def test_inputs_are_bounded_before_device_start(self):
        job = sample()
        with patch.object(cuda, "_Worker") as make:
            service = cuda.Service()
            bad = [dict(), dict(job, other=True), dict(job, xyz=job["xyz"][:, :22]), dict(job, turned=job["turned"][::-1]),
                   dict(job, turned=job["turned"].astype(np.float32)), sample(0), sample(513)]
            bad[0] = sample()
            bad[0]["xyz"][0, 2, 0] = np.nan
            self.assertEqual(service.compute(bad), [None]*len(bad))
            make.assert_not_called()
            make.return_value.compute.side_effect = lambda jobs: [report() for _ in jobs]
            self.assertEqual(service.compute([job, {}, job]), [report(), None, report()])
            self.assertEqual(service.compute([job]*9), [report()]*8+[None])
            self.assertEqual(service.compute([sample(512)]*4), [report()]*3+[None])
            make.assert_called_once()
            service.close()
            self.assertEqual(service.compute([job]), [None])

    def test_failed_worker_stays_out_of_the_queue(self):
        with patch.object(cuda, "_Worker") as make:
            worker = make.return_value
            worker.compute.side_effect = RuntimeError("device unavailable")
            service = cuda.Service()
            self.assertTrue(service.warm())
            self.assertEqual(service.compute([sample()]), [None])
            self.assertIn("device unavailable", service.error)
            self.assertFalse(service.warm())
            self.assertEqual(service.compute([sample()]), [None])
            make.assert_called_once()
            worker.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
