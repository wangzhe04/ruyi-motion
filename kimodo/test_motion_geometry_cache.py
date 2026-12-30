"""Only identical, in-scope measurements can be shared between solve and local receipt."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock
import os
import sys

import numpy as np

import motion_geometry_cache as cache
import motion_rules

_BODY = (("A", "B", .1, .01, "head"),)
_LEGS = dict(pairs=(("left-leg", "right-leg"),))


def _tensor(value):
    data = np.array(value)
    return SimpleNamespace(numpy=lambda: data)


def skeleton(count):
    return SimpleNamespace(name="somaskel77", bone_order_names=["A", "B"],
                           neutral_joints=_tensor([[0., 0., 0.], [0., 1., 0.]]),
                           joint_parents=_tensor([-1, 0]), relaxed_hands_rest_pose=_tensor([np.eye(3)]))


class Solver:
    def __init__(self):
        self.n = 10
        self.delay = {"head": np.arange(10.)}
        self.large = mock.Mock()
        self.large.__deepcopy__ = mock.Mock(side_effect=AssertionError("copied a live solver"))

    def arrival(self, part, f):
        return min(self.n-1, int(self.delay[part][f]))


class GeometryCache(TestCase):
    def setUp(self):
        self.calls = 0

        @cache.remember("legs")
        def measure(x, y=None, **kwargs):
            self.calls += 1
            return [{"n": self.calls, "rows": np.array([self.calls])}]

        @cache.remember("clearance")
        def clearance(tracks, sk, obstacles, **kw):
            self.calls += 1
            return [{"point": [1, 2, 3]}]

        @cache.remember("trace")
        def trace(args, base, n, sourced, tracks, detours=()):
            self.calls += 1
            return {"late": Solver().arrival, "point": np.array([1, 2, 3])}

        self.measure, self.clearance, self.trace = measure, clearance, trace
        self.rig = skeleton(77)
        self.x = np.arange(36.).reshape(4, 3, 3)

    def read(self):
        return self.measure(self.x, **_LEGS)

    def test_real_arrays_and_result_mutation(self):
        with cache.job() as stats:
            first = self.read()
            first[0]["rows"][0] = 7
            second = self.measure(self.x.copy(), **_LEGS)
            self.assertEqual(second[0]["rows"][0], 1)
            second[0]["rows"][0] = 19
            self.assertEqual(self.read()[0]["rows"][0], 1)
            self.assertEqual(stats["hits"], {"legs": 2})
            self.assertEqual(self.calls, 1)
            self.x.flat[0] = .000000000001
            self.assertEqual(self.read()[0]["n"], 2)
            self.measure(self.x.astype("f4"), **_LEGS)
            self.measure(self.x.reshape(2, -1), **_LEGS)
            self.measure(self.x, np.array([2]), **_LEGS)
            self.measure(self.x, size=2., **_LEGS)
            self.measure(self.x, window=(2, 3), **_LEGS)
            self.measure(self.x, before=(self.x, self.x), **_LEGS)
            self.assertEqual(self.calls, 8)

    def test_worker_nested_disabled_and_copied_context(self):
        self.read()
        self.read()
        with cache.job():
            retained = copy_context()
            self.read()
            with cache.job(enabled=False):
                self.read()
                self.read()
            with cache.job():
                self.read()
                self.read()
            with ThreadPoolExecutor(1) as pool:
                pool.submit(copy_context().run, self.read).result()
            self.read()
            self.assertEqual(self.calls, 7)
        retained.run(self.read)
        self.read()
        with cache.job():
            self.read()
        self.assertEqual(self.calls, 10)

    def test_published_file_replaced_with_same_size_and_timestamp(self):
        with TemporaryDirectory() as folder, cache.job():
            path = Path(folder)/"motion.npy"
            np.save(path, self.x)
            original = path.stat()
            self.measure(np.load(path), **_LEGS)
            self.measure(np.load(path), **_LEGS)
            np.save(path, -self.x)
            os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
            self.assertEqual(original.st_size, path.stat().st_size)
            self.assertEqual(self.measure(np.load(path), **_LEGS)[0]["n"], 2)

    def test_skeleton_scene_skin_and_rules(self):
        obs = [{"name": "surface", "bounds": [.04, .07]}]
        tracks = {"posed_joints": self.x}
        points = np.array([1., 0., 0.])

        @lru_cache(None)
        def body():
            return {"points": points}

        body()
        def clear():
            return self.clearance(tracks, self.rig, obs, homes={"prop": np.eye(3)}, scale=1.)

        with mock.patch.dict(sys.modules, motion_skin=SimpleNamespace(body=body)), cache.job():
            clear()[0]["point"].clear()
            self.assertEqual(clear()[0]["point"], [1, 2, 3])
            self.rig.neutral_joints.numpy()[1, 1] += .01
            clear()
            self.rig.bone_order_names.reverse()
            clear()
            obs[0]["bounds"][0] += .001
            clear()
            points[2] = -.031
            clear()
            with motion_rules.by(9):
                clear()
                clear()
            clear()
            self.assertEqual(self.calls, 6)

    def test_late_retains_only_independent_numeric_data(self):
        params = ({"poses": []}, None, 10, {}, {"track": self.x})
        with cache.job() as stats:
            first = self.trace(*params)
            first["late"].__self__.delay["head"][1] = 5
            second = self.trace(*deepcopy(params))
            self.assertEqual(second["late"]("head", 1), 1)
            second["late"].__self__.delay["head"][1] = 9
            self.assertEqual(self.trace(*params)["late"]("head", 1), 1)
            self.assertEqual(stats["hits"], {"trace": 2})
            self.trace(*params, detours=[{"frame": 1}])
            self.assertEqual(self.calls, 2)

    def test_external_sources_and_full_body_always_execute(self):
        with cache.job() as stats:
            for _ in range(2):
                self.trace({}, (self.x, self.x), 4, {}, {})
                self.trace({}, None, 4, {1: self.x}, {})
                self.measure(self.x)
                self.measure(self.x, pairs=(("hand", "foot"),))
            self.assertEqual(stats["entries"], 0)
            self.assertEqual(self.calls, 8)

    def test_capacity_bounds_include_byte_limit(self):
        with cache.job() as stats:
            for i in range(20):
                self.measure(self.x+i, **_LEGS)
            self.assertEqual(stats["entries"], cache._ENTRIES)
            self.assertLessEqual(stats["bytes"], cache._BYTES)
            self.read()
            self.assertEqual(self.calls, 20)
        with cache.job() as stats, mock.patch.object(cache, "_BYTES", 128):
            self.read()
            self.read()
            self.assertEqual(stats["entries"], 0)
        with cache.job() as stats, mock.patch.object(cache, "_INPUT", 128):
            self.read()
            self.read()
            self.assertEqual(stats["entries"], 0)

    def test_unsupported_mutation_and_interruption(self):
        @cache.remember("legs")
        def edit(x, **kwargs):
            x[0] += 1
            return [x[0]]

        @cache.remember("legs")
        def abort(x, **kwargs):
            raise InterruptedError

        with cache.job() as stats:
            self.measure(np.array([object()]), **_LEGS)
            self.measure(object(), **_LEGS)
            for _ in range(2):
                self.assertEqual(edit([1], **_LEGS), [2])
            with self.assertRaises(InterruptedError):
                abort(1, **_LEGS)
            self.assertEqual(stats["entries"], 0)

    def test_real_solver_and_readback_remeasure_changed_geometry(self):
        import motion_keys as keys
        import motion_keys_solve as solver
        import motion_readback as back
        import motion_selfclip as sc
        import motion_skin
        from test_motion_steps import pose

        args = dict(poses=[pose(0), pose(12)])
        n, sk = keys.length(args), solver.skeleton(77)
        old = solver.SOLVED.copy()
        self.addCleanup(solver.SOLVED.update, old)
        self.addCleanup(solver.SOLVED.clear)
        stepped, _, sourced = keys.walked(args, None, n)
        r, p, _, detours, _ = solver.solve(stepped, None, n, sourced)
        tracks = solver.replay(dict(local_rot_mats=r.astype("f4"), root_positions=p.astype("f4")), sk)
        motion_skin.body()
        obstacle = {"name": "wall", "boxMin": [4., 0., 4.], "boxMax": [5., 2., 5.]}
        read = lambda: back.clearance(tracks, sk, [obstacle])
        legs = lambda: sc.measure(tracks["global_rot_mats"], tracks["posed_joints"], **_LEGS)
        trace = lambda: solver.trace(stepped, None, n, sourced, tracks, detours)
        with cache.job() as stats:
            first, second = trace(), trace()
            for part in ("left-arm", "head"):
                for f in range(n):
                    self.assertEqual(first["late"](part, f), second["late"](part, f))
            np.testing.assert_array_equal(first["path"], second["path"])
            self.assertEqual(read(), read())
            self.assertEqual(legs(), legs())
            self.assertEqual(stats["hits"], {"trace": 1, "clearance": 1, "legs": 1})
            obstacle.update(boxMin=[-1., 0., -1.], boxMax=[1., 2., 1.])
            changed = read()
            self.assertEqual(stats["hits"]["clearance"], 1)
        self.assertTrue(changed)
        self.assertEqual(read(), changed)
