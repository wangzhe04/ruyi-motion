"""A full worker can make room for decisions. A failed experiment cannot poison later replays."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import motion_geometry_cache as cache
from test_motion_geometry_cache import skeleton


class Reservations(TestCase):
    def setUp(self):
        self.rig = skeleton(77)
        self.calls = {}

        def instrument(kind):
            @cache.remember(kind)
            def f(q, data, rig):
                self.calls[kind] = self.calls.get(kind, 0) + 1
                if q.get("fail"):
                    raise ValueError("rejected")
                if q.get("mutate"):
                    data[0] += 1.0
                return dict(position=data.copy(), serial=self.calls[kind])

            return f

        self.seat, self.lap = (instrument(k) for k in ("seatFit", "lapFit"))
        self.x = np.arange(12.0)

    def test_slots_are_lent_then_recovered_and_replayed(self):
        with patch.object(cache, "_ENTRIES", 3), cache.job() as stats:
            self.assertTrue(cache.reserve(seatFit=1, lapFit=2))
            for n in range(3):
                self.seat(dict(n=n), self.x, self.rig)
            self.assertEqual(stats["entries"], 3)
            for n in range(2):
                self.lap(dict(n=n), self.x, self.rig)
            self.assertEqual(stats["entries"], 3)
            self.assertEqual(stats["evictions"], 2)
            self.assertLessEqual(stats["bytes"], cache._BYTES)
            for _ in range(3):
                for n in range(2):
                    self.lap(dict(n=n), self.x, self.rig)["position"][2] = -8.0
                self.assertEqual(self.seat(dict(n=2), self.x, self.rig)["serial"], 3)
            self.assertEqual(self.lap(dict(n=1), self.x, self.rig)["position"][2], 2.0)
            self.assertEqual(self.calls, {"lapFit": 2, "seatFit": 3})
            self.assertFalse(cache.reserve(oppositeHands=1))

    def test_bytes_never_replace_an_earlier_decision(self):
        with patch.object(cache, "_BYTES", 2700), cache.job() as stats:
            self.assertTrue(cache.reserve(seatFit=1, lapFit=1))
            self.seat({}, np.arange(90.0), self.rig)
            before = stats["bytes"]
            self.lap({}, np.arange(90.0), self.rig)
            self.assertEqual(stats["entries"], 1)
            self.assertEqual(stats["bytes"], before)
            self.assertEqual(self.seat({}, np.arange(90.0), self.rig)["serial"], 1)
            self.assertNotIn("evictions", stats)

    def test_no_eviction_on_failure_or_input_mutation(self):
        with patch.object(cache, "_ENTRIES", 1), cache.job() as stats:
            self.assertTrue(cache.reserve(lapFit=1))
            self.seat({}, self.x, self.rig)
            with self.assertRaises(ValueError):
                self.lap(dict(fail=True), self.x, self.rig)
            self.lap(dict(mutate=True), self.x.copy(), self.rig)
            with patch.object(cache, "deepcopy", side_effect=MemoryError("out")):
                self.lap({}, self.x, self.rig)
            with patch.object(cache, "_BYTES", 500):
                self.lap({}, np.arange(200.0), self.rig)
            self.assertNotIn("evictions", stats)
            self.assertEqual(self.seat({}, self.x, self.rig)["serial"], 1)

    def test_job_bound_reservations(self):
        self.assertFalse(cache.reserve(seatFit=1))
        with cache.job():
            self.assertFalse(cache.reserve(lapFit=-1))
            self.assertFalse(cache.reserve(lapFit=True))
            self.assertTrue(cache.reserve(lapFit=3, palmPickup=2, oppositeHands=3))
            stale = copy_context()
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertFalse(pool.submit(stale.run, cache.reserve, seatFit=1).result())
            with cache.job(enabled=False):
                self.assertFalse(cache.reserve(lapFit=3))
            with cache.job():
                self.assertTrue(cache.reserve(other=cache._ENTRIES))
            self.assertFalse(cache.reserve(other=cache._ENTRIES))
        self.assertFalse(stale.run(cache.reserve, lapFit=3))

    def test_original_and_replayed_nested_plan_have_identical_ownership(self):
        counts = [0, 0]

        @cache.remember("seatFit")
        def proposed(request, steps, rig):
            counts[0] += 1
            return dict(gait=[steps["gait"][0]])

        @cache.remember("lapFit")
        def audit(request, steps, rig, plan):
            counts[1] += 1
            return dict(clean=plan["gait"][0]["start"] == steps["gait"][0]["start"])

        steps = dict(gait=[dict(start=7)])
        with cache.job() as stats:
            cache.reserve(seatFit=1, lapFit=1)
            for _ in range(3):
                plan = proposed({}, steps, self.rig)
                self.assertIsNot(plan["gait"][0], steps["gait"][0])
                self.assertTrue(audit({}, steps, self.rig, plan)["clean"])
            self.assertEqual(counts, [1, 1])
            self.assertEqual(stats["hits"], dict(seatFit=2, lapFit=2))

    def test_multiple_byte_victims_and_fresh_job(self):
        with patch.object(cache, "_BYTES", 3400), cache.job() as current:
            cache.reserve(lapFit=1)
            for i in range(3):
                self.seat(dict(i=i), np.arange(18.0), self.rig)
            self.assertEqual(current["entries"], 3)
            x = np.arange(253.0)
            self.lap({}, x, self.rig)
            self.assertEqual(current["entries"], 1)
            self.assertEqual(current["evictions"], 3)
            self.assertLessEqual(current["bytes"], cache._BYTES)
            self.lap({}, x, self.rig)
            self.assertEqual(self.calls["lapFit"], 1)
        with cache.job() as current:
            self.lap({}, x, self.rig)
            self.assertEqual(self.calls["lapFit"], 2)
            self.assertNotIn("evictions", current)

    def test_fresh_limb_labels_are_values_and_mutable_sharing_is_not_erased(self):
        row = "left-foot"
        name = "".join(["left", "-foot"])
        self.assertIsNot(row, name)
        shared = [np.arange(3.0)]
        x = cache._names_by_value([row, name, shared, shared, list(shared)])
        self.assertIs(x[0], x[1])
        self.assertIs(x[2], x[3])
        self.assertIsNot(x[2], x[4])
        self.assertIs(x[2][0], shared[0])
        with cache.job() as stats:
            cache.reserve(seatFit=1)
            self.seat(dict(side=row, other=row), self.x, self.rig)
            self.seat(dict(side=row, other=name), self.x, self.rig)
            self.assertEqual(stats["hits"], {"seatFit": 1})
            self.seat(dict(side=row, other="right-foot"), self.x, self.rig)
            self.assertEqual(self.calls["seatFit"], 2)
