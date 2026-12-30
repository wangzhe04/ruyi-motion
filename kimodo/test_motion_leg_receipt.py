"""The complete local pass can reuse a clean local leg check on the very same numeric inputs."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import unittest
from unittest.mock import patch

import numpy as np

import motion_geometry_cache as cache
import motion_rules
import motion_selfclip as sc


class LegReceipt(unittest.TestCase):
    def setUp(self):
        self.t = np.broadcast_to(np.eye(3), (8, 77, 3, 3)).copy()
        self.x = np.zeros((8, 77, 3))
        self.legs = sc.PAIRS[:1]
        self.checked = []
        self.enterContextCompat(patch.object(sc, "Posed"))
        self.enterContextCompat(patch.object(sc, "depths", side_effect=self.record))

    def enterContextCompat(self, manager):
        manager.start()
        self.addCleanup(manager.stop)

    def record(self, posed, pair):
        self.checked.append(pair)

    def narrow(self, **kwargs):
        return sc.measure(self.t, self.x, 1., pairs=self.legs, **dict({"before": None}, **kwargs))

    def full(self, *, should_skip=False, **kwargs):
        self.checked.clear()
        result = sc.measure(self.t, self.x, 1., **kwargs)
        self.assertEqual(result, [])
        self.assertEqual(tuple(self.checked), sc.DIRECTIONS[2:] if should_skip else sc.DIRECTIONS)

    def test_clean_scope_only_and_no_mutable_results(self):
        self.full()
        with cache.job() as stats:
            self.full()
            first = self.narrow()
            first.append("caller mutation")
            self.full(should_skip=True)
            with cache.job(enabled=False):
                self.full()
            with cache.job():
                self.full()
            self.assertEqual(stats["hits"]["clearLegs"], 1)
            retained = copy_context()
        retained.run(self.full)

    def test_positive_rows_and_custom_options_do_not_prove_absence(self):
        with cache.job():
            with patch.object(sc, "_summary", return_value=[{"depthMetres": .03}]):
                rows = self.narrow()
                rows.clear()
            self.full()
        with cache.job():
            for kw in (dict(window=(0, 3)), dict(least=.013), dict(before=(self.t, self.x))):
                self.narrow(**kw)
            self.full()
            self.narrow()
            self.full(window=(0, 3))
            self.full(least=.013)
            self.full(before=(self.t, self.x))
            sc.measure(self.t, self.x, .93)
            self.assertEqual(tuple(self.checked[-len(sc.DIRECTIONS):]), sc.DIRECTIONS)

    def test_numeric_changes_layout_and_rules_miss(self):
        with cache.job():
            self.narrow()
            self.t = self.t.copy()
            self.full(should_skip=True)
            self.x.flat[0] = np.nextafter(0., 1.)
            self.full()
            self.x.fill(0.)
            self.t = np.asfortranarray(self.t)
            self.full()
            self.t = self.t.copy()
            self.full(should_skip=True)
            with motion_rules.by(9):
                self.full()

    def test_no_foreign_thread_and_no_cache_exhaustion_bypass(self):
        with cache.job():
            self.narrow()
            with ThreadPoolExecutor(1) as pool:
                pool.submit(copy_context().run, self.full).result()
            with patch.object(cache, "_INPUT", 1):
                self.full()
            self.full(should_skip=True)
        with cache.job(), patch.object(cache, "_ENTRIES", 0):
            self.narrow()
            self.full()

    def test_prefetched_results_do_not_become_independent_local_evidence(self):
        with cache.job():
            with sc.backend(lambda job: None):
                self.narrow()
            self.full()
            self.narrow()
            self.full(should_skip=True)
            with sc.backend(lambda job: None):
                self.full()
                with sc.backend(lambda job: (_ for _ in ()).throw(InterruptedError())):
                    with self.assertRaises(InterruptedError):
                        sc.measure(self.t, self.x, 1.)
