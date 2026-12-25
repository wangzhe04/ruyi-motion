"""The benchmark: its ruler, how snapshots are put together, and the ones that are stored with the source."""
import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

import compose
import motion_bench as bench
import motion_keys_solve as solver
from motion_around import Stage
from motion_quality import pose_tracks
import runtime_payload

SK = compose.skeleton(77)
HERE = Path(__file__).resolve().parent


def standing(frames=30, **more):
    r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (frames, 1, 1, 1))
    p = np.tile([0., float(solver.preset("stand")["height"]), 0.], (frames, 1))
    return r, p, lambda r=r, p=p: Stage(pose_tracks(r, p, SK, 30), SK, **more)


def row(case, way="delivered", score=90, **more):
    hand = dict(metres=.01, hand="left", thing="door-leaf", frame=3, framesOver=0, over=[])
    one = dict(passed=True, score=score, clearance=[], worst=[], handInDoor=hand, wrist=dict(framesBeyond=2, left=2, right=0, degreesBeyond=1., frame=4), feet=dict(slidCentimetres=1., creptCentimetres=2.),
               stiffTorso=dict(seconds=.5, longest=.2), grip={})
    return dict(dict(case=case, way=way, passed=True, score=score, frames=60, cpuSeconds=4., cpuSecondsPerSecond=2., wallSeconds=5., takes=[one]), **more)


class RulerTests(unittest.TestCase):
    def test_a_hand_in_a_leaf_is_measured_without_any_allowance(self):
        _, _, stage = standing()
        import motion_skin
        still = stage()
        skin = motion_skin.all_of("left-hand", still.turned[:1], still.xyz[:1])[0]
        edge = float(skin[:, 0].min())
        def leaf(deep, **more):
            low, high = skin.min(axis=0), skin.max(axis=0)
            return dict(dict(name="leaf", object="door", kind="panel", boxMin=[edge-.15, low[1]-.3, low[2]-.3], boxMax=[edge+deep, high[1]+.3, high[2]+.3]), **more)
        moving = dict(door=(np.tile(np.eye(3), (30, 1, 1)), np.zeros((30, 3))))
        def measured(*solids):
            return bench.in_things(standing(obstacles=solids, objects=[dict(name="door")], moving=moving, homes=dict(door=np.zeros(3)))[2]())
        told = measured(leaf(.03))["handInDoor"]
        self.assertAlmostEqual(told["metres"], .03, delta=.002)
        self.assertEqual((told["hand"], told["framesOver"], told["over"]), ("left", 30, [[0, 30]]))
        self.assertEqual(measured(leaf(.015))["handInDoor"]["framesOver"], 0)
        self.assertEqual(measured(leaf(-.01)), {})
        # A cushion, a handle and what is only drawn are no doors.
        self.assertEqual(measured(leaf(.03, soft=.05), leaf(.03, kind="handle"), leaf(.03, ghost=True)), {})

    def test_wrists_feet_and_a_wooden_back(self):
        r, p, stage = standing(60)
        self.assertEqual(bench.wrists(stage())["framesBeyond"], 0)
        self.assertEqual(bench.feet(stage())["slidCentimetres"], 0.)
        self.assertEqual(bench.torso(stage()), dict(seconds=0., longest=0.))
        bent, slid = r.copy(), p.copy()
        bent[20:30, solver.SIDES["left"]["arm"][3]] = solver.wrist_bend("left", 0., -75.) @ bent[20:30, solver.SIDES["left"]["arm"][3]]
        told = bench.wrists(stage(r=bent))
        self.assertEqual((told["left"], told["right"], told["bend"]), (10, 0, "wristSide"))
        slid[:, 0] += .1*np.clip((np.arange(60)-20)/12., 0., 1.)
        self.assertAlmostEqual(bench.feet(stage(p=slid))["slidCentimetres"], 20., delta=2.)      # Both of them.
        swung = r.copy()
        swung[:, solver.SIDES["left"]["arm"][1]] = solver.turn("x", 60.*np.sin(np.arange(60)[:, None]*.2)) @ swung[:, solver.SIDES["left"]["arm"][1]]
        self.assertGreater(bench.torso(stage(r=swung))["seconds"], 1.)


class SnapshotTests(unittest.TestCase):
    def test_every_example_and_every_cycle_is_a_case_and_a_score_says_how_it_was_made(self):
        full, quick = bench.cases(HERE, "full"), bench.cases(HERE, "quick")
        self.assertEqual((len(full), len(quick)), (47, 26))
        self.assertEqual({way for _, way in quick}, {"once"})
        self.assertEqual(sum(name.startswith("cycle/") for name, _ in full), len(bench.CARS)*len(bench.CYCLES))
        parts = [bench.cases(HERE, "full")[k::3] for k in range(3)]
        self.assertEqual(sorted(row for part in parts for row in part), sorted(full))
        found = bench.snapshot(HERE, [row("example/a", score=80), row("example/b", "once", score=60), row("cycle/c/suv", score=70)], label="x")
        self.assertEqual(set(found["cases"]), {"example/a@delivered", "example/b@once", "cycle/c/suv@delivered"})
        self.assertEqual({key: value["score"]["least"] for key, value in found["summary"].items()}, {"example@delivered": 80, "example@once": 60, "cycle@delivered": 70})

    def test_parts_are_put_together_and_compared_only_with_their_own_way(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as said:
            one, two, both = (Path(tmp)/name for name in ("1.json", "2.json", "both.json"))
            bench.write(one, bench.snapshot(HERE, [row("example/a", score=80)]))
            bench.write(two, bench.snapshot(HERE, [row("example/b", score=90), row("example/c", takes=[], score=None, passed=False, verdict="cannot", reason="no step")]))
            bench.main(["merge", str(both), str(one), str(two)])
            self.assertEqual(json.loads(both.read_text("utf8"))["summary"]["example@delivered"]["cases"], 2)
            later = Path(tmp)/"later.json"
            bench.write(later, bench.snapshot(HERE, [row("example/a", score=85), row("example/b", "once", score=90), row("example/c", takes=[], score=None, passed=False, verdict="cannot", reason="no step")]))
            said.truncate(0)
            bench.main(["compare", str(both), str(later)])
            # Seconds that were taken beside other work are marked, stay marked when parts are put together, and are not compared.
            self.assertNotIn("times", json.loads(both.read_text("utf8")))
            text = said.getvalue()
            self.assertIn("CPU s per s", text)
            bench.write(two, bench.snapshot(HERE, [row("example/b", score=90)], loaded=True))
            bench.main(["merge", str(both), str(one), str(two)])
            self.assertEqual(json.loads(both.read_text("utf8"))["times"], "measured under load, not comparable")
            said.truncate(0)
            bench.main(["compare", str(both), str(later)])
            self.assertNotIn("CPU s per s", said.getvalue())
        self.assertIn("| example/a | delivered | 80 -> **85** |", text)
        self.assertIn("| example/b | once | - -> **90** |", text)
        self.assertRegex(text, r"example/c \| delivered \| cannot")

    def test_the_stored_snapshots_are_whole_and_of_the_versions_they_name(self):
        stored = sorted((HERE/"benchmark").glob("*.json"))
        self.assertIn(runtime_payload.version()+".json", [path.name for path in stored])
        for path in stored:
            with self.subTest(path.name):
                found = json.loads(path.read_text("utf8"))
                self.assertEqual((found["schema"], found["engine"]), (bench.SCHEMA, path.stem))
                self.assertEqual(found["summary"], json.loads(json.dumps(bench.summed(found["cases"].values()))))
                self.assertFalse([key for key, value in found["cases"].items() if "error" in value])
                self.assertTrue({f"{name}@{way}" for group in ("quick", "full") for name, way in bench.cases(HERE, group)} <= found["cases"].keys())
                # Nothing of the machine it was made on.
                self.assertIsNone(re.search(r"[A-Za-z]:[\\/]|Users|jobs/", path.read_text("utf8")))


class PackagesTests(unittest.TestCase):
    def test_the_tests_on_github_use_the_versions_of_the_package(self):
        lines = lambda name: {line.strip() for line in (HERE/name).read_text("utf8").splitlines() if line.strip() and not line.startswith("#")}  # noqa: E731
        self.assertEqual(lines("requirements-light.txt")-lines("requirements-win.txt"), set())


if __name__ == "__main__":
    unittest.main()
