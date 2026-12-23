"""One performance on other cars and chairs: what moves along, what is repaired, what is said, and the files of the job."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate

import compose
import engine
import motion_fit
import motion_fit_repair as repairs
import motion_fit_solve as fits
import motion_hyperlink as link
import motion_keys
import motion_kit
import motion_readback
import motion_recipes
import motion_solids
import plugin

GROUND = ["left-foot@ground", "right-foot@ground"]
SHAPES = "shape" in motion_readback.OBSTACLES["items"]["properties"]
SCHEMA = plugin.TOOLS["motion_keyframe"]["inputSchema"]


def sitting(kit="chair", **more):
    """Somebody steps back to a chair and sits down on it. Raw numbers, only the seat has a name."""
    feet = dict(leftFoot=dict(position=[.12, 0, .36]), rightFoot=dict(position=[-.12, 0, .36]),
                leftHand=dict(space="pelvis", position=[.15, .10, .36]), rightHand=dict(space="pelvis", position=[-.15, .10, .36]))
    return dict(dict(kits=[dict(preset=kit)], frames=60, poses=[
        dict(frame=0, name="stands", support=GROUND, pelvis=dict(position=[0, .99, .30], yawDegrees=0), spine=dict(leanDegrees=2), **feet),
        dict(frame=20, name="bows", support=GROUND, pelvis=dict(position=[0, .78, .14]), spine=dict(leanDegrees=38), **feet),
        dict(frame=36, name="sits", support=[*GROUND, "pelvis@seat"], pelvis=dict(anchor="seat"), spine=dict(leanDegrees=24), **feet),
        dict(frame=54, name="sits up", support=[*GROUND, "pelvis@seat"], pelvis=dict(anchor="seat"), spine=dict(leanDegrees=6), **feet)]), **more)


def fitted(request, spec, **options):
    return fits.Fitted(copy.deepcopy(request), spec, options.pop("own", None), options, lambda text: None)


class CarryTests(unittest.TestCase):
    def test_the_same_kit_changes_nothing(self):
        request = sitting()
        found = fitted(request, dict(preset="chair"))
        self.assertTrue(found.best.fine)
        self.assertEqual((found.changes(), found.scores), ([], [0]))
        for one, two in zip(found.finished()["poses"], request["poses"]):
            for key in ("leftFoot", "rightFoot"):
                np.testing.assert_allclose(one[key]["position"], two[key]["position"], atol=2e-3)

    def elsewhere(self, place, yaw, side):
        """The chair somewhere in a room with a second chair and a bin, and the person who sits down there."""
        request = sitting()
        request["poses"][0].update(head=dict(lookAt=[.2, 1.2, 3.]), shoulders=dict(left=dict(raiseDegrees=6)))
        request.update(kits=[dict(preset="chair"), dict(preset="chair", name="bench", position=[1.5, 0, -.5], yawDegrees=20)],
                       obstacles=[dict(name="bin", boxMin=[1.0, 0, 1.0], boxMax=[1.3, .4, 1.3])])
        if side == "right":
            request = motion_fit.mirror(request)
        request = motion_fit.moved(request, place, yaw)
        request["kits"][0] = dict(preset="chair", position=place, yawDegrees=yaw, side=side)
        return json.loads(json.dumps(request))

    def test_the_same_kit_in_the_same_place_changes_nothing(self):
        """Wherever the thing stands, however it is turned and whichever side is used."""
        for place, yaw, side in (([0, 0, 3.], 0, "left"), ([2., 0, -1.], 70., "left"), ([0, 0, 0], 0, "right"), ([1., 0, 2.], -110., "right")):
            request = self.elsewhere(place, yaw, side)
            before = motion_kit.expand(request)
            for spec in (dict(request["kits"][0]), {k: v for k, v in request["kits"][0].items() if k not in ("position", "yawDegrees")}):
                with self.subTest(place=place, yaw=yaw, side=side, told="position" in spec):
                    found = fitted(request, spec)
                    self.assertTrue(found.best.fine, found.reason())
                    self.assertEqual((found.changes(), found.scores), ([], [0]))
                    after = motion_kit.expand(found.finished())
                    for one, two in zip(before["poses"], after["poses"]):
                        self.assertEqual(one.get("shoulders"), two.get("shoulders"))
                        for key in ("pelvis", "leftFoot", "rightFoot", "leftHand", "rightHand"):
                            np.testing.assert_allclose(one[key]["position"], two[key]["position"], atol=2e-3)
                        if "head" in one:
                            np.testing.assert_allclose(one["head"]["lookAt"], two["head"]["lookAt"], atol=2e-3)
                    solids = [{row["name"]: motion_solids.Solid(row) for row in plain["obstacles"]} for plain in (before, after)]
                    self.assertEqual(list(solids[0]), list(solids[1]))
                    for name in solids[0]:
                        np.testing.assert_allclose(solids[0][name].middle, solids[1][name].middle, atol=2e-3, err_msg=name)

    def test_what_stands_around_goes_along_to_another_place(self):
        """The second chair and the bin keep their places beside the first one, there and on the other side."""
        request = self.elsewhere([0, 0, 3.], 0, "left")
        after = motion_kit.expand(fitted(request, dict(preset="chair", position=[10., 0, 0], side="right"), rounds=0).finished())
        rows = {row["name"]: row for row in after["obstacles"]}
        np.testing.assert_allclose(rows["bin"]["boxMin"], [10.-1.3, 0, 1.0], atol=1e-6)
        bench = motion_kit.Kit(fitted(request, dict(preset="chair", position=[10., 0, 0], side="right"), rounds=0).finished()["kits"][1])
        np.testing.assert_allclose((*bench.at, bench.yaw, bench.sign), (8.5, 0, -.5, -20, -1), atol=1e-6)

    def test_the_other_side_mirrors_everything_that_has_a_side(self):
        request = dict(sitting(), objects=[dict(name="ball", origin=[.3, 1., .2], keys=[dict(frame=0, position=[.3, 1., .2])], flights=[
            dict(startFrame=5, velocity=[1., 2., 0], spinDegreesPerSecond=90, spinAxis=[0, 1, 0])])],
            chains=[dict(name="braid", kind="hair", joint="left-hand", at=[.05, 0, 0], wind=[1, 0, 0])])
        request["poses"][1].update(hit=dict(kind="stop", part="left-hand"), shoulders=dict(left=dict(raiseDegrees=30)))
        seen = motion_fit.mirror(request)
        pose = seen["poses"][1]
        self.assertEqual((pose["hit"]["part"], pose["shoulders"]), ("right-hand", dict(right=dict(raiseDegrees=30))))
        flight, chain = seen["objects"][0]["flights"][0], seen["chains"][0]
        self.assertEqual((flight["velocity"], flight["spinAxis"]), ([-1., 2., 0], [0, -1, 0]))
        self.assertEqual((chain["joint"], chain["at"], chain["wind"]), ("right-hand", [-.05, 0, 0], [-1, 0, 0]))
        self.assertEqual(json.loads(json.dumps(motion_fit.mirror(seen))), json.loads(json.dumps(request)))

    def test_files_for_one_engine_are_not_made_for_every_car(self):
        found = fitted(dict(sitting(), unreal=True, blender=True), dict(preset="chair"), rounds=0)
        self.assertFalse({"unreal", "blender", "glb", "rootMotion"} & found.finished().keys())

    def test_a_higher_seat_takes_the_hips_along_and_the_feet_stay_on_the_floor(self):
        found = fitted(sitting(), dict(preset="chair", measures=dict(seatHeight=.56)), rounds=0)
        rows = motion_kit.expand(found.finished())["poses"]
        heights = [pose["pelvis"]["position"][1] for pose in rows]
        self.assertAlmostEqual(heights[-1], .56+.115, places=3)
        self.assertAlmostEqual(heights[0], .99, delta=.01)
        self.assertTrue(.78 < heights[1] < .90, heights)
        for pose in rows:
            for key in ("leftFoot", "rightFoot"):
                self.assertEqual(pose.get(key, dict(position=[0, 0, 0]))["position"][1], 0)

    def test_raw_numbers_need_to_know_their_kit(self):
        request = sitting()
        for pose in request["poses"][2:]:
            pose["pelvis"] = dict(position=[0, .565, -.02])
        del request["kits"]
        found = fitted(request, dict(preset="chair", measures=dict(seatHeight=.55)), rounds=0, own=dict(preset="chair"))
        self.assertAlmostEqual(motion_kit.expand(found.finished())["poses"][-1]["pelvis"]["position"][1], .665, places=2)

    def test_leg_first_and_sit_first_know_their_cars(self):
        rows, _, = motion_fit.told(dict(example="enter-driver-seat-car"), None, None), None
        self.assertEqual(rows[0][0], "enter-driver-seat-car")
        self.assertGreater(len(rows), 2)
        for kit, name in (("sedan", "enter-driver-seat-car"), ("suv", "enter-driver-seat-car"), ("pickup", "enter-high-car-climb-in")):
            with self.subTest(kit):
                self.assertEqual(motion_fit.by_size(rows, dict(preset=kit))[0][0], name)
        self.assertEqual(len(motion_fit.told(dict(example="enter-driver-seat-car", variants=False), None, None)), 1)

    def test_a_passenger_has_no_wheel(self):
        request = motion_recipes.example("enter-driver-seat-car")["request"]
        scene, notes = motion_kit.Scene(dict(kits=[motion_fit.canonical(dict(preset="sedan", side="right"))])), {}
        fresh = motion_fit.without_missing(copy.deepcopy(request), scene, notes)
        self.assertTrue(any("wheel" in key for key in notes))
        for pose in fresh["poses"]:
            for key in motion_fit.LIMBS:
                self.assertIn(pose.get(key, {}).get("anchor", "seat"), scene.anchors)

    def test_an_angle_that_leans_back_follows_the_back_rest(self):
        request = motion_recipes.example("enter-driver-seat-car")["request"]
        found = fits.Fitted.__new__(fits.Fitted)
        found.spec, found.notes, found.progress = dict(preset="sports"), {}, lambda text: None
        moved, _ = found.carried(copy.deepcopy(request), None, dict(retime=False))
        was, now = (motion_kit.Kit(dict(preset=name)).anchors["seat"]["pitchDegrees"] for name in ("sedan", "sports"))
        tilts = [(a["pelvis"].get("pitchDegrees"), b["pelvis"].get("pitchDegrees")) for a, b in zip(request["poses"], moved.poses) if a.get("pelvis", {}).get("pitchDegrees", 0) < -15]
        self.assertLess(now, was)
        self.assertTrue(tilts and all(b < a for a, b in tilts), tilts)


class RepairTests(unittest.TestCase):
    def step_over(self, height):
        """Somebody lifts the right foot over a bar that is higher than the pose thought."""
        solid = dict(name="bar", boxMin=[-.6, 0, .28], boxMax=[.6, height, .36])
        return dict(kits=[dict(preset="custom", solids=[solid])], frames=50, poses=[
            dict(frame=0, support=GROUND, pelvis=dict(position=[0, .98, 0]), leftFoot=dict(position=[.1, 0, 0]), rightFoot=dict(position=[-.1, 0, 0])),
            dict(frame=22, support=["left-foot@ground"], pelvis=dict(position=[.05, .96, .16]), rightFoot=dict(position=[-.1, .30, .30], pitchDegrees=10)),
            dict(frame=44, support=GROUND, pelvis=dict(position=[0, .93, .34]), leftFoot=dict(position=[.1, 0, 0], pitchDegrees=25), rightFoot=dict(position=[-.1, 0, .62]))])

    def test_a_foot_is_lifted_over_what_is_in_its_way(self):
        found = fitted(self.step_over(.36), dict(preset="custom", solids=[dict(name="bar", boxMin=[-.6, 0, .28], boxMax=[.6, .36, .36])]), rounds=10)
        self.assertGreater(found.scores[0], 5.)
        self.assertTrue(found.best.fine, found.reason())
        self.assertEqual(sorted(found.scores, reverse=True), found.scores)
        # As little as it takes: the ends of the step stay where they were.
        for frame in (0, 44):
            foot = next(pose for pose in found.finished()["poses"] if pose["frame"] == frame)["rightFoot"]["position"]
            np.testing.assert_allclose(foot, [-.1, 0, 0 if not frame else .62], atol=.03)

    def test_what_cannot_be_done_is_said(self):
        wall = dict(preset="custom", solids=[dict(name="bar", boxMin=[-.6, 0, .28], boxMax=[.6, 1.6, .36])])
        found = fitted(self.step_over(1.6), wall, rounds=3)
        self.assertFalse(found.best.fine)
        self.assertRegex(found.reason(), "still goes 0.[0-9]+ m into 'bar' at frame")

    def test_the_guess_for_a_knee_is_what_the_solver_then_does(self):
        look = repairs.Look(motion_kit.expand(sitting()))
        knee = look.joint("LeftShin", 54)
        leg = repairs.TwoBones(look, "left", "leg", 54, knee)
        np.testing.assert_allclose(leg.first, knee, atol=2e-3)
        moved = sitting()
        for pose in moved["poses"]:
            pose["leftFoot"] = dict(position=[.15, 0, .31])
        there = repairs.Look(motion_kit.expand(moved)).joint("LeftShin", 54)
        guess = knee+leg.at(np.zeros(3), np.array([.03, 0, -.05]), 0.)-leg.first
        self.assertGreater(np.linalg.norm(there-knee), .02)
        self.assertLess(np.linalg.norm(guess-there), .015)


class JobTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (self.home / sub).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))

    def test_admission_answers_in_words(self):
        for args, text in ((dict(kits=[dict(preset="suv")]), "exactly one of source, example and request, got none"),
                           (dict(example="enter-car", kits=[dict(preset="suv")]), "No example called 'enter-car'"),
                           (dict(example="enter-driver-seat-car", kits=[dict(preset="suv", measures=dict(roof=1))]), r"kits\[0\]: kits.measures: unknown roof"),
                           (dict(request=dict(poses=[dict(frame=0, feet=1)]), kits=[dict(preset="suv")]), r"request.poses\[0\]: Unknown field feet"),
                           (dict(example="enter-driver-seat-car", kits=[dict(preset="lorry")]), "'lorry' is not one of")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                plugin.call("motion_fit", args)
        self.assertEqual(list((self.home/"jobs").iterdir()), [])
        self.assertTrue(link.capabilities()["capabilities"]["fit"])
        self.assertIn("suv", link.capabilities()["capabilities"]["kits"])

    def test_takes_receipts_and_requests_that_run_again(self):
        args = dict(request=sitting(), kits=[dict(preset="stool", measures=dict(seatHeight=.52)), dict(preset="chair", side="right", position=[1., 0, 2.], yawDegrees=90)])
        validate(args, plugin.TOOLS["motion_fit"]["inputSchema"])
        job = self.home/"jobs"/("a"*32)
        job.mkdir()
        progress, stages = engine.JobProgress(job), []
        def told(stage):
            progress(stage)
            stages.append(plugin.read(job/"status.json"))
        told.ready = progress.ready
        result = json.loads(json.dumps(engine.execute(job, "motion_fit", args, told)))
        # The first take is named in the status while the second one is still being solved.
        self.assertNotIn("ready", stages[0])
        second = [row for row in stages if row["stage"].startswith("kit")][-1]
        self.assertRegex(second["stage"], "kit 2 of 2, chair: .*About [0-9]+ min to go")
        self.assertEqual([(row["take"], row["path"]) for row in second["ready"]], [(1, result["takes"][0]["path"])])
        self.assertEqual((result["count"], [row["take"] for row in result["takes"]]), (2, [1, 2]))
        manifest = link.describe(job, "motion_fit", args, result, {})
        masters = [item for item in manifest["artifacts"] if item["role"] == "master"]
        self.assertEqual([item["path"] for item in masters], [row["path"] for row in result["takes"]])
        self.assertEqual([item["candidate"] for item in masters], [1, 2])
        told = next(check["reason"] for check in manifest["checks"] if check["name"] == "fit_takes")
        self.assertIn(f"How the takes look, 0 to 100: {result['takes'][0]['score']}, {result['takes'][1]['score']}.", told)
        for row in result["takes"]:
            folder = self.home/Path(row["path"]).parent
            saved = plugin.read(folder/"request.json")
            validate(saved["authored"], SCHEMA)
            motion_keys.validate(saved["args"])
            self.assertEqual(row["passed"], fits.verify(folder, row)["passed"])
            # passed is a matter of reach and clearance. How it looks stands in the same row, so that nobody has to open a file for it.
            told = plugin.read(folder/"keys.json")["keys"]["interaction"]
            self.assertEqual((row["score"], row["counts"]), (told["score"], told["counts"]))
            self.assertEqual([(item["kind"], item["severity"], item["frame"], item["text"], item["fix"]) for item in row["worst"]],
                             [(item["kind"], item["severity"], item["frame"], item["text"], item["fix"]) for item in told["worst"][:3]])
            self.assertIn("score", result["read"])
        self.assertIn("reach, contacts and clearance", plugin.TOOLS["motion_fit"]["description"])
        for key, value in (("scoreV2", 1), ("counts", dict(error=9, warning=9, note=9))):
            with self.assertRaisesRegex(ValueError, "disagrees with its takes"):
                fits.verify(self.home/Path(result["takes"][0]["path"]).parent, dict(result["takes"][0], **{key: value}))
        # The second one stands turned in the scene, and so does the person on it.
        data = engine.arrays(self.home/Path(result["takes"][1]["path"]))
        np.testing.assert_allclose(data["root_positions"][-1][[0, 2]], [1.-.02, 2.], atol=.02)
        # A forged table is noticed.
        forged = copy.deepcopy(result)
        forged["takes"][0]["passed"] = not forged["takes"][0]["passed"]
        with self.assertRaisesRegex(ValueError, "disagrees with its takes"):
            link.describe(job, "motion_fit", args, forged, {})
        forged = copy.deepcopy(result)
        forged["takes"][1]["score"] = 100 if forged["takes"][1]["score"] != 100 else 99
        with self.assertRaisesRegex(ValueError, "disagrees with its takes"):
            link.describe(job, "motion_fit", args, forged, {})

    def test_a_kit_without_the_named_place_does_not_stop_the_others(self):
        request = dict(sitting(), kits=[dict(preset="chair", anchors=dict(mark=dict(position=[0, .9, -.6])))])
        request["poses"][3]["leftFoot"] = dict(position=[.12, 0, "mark+.96"])
        job = self.home/"jobs"/("b"*32)
        job.mkdir()
        kits = [dict(preset="chair"), dict(preset="chair", anchors=dict(mark=dict(position=[0, .9, -.6])))]
        result = json.loads(json.dumps(engine.execute(job, "motion_fit", dict(request=request, kits=kits, rounds=1), lambda stage: None)))
        self.assertEqual((result["count"], [row["take"] for row in result["takes"]], len(result["notMade"])), (2, [1], 1))
        self.assertIn("no kit has a place 'mark'", result["notMade"][0]["reason"])
        checks = {row["name"]: row["status"] for row in link.describe(job, "motion_fit", dict(request=request, kits=kits), result, {})["checks"]}
        self.assertEqual(checks["fit_takes"], "inconclusive")
        with self.assertRaisesRegex(ValueError, "no kit has a place 'mark'"):
            fits.fit(self.home/"jobs"/("c"*32), dict(request=request, kits=kits[:1], rounds=1), lambda stage: None)

    def test_hands_a_little_too_deep_can_wait_until_the_body_is_right(self):
        look = repairs.Look(motion_kit.expand(sitting()))
        row = lambda part, deep, **more: dict(more, part=part, obstacle="leaf", depthMetres=deep, peakFrame=9)  # noqa: E731
        look.overlaps = [row("left-hand", .03), row("left-leg", .03), row("right-hand", .06), row("right-hand", .03, through=True)]
        waits = look.patient()
        self.assertEqual([(r["part"], r["depthMetres"]) for r in waits.sunk], [("left-hand", .03)])
        self.assertEqual(len(waits.overlaps), 3)
        self.assertAlmostEqual(look.score-waits.score, 7.)
        self.assertEqual((len(waits.strict().overlaps), waits.strict().sunk, len(look.overlaps)), (4, [], 4))
        # Nothing is waved through: with only the hand left it is not fine yet.
        look.overlaps = [row("left-hand", .03)]
        self.assertTrue(look.patient().fine)
        self.assertFalse(look.patient().strict().fine)

    @unittest.skipUnless(SHAPES, "round limbs against upright boxes are too coarse for the opening of a car")
    def test_the_whole_cycle_on_an_suv_keeps_the_hands_out_of_the_door(self):
        """The take that was published with 2.1.0 had a hand 4 cm in the door in frames 109 to 111, and it passed."""
        import motion_around
        import motion_bench
        found = fitted(motion_recipes.example("car-full-cycle")["request"], dict(preset="suv"))
        self.assertTrue(found.best.fine, found.reason())
        look = repairs.Look(motion_kit.expand(found.finished()))
        stage = motion_around.of_request(look.plain, look.tracks, look.sk)
        self.assertEqual(motion_bench.in_things(stage)["handInDoor"]["framesOver"], 0)
        self.assertEqual(motion_bench.wrists(stage)["framesBeyond"], 0)

    @unittest.skipUnless(SHAPES, "round limbs against upright boxes are too coarse for the opening of a car")
    def test_the_shipped_entry_fits_a_higher_and_a_mirrored_car(self):
        request = motion_recipes.example("enter-driver-seat-car")["request"]
        for spec in (dict(preset="suv"), dict(preset="compact", side="right", steering="right")):
            with self.subTest(spec):
                found = fitted(request, spec, rounds=8)
                self.assertTrue(found.best.fine, found.reason())
                plain = motion_kit.expand(found.finished())
                look = repairs.Look(plain)
                self.assertTrue(look.fine, look.overlaps+look.misses)
                hips, sign = look.xyz[:, 0], -1. if spec.get("side") == "right" else 1.
                kit = motion_kit.Kit(spec)
                self.assertLess(np.linalg.norm(hips[-1]-kit.place(kit.anchors["seat"]["position"])), .03)
                # The same order on every car: inner foot in first, then the hips, the outer foot last.
                feet = {side: repairs.solver.points(look.tracks, compose.skeleton(77), side+"-foot")[:, 0]*sign for side in ("left", "right")}
                inner, outer = ("right", "left") if sign > 0 else ("left", "right")
                first = lambda track: int(np.flatnonzero(track < -.2)[0])  # noqa: E731
                self.assertTrue(first(feet[inner]) < first(hips[:, 0]*sign) < first(feet[outer]))


if __name__ == "__main__":
    unittest.main()
