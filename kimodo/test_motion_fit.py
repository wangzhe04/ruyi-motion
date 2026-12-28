"""One performance on other cars and chairs: what moves along, what is repaired, what is said, and the files of the job."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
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


class WrittenTests(unittest.TestCase):
    """What a repair or a change of pace writes into the request."""

    def test_a_pose_that_a_repair_puts_in_gets_the_change(self):
        for channel, change, read in ((("pelvis", 1), -.07, lambda pose: pose["pelvis"]["position"][1]-1.), (("spine", "leanDegrees"), 9., lambda pose: pose.get("spine", {}).get("leanDegrees", 0.))):
            for frame in (8, 20, 30, 52):
                request = repairs.Request(dict(kits=[dict(preset="sedan")], poses=[dict(frame=f, pelvis=dict(position=[.5, 1., -.3]), spine=dict(leanDegrees=0.)) for f in (0, 60)]))
                request.add(channel, frame, change)
                with self.subTest(channel=channel, frame=frame):
                    self.assertEqual([pose["frame"] for pose in request.poses], [0, frame, 60])
                    self.assertAlmostEqual(read(request.poses[1]), change, places=3)
                    for pose in (request.poses[0], request.poses[2]):
                        self.assertLess(abs(read(pose)), .35*abs(change))

    def test_the_flight_of_a_thing_keeps_to_the_hands_that_throw_and_catch_it(self):
        import motion_throw
        request = dict(frames=101, poses=[dict(frame=f, pelvis=dict(position=[0, 1, 0])) for f in range(0, 101, 20)], objects=[
            dict(name="ball", held=[dict(joint="right-hand", startFrame=0, endFrame=40), dict(joint="left-hand", startFrame=60, endFrame=101)], flights=[dict(startFrame=40, endFrame=60)]),
            dict(name="hat", held=[dict(joint="left-hand", startFrame=0, endFrame=40)], flights=[dict(startFrame=40, endFrame=60, to=[1, 0, 1])]),
            dict(name="cap", held=[dict(joint="left-hand", startFrame=0, endFrame=40)], flights=[dict(startFrame=40)])])
        motion_throw.validate(request, 101)
        for pace in (.8, .93, 1.13, 1.3):
            # A look at the old and the new way: the hips go this much farther in the same frames.
            look = [SimpleNamespace(names=["Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot"], xyz=np.linspace(0, far, 101)[:, None, None]*np.ones((1, 5, 1))*[1., 0., 0.]) for far in (5., 5.*pace)]
            now, told = fits.retimed(request, *look)
            with self.subTest(pace=pace):
                self.assertEqual(told == {}, abs(pace-1) < .1)
                motion_throw.validate(now, now["frames"])
                for thing in now["objects"]:
                    self.assertEqual(thing["flights"][0]["startFrame"], thing["held"][0]["endFrame"], thing["name"])
                self.assertEqual(now["objects"][0]["flights"][0]["endFrame"], now["objects"][0]["held"][1]["startFrame"])


class GripTests(unittest.TestCase):
    """The last thing in the way is the hand of somebody who holds something. It may take hold a little farther along, or turn its elbow."""

    def held(self, car, anchor, **more):
        return repairs.Request(dict(kits=[dict(preset=car)], poses=[dict(frame=f, pelvis=dict(position=[.5, .95, -.3]), leftHand=dict(anchor=anchor, **copy.deepcopy(more))) for f in (0, 10, 20)]))

    def test_a_hand_slides_along_a_thing_and_never_off_it(self):
        for car, anchor, ways in (("sedan", "handle-outside", ["along"]), ("sedan", "pull", ["along"]), ("sedan", "door-edge", ["along"]), ("sedan", "door-panel", [1, 2]), ("sports", "door-edge", [0, 2]),
                                  ("sedan", "release", []), ("sedan", "wheel-left", [])):
            request = self.held(car, anchor)
            kit, row = request.scene.anchors[anchor]
            with self.subTest(car=car, anchor=anchor):
                found = repairs.grasp(request, 10, "leftHand")
                self.assertEqual([name for name, *_ in found], ways)
                solids = [motion_solids.Solid(kit.solid(solid)) for solid in kit.solids if solid.get("object") == row.get("part")]
                near = lambda place: min(abs(solid.distance(np.array(kit.place(place))[None])[0]) for solid in solids)  # noqa: E731
                for name, way, back, on in found:
                    self.assertLessEqual(max(back, on), .12)
                    for far in (-back, on):
                        self.assertLess(abs(near(np.add(row["position"], far*way))-near(row["position"])), .013, name)
        # A raised palm on the top of a door without a frame would float: up is no way there.
        self.assertNotIn(1, [name for name, *_ in repairs.grasp(self.held("sports", "door-edge"), 10, "leftHand")])

    def test_steps_do_not_add_up_beyond_the_room(self):
        request = self.held("sedan", "handle-outside")
        self.assertTrue(repairs.slide_hold(request, "leftHand", "along", 10, .04))
        self.assertEqual([pose["leftHand"]["offset"] for pose in request.poses], [[0, 0, .04]]*3)
        self.assertTrue(repairs.slide_hold(request, "leftHand", "along", 10, .04))
        self.assertFalse(repairs.slide_hold(request, "leftHand", "along", 10, .04))
        self.assertLessEqual(request.poses[0]["leftHand"]["offset"][2], .0501)
        # Hover is the way there and goes along, another place does not.
        request = self.held("sedan", "handle-outside")
        request.poses[0]["leftHand"]["hover"], request.poses[2]["leftHand"] = .08, dict(anchor="pull")
        repairs.slide_hold(request, "leftHand", "along", 10, -.04)
        self.assertEqual([pose["leftHand"].get("offset") for pose in request.poses], [[0, 0, -.04]]*2+[None])

    def regripped(self, faults, request=None, grave=()):
        """Fitted.regripped with a stand-in for the solver. faults: {frame: which (kind, amount) puts it right}, amounts as the hand has them in the end.
        grave: turns of the elbow with which the arm goes into the ribs."""
        request = request or self.held("sedan", "handle-outside")
        for k, extra in enumerate((60, 70, 80)):
            request.poses.append(dict(copy.deepcopy(request.poses[k]), frame=extra))
        solves = []

        def look(request):
            solves.append(copy.deepcopy(request.args))
            rows = []
            for frame, right in faults.items():
                pose = min(request.poses, key=lambda pose: abs(pose["frame"]-frame))["leftHand"]
                now = pose.get("swivelDegrees", 0.) if right and right[0] == "elbow" else pose.get("offset", [0, 0, 0])[2]
                if right is None or abs(now-right[1]) > 1e-6:
                    rows.append(dict(part="left-hand", obstacle="door-leaf", depthMetres=.03, startFrame=frame-2, endFrame=frame+2, peakFrame=frame, moveMetres=[0, .03, 0], at=[0, 0, 0]))
            found = SimpleNamespace(overlaps=rows, misses=[], frames=90, plain=dict(poses=request.poses, contacts=[dict(joint="left-hand", startFrame=0, endFrame=90)]),
                                    grave=lambda: [row for pose in request.poses for row in grave if pose["leftHand"].get("swivelDegrees") == row])
            found.score = sum(4.+100.*row["depthMetres"] for row in rows)
            return found
        fit = object.__new__(fits.Fitted)
        fit.look, fit.progress, fit.tries, fit.scores = look, lambda text: None, 0, []
        best, kept = fit.regripped(look(request), request)
        return best, kept, len(solves)-1, request

    def test_every_moment_keeps_what_helps_it_and_nothing_else_changes(self):
        best, kept, solves, _ = self.regripped({10: ("elbow", -20.)})
        self.assertEqual((best.score, solves), (0, 1))                       # The first try was right and is not solved twice.
        self.assertEqual([pose["leftHand"].get("swivelDegrees") for pose in kept.poses], [-20.]*3+[None]*3)
        best, kept, solves, _ = self.regripped({10: ("elbow", 40.), 70: ("elbow", 20.)})
        self.assertEqual((best.score, solves), (0, 5))
        self.assertEqual([pose["leftHand"].get("swivelDegrees") for pose in kept.poses], [40.]*3+[20.]*3)
        best, kept, solves, request = self.regripped({10: None})
        self.assertGreater(best.score, 0)
        self.assertIs(kept, request)
        self.assertLessEqual(solves, len(repairs.TRIES))
        # What was tried is told like every other change.
        _, kept, _, _ = self.regripped({10: ("elbow", 40.)})
        fit = object.__new__(fits.Fitted)
        fit.request, fit.spec = kept, dict(preset="sedan")
        self.assertEqual(fit.changes(), ["turns the left elbow out by 40 degrees at frame 10"])
        _, kept, _, _ = self.regripped({10: ("hold", .04)})
        fit.request = kept
        self.assertEqual(fit.changes(), ["takes hold with the left hand 0.04 m farther along it at frame 10"])

    def test_a_new_grip_that_fails_the_take_in_another_way_is_none(self):
        best, kept, _, request = self.regripped({10: ("elbow", -20.)}, grave=(-20.,))
        self.assertGreater(best.score, 0)
        self.assertIs(kept, request)

    def test_the_hand_that_holds_is_asked_and_not_the_one_on_its_way(self):
        plain = dict(poses=[], contacts=[dict(joint="left-hand", startFrame=40, endFrame=61)])
        row = lambda part, frame, weight: dict(part=part, frame=frame, weight=weight)  # noqa: E731
        found = [row("left-hand", 36, 9.), row("left-leg", 40, 20.), row("left-hand", 42, 2.), row("left-arm", 46, 3.), row("right-hand", 44, 1.)]
        self.assertEqual({r["part"]: r["frame"] for r in repairs.one_per_hand(found, plain)}, {"left-arm": 46, "right-hand": 44})

    def test_the_pose_with_the_least_room_counts_for_the_whole_hold(self):
        request = self.held("sedan", "door-panel")
        free = {name: (back, on) for name, _, back, on in repairs.grasp(request, 10, "leftHand")}
        request.poses[2]["leftHand"]["offset"] = [0., 0., .10]
        self.assertGreater(free[2][1], .05)
        tight = {name: (back, on) for name, _, back, on in repairs.grasp(request, 10, "leftHand")}
        self.assertLessEqual(tight[2][1], .021)
        repairs.slide_hold(request, "leftHand", 2, 10, .08)
        self.assertAlmostEqual(max(pose["leftHand"].get("offset", [0, 0, 0])[2] for pose in request.poses), .12, delta=.0101)

    def test_a_hand_held_by_numbers_is_not_taken_for_the_one_on_the_handle(self):
        request = self.held("sedan", "handle-outside")
        request.poses.extend(dict(frame=f, leftHand=dict(position=[.9, .8, .4])) for f in (100, 110, 120))
        self.assertEqual(repairs.grasp(request, 110, "leftHand"), [])
        look = SimpleNamespace(plain=dict(poses=[], contacts=[dict(joint="left-hand", startFrame=100, endFrame=121)]))
        problem = dict(part="left-hand", frame=110, span=(108, 112))
        self.assertFalse(repairs.regrip(look, request, problem, "hold", .04))
        self.assertTrue(repairs.regrip(look, request, problem, "elbow", 20.))
        self.assertEqual([pose["leftHand"].get("swivelDegrees") for pose in request.poses], [None]*3+[20.]*3)

    def test_the_report_says_how_far_the_hand_went_and_not_how_far_it_wanted(self):
        request = self.held("sedan", "handle-outside")
        look = SimpleNamespace(plain=dict(poses=[], contacts=[dict(joint="left-hand", startFrame=0, endFrame=21)]))
        self.assertTrue(repairs.regrip(look, request, dict(part="left-hand", frame=10, span=(8, 12)), "hold", .08))
        self.assertEqual(list(request.total.values()), [request.poses[0]["leftHand"]["offset"][2]])
        self.assertLess(request.poses[0]["leftHand"]["offset"][2], .06)


class DraftTests(unittest.TestCase):
    """A draft may be looked at. Nothing that comes out of it may pass for a take."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for name, draft in (("a"*32, True), ("b"*32, False)):
            for folder in (self.home/"jobs"/name, self.home/"jobs"/name/"01"):
                folder.mkdir(parents=True)
                np.savez(folder/"motion.npz", posed_joints=np.zeros((30, 77, 3)))
                plugin.save(folder/"request.json", dict(name="motion_keyframe", args=dict(sitting(), **({"draft": True} if draft else {}))))
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))

    def test_every_tool_that_makes_something_of_a_take_refuses_a_draft(self):
        for name in ("a"*32, "b"*32):
            for path in (f"jobs/{name}/motion.npz", f"jobs/{name}/01/motion.npz"):
                for tool, args in dict(motion_compose=dict(clips=[dict(source="inbox/x.npz"), dict(source=path)]), motion_loop=dict(source=path), motion_perform=dict(source=path), kimodo_convert=dict(source=path, to="glb"),
                                       motion_audition=dict(motions=["inbox/x.npz", path]), motion_keyframe=dict(base=dict(source=path), poses=[dict(frame=0)]), motion_editor_import=dict(source=path, project="p"),
                                       motion_scene=dict(performers=dict(a=dict(source=path), b=dict(poses=[dict(frame=0)]))), kimodo_generate=dict(segments=[], pins=[dict(source=path, type="fullbody", frames=[0])])).items():
                    with self.subTest(tool=tool, path=path):
                        if name[0] == "a":
                            with self.assertRaisesRegex(ValueError, "is a draft: solved once and not checked"):
                                link.refuse_drafts(tool, args, self.home)
                        else:
                            link.refuse_drafts(tool, args, self.home)
                for tool in ("kimodo_review", "motion_analyze", "motion_fit"):
                    link.refuse_drafts(tool, dict(source=path), self.home)

    def test_the_door_is_shut_at_admission(self):
        with patch.object(plugin.subprocess, "Popen") as spawn, self.assertRaisesRegex(ValueError, "is a draft"):
            plugin.call("motion_compose", dict(clips=[dict(source="jobs/"+"a"*32+"/motion.npz")]))
        spawn.assert_not_called()

    def test_a_fit_takes_the_poses_of_a_draft_and_makes_whole_takes(self):
        for args in (dict(source="jobs/"+"a"*32+"/motion.npz"), dict(request=dict(sitting(), draft=True))):
            (_, request, _), = motion_fit.told(args, plugin.read, self.home)
            self.assertNotIn("draft", request)
            self.assertEqual(len(request["poses"]), 4)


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
                           (dict(request=dict(sitting(), wait=1), kits=[dict(preset="chair")]), r"request\.wait.*outer motion_fit"),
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

    def test_a_draft_of_every_kit_is_solved_once_and_not_measured(self):
        args = dict(request=sitting(), kits=[dict(preset="stool", measures=dict(seatHeight=.52)), dict(preset="chair", side="right")], draft=True)
        validate(args, plugin.TOOLS["motion_fit"]["inputSchema"])
        job = self.home/"jobs"/("a"*32)
        job.mkdir()
        with patch.object(motion_keys, "overlaps", side_effect=AssertionError("measured")):
            result = json.loads(json.dumps(engine.execute(job, "motion_fit", args, engine.JobProgress(job))))
        self.assertEqual([(row["verdict"], row["passed"], row["score"], row["rounds"]) for row in result["takes"]], [("draft", False, None, 0)]*2)
        self.assertEqual((result["passed"], result["count"]), (0, 2))
        check = next(check for check in link.describe(job, "motion_fit", args, result, {})["checks"] if check["name"] == "fit_takes")
        self.assertEqual(check["status"], "not_verified")
        for row in result["takes"]:
            saved = plugin.read(self.home/Path(row["path"]).parent/"request.json")
            # The request to go on with is that of the take.
            self.assertTrue(saved["args"]["draft"])
            self.assertNotIn("draft", saved["authored"])
            self.assertFalse(fits.verify(self.home/Path(row["path"]).parent, row)["passed"])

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
