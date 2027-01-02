import json
from pathlib import Path
import re
import unittest
from unittest import mock

import motion_plan
import motion_recipes
import plugin
import runtime_payload
import runtime_payload

GROUND = ["left-foot@ground", "right-foot@ground"]
SEATED = ["pelvis@seat", "left-foot@car", "right-foot@car"]


def pose(frame, name, support, **extra):
    return dict(frame=frame, name=name, support=support, **extra)


def plan(poses, **extra):
    return plugin.call("motion_plan", dict(poses=poses, **extra))


def kinds(report):
    return [row["kind"] for row in report["gaps"]]


CAR = [pose(0, "stand", GROUND, pelvis=[.45, .98, .05]),
       pose(45, "right foot in, head ducked", ["left-foot@ground", "right-foot@car"], pelvis=[.12, .84, -.02]),
       pose(75, "hips on seat", ["pelvis@seat", "left-foot@ground", "right-foot@car"], pelvis=[-.34, .62, -.08]),
       pose(105, "legs in", SEATED, pelvis=[-.5, .6, -.08])]


class PlanTest(unittest.TestCase):
    def test_manual_pose_names_are_labels_only_and_support_is_not_invented(self):
        rows = [dict(frame=0, support=GROUND), dict(frame=12, support=GROUND)]
        before = json.dumps(rows)
        self.assertEqual(plan(rows)["poses"], rows)
        self.assertEqual(json.dumps(rows), before)
        with self.assertRaisesRegex(ValueError, r"poses\[0\].support \(frame 0\).*poses\[2\].support \(frame 42\).*pelvis@seat"):
            plan([dict(frame=0), rows[1], dict(frame=42)])
        with self.assertRaisesRegex(ValueError, r"poses\[19\].support"):
            plan([dict(frame=i) for i in range(20)])
        self.assertEqual(plan([dict(frame=0, way="auto"), dict(frame=17)])["poses"][1], dict(frame=17))

    def setUp(self):
        # What the plan says does not hang on what is installed on this machine.
        self.models = self.enterContext(mock.patch.object(plugin, "ready_models", return_value=["Kimodo-SOMA-RP"]))

    def test_without_a_model_or_with_a_kit_key_poses_make_it_alone(self):
        """Nothing is recommended that this installation cannot do, and no text model touches hands that lie on named places."""
        walk = [pose(0, "stand", GROUND, pelvis=[0, 1, 0]), pose(40, "there", GROUND, pelvis=[0, 1, 1.2])]
        walk[0]["move"] = "walk"
        self.assertIn("kimodo_generate", " ".join(plan(CAR)["method"]["steps"]))
        self.models.return_value = []
        for given in (dict(poses=CAR), dict(poses=walk)):
            method = plugin.call("motion_plan", given)["method"]
            self.assertEqual(method["use"], "keys")
            self.assertNotIn("kimodo_generate", " ".join(method["steps"]))
        self.assertIn("No text model", method["why"])
        self.models.return_value = ["Kimodo-SOMA-RP"]
        method = plan([pose(0, "takes the handle", GROUND, leftHand=dict(anchor="handle-outside")), pose(20, "pulls", GROUND, leftHand=dict(anchor="handle-outside"))],
                      kits=[dict(preset="sedan")])["method"]
        self.assertNotIn("kimodo_generate", " ".join(method["steps"]))
        self.assertIn("motion_fit", " ".join(method["steps"]))

    def test_shipped_examples_are_not_called_too_fast(self):
        """A foot that lifts off, or that comes down from a step begun poses ago, has not changed its place within one gap."""
        for name in motion_recipes.examples():
            example = motion_recipes.example(name)
            if example.get("tool", "motion_keyframe") == "motion_keyframe":
                with self.subTest(name):
                    self.assertFalse([gap for gap in plugin.call("motion_plan", example["request"])["gaps"] if gap["kind"] in ("too_fast", "contact_lead")])
        # From one place to the next, or up and down again, in a tenth of a second is still told.
        hop = plan([pose(0, "a", ["left-foot@ground", "right-foot@ground"]), pose(3, "b", ["left-foot@ground", "right-foot@step"]), pose(20, "c", ["left-foot@ground", "right-foot@step"])])
        self.assertEqual(kinds(hop), ["too_fast"])
        tap = plan([pose(0, "a", GROUND), pose(11, "b", GROUND), pose(12, "up", ["left-foot@ground"], rightFoot=dict(position=[-.1, .2, 0])), pose(15, "down", ["left-foot@ground", "right-foot@step"]), pose(30, "c", ["left-foot@ground", "right-foot@step"])])
        self.assertEqual(kinds(tap), ["too_fast"])
        # A pose that has the hand on its way is part of the reach. One in which it hangs, or is far off, is not.
        for hand, told in ((dict(position=[-.2, 1.1, .2]), []), (dict(position=[-.2, .3, -.5]), ["contact_lead"]), (dict(relax=True), ["contact_lead"])):
            reach = plan([pose(0, "a", GROUND), pose(20, "b", GROUND, rightHand=hand), pose(23, "c", GROUND, contacts=["right-hand@wall"], rightHand=dict(position=[-.2, 1.2, .5]))])
            self.assertEqual(kinds(reach), told, hand)

    def test_a_full_sentence_fits_into_names_and_the_action(self):
        words = "Right foot over the sill, head under the roof edge, left hand still on the door, weight on the left leg"
        report = plan([CAR[0], dict(CAR[1], name=words), *CAR[2:]], types=["interaction"], frames=150, action="Get into the car. "*20)
        self.assertIn("gaps", report)
        told = plan([CAR[0], dict(CAR[1], role="contact", purpose=words), *CAR[2:]], types=["interaction"], frames=150)
        self.assertEqual((told["poses"][1]["role"], told["poses"][1]["purpose"]), ("contact", words))

    def test_first_and_last_pose_alone_are_not_a_plan(self):
        report = plan([CAR[0], CAR[-1]], types=["interaction"], frames=150)
        self.assertFalse(report["ready"])
        self.assertIn("support_jump", kinds(report))
        self.assertIn("long_travel", kinds(report))
        gap = report["gaps"][0]
        self.assertTrue(0 < gap["suggestedFrame"] < 105)
        self.assertIn("motion_plan again", report["next"])

    def test_poses_in_between_complete_it(self):
        report = plan(CAR, types=["interaction", "transition"], frames=150)
        self.assertEqual((report["ready"], report["gaps"]), (True, []))
        self.assertEqual(report["method"]["use"], "hybrid")
        self.assertEqual(report["method"]["objects"], ["car", "seat"])
        self.assertEqual(set(report["accept"]), {"interaction", "transition"})

    def test_order_of_support_matters(self):
        lost = plan([pose(0, "left", ["left-foot@ground"]), pose(20, "right", ["right-foot@ground"])])
        self.assertIn("support_jump", kinds(lost))
        shifted = plan([pose(0, "left", ["left-foot@ground"]), pose(10, "both", GROUND),
                        pose(20, "right", ["right-foot@ground"])])
        self.assertTrue(shifted["ready"])
        # Both hands take a tray together while the feet stand.
        tray = plan([pose(0, "reach", GROUND), pose(20, "hold", [*GROUND, "left-hand@tray", "right-hand@tray"])])
        self.assertNotIn("support_jump", kinds(tray))
        moved = plan([pose(0, "a", ["left-foot@ground"]), pose(20, "b", ["left-foot@step"])])
        self.assertIn("no_support_left", kinds(moved))

    def test_steps_and_flight_are_not_missing_poses(self):
        walk = plan([pose(0, "a", GROUND, pelvis=[0, 1, 0], move="walk"), pose(60, "b", GROUND, pelvis=[0, 1, 2])])
        self.assertTrue(walk["ready"])
        self.assertEqual(walk["method"]["use"], "text")
        jump = plan([pose(0, "crouch", GROUND, pelvis=[0, .6, 0], move="jump"), pose(10, "top", [], pelvis=[0, 1.3, 0]),
                     pose(20, "land", GROUND, pelvis=[0, .7, 0])])
        self.assertTrue(jump["ready"], jump["gaps"])

    def test_a_jump_without_crouch_push_or_landing_gets_a_hint(self):
        def hint(*rows, **more):
            report = plan(list(rows), **more)
            found = [g for g in report["gaps"] if g["kind"] == "stiff_jump"]
            self.assertEqual("burst" in report["read"], bool(found))
            self.assertFalse(any(g["must"] for g in found))
            return " ".join(g["why"]+" "+g["do"] for g in found)
        at = lambda frame, name, y, z=0., support=GROUND, **more: pose(frame, name, support, pelvis=[0, y, z], **more)  # noqa: E731
        air = [dict(startFrame=10, endFrame=22)]
        # The jump that a person called unnatural: lowest at the take-off and at the landing.
        bare = [at(0, "stand", 1.), at(10, "off", .85), at(22, "on", .85, .8), at(34, "up", 1., .8, move="walk"), at(94, "end", 1., 2.8)]
        text = hint(*bare, ballistic=air)
        for words in ("take-off with straight legs", "sinking into the knees", "jump-vertical-land", "topic burst", "pelvis 0.70 m"):
            self.assertIn(words, text)
        self.assertNotIn("a crouch before it", text)
        text = hint(at(0, "stand", 1., move="jump"), at(14, "on", 1., .5), at(40, "end", 1., .5))
        self.assertIn("a crouch before it, sinking", text)
        self.assertIn("hands behind", text)
        # A hand on a rail is not asked to swing.
        text = hint(at(0, "stand", 1., move="jump", contacts=["left-hand@rail"]), at(14, "on", 1., .5), at(40, "end", 1., .5))
        self.assertIn("a crouch before it", text)
        self.assertNotIn("hands", text)
        # The crouch, the push and the sinking are all there, also for a small body on a high floor.
        good = [at(0, "stand", 1.), at(8, "down", .7), at(15, "off", 1.05, .1, move="jump"), at(21, "top", 1.25, .4, []),
                at(27, "on", .95, .7), at(33, "deep", .74, .8), at(50, "end", 1., .8)]
        self.assertEqual(hint(*good), "")
        small = [dict(p, pelvis=[v*.5+(3 if i == 1 else 0) for i, v in enumerate(p["pelvis"])]) for p in good]
        self.assertEqual(hint(*small, characterScale=.5, groundMetres=3.), "")
        self.assertIn("sinking", hint(*small[:5], small[6], characterScale=.5, groundMetres=3.))
        # Names and roles count where no heights are given.
        told = [pose(0, "stand", GROUND), pose(10, "deep crouch", GROUND), pose(17, "push off", GROUND, move="jump"),
                pose(30, "touch down", GROUND), pose(36, "knees absorb it", GROUND)]
        self.assertEqual(hint(*told), "")
        self.assertIn("sinking", hint(*told[:4]))
        # No jump off both feet: leaps, runs, falls, hops, vaults, hands on something, and clips that are edited.
        for name, rows, more in (
                ("leap", [at(0, "a", 1.), at(10, "b", .95, support=["left-foot@ground"], move="jump"), at(24, "c", .95, 1., ["right-foot@ground"])], {}),
                ("run", [at(0, "a", 1., move="run"), at(10, "b", .95, 1., move="jump"), at(24, "c", .95, 2.)], {}),
                ("fall", [at(0, "a", 1., move="fall"), at(20, "b", .9)], {}),
                ("thrown", [at(0, "a", 1., move="jump"), at(20, "b", .2, -1., ["pelvis@ground"])], {}),
                ("hop", [at(0, "a", 1., move="jump"), at(7, "b", 1., .2), at(30, "c", 1., .2)], {}),
                ("vault", [at(0, "a", 1., support=[*GROUND, "left-hand@wall"], move="jump"), at(20, "b", 1., .8)], {}),
                ("mantle", [at(0, "a", 1., move="jump"), at(12, "b", 1.3, .2, ["left-hand@ledge", "right-hand@ledge"])], {}),
                ("base", bare, dict(ballistic=air, base=dict(source="inbox/a.npz")))):
            with self.subTest(name):
                self.assertEqual(hint(*rows, **more), "")
        for recipe in motion_recipes.recipes():
            self.assertNotIn("stiff_jump", kinds(plan(recipe["poses"])), recipe["id"])

    def test_height_turn_and_contact_switch(self):
        report = plan([pose(0, "a", GROUND, pelvis=[0, 1, 0], yawDegrees=0, contacts=["left-hand@outer-handle"]),
                       pose(30, "b", GROUND, pelvis=[0, .5, 0], yawDegrees=90, contacts=["left-hand@inner-handle"])])
        self.assertEqual(set(kinds(report)), {"height_jump", "big_turn", "contact_switch"})

    def test_turns_use_the_short_way_and_full_turns_need_a_middle(self):
        def turn(a, b, **extra):
            return kinds(plan([pose(0, "a", GROUND, yawDegrees=a, **extra), pose(40, "b", GROUND, yawDegrees=b)]))
        self.assertEqual(turn(350, 10), [])
        self.assertEqual(turn(-179, 179), [])
        self.assertEqual(turn(0, 120), ["big_turn"])
        self.assertEqual(turn(0, 360, move="turn"), ["full_turn"])
        self.assertEqual(turn(0, 120, move="turn"), [])

    def test_impossible_speed_is_not_ready(self):
        def go(move, frames, z=0., y=1.):
            return plan([pose(0, "a", GROUND, pelvis=[0, 1, 0], move=move), pose(frames, "b", GROUND, pelvis=[0, y, z])])["ready"]
        self.assertFalse(go("walk", 2, z=50))
        self.assertFalse(go("jump", 10, y=900))
        self.assertTrue(go("walk", 60, z=2.6))
        self.assertTrue(go("run", 30, z=6))

    def test_regrip_kick_and_ride(self):
        def grip(span):
            return plan([pose(0, "a", GROUND, contacts=["left-hand@collar"]),
                         pose(span, "b", GROUND, contacts=["left-hand@sleeve"])])
        self.assertFalse(grip(6)["ready"])
        self.assertTrue(grip(20)["ready"])
        kick = plan([pose(0, "wind up", ["left-foot@ground"], role="anticipation"),
                     pose(8, "heel on door", ["left-foot@ground"], contacts=["right-foot@door"], role="peak"),
                     pose(20, "down", GROUND, role="settle")], types=["burst", "interaction"])
        self.assertTrue(kick["ready"], kick["gaps"])
        bike = ["pelvis@saddle", "left-foot@pedal-left", "right-foot@pedal-right"]
        self.assertTrue(plan([pose(i*20, f"r{i}", bike, pelvis=[0, 1, i*1.5], move="ride") for i in range(4)])["ready"])

    def test_hurried_changes_are_advice_only(self):
        report = plan([pose(0, "a", GROUND), pose(2, "b", GROUND, contacts=["right-hand@cup"])], types=["interaction"])
        self.assertTrue(report["ready"])
        self.assertEqual(kinds(report), ["contact_lead"])

    def test_burst_loop_and_interaction_need_their_beats(self):
        hit = plan([pose(0, "guard", GROUND), pose(20, "punch", GROUND, role="peak")], types=["burst"])
        self.assertEqual(kinds(hit), ["missing_anticipation", "missing_settle"])
        self.assertEqual(kinds(plan([CAR[0], CAR[1]], types=["loop"])), ["open_loop"])
        self.assertIn("missing_contact", kinds(plan([pose(0, "a", GROUND), pose(9, "b", GROUND)], types=["interaction"])))

    def test_the_name_must_agree_with_the_data(self):
        def step(name, support):
            return kinds(plan([pose(0, "站稳", GROUND), pose(15, name, support)]))
        self.assertIn("said_not_done", step("右脚向后撤一步", GROUND))
        self.assertNotIn("said_not_done", step("右脚离地后撤", ["left-foot@ground"]))
        self.assertNotIn("said_not_done", step("左脚蹬地，脚跟抬起", GROUND))
        self.assertNotIn("said_not_done", step("左脚蹬地右脚离地前送", ["left-foot@ground"]))
        held = [pose(0, "握住杯子", GROUND, contacts=["left-hand@cup"])]
        self.assertIn("said_not_done", kinds(plan(held+[pose(15, "左手松开杯子", GROUND, contacts=["left-hand@cup"])])))
        self.assertNotIn("said_not_done", kinds(plan(held+[pose(15, "左手抬起杯子", GROUND, contacts=["left-hand@cup"])])))

    def test_left_and_right_must_agree_with_the_numbers(self):
        def turn(name, yaw):
            return kinds(plan([pose(0, "站稳", GROUND, yawDegrees=0), pose(20, name, GROUND, yawDegrees=yaw)]))
        self.assertIn("wrong_side", turn("身体向左转，看向门", -40))
        self.assertNotIn("wrong_side", turn("身体向左转，看向门", 40))
        self.assertIn("wrong_side", turn("向右后转", 60))
        self.assertNotIn("wrong_side", turn("头向左转，身体不动", -10))
        def shift(name, x, yaw=0, z=0.):
            return kinds(plan([pose(0, "站稳", GROUND, pelvis=[0, 1, 0], yawDegrees=yaw),
                               pose(20, name, GROUND, pelvis=[x, 1, z], yawDegrees=yaw)]))
        self.assertIn("wrong_side", shift("重心移到左脚", -.08))
        self.assertNotIn("wrong_side", shift("重心移到左脚", .08))
        self.assertNotIn("wrong_side", shift("重量压到右腿", 0., yaw=90, z=.08))
        self.assertIn("wrong_side", shift("重量压到右腿", 0., yaw=90, z=-.08))

    def test_the_leg_on_the_side_of_the_door_goes_out_first_and_in_last(self):
        car, seat = ["pelvis@seat", "left-foot@car", "right-foot@car"], dict(pelvis=[-.5, .6, -.1])
        out = pose(60, "站到车外", GROUND, pelvis=[.4, 1, 0], yawDegrees=40)
        def leave(first):
            other = "right" if first == "left" else "left"
            return kinds(plan([pose(0, "坐着", car, yawDegrees=0, **seat),
                               pose(25, "一只脚踩到车外", ["pelvis@seat", f"{first}-foot@ground", f"{other}-foot@car"], pelvis=[-.3, .6, -.1]), out]))
        def enter(first):
            other = "right" if first == "left" else "left"
            return kinds(plan([dict(out, frame=0), pose(25, "一只脚进车", ["pelvis@seat", f"{first}-foot@car", f"{other}-foot@ground"],
                                                        pelvis=[-.3, .6, -.1]), pose(60, "坐好", car, yawDegrees=0, **seat)]))
        self.assertIn("wrong_leg_first", leave("right"))
        self.assertNotIn("wrong_leg_first", leave("left"))
        self.assertIn("wrong_leg_first", enter("left"))
        self.assertNotIn("wrong_leg_first", enter("right"))

    def test_shipped_car_entry_is_right_and_its_mirrored_legs_are_not(self):
        rows = motion_recipes.recipes()
        car = [next(r for r in rows if r["id"] == i) for i in ("enter-driver-seat-car", "exit-driver-seat-car")]
        swap = {"left": "right", "right": "left"}
        for recipe in car:
            self.assertNotIn("wrong_leg_first", kinds(plan(recipe["poses"])))
            poses = [dict(p, support=[swap[s.split("-")[0]]+s[s.index("-"):] if "-foot" in s else s for s in p["support"]])
                     for p in recipe["poses"]]
            self.assertIn("wrong_leg_first", kinds(plan(poses)), recipe["id"])

    def test_every_example_that_is_named_somewhere_is_shipped(self):
        """A variant that is not there would only be noticed when somebody's car needs it."""
        guide = Path(__file__).with_name("guide")
        shipped = {path.stem for path in (guide/"examples").glob("*.json")}
        self.assertEqual(shipped, {Path(name).stem for name in runtime_payload.RUNTIME if name.startswith("guide/examples/")})
        for path in [*guide.glob("*.json"), *(guide/"actions").glob("*.json"), *(guide/"examples").glob("*.json")]:
            text = path.read_text("utf8")
            named = {*(json.loads(text).get("variants", ()) if path.parent.name == "examples" else ()), *re.findall(r'"example"\s*:\s*"([^"]+)"', text)}
            with self.subTest(path.stem):
                self.assertLessEqual(named-{"list"}, shipped)
        for name in ("MOTION_2.md", "MOTION_2_EN.md"):
            text = Path(__file__).with_name(name)
            if text.is_file():
                self.assertLessEqual(set(re.findall(r'"example"\s*:\s*"([^"]+)"', text.read_text("utf8")))-{"list"}, shipped, name)

    def test_poses_that_name_places_are_planned_like_numbers(self):
        for name in ("enter-driver-seat-car", "exit-driver-seat-car", "enter-low-car-sit-first", "exit-low-car-both-feet", "enter-tight-gap", "enter-high-car-climb-in", "exit-high-car-climb-down",
                     "car-full-cycle", "car-full-cycle-low", "car-full-cycle-high"):
            with self.subTest(name):
                request = motion_recipes.example(name)["request"]
                answer = motion_plan.plan({k: v for k, v in request.items() if k != "contacts"})
                self.assertEqual([gap for gap in answer["gaps"] if gap["must"]], [])
                self.assertEqual(answer["read"][:2], ["vehicle", "kits"])

    def test_whole_examples_of_cars_of_every_height_start_with_the_right_leg(self):
        for name in ("enter-low-car-sit-first", "exit-low-car-both-feet", "enter-driver-seat-car", "exit-driver-seat-car", "enter-high-car-climb-in", "exit-high-car-climb-down"):
            request = json.loads((motion_plan.GUIDE / "examples" / (name+".json")).read_text("utf8"))["request"]
            swapped = json.dumps(request["poses"]).replace("left-foot", "@@").replace("right-foot", "left-foot").replace("@@", "right-foot")
            for poses, wrong in ((request["poses"], False), (json.loads(swapped), True)):
                with self.subTest(name, swapped=wrong):
                    self.assertEqual("wrong_leg_first" in kinds(motion_plan.plan(dict(request, poses=poses))), wrong)

    def test_a_leg_may_swing_over_a_saddle(self):
        on = dict(pelvis=[0, 1.45, 0], yawDegrees=0)
        for seat in ("horse", "saddle"):
            feet = ["left-foot@stirrup", "right-foot@stirrup"]
            poses = [pose(0, "站在左侧", GROUND, pelvis=[.6, 1, 0], yawDegrees=-90),
                     pose(20, "左脚踩镫", ["left-foot@stirrup", "right-foot@ground"], pelvis=[.5, 1.1, 0]),
                     pose(60, "坐上", ["pelvis@"+seat, *feet], **on)]
            self.assertNotIn("wrong_leg_first", kinds(plan(poses)))

    def test_a_side_step_that_is_meant_is_no_crab(self):
        def walk(name):
            return kinds(plan([pose(0, name, GROUND, pelvis=[0, 1, 0], yawDegrees=0, move="walk"),
                               pose(60, "b", GROUND, pelvis=[1.5, 1, 0], yawDegrees=0)]))
        self.assertIn("crab_walk", walk("走过去"))
        self.assertNotIn("crab_walk", walk("持枪横移"))

    def test_a_move_on_the_wrong_pose_is_named(self):
        def advice(first, second):
            rows = [pose(0, "stand", GROUND, pelvis=[0, .99, 0], **first), pose(90, "arrive", GROUND, pelvis=[0, .99, 3], **second)]
            return next((g["do"] for g in plan(rows)["gaps"] if g["kind"] == "long_travel"), None)
        self.assertIn("Put move=walk on 'stand', not on 'arrive'", advice({}, dict(move="walk")))
        self.assertIn("Set move", advice({}, {}))
        self.assertIsNone(advice(dict(move="walk"), {}))

    def test_advice_on_move_knows_flights_and_the_way_behind(self):
        def advice(*rows):
            return next(g["do"] for g in plan(list(rows))["gaps"] if g["kind"] == "long_travel")
        # The second pose walks on itself, so it needs its move as well.
        text = advice(pose(0, "start", GROUND, pelvis=[0, 1, 0]), pose(45, "corner", GROUND, pelvis=[0, 1, 1.5], move="walk"),
                      pose(90, "end", GROUND, pelvis=[1.5, 1, 1.5]))
        self.assertIn("Put move=walk on 'start' too", text)
        self.assertNotIn("not on", text)
        # Nobody walks through the air.
        text = advice(pose(0, "take off", [], pelvis=[0, 1, 0]), pose(12, "land", GROUND, pelvis=[0, 1, 1.], move="walk"),
                      pose(70, "end", GROUND, pelvis=[0, 1, 3]))
        self.assertNotIn("move=walk", text)
        self.assertIn("move=jump", text)
        # Both feet may carry at the take-off and at the landing. The ballistic window still says what lies between.
        rows = [pose(0, "stand", GROUND, pelvis=[0, 1, 0]), pose(10, "take off", GROUND, pelvis=[0, .85, 0]),
                pose(22, "land", GROUND, pelvis=[0, .85, .8], move="walk"), pose(80, "end", GROUND, pelvis=[0, 1, 2.8])]
        gap = next(g for g in plan(rows, ballistic=[dict(startFrame=10, endFrame=22)])["gaps"] if g["kind"] == "long_travel")
        self.assertNotIn("move=walk", gap["do"])
        # A runner changes feet in the air. The window says so, and no pose has to be put in between.
        stride = [pose(0, "strike", ["left-foot@ground"], pelvis=[0, .95, 0]), pose(5, "toe off", ["left-foot@ground"], pelvis=[0, 1, .55]), pose(10, "strike", ["right-foot@ground"], pelvis=[0, .95, 1.1])]
        changes = lambda **more: [g for g in plan(stride, **more)["gaps"] if g["kind"] in ("support_jump", "too_fast")]  # noqa: E731
        self.assertTrue(changes())
        self.assertEqual(changes(ballistic=[dict(startFrame=5, endFrame=10)]), [])
        # Nobody reads the base here, so it may well walk by itself.
        gap = next(g for g in plan(rows, base=dict(source="inbox/a.npz"))["gaps"] if g["kind"] == "long_travel")
        self.assertFalse(gap["must"])
        self.assertIn("by itself", gap["do"])
        # What another tool has to refuse does not stop the planner.
        for odd in (None, 3, [None], [dict(startFrame="a")]):
            plan(rows, ballistic=odd)

    def test_getting_up_leaves_no_foot_behind(self):
        def rise(z, height=1.):
            return "limb_left_behind" in kinds(plan([
                pose(0, "lie with the foot planted", ["left-foot@ground", "pelvis@ground"], pelvis=[0, .12, 0]),
                pose(30, "half up", ["left-foot@ground"], pelvis=[0, .5, z/2]),
                pose(60, "up", ["left-foot@ground"], pelvis=[0, height, z])]))
        self.assertFalse(rise(.35))
        self.assertTrue(rise(1.))
        self.assertTrue(rise(.35, 1.6))

    def test_a_stand_that_never_straightens_is_named(self):
        def stand(y, name="站着等", **more):
            return "half_squat" in kinds(plan([pose(i*30, f"{name}{i}", GROUND, pelvis=[0, y, 0]) for i in range(3)], **more))
        self.assertTrue(stand(.95))
        self.assertFalse(stand(.99))
        self.assertFalse(stand(.95, "屈膝准备"))
        # The height it recommends itself for the widest point of a step.
        self.assertFalse(stand(.97))
        self.assertTrue(stand(1.06, characterScale=1.12))
        self.assertFalse(stand(1.11, characterScale=1.12))

    def test_equal_gaps_are_named_except_in_walking_and_loops(self):
        def even(frames, **more):
            return "even_timing" in kinds(plan([pose(f, f"p{f}", GROUND) for f in frames], **more))
        equal, lively = [0, 12, 24, 37, 49, 61, 73], [0, 14, 21, 27, 45, 53, 75]
        self.assertTrue(even(equal))
        self.assertFalse(even(lively))
        self.assertFalse(even(equal[:5]))
        self.assertFalse(even(equal, types=["locomotion"]))
        self.assertTrue(plan([pose(f, f"p{f}", GROUND) for f in equal])["ready"])

    def test_a_walk_planned_step_by_step_is_named(self):
        # An agent planned 16 poses with move=walk, then left move out and placed every foot by hand.
        steps = [pose(i*8, f"step {i}", [("left", "right")[i % 2]+"-foot@ground"], pelvis=[0, .98, .35*i], move="walk") for i in range(8)]
        told = plan(steps+[pose(80, "stands", GROUND, pelvis=[0, 1, 2.6])])
        rows = [g for g in told["gaps"] if g["kind"] == "walk_by_pose"]
        self.assertEqual([r["frames"] for r in rows], [[0, 56]])
        self.assertFalse(rows[0]["must"])
        self.assertIn("Keep `move`", told["next"])
        short = plan([pose(0, "a", GROUND, pelvis=[0, 1, 0], move="walk"), pose(40, "bend", GROUND, pelvis=[0, 1, 1.2], move="walk"),
                      pose(80, "b", GROUND, pelvis=[.6, 1, 2.2])])
        self.assertNotIn("walk_by_pose", kinds(short))
        self.assertNotIn("Keep `move`", plan([pose(0, "a", GROUND), pose(30, "b", GROUND)])["next"])
        stairs = [pose(i*8, f"step {i}", [("left", "right")[i % 2]+f"-foot@step{i}"], pelvis=[0, 1+.17*i, .3*i], move="walk") for i in range(8)]
        self.assertNotIn("walk_by_pose", kinds(plan(stairs)))
        slope = [pose(i*8, f"step {i}", [("left", "right")[i % 2]+"-foot@ground"], pelvis=[0, 1+.17*i, .3*i], move="walk") for i in range(8)]
        self.assertNotIn("walk_by_pose", kinds(plan(slope)))
        child = [pose(i*8, f"step {i}", [("left", "right")[i % 2]+"-foot@ground"], pelvis=[0, .4, .12*i], move="walk") for i in range(5)]
        self.assertIn("walk_by_pose", kinds(plan(child, characterScale=.4)))
        self.assertNotIn("walk_by_pose", kinds(plan(child)))
        march = [pose(i*8, f"step {i}", [("left", "right")[i % 2]+"-foot@ground"], pelvis=[0, 1, 0], move="walk") for i in range(8)]
        self.assertNotIn("walk_by_pose", kinds(plan(march)))

    def test_walking_goes_where_the_body_faces(self):
        def walk(yaw, x, z):
            return kinds(plan([pose(0, "a", GROUND, pelvis=[0, 1, 0], yawDegrees=yaw, move="walk"),
                               pose(60, "b", GROUND, pelvis=[x, 1, z], yawDegrees=yaw)]))
        self.assertIn("crab_walk", walk(0, 1.5, 0))
        self.assertEqual(walk(90, 1.5, 0), [])
        self.assertEqual(walk(0, 0, -1.5), [])

    def test_bad_input_is_refused_with_a_short_reason(self):
        for poses, extra, text in (
                ([pose(5, "a", GROUND), pose(5, "b", GROUND)], {}, "time order"),
                ([pose(0, "a", GROUND), pose(40, "b", GROUND)], dict(frames=30), "below frames"),
                ([pose(0, "a", ["left-hand@cup"], contacts=["left-hand@door"])], {}, "two places")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                plan(poses, **extra)
        for support in (["tail@ground"], ["left-foot@Über"], ["left-foot@ground\n"]):
            with self.subTest(support), self.assertRaises(Exception):
                plan([pose(0, "a", support)])

    def test_an_engine_without_the_guide_still_starts(self):
        from unittest.mock import patch
        self.assertTrue(plugin.rlink.capabilities()["capabilities"]["motionPlan"])
        with patch.object(plugin.rlink, "planner", return_value=False):
            self.assertFalse(plugin.rlink.capabilities()["capabilities"]["motionPlan"])

    def test_schema_errors_name_the_limit(self):
        with self.assertRaisesRegex(ValueError, "actions: has 13 items, at most 12"):
            plugin.call("motion_guide", dict(actions=[f"wave {i}" for i in range(13)]))
        self.assertEqual(plugin.call("motion_guide", dict(topic="burst")), plugin.call("motion_guide", dict(topics=["burst"])))
        with self.assertRaisesRegex(ValueError, r"poses\[0\]: Unknown field feet. Allowed: "):
            plan([dict(pose(0, "a", GROUND), feet=[])])
        self.assertTrue(plan(CAR, characterScale=1.1, objects=[], obstacles=[])["ready"])

    def test_malformed_kits_name_the_field_before_resolving_places(self):
        self.assertIn("kits", str(plan(CAR, kits='[{"preset":"chair"}]')["readAs"]))
        for kits, field in ((["chair"], "kits[0]"),
                            ([{}], "preset"), ([{"preset": "unknown"}], "preset")):
            with self.subTest(kits=kits):
                with self.assertRaises(ValueError) as problem:
                    plan(CAR, kits=kits)
                self.assertIn(field, str(problem.exception))

    def test_read_only_deterministic_and_never_approval(self):
        self.assertEqual(plan(CAR), plan(CAR))
        self.assertTrue(plan(CAR)["readOnly"])
        self.assertIn("never that it will look good", motion_plan.plan.__doc__)

    def test_single_pose_needs_company_unless_additive(self):
        self.assertIn("single_pose", kinds(plan([CAR[0]])))
        self.assertNotIn("single_pose", kinds(plan([CAR[0]], types=["additive"])))

    def test_one_request_serves_the_plan_and_the_take(self):
        jobs = {"idempotencyKey", "priority", "expectedSources", "wait"}
        mine, take = (plugin.TOOLS[name]["inputSchema"]["properties"].keys() for name in ("motion_plan", "motion_keyframe"))
        self.assertEqual(take-mine, jobs)
        for draft in (True, False):
            self.assertTrue(plan([CAR[0]], draft=draft, surface=False)["gaps"])

    def test_guide_ships_and_is_bounded(self):
        from runtime_payload import RUNTIME
        listed = plugin.call("motion_guide", {})["topics"]
        self.assertEqual([row["topic"] for row in listed], list(motion_plan.TOPICS))
        self.assertEqual({"guide/"+t+".json" for t in motion_plan.TOPICS},
                         {n for n in RUNTIME if n.startswith("guide/") and n.count("/") == 1})
        self.assertEqual({p.stem for p in motion_plan.GUIDE.glob('*.json')}, set(motion_plan.TOPICS))
        for topic in motion_plan.TOPICS:
            row = plugin.call("motion_guide", dict(topics=[topic]))["topics"][0]
            with self.subTest(topic):
                self.assertEqual(set(row), {"topic", "title", "when", "entries"})
                self.assertEqual(row["topic"], topic)
                # Three pages come in one answer. Ruyi shows an agent at least 24,000 characters of it.
                self.assertTrue(8 <= len(row["entries"]) <= 40)
                self.assertLess(len(json.dumps(row, ensure_ascii=False)), 7500)
                self.assertTrue(all({"id", "do", "check"} <= set(e) for e in row["entries"]))
                self.assertNotRegex(str(row), r"bpy|kit\.|shot_pass|\.blend|https?:")

    def test_a_long_wish_list_gets_the_first_answers_and_the_rest_by_name(self):
        asked = ["timing", "contact", "joints", "review", "props"]
        found = plugin.call("motion_guide", dict(topics=asked))
        self.assertEqual(([row["topic"] for row in found["topics"]], found["notAnswered"]), (asked[:3], asked[3:]))
        found = plugin.call("motion_guide", dict(topics=asked[:4], actions=["sit down on a chair", "kick", "wave"]))
        self.assertEqual((found["notAnswered"], found["notAnsweredTopics"], len(found["topics"])), (["wave"], ["review"], 3))
        self.assertNotIn("notAnswered", plugin.call("motion_guide", dict(topics=asked[:3], actions=["kick"])))

    def test_plan_names_topics_to_read(self):
        self.assertEqual(plan(CAR, types=["interaction"])["read"], ["vehicle", "keyframing", "contact"])
        hit = plan([pose(0, "guard", GROUND), pose(20, "punch", GROUND, role="peak")], types=["burst"])
        self.assertEqual(hit["read"][0], "burst")

    def test_read_uses_the_scene_before_action_words(self):
        still = [pose(0, "a", GROUND), pose(30, "b", GROUND)]
        for topic, request in (
                ("terrain-sense", dict(poses=[still[0], pose(30, "b", ["right-foot@step2"])])),
                ("terrain-sense", dict(poses=[dict(still[0], pelvis=[0, 1, 0]), dict(still[1], pelvis=[0, 1.7, 0])])),
                ("load-sense", dict(objects=[dict(name="prop", held=[dict(joint="left-hand")])])),
                ("social-sense", dict(types=["multi"])), ("impact-sense", dict(poses=[still[0], dict(still[1], hit={})])),
                ("home-sense", dict(objects=[dict(name="chair")])), ("props", dict(contacts=[dict(object="drawer")])),
                ("vehicle", dict(kits=[dict(preset="pickup")]))):
            with self.subTest(request):
                read = motion_plan.plan(dict(poses=still, action="dance and talk") | request)["read"]
                self.assertEqual(len(set(read)), 3)
                self.assertIn(topic, read)

    def test_vehicle_door_and_explicit_timing_topics(self):
        pickup = motion_recipes.example("exit-high-car-climb-down")["request"]
        for extra, topic in (({}, "terrain-sense"), (dict(tempo=dict(bpm=120)), "music"),
                             (dict(speech=dict(words=[dict(text="go", startMs=0, endMs=200)])), "speech")):
            with self.subTest(topic):
                read = motion_plan.plan(pickup | extra)["read"]
                self.assertIn(topic, read)
                self.assertIn("vehicle", read)
                self.assertNotIn("home-sense", read)
        self.assertIn("home-sense", plan([pose(0, "a", GROUND), pose(30, "b", GROUND)],
                                         objects=[dict(name="door")])["read"])

    def test_high_cab_leads_with_the_foot_by_the_door(self):
        entries = motion_plan.guide(dict(topics=["vehicle"]))["topics"][0]["entries"]
        cab = next(e for e in entries if e["id"] == "high-cab-like-a-ladder")
        self.assertIn("从左门下先左脚，从右门下先右脚", cab["do"])

    def test_unmatched_actions_leave_the_choice_to_the_caller(self):
        actions = """从卡车上下来，然后关上车门
端着一托盘咖啡从厨房走到客厅放下
从浴缸里站起来跨出去
坐到高脚凳上
下班回家，在门口脱鞋
抱着熟睡的孩子，用钥匙开门
在公交车上站着抓扶手，车突然刹车
走下人行道过马路，先左右看看
踢足球射门
投篮以后落地
从马背上下来
蹲下摸一只狗
两个人一起抬沙发上楼梯
老人拄拐杖从椅子上慢慢站起来
小孩开心得蹦蹦跳跳
看到蜘蛛吓得往后退
放下手机，回到刚才瘦腿交叉靠墙的姿势
坐在长椅上无聊地等车
雨中撑伞，跳过一个水坑
在冰面上小心地走
get out of the back seat of a taxi with a suitcase
climb down from a tall tractor cab
mop the floor
take a heavy bag of groceries out of the car trunk
step onto a moving escalator
walk a dog that suddenly pulls on the leash
serve in tennis
get into a kayak from a dock
a mother lifts a baby out of a crib
an old man slowly picks up a fallen newspaper
a child reaches for a jar on a high shelf
two friends high five
cheer and jump when the team scores
freeze in fear hearing footsteps behind
after shooting return to the guard stance
sit still and wait in a hospital corridor
carry a tray down narrow stairs
climb out of a swimming pool
put a sleeping child into a car seat
open an umbrella while walking out of a door""".splitlines()
        self.assertEqual(len(actions), 40)
        actions += ["下车后走进大楼", "climb down the ladder on the wall", "sit down on a chair beside the bed",
                    "pick up a coin from a box", "pull the door open, step out and close it", "推开玻璃门", "爬下卡车的梯子",
                    "close a drawer", "get into a supercar", "get in and out of the car"]
        examples = motion_recipes.examples()
        self.assertEqual((len(motion_recipes.recipes()), len(examples)), (94, 37))
        self.assertIn("ankle-wrap", examples)
        rows = motion_recipes.recipes() + [motion_recipes.example(n) for n in examples]
        poses = [pose(i, str(i), GROUND) for i in (0, 42, 90, 119)]
        for action in actions:
            with self.subTest(action):
                answer = motion_plan.guide(dict(actions=[action]))
                self.assertEqual(answer["recipes"], [])
                self.assertNotIn("examples", answer)
                self.assertEqual([e["id"] for e in answer["advice"]], ["end-first"])
                self.assertLess(len(json.dumps(answer, ensure_ascii=False)), 4900)
                self.assertLess(list(answer).index("available"), list(answer).index("recipes"))
                items = [i.split(" ", 1) for line in answer["available"] for i in line.split("：", 1)[1].split(" · ")]
                self.assertCountEqual([name for name, title in items], {r["id"] for r in rows})
                self.assertCountEqual([name for name, title in items if title.endswith("*")], examples)
                titles = dict(items)
                for row in rows:
                    self.assertIn(row["title"], titles[row["id"]])
                report = motion_plan.plan(dict(poses=poses, frames=120, action=action))
                self.assertEqual(report["recipes"], [])
                self.assertIn("no recipe chosen", report["recipeHint"])
                self.assertIn("motion_guide", report["recipeHint"])
                self.assertNotIn("short_time", kinds(report))

    def test_sentence_aliases_keep_their_timing_warnings(self):
        for action, name, frames in (("一个人走到餐椅前坐下", "sit-down-on-chair", 165),
                                     ("把箱子搬到齐胸高的架子上", "lift-heavy-box-to-shelf", 258),
                                     ("把箱子搬上架子", "lift-heavy-box-to-shelf", 258)):
            with self.subTest(action):
                row = motion_recipes.find(name)[0]
                quick = [dict(p, frame=round(p["frame"]*.4)) for p in row["poses"]]
                report = plan(quick, frames=quick[-1]["frame"]+1, action=action)
                self.assertIn("short_time", kinds(report))
                self.assertEqual(report["recipes"], [dict(id=name, title=row["title"], frames=frames)])
                self.assertEqual(motion_plan.guide(dict(actions=[action]))["recipes"], [row])

    def test_stairs_timing_needs_the_round_trip(self):
        row = motion_recipes.find("stairs-up-and-down")[0]
        down = [dict(p, frame=p["frame"]-132) for p in row["poses"] if p["frame"] >= 132]
        for action in ("walk down stairs", "下楼梯", "walk up stairs", "上楼梯", "climb stairs"):
            with self.subTest(action):
                report = plan(down, frames=80, action=action)
                self.assertNotIn("short_time", kinds(report))
                self.assertEqual(report["recipes"], [])
        self.assertIn("short_time", kinds(plan(down, frames=80, action="上下楼")))

    def test_recipe_follow_up_uses_the_optional_example_field(self):
        answer = motion_plan.guide(dict(actions=["handshake", "sit-down-on-chair"]))
        linked, standalone = answer["recipes"]
        self.assertIn("`example` field", answer["use"])
        self.assertIn("adapt the poses", answer["use"])
        self.assertNotIn("example=id", answer["use"])
        self.assertNotIn("example", standalone)
        self.assertEqual(motion_plan.guide(dict(example=linked["example"]))["example"]["id"], "handshake-pass-cup")
        with self.assertRaisesRegex(ValueError, '"example":"handshake-pass-cup"'):
            motion_plan.guide(dict(example="handshake"))

    def test_large_action_answers_keep_follow_up_names(self):
        for names in (["ride-together"], ["ride-together", "car-full-cycle-low"], ["car-full-cycle", "read-bad-news"]):
            with self.subTest(names):
                answer = motion_plan.guide(dict(actions=names))
                self.assertLessEqual(len(json.dumps(answer, ensure_ascii=False)), 24000)
                self.assertEqual(answer["exampleRefs"], names)
                for name in answer["exampleRefs"]:
                    self.assertIn("request", motion_plan.guide(dict(example=name))["example"])
        topics = ["timing", "video", "vehicle", "contact"]
        answer = motion_plan.guide(dict(actions=["exit-driver-seat-car", "climb-through-window", "x"*600], topics=topics))
        self.assertLessEqual(len(json.dumps(answer, ensure_ascii=False)), 24000)
        self.assertEqual([t["topic"] for t in answer["topics"]] + answer["notAnsweredTopics"], topics)
        self.assertEqual(answer["notAnswered"], ["x"*600])
        escaped = [str(i) + "\x01"*599 for i in range(10)]
        answer = motion_plan.guide(dict(actions=["handshake", "ride-together", *escaped]))
        self.assertLessEqual(len(json.dumps(answer, ensure_ascii=False)), 24000)
        self.assertEqual(answer["notAnsweredCount"], len(escaped))
        self.assertEqual(answer["recipes"][0]["id"], "handshake")
        self.assertEqual(answer["exampleRefs"], ["ride-together"])

    def test_an_action_without_an_example_names_the_nearest_one(self):
        rows = {row["id"]: row for row in motion_recipes.recipes()}
        for name, near in motion_recipes._NEAREST.items():
            with self.subTest(name):
                self.assertNotIn("example", rows[name])
                self.assertIn(near, motion_recipes.examples())
                answer = motion_plan.guide(dict(actions=[name]))
                self.assertEqual(answer["nearestExample"], {name: near})
                self.assertIn("nearestExample", answer["use"])
                self.assertLessEqual(len(json.dumps(answer, ensure_ascii=False)), 24000)
                with self.assertRaisesRegex(ValueError, f"The nearest example is {near}\\."):
                    motion_recipes.example(name)
        for name in ("lift-heavy-box-to-shelf", "cup-pick-drink-return", "walk-loop"):
            answer = motion_plan.guide(dict(actions=[name]))
            self.assertNotIn("nearestExample", answer)
            self.assertEqual(answer["recipes"][0].get("example"), None if name == "walk-loop" else name)

    def test_explicit_choices_and_cycle_duration(self):
        for row in motion_recipes.recipes():
            for label in (row["id"], row["title"], *row["aliases"]):
                self.assertEqual(motion_plan.guide(dict(actions=[label]))["recipes"], [row], label)
        for name in motion_recipes.examples():
            whole = motion_recipes.example(name)
            self.assertEqual(motion_plan.guide(dict(example=name))["example"], whole)
            for label in (name, whole["title"]):
                answer = motion_plan.guide(dict(actions=[label]))
                self.assertNotIn("available", answer)
                if answer["recipes"]:
                    self.assertEqual(answer["recipes"][0]["example"], name)
                elif "exampleRefs" in answer:
                    self.assertEqual(answer["exampleRefs"], [name])
                    self.assertGreater(len(json.dumps(whole, ensure_ascii=False)), 24000)
                else:
                    self.assertEqual(answer["examples"], {name: whole})
        mixed = motion_plan.guide(dict(actions=["get in and out of the car", "enter-driver-seat-car"]))
        self.assertIn("car-full-cycle ", " ".join(mixed["available"]))
        self.assertEqual([r["id"] for r in mixed["recipes"]], ["enter-driver-seat-car"])
        self.assertLess(len(json.dumps(mixed, ensure_ascii=False)), 9240)
        entry = motion_recipes.example("enter-driver-seat-car")
        both = motion_plan.guide(dict(actions=[entry["title"], entry["id"]]))
        self.assertEqual(both["examples"][entry["id"]], entry)
        self.assertEqual(both["recipes"], mixed["recipes"])
        exits = ["exit-high-car-climb-down", "exit-low-car-both-feet"]
        self.assertEqual(list(motion_plan.guide(dict(actions=exits))["examples"]), exits)
        poses = [pose(i, str(i), GROUND) for i in (0, 42, 90, 119)]
        for action in ("car-full-cycle", motion_recipes.example("car-full-cycle")["title"]):
            report = plan(poses, frames=120, action=action)
            self.assertEqual(report["recipes"][0]["frames"], 462)
            self.assertEqual(kinds(report), ["short_time"])
            self.assertIn(report["recipes"][0]["title"], report["gaps"][0]["why"])
            self.assertNotIn("short_time", kinds(plan(poses, frames=278, action=action)))

    def test_short_advice_uses_facts_only(self):
        facts = dict(kits=[dict(preset="drawer")], contacts=[dict(object="drawer")], frames=90, support=GROUND)
        for action in ("close a drawer", "push the door open"):
            answer = plugin.call("motion_guide", dict(actions=[action], **facts))
            self.assertLess(len(json.dumps(answer, ensure_ascii=False)), 4900)
            self.assertEqual([e["id"] for e in answer["advice"]], ["end-first", "material-feedback", "pin-then-move-body"])
            self.assertIn("抽屉沿轨道", answer["advice"][1]["do"])
            self.assertIn("0.30", " ".join(answer["available"]))

    def test_hands_and_feet_cannot_stay_behind(self):
        def rung(i, hand):
            return pose(i*20, f"p{i}", [f"left-foot@rung{i+1}", f"right-foot@rung{i+1}", hand], pelvis=[0, 1+.3*i, 0])
        stuck = plan([rung(i, "left-hand@ladder") for i in range(5)])
        self.assertIn("limb_left_behind", kinds(stuck))
        moved = plan([rung(i, f"left-hand@rung{i+5}") for i in range(5)])
        self.assertNotIn("limb_left_behind", kinds(moved))
        glide = plan([pose(i*20, f"g{i}", GROUND, pelvis=[0, 1, .4*i]) for i in range(5)])
        self.assertIn("limb_left_behind", kinds(glide))
        walk = plan([pose(i*20, f"w{i}", GROUND, pelvis=[0, 1, .4*i], move="walk") for i in range(5)])
        self.assertEqual(kinds(walk), [])

    def test_recipe_gives_time_and_poses(self):
        row = plugin.call("motion_guide", dict(actions=["坐到椅子上"]))
        self.assertEqual(row["recipes"][0]["id"], "sit-down-on-chair")
        self.assertNotIn("available", row)
        quick = [dict(p, frame=round(p["frame"]*.4)) for p in row["recipes"][0]["poses"]]
        for action in ("坐到椅子上", "sit-down-on-chair", row["recipes"][0]["title"]):
            report = plan(quick, frames=quick[-1]["frame"]+1, action=action)
            self.assertIn("short_time", kinds(report))
            self.assertEqual(report["recipes"][0]["id"], "sit-down-on-chair")

    def test_checked_plan_goes_straight_into_key_pose_authoring(self):
        import motion_keys
        from jsonschema import validate
        for row in [dict(frames=150, poses=CAR), *motion_recipes.recipes()]:
            with self.subTest(row.get("id", "car")):
                args = dict(frames=row["frames"], poses=plan(row["poses"], frames=row["frames"])["poses"])
                validate(args, plugin.TOOLS["motion_keyframe"]["inputSchema"])
                motion_keys.validate(args)

    def test_one_pose_list_serves_both_tools(self):
        import motion_keys
        from jsonschema import validate
        foot = dict(position=[.1, 0, .2], yawDegrees=5)
        poses = [pose(0, "a", GROUND, pelvis=dict(position=[0, 1, 0], yawDegrees=10, rollDegrees=2), leftFoot=foot,
                      contacts=["left-hand@door"], spine=dict(leanDegrees=5)),
                 pose(20, "b", GROUND, pelvis=[0, 1, .1], yawDegrees=12, contacts=["left-hand@door"]),
                 pose(40, "c", GROUND, pelvis=[0, 1, .1], head=dict(yawDegrees=20))]
        report = plan(poses)
        self.assertTrue(report["ready"], report["gaps"])
        self.assertEqual(report["poses"][0]["leftFoot"], foot)
        self.assertEqual(report["poses"][0]["pelvis"], dict(position=[0, 1, 0], yawDegrees=10, rollDegrees=2))
        self.assertEqual(report["poses"][1]["pelvis"], dict(position=[0, 1, .1], yawDegrees=12))
        self.assertEqual(report["contacts"], [dict(joint="left-hand", object="door", startFrame=0, endFrame=21)])
        self.assertIn("big_turn", kinds(plan([dict(poses[0]), pose(20, "b", GROUND, pelvis=dict(
            position=[0, 1, 0], yawDegrees=120))])))
        args = dict(poses=report["poses"], contacts=report["contacts"],
                    objects=[dict(name="door", origin=[1, 0, 0], keys=[dict(frame=0, degrees=0)])])
        validate(args, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        motion_keys.validate(args)

    def test_every_shipped_recipe_is_complete(self):
        for row in motion_recipes.recipes():
            with self.subTest(row["id"]):
                self.assertEqual(motion_recipes.check(row), [])
                self.assertIn(row["id"], [r["id"] for r in motion_recipes.find(row["title"], 3)])


if __name__ == "__main__":
    unittest.main()
