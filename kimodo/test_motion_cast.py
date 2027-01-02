"""Several performers in one scene: contacts between them, blows, things that change hands, finished takes, joins and receipts."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import ValidationError, validate
from scipy.spatial.transform import Rotation

import compose
import engine
import motion_cast as cast
import motion_cast_body as body
import motion_cast_check as check
import motion_cast_files as files
import motion_cast_picture as picture
import motion_cast_solve as cast_solve
import motion_hyperlink as link
import motion_keys
import motion_keys_solve as solver
import motion_react
import motion_rules
import plugin
from motion_editor import source_manifest

SK = compose.skeleton(77)
NAMES = list(SK.bone_order_names)
FLOOR = ["left-foot@ground", "right-foot@ground"]
SCHEMA = Path(__file__).resolve().parents[1]/"docs/ruyi-hyperlink-v1.schema.json"


def pose(frame, **more):
    return dict(frame=frame, name=f"pose {frame}", support=FLOOR, **more)


def pair(first=(), second=(), *, apart=.84, frames=61, **more):
    """Two people who face each other and stand, with a few poses of their own."""
    last = [pose(frames-1)]
    return dict(frames=frames, performers=dict(
        a=dict(place=dict(position=[0, 0, -apart/2]), poses=[*(first or [pose(0)]), *last]),
        b=dict(place=dict(position=[0, 0, apart/2], yawDegrees=180), poses=[*(second or [pose(0)]), *last])), **more)


def touch(who, on, a, b, **more):
    return dict(who=who, on=on, startFrame=a, endFrame=b, **more)


def checked(args):
    """The request as plugin.call takes it."""
    validate(args, cast.FULL)
    args = cast.prepared(plugin.typed_arguments(args, cast.FULL))
    cast.validate(args)
    return args


def quiet(args):
    """Bodies that do nothing but what is written, for tests that compare two scenes to the bit."""
    return dict(args, performers={name: dict(spec, layers=dict(alive=0), face=False) for name, spec in args["performers"].items()})


def play(args):
    stage = cast_solve.Stage(checked(args))
    stage.left = stage.play()
    return stage


class RequestTests(unittest.TestCase):
    def test_scene_sheet_refuses_frames_before_the_film(self):
        scene = dict(frames=40, touches=[])
        self.assertEqual(picture.wanted(dict(frames=[39, 40, 42]), scene)[2], [39])
        with self.assertRaisesRegex(ValueError, "Frame 0 .*frames 15 to 29"):
            picture.wanted(dict(start=.5, seconds=.5, frames=[0]), scene)
        self.assertEqual(picture.wanted(dict(fps=60, frames=[39]), scene)[1][-1], 39)

    def test_stills_alone_may_show_any_frame_of_the_scene(self):
        """Nothing is filmed, so no film decides which frames there are."""
        for count, frame in ((63, 62), (603, 592)):
            scene = dict(frames=count, touches=[])
            self.assertEqual(picture.wanted(dict(film=False, fps=24, frames=[frame]), scene)[2], [frame])
            self.assertEqual(picture.wanted(dict(film=False, frames=[count]), scene)[2], [count-1])
        with self.assertRaises(ValueError):
            picture.wanted(dict(film=False, start=0, seconds=1, frames=[62]), dict(frames=63, touches=[]))

    def refuse(self, text, args):
        with self.assertRaisesRegex(ValueError, text):
            checked(args)

    def test_errors_name_the_place_and_say_what_to_write(self):
        good = pair(touches=[touch("a.right-hand", "b.right-hand", 20, 40)])
        checked(good)

        def edit(path, value):
            args, spot = copy.deepcopy(good), None
            spot = args
            for key in path[:-1]:
                spot = spot[key]
            spot[path[-1]] = value
            return args
        for path, value, text in (
                (("touches", 0, "on"), "c.right-hand", "there is no performer 'c'. Performers: a, b"),
                (("touches", 0, "on"), "b.righthand", "A body has these places: right-hand"),
                (("touches", 0, "on"), "b.nostril", "A body has these places: head, forehead, .*left-hand.* The same with right-"),
                (("touches", 0, "on"), "right-hand", "touches\\[0\\].on is 'right-hand', |as: take|Things: none"),
                (("touches", 0, "on"), "a.left-shoulder", "which is this performer itself"),
                (("touches", 0, "endFrame"), 21, "needs endFrame at least 2 after"),
                (("touches", 0, "endFrame"), 90, "the largest allowed value is 61"),
                (("touches", 0, "as"), "clasp", None), (("touches", 0, "as"), "grip", "grips 'b.right-hand'"),
                (("performers", "a", "poses", 0, "rightHand"), dict(space="b.nose", position=[0, 0, 0]), "performers.a.poses\\[0\\].rightHand.space is 'b.nose'"),
                (("performers", "a", "poses", 0, "head"), dict(lookAt="cup"), "Name a place on a partner \\(b.head\\)"),
                (("performers", "a", "poses", 0, "pelvis"), dict(space="b.chest"), "needs position"),
                (("performers", "a", "startFrame"), 3, "belong to source"),
                (("performers", "b"), dict(), "needs poses, or source")):
            with self.subTest(path=path, value=value):
                checked(edit(path, value)) if text is None else self.refuse(text, edit(path, value))
        with self.assertRaisesRegex(ValueError, "performers.a.poses\\[1\\].frame is 0"):
            checked(edit(("performers", "a", "poses"), [pose(0), pose(0)]))
        self.refuse("One performer alone", dict(performers=dict(a=dict(poses=[pose(0), pose(9)]))))
        self.refuse("take a place at frame 30|has a place at frame 30, but touches\\[0\\]", edit(
            ("performers", "a", "poses"), [pose(0), pose(30, rightHand=dict(position=[0, 1, .3])), pose(60)]))
        both = pair(touches=[touch("a.right-hand", "b.right-forearm", 20, 40), touch("b.right-hand", "a.right-forearm", 22, 40)])
        self.refuse("Write one touch instead: \\{who: a.right-hand, on: b.right-hand, as: clasp\\}", both)

    def test_a_scene_that_is_too_long_is_told_how_to_make_it_in_parts(self):
        recipe = ("0 to 1500, 1488 to 2988 and 2976 to the end.*names its frames.*same names, places and objects.*12 frames.*everybody stands calm, no touch begins or ends.*"
                  "motion_compose, blendFrames 12 and expectedFrames, the length you planned, at most 3600.")
        # A caller meets the contract first, which only knows that a number is too large.
        for more in (dict(frames=2000), dict(performers=pair([pose(0), pose(1600)])["performers"]), dict(touches=[touch("a.right-hand", "b.right-hand", 1490, 1510)])):
            with self.subTest(list(more)), self.assertRaisesRegex(ValueError, "greater than the maximum of 1(499|500)\\. .*"+recipe):
                plugin.call("motion_scene", dict(pair(), **more))
        # Frames that are not written as numbers get past it, to the check of the scene itself.
        args = pair()
        del args["frames"]
        for spec in args["performers"].values():
            spec["poses"][-1]["frame"] = 1600
        with self.assertRaisesRegex(ValueError, "at most 1500 frames, the last pose is at 1600\\. .*"+recipe):
            cast.validate(args)
        with patch.object(plugin, "submit", return_value=dict(state="running")):
            answer = plugin.call("motion_scene", dict(pair(), characterScale=9000))
        self.assertIn("characterScale", answer["readAs"][0])
        self.assertNotIn("motion_compose", answer["readAs"][0])

    def test_two_performers_cannot_begin_in_one_place(self):
        alone = dict(poses=[pose(0), pose(29)])
        self.refuse("b begins in the same place as a. Give one of them a place, for example performers.b.place \\{position: \\[0, 0, 0.9\\], yawDegrees: 180\\}", dict(performers=dict(a=alone, b=alone)))
        self.refuse("b begins in the same place as a", dict(performers=dict(a=alone, b=dict(alone, place=dict(position=[.02, 0, 0])))))
        self.refuse("b begins in the same place as a", dict(performers=dict(a=dict(source="inbox/x.npz"), b=dict(source="inbox/x.npz"))))
        checked(dict(performers=dict(a=alone, b=dict(alone, place=dict(position=[.5, 0, 0])))))
        # Somebody who sits on the shoulders of the other one is above, and somebody who is carried is where the partner is.
        checked(dict(performers=dict(a=alone, b=dict(poses=[dict(frame=f, support=[], pelvis=dict(position=[0, 1.6, 0])) for f in (0, 29)]))))
        checked(dict(performers=dict(a=alone, b=dict(poses=[dict(frame=f, support=[], pelvis=dict(space="a.chest", position=[0, -.2, -.26])) for f in (0, 29)]))))

    def test_a_thing_changes_hands_only_where_its_holds_say_so(self):
        args = pair(objects=[dict(name="cup", origin=[0, 1.1, 0], held=[dict(joint="a.left-hand", startFrame=0, endFrame=30), dict(joint="b.left-hand", startFrame=30, endFrame=61)])],
                    touches=[touch("b.left-hand", "cup", 24, 36)])
        checked(args)
        late = copy.deepcopy(args)
        late["objects"][0]["held"][1]["startFrame"] = 33
        self.refuse("ends at 30 and that of b.left-hand begins at 33. Write the same frame", late)
        alone = copy.deepcopy(args)
        alone["objects"][0]["held"].pop()
        self.refuse("never holds it. Add", alone)
        short = copy.deepcopy(args)
        short["objects"][0]["held"][0]["joint"] = "left-hand"
        self.refuse("held\\[0\\].joint is 'left-hand'. Write whose part it is, for example a.right-hand", short)

    def test_the_tool_list_stays_short_and_the_full_rules_still_hold(self):
        shown = plugin.TOOLS["motion_scene"]["inputSchema"]
        self.assertLess(len(json.dumps(shown)), 15200)
        args = pair()
        args["performers"]["a"]["poses"][0]["pelvs"] = {}
        validate(args, shown)
        with tempfile.TemporaryDirectory() as tmp, patch.object(plugin, "HOME", Path(tmp)):
            with patch.object(plugin, "submit", return_value=dict(state="running")):
                self.assertIn("pelvs as pelvis", plugin.call("motion_scene", args)["readAs"][0])
        whole = plugin.typed_arguments(pair(frames=61.), cast.FULL)
        self.assertIs(type(whole["frames"]), int)
        # Reading a request leaves it alone: a body that is placed in the scene twice must not move twice.
        given = pair()
        given["performers"]["a"]["poses"][0].update(pelvis=dict(position=[0, 1, 0]), leftHand=dict(position=[.3, 1, .2]), rightFoot=dict(position=[-.1, 0, 0]))
        read = plugin.typed_arguments(given, cast.FULL)["performers"]["a"]["poses"][0]
        for part in ("pelvis", "leftHand", "rightFoot"):
            self.assertIsNot(read[part], given["performers"]["a"]["poses"][0][part], part)
        self.assertIn("motion_scene", link.capabilities()["agent"]["routes"]["severalCharacters"])
        self.assertTrue(link.capabilities()["capabilities"]["motionScene"])
        self.assertTrue(link.cpu_task("motion_scene", {}) and link.host_task("motion_scene", dict(blender=True)))

    def test_everybody_is_written_as_if_alone_and_put_in_place(self):
        spec = dict(place=dict(position=[1, 0, 2], yawDegrees=90), poses=[dict(frame=0), dict(
            frame=9, pelvis=dict(position=[0, 1, .5], yawDegrees=10), head=dict(lookAt=[0, 1, 3]), leftFoot=dict(position=[.1, 0, .2], yawDegrees=5),
            rightFoot=dict(position=[.4, 0, .3], yawDegrees=5, space="scene"), leftHand=dict(position=[0, 1, 1], thumb=[0, 0, 1]), rightHand=dict(position=[0, 0, 0], space="b.head"))])
        first, second = cast.placed(spec, .97)["poses"]
        self.assertEqual(first["pelvis"], dict(position=[1, .97, 2], yawDegrees=90))
        np.testing.assert_allclose(second["pelvis"]["position"], [1.5, 1, 2], atol=1e-9)
        self.assertEqual(second["pelvis"]["yawDegrees"], 100)
        np.testing.assert_allclose(second["head"]["lookAt"], [4, 1, 2], atol=1e-9)
        np.testing.assert_allclose(second["leftFoot"]["position"], [1.2, 0, 1.9], atol=1e-9)
        self.assertEqual((second["rightFoot"]["position"], second["rightFoot"]["yawDegrees"]), ([.4, 0, .3], 5))
        np.testing.assert_allclose(second["leftHand"]["thumb"], [1, 0, 0], atol=1e-9)
        self.assertEqual(second["rightHand"]["position"], [0, 0, 0])
        self.assertEqual(spec["poses"][1]["pelvis"]["yawDegrees"], 10)

    def test_repeated_stance_is_placed_once_per_pose(self):
        stance = dict(pelvis=dict(position=[0, 1, 0]), leftFoot=dict(position=[.1, 0, .2], yawDegrees=5))
        spec = dict(place=dict(position=[1, 0, 2], yawDegrees=90), poses=[pose(f, **stance) for f in (0, 10, 20)])
        self.assertEqual(cast.placed(spec), cast.placed(json.loads(json.dumps(spec))))


class SolveTests(unittest.TestCase):
    def test_without_a_partner_the_motion_is_that_of_motion_keyframe(self):
        request = motion_keys.prepared(plugin.call("motion_guide", dict(example="draw-sword-from-back"))["example"]["request"])
        request["layers"] = dict(alive=0)                        # Idle hands and seats of somebody alone move a little differently since rules 64.
        frames = motion_keys.length(request)
        stepped, _, sourced = motion_keys.walked(request, None, frames)
        r, p, *_ = solver.solve(stepped, None, frames, sourced)
        things = [dict(row, held=[dict(hold, joint="a."+hold["joint"]) for hold in row["held"]]) for row in request["objects"]]
        far = dict(place=dict(position=[0, 0, 9]), poses=[pose(0)])
        stage = play(dict(frames=frames, performers=dict(a={k: v for k, v in request.items() if k in ("poses", "contacts", "ballistic", "offsets", "layers")}, b=far), objects=things,
                          **{k: request[k] for k in ("obstacles",) if k in request}))
        self.assertEqual(stage.actors["a"].eased, [])
        np.testing.assert_allclose(stage.actors["a"].r, r, rtol=0, atol=1e-12)
        np.testing.assert_allclose(stage.actors["a"].p, p, rtol=0, atol=1e-12)

    def test_a_handshake_meets_exactly_and_leaves_the_rest_alone(self):
        lean = [pose(0, head=dict(lookAt="b.head")), pose(28, pelvis=dict(position=[0, .99, .03]), spine=dict(leanDegrees=7, twistDegrees=12))]
        other = [pose(0, head=dict(lookAt="a.head")), pose(26, pelvis=dict(position=[.02, .99, .02]), spine=dict(leanDegrees=6, twistDegrees=10))]
        plain, stage = play(pair(lean, other)), play(pair(lean, other, touches=[touch("a.right-hand", "b.right-hand", 30, 50)]))
        self.assertLess(stage.left, cast_solve.SETTLED)
        self.assertLess(len(stage.rounds), 8)
        (ra, pa), (rb, pb) = (stage.actors[name].frame("right-hand") for name in "ab")
        span = slice(30, 50)
        # The palms lie on each other the whole time, face each other, and both thumbs are up.
        self.assertLess(np.ptp(np.linalg.norm(pa-pb, axis=1)[span]), 2e-4)
        self.assertLess(np.linalg.norm(pa-pb, axis=1)[span].max(), .06)
        self.assertLess(np.einsum("ni,ni->n", ra[span][:, :, 1], rb[span][:, :, 1]).max(), -.98)
        self.assertGreater(min(ra[span][:, 1, 2].min(), rb[span][:, 1, 2].min()), .9)
        self.assertGreater(np.ptp(pa[span][:, 1]), .04)                 # It pumps.
        for name in "ab":
            one, two = stage.actors[name], plain.actors[name]
            arm = list(solver.SIDES["right"]["hand"])
            others = [j for j in range(77) if j not in arm]
            self.assertTrue(np.array_equal(one.p, two.p))
            np.testing.assert_allclose(one.r[:, others], two.r[:, others], atol=1e-4)     # The heads look at heads that are where they were.
        found = check.measure(stage)
        self.assertTrue(found["passed"], found["warnings"])
        self.assertLess(found["touches"][0]["maxErrorMetres"], 1e-3)
        self.assertTrue(any(b-a > 20 for a, b in found["looks"][0]["eyeContact"]))

    def test_hands_meet_where_the_one_who_is_farther_away_still_reaches(self):
        far = pair([pose(0), pose(25, pelvis=dict(position=[0, .97, -.12]))], [pose(0), pose(25, pelvis=dict(position=[0, .97, .12]), spine=dict(leanDegrees=10))], apart=.98,
                   touches=[touch("a.right-hand", "b.right-hand", 30, 50)])
        self.assertTrue(check.measure(play(far))["touches"][0]["passed"])
        far["touches"][0]["meetAt"] = [0, 1.05, .1]
        fixed = check.measure(play(far))["touches"][0]
        self.assertFalse(fixed["passed"])
        self.assertIn("a's hand is", fixed["why"])

    def test_a_hand_lies_on_the_skin_of_a_partner_who_moves(self):
        walk = [dict(pose(0), move="walk", pelvis=dict(position=[0, 1, 0])), pose(50, pelvis=dict(position=[0, 1, .9]))]
        args = dict(frames=61, performers=dict(a=dict(place=dict(position=[-.6, 0, 0]), poses=[*walk, pose(60)]), b=dict(poses=[*walk, pose(60)])),
                    touches=[touch("a.left-hand", "b.right-shoulder", 20, 61)])
        stage = play(args)
        row = check.measure(stage)["touches"][0]
        self.assertTrue(row["passed"], row)
        self.assertLess(row["maxErrorMetres"], 2e-3)
        self.assertLess(max(row["gapMetres"], row["sinkMetres"]-.02), .004)
        spot, out = body.skin(stage.actors["b"].tracks, "right-shoulder")
        self.assertGreater(out[30, 1], .8)
        args["performers"]["a"]["place"]["position"][0] = -.48
        self.assertIn("a is too close for the arm to fold that far", check.measure(play(args))["touches"][0]["why"])
        # The palm faces the skin.
        self.assertGreater((stage.actors["a"].frame("left-hand")[0][30:, :, 1]*out[30:]).sum(axis=1).min(), .8)

    def test_somebody_who_is_placed_stands_on_the_floor_of_the_scene(self):
        for ground in (0., .5, -.3):
            stage = play(quiet(dict(pair(), groundMetres=ground)))
            for actor in stage.actors.values():
                self.assertAlmostEqual(float(actor.p[30, 1]), 1.+ground, delta=.015)

    def test_a_carried_body_rides_on_its_partner(self):
        hang = dict(leftFoot=dict(space="pelvis", position=[.2, -.5, .3]), rightFoot=dict(space="pelvis", position=[-.2, -.5, .3]))
        ride = [dict(frame=f, name="hangs on", support=[], pelvis=dict(space="a.chest", position=[0, -.2+.001*f, -.26], pitchDegrees=6), **hang) for f in (0, 60)]
        args = dict(frames=61, performers=dict(a=dict(poses=[dict(pose(0), move="walk", pelvis=dict(position=[0, .98, 0]), spine=dict(leanDegrees=20)), pose(50, pelvis=dict(
            position=[.3, .98, 1.2], yawDegrees=40)), pose(60)]), b=dict(poses=ride)))
        stage = play(args)
        turned, at = stage.actors["a"].frame("chest")
        own = np.einsum("nji,nj->ni", turned, stage.actors["b"].p-at)
        np.testing.assert_allclose(own[:, [0, 2]], np.tile([0, -.26], (61, 1)), atol=2e-4)
        np.testing.assert_allclose(own[[0, 30, 60], 1], [-.2, -.17, -.14], atol=2e-4)
        steps = Rotation.from_matrix(np.einsum("nji,njk->nik", turned, stage.actors["b"].r[:, 0])).magnitude()
        self.assertLess(np.degrees(np.ptp(steps)), .1)


class ThingTests(unittest.TestCase):
    MUG = dict(thumb=.6, index=.6, middle=.6, ring=.6, pinky=.7)

    def passing(self, **more):
        give = dict(leftHand=dict(space="scene", position=[-.045, 1.1, .02], palm="inward", fingers=self.MUG), spine=dict(leanDegrees=10, twistDegrees=-16))
        a = [pose(0, leftHand=dict(space="chest", position=[.12, -.05, .3], palm="inward", fingers=self.MUG)), pose(24, **give), pose(33, **give),
             pose(50, spine=dict(leanDegrees=0), leftHand=dict(relax=True))]
        b = [pose(0), pose(24, spine=dict(leanDegrees=9, twistDegrees=-15)), pose(36, spine=dict(leanDegrees=9, twistDegrees=-15)),
             pose(54, spine=dict(leanDegrees=0), leftHand=dict(space="chest", position=[.1, .02, .3], palm="inward", fingers=self.MUG))]
        return pair(a, b, frames=66, objects=[dict(name="cup", origin=[.075, 1.15, -.12], held=[dict(joint="a.left-hand", startFrame=0, endFrame=34), dict(
            joint="b.left-hand", startFrame=34, endFrame=66)])], obstacles=[dict(name="mug", object="cup", boxMin=[.035, 1.1, -.16], boxMax=[.115, 1.2, -.08])],
            touches=[touch("b.left-hand", "cup", 26, 41)], **more)

    def test_a_cup_goes_from_hand_to_hand_without_a_jump(self):
        stage = play(self.passing())
        self.assertLess(stage.left, cast_solve.SETTLED)
        turned, at = stage.now["cup"]
        for name, span in (("a", slice(0, 41)), ("b", slice(26, 66))):
            r, p = stage.actors[name].frame("left-hand")
            own = np.einsum("nji,nj->ni", r, at-p)[span]
            np.testing.assert_allclose(own, np.tile(own[8], (len(own), 1)), atol=3e-3)       # In both hands while they share it.
        self.assertLess(np.linalg.norm(np.diff(at, axis=0), axis=1).max(), .05)
        # The hands are on opposite sides and not in each other.
        ra, rb = (stage.actors[name].frame("left-hand")[0][30] for name in "ab")
        self.assertLess(ra[:, 1] @ rb[:, 1], -.7)
        found = check.measure(stage)
        self.assertTrue(found["passed"], found["warnings"])
        self.assertEqual((found["touches"][0]["changesHandsFrame"], found["touches"][0]["fromHand"]), (34, "a.left-hand"))

    def test_a_box_hangs_between_two_people_who_walk(self):
        def person(me):
            s = 1 if me == "a" else -1
            hands = {f"{side}Hand": dict(space="box", position=[x*s, .05, -.3*s], palm="inward") for side, x in (("left", .19), ("right", -.19))}
            return dict(place=dict(position=[0, 0, -.62*s], yawDegrees=0 if s > 0 else 180), poses=[
                dict(pose(0), move="walk", pelvis=dict(position=[0, .97, 0]), spine=dict(leanDegrees=5), **hands), dict(pose(60), pelvis=dict(position=[.8*s, .97, 0]), **hands)],
                contacts=[dict(joint=side+"-hand", object="box", startFrame=0, endFrame=61) for side in ("left", "right")])
        stage = play(dict(frames=61, performers=dict(a=person("a"), b=person("b")), objects=[dict(name="box", origin=[0, .78, 0], held=[dict(
            joint="a.shoulders+b.shoulders", startFrame=0, endFrame=61)])]))
        turned, at = stage.now["box"]
        self.assertAlmostEqual(at[-1, 0]-at[0, 0], .8, delta=.03)
        middle = (stage.actors["a"].frame("shoulders")[1]+stage.actors["b"].frame("shoulders")[1])/2
        self.assertLess(np.ptp(np.linalg.norm(at-middle, axis=1)), 1e-3)
        for name in "ab":
            for side in ("left", "right"):
                r, p = stage.actors[name].frame(side+"-hand")
                self.assertLess(np.ptp(np.einsum("nji,nj->ni", turned, p-at), axis=0).max(), 2e-3, (name, side))
        # Both take the same steps at the same time.
        feet = [stage.actors[name].tracks["posed_joints"][:, NAMES.index(foot)] for name, foot in (("a", "LeftFoot"), ("b", "RightFoot"))]
        self.assertLess(np.abs(feet[0][:, 0]-feet[1][:, 0]).max(), .12)


def motion_kit_handle():
    """The outside handle of the front door of an suv, as the door sees it."""
    import motion_kit
    kit = motion_kit.Kit(dict(preset="suv"))
    return np.array(kit.anchors["handle-outside"]["position"])-kit.parts["door"]["origin"]


class KitTests(unittest.TestCase):
    """One car that two people use, each written as in motion_keyframe with the car at the origin."""

    @staticmethod
    def opening(start=0):
        """Somebody opens the front door of a car whose left side is used."""
        feet = dict(leftFoot=dict(position=[.55, 0, -.46], yawDegrees=-40), rightFoot=dict(position=[.36, 0, -.62], yawDegrees=-52))
        stand = lambda x, z: dict(pelvis=dict(position=[x, .985, z], yawDegrees=-50), spine=dict(leanDegrees=16, sideDegrees=5), **feet)  # noqa: E731
        return [pose(start, **stand(.44, -.56)), pose(start+12, leftHand=dict(anchor="handle-outside"), head=dict(lookAt="handle-outside"), **stand(.385, -.49)),
                pose(start+18, leftHand=dict(anchor="handle-outside"), **stand(.38, -.515)), pose(start+32, leftHand=dict(anchor="handle-outside"), **stand(.48, -.55)),
                pose(start+44, leftHand=dict(relax=True), **stand(.46, -.56))]

    def car(self, late=6, **more):
        stroke = lambda k: dict(drive=dict(strokes=[dict(to=30, startFrame=18+k, endFrame=32+k)]))  # noqa: E731
        return dict(frames=56, kits=[dict(preset="sedan", sides="both", **more)], performers=dict(
            driver=dict(kit="left", poses=self.opening()), other=dict(kit="right", mirror=True, poses=[pose(0, **{k: v for k, v in self.opening()[0].items() if k not in ("frame", "name", "support")}), *self.opening(late)[1:]])),
            objects=[dict(name="left-door", **stroke(0)), dict(name="right-door", **stroke(late))])

    def test_one_car_has_two_sides_and_each_door_follows_its_own_person(self):
        plain = checked(self.car())
        names = [row["name"] for row in plain["obstacles"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue({"left-seat", "right-seat", "left-roof", "left-steering-wheel"} <= set(names))
        self.assertFalse({"right-roof", "left-far-door", "right-far-seat", "right-steering-wheel", "right-dashboard"} & set(names))
        left, right = plain["objects"]
        self.assertAlmostEqual(left["origin"][0]+right["origin"][0], -1.84)                        # as wide as the car
        opened = lambda row, frame: abs(next(key["degrees"] for key in row["keys"] if key["frame"] >= frame))  # noqa: E731
        self.assertEqual((opened(left, 17), opened(right, 23)), (0, 0))
        for frame in (26, 32, 55):
            self.assertAlmostEqual(opened(left, frame), opened(right, min(55, frame+6)), delta=3 if frame == 55 else .01)
        self.assertLess(left["mechanism"]["opens"]*left["axis"][1]*right["mechanism"]["opens"]*right["axis"][1], 0)       # They open away from each other.
        people = plain["performers"]
        self.assertEqual((people["other"]["place"]["position"], "kit" in people["other"]), ([-1.84, 0, 0], False))
        self.assertEqual([(row["joint"], row["object"], row["startFrame"]) for name in ("driver", "other") for row in people[name]["contacts"]],
                         [("left-hand", "left-door", 12), ("right-hand", "right-door", 18)])
        one, two = (next(row["pelvis"] for row in cast.placed(people[name])["poses"] if row["frame"] == at) for name, at in (("driver", 32), ("other", 38)))
        np.testing.assert_allclose(two["position"], one["position"]*np.array([-1, 1, 1])+[-1.84, 0, 0], atol=1e-6)
        self.assertEqual(two["yawDegrees"], -one["yawDegrees"])

    def test_both_hold_the_handle_of_a_car_that_stands_anywhere(self):
        ways = []
        for more in (dict(), dict(position=[2., 0, 1.], yawDegrees=70)):
            with self.subTest(more):
                stage = play(quiet(self.car(**more)))
                for name, side, door, a in (("driver", "left", "left-door", 12), ("other", "right", "right-door", 18)):
                    r, p = stage.now[door]
                    hand = np.einsum("nji,nj->ni", r, stage.actors[name].frame(side+"-hand")[1]-p)[a:a+20]
                    self.assertLess(np.ptp(hand, axis=0).max(), .037)      # .024 up to rules 63: who stands upright has the handle farther below.
                    ways.append(np.linalg.norm(hand, axis=1))
                    self.assertGreater(np.degrees(Rotation.from_matrix(r[0].T @ r[33+a-12]).magnitude()), 25)
                self.assertEqual(check.measure(stage)["between"], [])
        # The same on both sides, and wherever the car stands.
        np.testing.assert_allclose(ways, np.tile(ways[0], (4, 1)), atol=.012)

    def test_everything_that_has_a_side_changes_it_for_the_other_side_of_the_car(self):
        args = self.car()
        for spec in args["performers"].values():
            spec.update(offsets=[dict(part="left-arm", frames=2)], chains=[dict(name="strap", kind="strap", joint="left-upper-arm", at=[.1, 0, 0])])
            spec["poses"][3] = dict(spec["poses"][3], hit=dict(kind="stop", part="left-hand"))
        people = checked(args)["performers"]
        for name, side in (("driver", "left"), ("other", "right")):
            spec = people[name]
            self.assertEqual((spec["offsets"][0]["part"], spec["chains"][0]["joint"]), (side+"-arm", side+"-upper-arm"))
            self.assertEqual([row["hit"]["part"] for row in spec["poses"] if "hit" in row], [side+"-hand"])
            self.assertEqual(spec["chains"][0]["at"][0], .1 if side == "left" else -.1)

    def test_what_is_wrong_with_a_kit_is_said(self):
        def refuse(text, change):
            args = self.car()
            change(args)
            with self.assertRaisesRegex(ValueError, text):
                checked(args)
        refuse("performers.driver.kit is 'middle'. The kits are 'left', 'right'", lambda a: a["performers"]["driver"].update(kit="middle"))
        refuse("performers.driver names places of a kit. Write which one", lambda a: a["performers"]["driver"].pop("kit"))
        refuse("driver uses the kit 'left', which says where", lambda a: a["performers"]["driver"].update(place=dict(position=[0, 0, 1])))
        refuse("driver.mirror turns poses for the left side", lambda a: a["performers"]["driver"].update(mirror=True))
        refuse("has kit or mirror, but the scene has no kits", lambda a: (a.pop("kits"), a.pop("objects")))
        refuse("performers.driver.poses\\[1\\].leftHand: no kit has a place 'handel'", lambda a: a["performers"]["driver"]["poses"][1]["leftHand"].update(anchor="handel"))
        refuse("write side or sides, not both", lambda a: a["kits"][0].update(side="left"))
        refuse("objects 'left-door': drive.strokes\\[0\\].endFrame is 70", lambda a: a["objects"][0]["drive"]["strokes"][0].update(endFrame=70))


class HoldTests(unittest.TestCase):
    def test_a_thing_that_floats_beside_its_hand_is_told_with_the_place_of_the_palm(self):
        carry = dict(leftHand=dict(space="chest", position=[.15, -.1, .35], palm="up"))
        args = pair([pose(0, **carry), pose(30, **carry)], frames=40, objects=[dict(name="parcel", origin=[.15, 1.35, -.66], held=[dict(joint="a.left-hand", startFrame=0, endFrame=40)])],
                    obstacles=[dict(name="box", object="parcel", boxMin=[.05, 1.3, -.76], boxMax=[.25, 1.4, -.56])], apart=2.)
        found = check.measure(play(quiet(args)))
        self.assertFalse(found["passed"])
        text = next(text for text in found["warnings"] if "parcel" in text)
        self.assertRegex(text, r"^'parcel' floats 0\.[123][0-9] m from a's left hand when its hold begins at frame 0\. The palm is at \[")
        shift = np.array(json.loads(text.split("Move the thing by ")[1].split("]")[0]+"]"))
        args["objects"][0]["origin"] = np.round(np.array(args["objects"][0]["origin"])+shift, 3).tolist()
        for key in ("boxMin", "boxMax"):
            args["obstacles"][0][key] = np.round(np.array(args["obstacles"][0][key])+shift, 3).tolist()
        self.assertEqual([text for text in check.measure(play(quiet(args)))["warnings"] if "floats" in text], [])


    def scene(self, joint, half, at, scale=1., **person):
        hand = dict(position=(np.array([-.25, 1.12, .4])*scale).tolist(), palm=[1, 0, 0], thumb=[0, 0, 1], fingers=person.pop("fingers", "grip"))
        args = quiet(pair([pose(0, rightHand=hand), pose(30, rightHand=hand)], frames=40, apart=4.))
        args["performers"]["a"].update(characterScale=scale, place=dict(position=[0, 0, 0]), **person)
        return dict(args, objects=[dict(name="load", origin=at, held=[dict(joint=joint, startFrame=0, endFrame=40)])],
                    obstacles=[dict(name="body", object="load", boxMin=(np.array(at)-half).tolist(), boxMax=(np.array(at)+half).tolist())])

    def floating(self, args):
        return [text for text in check.measure(play(args))["warnings"] if " floats " in text]

    def test_what_two_carry_is_in_the_hands_of_both(self):
        """A box that hung in the middle between two people who stood there passed."""
        args = self.scene("a.right-hand+b.left-hand", .05, [0, 1.05, 1.])
        told = self.floating(args)
        self.assertEqual(len(told), 2)
        self.assertRegex(" ".join(told), "from a's right hand .* from b's left hand ")
        with motion_rules.by(63):
            self.assertEqual(self.floating(args), [])
        # To move the thing to one of them takes it away from the other.
        self.assertNotIn("Move the thing", " ".join(told))
        hands = play(args).actors
        for name, side, text in zip("ab", ("right", "left"), told):
            by = np.array(json.loads(text.split("Move that hand by ")[1].split("]")[0]+"]"))
            spot = body.frame(hands[name].tracks, side+"-hand", 1.)[1][0]+by
            self.assertLess(np.abs(spot-[0, 1.05, 1.]).max(), .051)

    def test_a_finger_on_it_is_enough_and_a_small_person_has_small_hands(self):
        """A scene asked for the palm within 5 cm, whoever it was."""
        args = self.scene("a.right-hand", .01, [-.25, 1.12, .4], fingers="open")
        tip = play(args).actors["a"].tracks["posed_joints"][0, compose.skeleton(77).bone_order_names.index("RightHandMiddleEnd")]
        args = self.scene("a.right-hand", .01, tip.tolist(), fingers="open")
        self.assertEqual(self.floating(args), [])
        with motion_rules.by(63):
            self.assertEqual(len(self.floating(args)), 1)
        small = self.scene("a.right-hand", .01, [-.125, .505, .2], scale=.5)
        self.assertEqual(len(self.floating(small)), 1)
        with motion_rules.by(63):
            self.assertEqual(self.floating(small), [])


class RoundTests(unittest.TestCase):
    """How often a scene is solved again because the life of somebody has no room."""

    def passes(self, starts):
        """Play with rounds that are made up: each pass begins with one of these errors and is still at once."""
        stage, left = cast_solve.Stage(checked(pair())), iter(starts)
        with patch.object(stage, "solve", lambda actor, *_: None), patch.object(stage, "crowded", lambda *_: True):
            def settle():
                stage.rounds += [next(left), 0.]
                stage.begun = stage.rounds[-2]
                return 0.
            with patch.object(stage, "settle", settle):
                stage.play()
        return len(stage.rounds)//2, stage.notes

    def test_a_pass_that_begins_as_the_one_before_is_the_last(self):
        self.assertEqual(self.passes([3.7, .161, .087, .0878, .09])[0], 4)
        count, notes = self.passes([3.7, .161, .1612, .1, .1])
        self.assertEqual(count, 3)
        self.assertIn("The life of a and b has no room", notes[0])
        self.assertEqual(self.passes([3.7, .16, .08, .04, .02])[0], len(motion_keys.YIELDS)+1)

    def test_the_stage_text_says_which_pass_and_nothing_is_solved_twice(self):
        told, count = [], []
        stage = cast_solve.Stage(checked(pair(touches=[touch("a.right-hand", "b.right-hand", 24, 44)])), told.append)
        real = solver.Solver.run
        with patch.object(solver.Solver, "run", lambda work: (count.append(1), real(work))[1]):
            stage.play()
        self.assertTrue(any("pass 1 of at most" in text for text in told), told)
        rounds = sum("round" in text for text in told)
        self.assertLessEqual(len(count), 2*rounds)                                      # The last look at everybody costs nothing.


class BlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        guard = {side+"Hand": dict(space="chest", position=[x, .25, .28], fingers="grip") for side, x in (("left", .1), ("right", -.1))}
        feet = dict(leftFoot=dict(position=[.1, 0, .2], yawDegrees=-12), rightFoot=dict(position=[-.16, 0, -.27], yawDegrees=-55, pitchDegrees=14))
        stand = dict(pelvis=dict(position=[0, .94, 0], yawDegrees=-30), spine=dict(leanDegrees=9), **feet, **guard)
        go = dict(pelvis=dict(position=[.02, .91, .17], yawDegrees=16), spine=dict(leanDegrees=16, twistDegrees=20), **feet)
        hits = [pose(0, **stand), pose(18, **dict(stand, pelvis=dict(position=[-.03, .9, .0], yawDegrees=-36))), pose(22, **go), pose(26, **go), pose(40, **stand)]
        cls.args = quiet(pair(hits, [pose(0, **stand)], apart=1.17, frames=75, touches=[touch("a.right-hand", "b.left-cheek", 22, 25, **{"as": "strike"}, reaction=.8)]))
        cls.calm = copy.deepcopy(cls.args)
        cls.calm["touches"][0].pop("reaction")
        cls.stage, cls.still = play(cls.args), play(cls.calm)

    def test_the_fist_arrives_on_time_and_fast(self):
        row = check.measure(self.stage)["touches"][0]
        self.assertTrue(row["passed"], row)
        self.assertLessEqual(abs(row["arrivesFrame"]-22), 1)
        self.assertGreater(row["metresPerSecond"], 5)
        self.assertNotIn("note", row)

    def test_a_kick_and_a_slap_land_at_full_speed_without_a_word_more(self):
        """Nobody has to know about hit: strike is one."""
        stand = [pose(0), pose(14)]
        kick = dict(rightFoot=dict(space="pelvis", position=[-.1, -.62, .1], pitchDegrees=30), pelvis=dict(position=[.03, .97, .02]), support=["left-foot@ground"])
        for name, who, on, poses, least in (
                ("kick", "a.right-foot", "b.belly", [*stand, dict(pose(20), **kick), dict(pose(30), pelvis=dict(position=[.03, .98, .08], pitchDegrees=-12), support=["left-foot@ground"]), dict(pose(38), **kick)], 4.3),
                ("slap", "a.right-hand", "b.left-shoulder", [*stand, dict(pose(24), rightHand=dict(position=[-.3, 1.1, .1])), dict(pose(30), spine=dict(leanDegrees=10, twistDegrees=15)), pose(40, spine=dict(leanDegrees=0))], 6.2)):
            with self.subTest(name):
                args = quiet(pair(poses, apart=1.05 if name == "kick" else .66, frames=61, touches=[touch(who, on, 30, 33, **{"as": "strike"}, **({"tip": "palm"} if name == "slap" else {}))]))
                stage = play(args)
                row = check.measure(stage)["touches"][0]
                self.assertTrue(row["passed"], row)
                self.assertGreater(row["metresPerSecond"], least)
                self.assertNotIn("note", row)
                self.assertFalse(any("hit" in row for spec in stage.args["performers"].values() for row in spec["poses"]))
        # From too far away the arm is straight before it is there. No timing helps then, and the note says what does.
        args["performers"]["a"]["place"]["position"][2] -= .12
        row = check.measure(play(args))["touches"][0]
        self.assertLess(row["metresPerSecond"], 3)
        self.assertIn("The arm is straight before it is there", row["note"])

    def test_a_blow_that_misses_says_by_how_much(self):
        args = copy.deepcopy(self.calm)
        args["performers"]["b"]["place"]["position"][2] += .2
        row = check.measure(play(args))["touches"][0]
        self.assertFalse(row["passed"])
        self.assertAlmostEqual(row["missMetres"], .2, delta=.03)
        self.assertRegex(row["why"], "stops 0.[12][0-9] m away from b.left-cheek at frame 22. Bring a nearer by that much")

    def test_the_head_goes_first_then_the_chest_then_the_hips(self):
        hit, still = self.stage.actors["b"], self.still.actors["b"]
        self.assertTrue(np.array_equal(hit.r[:23, 0], still.r[:23, 0]) and np.array_equal(hit.p[:23], still.p[:23]))
        first = {}
        for joint in ("Head", "Chest", "Hips"):
            moved = np.linalg.norm(hit.tracks["posed_joints"]-still.tracks["posed_joints"], axis=2)[:, NAMES.index(joint)]
            turned = Rotation.from_matrix(np.einsum("nji,njk->nik", *(x.tracks["global_rot_mats"][:, NAMES.index(joint)] for x in (still, hit)))).magnitude()
            first[joint] = int(np.flatnonzero(np.degrees(turned) > .25*np.degrees(turned).max())[0])
            self.assertGreater(moved.max(), .05)
        self.assertLessEqual(first["Head"], first["Chest"])
        self.assertLess(first["Chest"], first["Hips"])
        # The head is thrown away from the fist, not towards it.
        away = hit.tracks["posed_joints"][26, NAMES.index("HeadEnd")]-still.tracks["posed_joints"][26, NAMES.index("HeadEnd")]
        self.assertGreater(away[2], .03)

    def test_the_feet_catch_the_body_and_the_poses_go_on_from_there(self):
        told, hit, still = self.stage.blows[0]["told"], self.stage.actors["b"], self.still.actors["b"]
        self.assertAlmostEqual(told["carriedMetres"], .34, delta=.04)
        self.assertEqual([row["foot"] for row in told["steps"]], ["right", "left"])        # The rear foot of this stance goes first.
        way = np.array(self.stage.ways[0][0])*[1., 0., 1.]
        way /= np.linalg.norm(way)
        for row in told["steps"]:
            path = hit.frame(row["foot"]+"-foot")[1]-still.frame(row["foot"]+"-foot")[1]
            self.assertLess(np.abs(path[:row["startFrame"]]).max(), .012)                  # It stands until it steps
            np.testing.assert_allclose(path[row["endFrame"]:], np.tile(told["carriedMetres"]*way, (75-row["endFrame"], 1)), atol=.012)      # and stands again after it.
            self.assertGreater(path[row["startFrame"]:row["endFrame"], 1].max(), .03)
        np.testing.assert_allclose((hit.p-still.p)[-1], told["carriedMetres"]*way, atol=.03)

    def test_the_answer_grows_with_the_blow_and_can_be_kept_small(self):
        axes = {name: np.eye(3) for name in ("head", "chest", "pelvis")}
        place = dict(axes, neck=np.array([0, 1.46, 0.]), waist=np.array([0, 1.05, 0.]), feet=dict(left=np.array([.1, 0, .2]), right=np.array([-.1, 0, -.2])))
        blow = dict(frame=5, part="left-jaw", place=np.array([.05, 1.6, .1]), way=np.array([-1., 0, 0]))
        rows = [motion_react.answer(dict(blow, strength=s), place, 60) for s in (.2, .6, 1.)]
        sizes = [np.abs(row["head"]).max() for row in rows]
        self.assertTrue(sizes[0] < sizes[1] < sizes[2] < 70)
        self.assertEqual([len(row["told"]["steps"]) for row in rows], [0, 2, 3])
        # Hit from its left, the head turns and tips to its right.
        self.assertTrue(rows[1]["head"][8, 0] < 0 and rows[1]["head"][8, 2] < 0)
        self.assertEqual(motion_react.answer(dict(blow, strength=1., step=False), place, 60)["told"]["steps"], [])
        self.assertAlmostEqual(motion_react.answer(dict(blow, strength=.3, step=.5), place, 60)["told"]["carriedMetres"], .5)
        belly = motion_react.answer(dict(blow, part="belly", place=np.array([0, 1.1, .1]), way=np.array([0, 0, -1.]), strength=.8), place, 60)
        self.assertGreater(belly["spine"][:, 0].max(), 15)                                  # It folds forward around the fist.


class CheckTests(unittest.TestCase):
    def test_bodies_in_each_other_are_told_and_declared_contact_is_not(self):
        close = play(pair(apart=.16, frames=12))
        found = check.measure(close)
        self.assertFalse(found["passed"])
        self.assertTrue(any({text.split(".")[1] for text in row["parts"]} == {"torso"} for row in found["between"]))
        self.assertGreater(found["between"][0]["metres"], .05)
        self.assertIn("stand in each other", found["warnings"][0])
        self.assertEqual(check.measure(play(pair(apart=.9, frames=12)))["between"], [])

    def test_two_bodies_in_one_place_are_told_with_the_way_out(self):
        """The skin of two equal bodies in one place is nowhere far from the other, and still one is in the other."""
        for aside in (0., .015, .1):
            with self.subTest(aside):
                there = dict(pelvis=dict(position=[aside, 1., 1.]))
                stage = play(quiet(dict(frames=30, performers=dict(a=dict(place=dict(position=[0, 0, 1]), poses=[pose(0), pose(29)]), b=dict(poses=[
                    dict(pose(0), pelvis=dict(position=[aside, 1., 0.])), dict(pose(18), **there), dict(pose(29), **there)])))))
                stage.actors["b"].pose(stage.actors["a"].r, stage.actors["a"].p+np.where(np.arange(30) < 15, 1.2, aside)[:, None]*[1., 0., 0.])
                found = check.measure(stage)
                self.assertFalse(found["passed"])
                row = found["between"][0]
                self.assertEqual((row["startFrame"], row["endFrame"]), (14 if aside else 14, 30))
                self.assertGreater(row["metres"], .1)
                self.assertGreater(row["apartMetres"], .2)
                self.assertRegex(found["warnings"][0], r"^(a and b|b and a) stand in each other from frame 1[45] to 29.*0\.[2-5][0-9] m towards")
                # Moved as far as it says, they are clear of each other.
                gone = np.array(dict(X=[1., 0, 0], Z=[0, 0, 1.])[row["towards"][1]])*(1 if row["towards"][0] == "+" else -1)*row["apartMetres"]
                mover = stage.actors[row["parts"][0].split(".")[0]]
                mover.pose(mover.r, mover.p+(np.arange(30) >= 15)[:, None]*gone)
                self.assertFalse([other for other in check.measure(stage)["between"] if "apartMetres" in other and other["startFrame"] >= 15])

    def test_what_goes_through_between_two_frames_is_told(self):
        stage = play(quiet(pair(apart=3., frames=20)))
        one = stage.actors["a"]
        one.pose(one.r, one.p*[1., 1., 0.]+np.where(np.arange(20) < 10, .75, 2.25)[:, None]*[0., 0., 1.])        # past b, who stands at 1.5
        row = check.measure(stage)["between"][0]
        self.assertEqual((row["startFrame"], row["endFrame"], row.get("betweenFrames")), (9, 11, True))
        self.assertIn("between the frames 9 and 10", check.advise(row))
        beside = play(quiet(pair(apart=3., frames=20)))
        one = beside.actors["a"]
        one.pose(one.r, one.p*[1., 1., 0.]+np.where(np.arange(20) < 10, .75, 2.25)[:, None]*[0., 0., 1.]+[.8, 0, 0])
        self.assertEqual(check.measure(beside)["between"], [])

    def test_depth_is_measured_from_the_skin(self):
        stage = play(pair(apart=2., frames=4))
        skin = check.Skins(stage.actors["b"])
        spot, out = body.skin(stage.actors["b"].tracks, "belly")
        for metres in (.02, .05, -.03):
            depth, part = skin.depth((spot[0]-out[0]*metres)[None], 0)
            self.assertAlmostEqual(float(depth[0]), metres, delta=.012)
            self.assertEqual(part[0], "torso")

    def test_every_named_place_lies_on_the_skin(self):
        tracks = dict(global_rot_mats=np.tile(np.eye(3), (1, 77, 1, 1)), posed_joints=body.rest()[None], root_positions=body.rest()[None, 0])
        skin = body.stretched()
        for name in cast.PLACES:
            with self.subTest(name):
                turned, at = body.frame(tracks, name)
                self.assertEqual((turned.shape, at.shape), ((1, 3, 3), (1, 3)))
                spot, out = body.skin(tracks, name, toward=np.array([0, .4, 1.]))
                self.assertLess(np.linalg.norm(skin-spot[0], axis=1).min(), .02)
                self.assertAlmostEqual(float(np.linalg.norm(out[0])), 1, places=6)
        for a, b in (("left-jaw", "right-jaw"), ("left-shoulder", "right-shoulder"), ("left-chest", "right-chest")):
            one, other = (body.skin(tracks, name)[0][0] for name in (a, b))
            np.testing.assert_allclose(one*[-1, 1, 1], other, atol=.012)


class JobTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (self.home / sub).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))
        self.count = 0

    def job(self, operation, args):
        """Admission, the worker's own work() and the receipt, as a host sees them."""
        self.count += 1
        schema = plugin.TOOLS[operation]["inputSchema"]
        validate(args, schema)
        args = checked(args) if operation == "motion_scene" else motion_keys.prepared(args) if operation == "motion_keyframe" else plugin.typed_arguments(args, schema)
        if link.staged(args):
            files.admit(operation, args)
        folder = self.home/"jobs"/f"{self.count:032x}"
        folder.mkdir()
        plugin.save(folder/"request.json", dict(name=operation, args=args, expectedSources={}))
        engine.work(folder)
        status = plugin.call("kimodo_status", dict(id=folder.name))
        self.assertEqual(status["state"], "done", status.get("error"))
        validate(status["rlink"], json.loads(SCHEMA.read_text("utf8")))
        return status

    def motion(self, status, k=0):
        return engine.arrays(self.home/status["result"]["performers"][k]["path"])

    def test_everybody_gets_what_one_person_gets(self):
        """Life, beats, repeated poses, loose parts and eyes, as motion_keyframe writes them out for one."""
        args = pair([pose(0, head=dict(lookAt="b.head")), dict(count="2", name="lean", support=["left-foot@ground", "right-foot@ground"], spine=dict(sideDegrees=8), accent=.6),
                     dict(count="3", like="lean", mirror=True)], tempo=dict(bpm=120), touches=[touch("a.right-hand", "b.right-hand", 24, 44)])
        args["performers"]["a"]["chains"] = [dict(name="ponytail", kind="hair")]
        args["performers"]["b"].update(layers=dict(alive=0), style=dict(tired=.5))
        plain = checked(args)["performers"]
        self.assertEqual([p["frame"] for p in plain["a"]["poses"]], [0, 15, 30, 60])
        self.assertEqual([p.get("spine", {}).get("sideDegrees") for p in plain["a"]["poses"]], [None, 8, -8, None])
        self.assertEqual((plain["a"]["layers"], plain["a"]["face"]), (dict(alive=.6), True))
        self.assertNotIn("face", plain["b"])
        status = self.job("motion_scene", args)
        result, folder = status["result"], self.home/"jobs"/status["id"]
        self.assertTrue(result["passed"], (result["warnings"], [row["warnings"] for row in result["performers"]]))
        self.assertLess(result["touches"][0]["maxErrorMetres"], .002)
        files = {row["path"].split("/", 2)[2] for row in status["rlink"]["artifacts"]}
        self.assertTrue({"01/face.json", "01/chains.json"} <= files and not {"02/face.json", "02/chains.json"} & files, files)
        self.assertIn("chains", result["performers"][0])
        # What the guides send a reader to is in the answer: the accent on its beat, and the report on every person.
        self.assertEqual([row["frame"] for row in result["performers"][0]["accents"]][:1], [15])
        for row in result["performers"]:
            self.assertTrue(0 <= row["interaction"]["score"] <= 100 and len(row["interaction"]["worst"]) <= 3, row["interaction"])
        view = json.loads((folder/"view.json").read_text("utf8"))
        self.assertEqual([len(row.get("chains", ())) for row in view["characters"]], [1, 0])
        # The eyes are on the other one: straight ahead of the head or turned towards the partner's eyes.
        tracks = solver.replay(self.motion(status), SK)
        partner = solver.replay(self.motion(status, 1), SK)
        left, right = NAMES.index("LeftEye"), NAMES.index("RightEye")
        middle = tracks["posed_joints"][:, [left, right]].mean(axis=1)
        way = partner["posed_joints"][:, [left, right]].mean(axis=1)-middle
        look = tracks["global_rot_mats"][:, left, :, 2]
        self.assertLess(np.degrees(np.arccos((look*way).sum(axis=1)/np.linalg.norm(way, axis=1)))[3:].mean(), 5.)

    def test_a_review_of_a_scene_refuses_what_it_would_not_do(self):
        folder = self.home/"jobs"/("5"*32)
        folder.mkdir()
        plugin.save(folder/"scene.json", dict(performers=[], frames=10))
        path = f"jobs/{folder.name}/scene.json"
        with patch.object(files, "opened", return_value=(folder, dict(frames=10))):
            for more, text in ((dict(viewOnly=True), "view.json is there already"), (dict(views=["left-hand"]), "views is for one person.*01/motion.npz with views or problems"), (dict(problems=True, rig="hero"), "problems, rig is for one person"), (dict(seconds=10, fps=60), "At most 240")):
                with self.subTest(more), self.assertRaisesRegex(ValueError, text):
                    files.admit("kimodo_review", dict(source=path, **more))
            files.admit("kimodo_review", dict(source=path, seconds=2, view="top", frames=[3], film=False))
            # After the end comes the last frame, and it is told. A frame that is there is not replaced by another.
            files.admit("kimodo_review", dict(source=path, frames=[9, 10]))
            with self.assertRaisesRegex(ValueError, "Frame 9 .*frames 0 to 2"):
                files.admit("kimodo_review", dict(source=path, seconds=.1, frames=[9]))

    def test_a_place_of_a_kit_is_refused_with_a_way_out(self):
        args = pair([pose(0, leftHand=dict(anchor="pull"))])
        with self.assertRaisesRegex(ValueError, "performers.a.poses.0..leftHand names a place of a kit. Add kits to the scene"):
            checked(args)

    def test_receipt_has_one_master_per_performer_and_notices_changes(self):
        status = self.job("motion_scene", pair(touches=[touch("a.right-hand", "b.right-hand", 24, 44)], unreal=True))
        result, receipt = status["result"], status["rlink"]
        masters = [row for row in receipt["artifacts"] if row["role"] == "master"]
        self.assertEqual([(row["performer"], row["path"].split("/")[2], row["frames"]) for row in masters], [("a", "01", 61), ("b", "02", 61)])
        self.assertEqual({row["name"]: row["status"] for row in receipt["checks"]}, dict(effector_targets="passed", limb_reach="passed", body_clearance="passed", artifact_integrity="passed", ue_asset_reload="not_verified"))
        self.assertTrue(result["passed"], result["warnings"])
        self.assertEqual(result["scene"], f"jobs/{status['id']}/scene.json")
        # Everybody has the same clock and origin, and the packets for Unreal start at the actor.
        self.assertEqual([row["start"]["unrealLocationCm"] for row in result["performers"]], [[0., -42., 0.], [0., 42., 0.]])
        folder = self.home/"jobs"/status["id"]
        for number in ("01", "02"):
            self.assertEqual(json.loads((folder/number/"motion.ue.json").read_text("utf8"))["pelvisCm"][0][:2], [0., 0.])
        path, digest = masters[1]["path"], masters[1]["sha256"]
        self.assertIn(path.replace("motion.npz", "motion.ue.json"), source_manifest(path, {path: digest}, self.home))
        only = plugin.call("kimodo_status", dict(id=status["id"], scope="masters"))
        self.assertEqual((only["code"], only["files"]), ("motion.master_verified", [row["path"] for row in masters]))
        validate(only["rlink"], json.loads(SCHEMA.read_text("utf8")))
        (folder/"02/motion.npz").write_bytes((folder/"01/motion.npz").read_bytes())
        self.assertEqual(plugin.call("kimodo_status", dict(id=status["id"]))["code"], "motion.artifact_changed")

    def test_a_finished_take_comes_onto_the_stage_unchanged(self):
        r = np.tile(solver.preset("stand")["joints"], (40, 1, 1, 1))
        r[:, 12] = Rotation.from_euler("x", 20*np.sin(np.arange(40)*.2)[:, None], degrees=True).as_matrix() @ r[:, 12]
        p = np.tile([0., 1., 0.], (40, 1))+np.arange(40)[:, None]*[0, 0, .01]
        np.savez(self.home/"inbox/take.npz", local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
        status = self.job("motion_scene", dict(performers=dict(a=dict(source="inbox/take.npz"), b=dict(source="inbox/take.npz", place=dict(position=[1, 0, 2], yawDegrees=90), startFrame=10))))
        self.assertEqual(status["result"]["frames"], 50)
        a, b = self.motion(status), self.motion(status, 1)
        self.assertTrue(np.array_equal(a["local_rot_mats"][:40], r.astype(np.float32)) and np.array_equal(a["root_positions"][:40], p.astype(np.float32)))
        self.assertTrue(np.array_equal(b["local_rot_mats"][10:, 1:], r[:, 1:].astype(np.float32)))
        np.testing.assert_allclose(b["root_positions"][[0, 10, 49]], [[1, 1, 2], [1, 1, 2], [1.39, 1, 2]], atol=1e-6)
        self.assertEqual([row["edited"] for row in status["result"]["performers"]], [False, False])
        # One more touch bends the arm it names and nothing else.
        meet = self.job("motion_scene", dict(performers=dict(a=dict(source="inbox/take.npz", sourceEnd=30), b=dict(place=dict(position=[0, 0, 1.0], yawDegrees=180), poses=[pose(0)])), touches=[
            touch("a.right-hand", "b.right-hand", 14, 26)]))
        self.assertTrue(meet["result"]["touches"][0]["passed"])
        arm = list(solver.SIDES["right"]["hand"])
        same = [j for j in range(77) if j not in arm]
        self.assertTrue(np.array_equal(self.motion(meet)["local_rot_mats"][:, same], r[:30][:, same].astype(np.float32)))

    def test_hands_that_hold_each_other_in_finished_takes_meet_where_the_takes_have_them(self):
        """Two takes that were made apart, each with a hand up. Without this rule both hands went down beside the hips."""
        def take(name, side, at):
            args = dict(poses=[pose(0, **{side+"Hand": dict(position=at)})], layers=dict(alive=0), face=False, frames=40)
            motion_keys.validate(args, 40)
            stepped, _, sourced = motion_keys.walked(args, None, 40)
            r, p, *_ = solver.solve(stepped, None, 40, sourced)
            np.savez(self.home/f"inbox/{name}.npz", local_rot_mats=np.asarray(r, np.float32), root_positions=np.asarray(p, np.float32))
            return dict(source=f"inbox/{name}.npz")

        def hand(status, k, side):
            data = self.motion(status, k)
            turned, xyz = solver.forward(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), SK, cast_solve.offsets())
            axes, at = body.frame(dict(global_rot_mats=turned, posed_joints=xyz), side+"-hand")
            return axes[:, :, 0]*solver.SIDES[side]["sign"], at
        first, second, beside = take("one", "left", [.34, 1.56, .22]), take("two", "right", [-.34, 1.46, .26]), dict(position=[.74, 0, 0])
        hold = [touch("a.left-hand", "b.right-hand", 10, 30)]
        alone = self.job("motion_scene", dict(performers=dict(a=first, b=dict(second, place=beside))))
        both = self.job("motion_scene", dict(performers=dict(a=first, b=dict(second, place=beside)), touches=hold))
        self.assertTrue(both["result"]["touches"][0]["passed"], both["result"]["touches"])
        (way_a, a), (way_b, b), (was_a, one), (was_b, two) = (hand(status, k, side) for status in (both, alone) for k, side in ((0, "left"), (1, "right")))
        np.testing.assert_allclose((a+b)[20]/2, (one+two)[20]/2, atol=.03)
        for now, was in ((way_a, was_a), (way_b, was_b)):
            self.assertGreater(float(now[20] @ was[20]), .7)
        # Somebody without a take comes to the hand of the one who has it.
        came = self.job("motion_scene", dict(performers=dict(a=first, b=dict(place=beside, poses=[pose(0)])), touches=hold))
        self.assertTrue(came["result"]["touches"][0]["passed"], came["result"]["touches"])
        self.assertLess(np.linalg.norm(hand(came, 0, "left")[1][20]-one[20]), .05)
        # And a place that is asked for counts more.
        asked = self.job("motion_scene", dict(performers=dict(a=first, b=dict(second, place=beside)), touches=[dict(hold[0], meetAt=[.37, 1.2, .3])]))
        self.assertLess(np.linalg.norm(hand(asked, 0, "left")[1][10]-[.37, 1.2, .3]), .05)

    def test_held_hands_turn_calmly_wherever_the_takes_have_them(self):
        """Only the numbers, without a solver: arms that rise at the sides point at each other, and how far they are raised hangs on a few centimetres."""
        n, up, ahead, left = 60, *np.eye(3)[[1, 2, 0]]
        frame = dict(a=np.tile(ahead, (n, 1)), b=np.tile(ahead, (n, 1)))
        noise = np.random.default_rng(2).normal(0, .01, (2, n, 3))

        def held(first, second):
            """The two finger directions of the takes in, those of the held hands and the back of the leading one out."""
            def actor(way, sign):
                way = way/np.linalg.norm(way, axis=1, keepdims=True)
                axes = np.zeros((n, 3, 3))
                axes[:, :, 0] = way*sign
                return SimpleNamespace(brought=lambda part: (axes, None))
            still = SimpleNamespace(n=n, fronts=frame.__getitem__, actors=dict(a=actor(first, solver.SIDES["left"]["sign"]), b=actor(second, solver.SIDES["right"]["sign"])))
            fingers, back = cast_solve.Stage.holding(still, dict(who="a.left-hand", on="b.right-hand", kind="hold"))
            return fingers["a.left-hand"], fingers["b.right-hand"], back
        high = np.radians(np.linspace(-20, 40, n))[:, None]
        rising = [sign*left*np.cos(high)+up*np.sin(high)+row for sign, row in zip((1, -1), noise)]
        hanging, forward = (np.tile(way, (n, 1)) for way in (-up+.2*ahead, ahead+.2*up))
        for name, ways in dict(rising=rising, hanging=[hanging]*2, forward=[forward]*2, raised=[np.tile(up+.1*ahead, (n, 1))]*2, against=[np.tile(left, (n, 1)), np.tile(-left, (n, 1))]).items():
            with self.subTest(name):
                one, other, back = held(*ways)
                for v in (one, other, back):
                    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1., atol=1e-9)
                    self.assertLess(np.degrees(np.arccos(np.clip((v[1:]*v[:-1]).sum(1), -1, 1))).max(), 12.)
                for v in (one, other):                      # The palms lie on each other, whatever way the fingers go.
                    np.testing.assert_allclose((v*back).sum(1), 0., atol=1e-9)
        self.assertGreater(float((held(hanging, hanging)[0] @ -up).min()), .95)
        self.assertGreater(float((held(forward, forward)[0]*forward).sum(1).min()), .99)
        self.assertGreater(float((held(forward, forward)[2] @ up).min()), .95)

    def test_finished_takes_that_are_longer_than_a_scene_are_not_cut_in_silence(self):
        r, p = np.tile(solver.preset("stand")["joints"], (1520, 1, 1, 1)), np.tile([0., 1., 0.], (1520, 1))
        np.savez(self.home/"inbox/long.npz", local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
        args = dict(performers=dict(a=dict(source="inbox/long.npz"), b=dict(source="inbox/long.npz", place=dict(position=[1, 0, 0]))))
        stage = cast_solve.Stage(args)
        self.assertEqual(stage.n, 1500)
        self.assertRegex(stage.notes[0], "go on to frame 1520.*The rest was left out.*blendFrames 12")
        self.assertEqual([cast_solve.Stage(dict(args, frames=frames)).notes for frames in (900, 1500)], [[], []])

    def test_a_long_scene_is_whole_again_only_with_frames_in_common(self):
        """The recipe for a scene longer than one may be, in small: three parts of one take in which both walk on, cut as the parts of a long scene are."""
        r = np.tile(solver.preset("stand")["joints"], (100, 1, 1, 1))
        p = np.tile([0., 1., 0.], (100, 1))+np.arange(100)[:, None]*[0, 0, .012]
        np.savez(self.home/"inbox/walk.npz", local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
        whole = self.job("motion_scene", dict(performers=dict(a=dict(source="inbox/walk.npz"), b=dict(source="inbox/walk.npz", place=dict(position=[1, 0, 0])))))
        path = whole["result"]["scene"]

        def joined(edges, **more):
            status = self.job("motion_compose", dict(clips=[dict(source=path, startFrame=a, endFrame=b) for a, b in edges], **more))
            ends = [np.linalg.norm(self.motion(status, k)["root_positions"][-1]-self.motion(whole, k)["root_positions"][-1]) for k in (0, 1)]
            return status["result"]["frames"], max(ends)
        frames, off = joined(((0, 44), (32, 76), (64, 100)), blendFrames=12)
        self.assertEqual(frames, 100)
        self.assertLess(off, 1e-5)
        # One frame in common and the usual blend: every join loses eleven frames, and the parts are moved to meet at the wrong moments.
        frames, off = joined(((0, 33), (32, 65), (64, 100)))
        self.assertEqual(frames, 78)
        self.assertGreater(off, .2)

    def test_whole_scenes_are_cut_and_looped_in_step(self):
        lean = dict(pelvis=dict(position=[0, .99, .03]), spine=dict(leanDegrees=7, twistDegrees=12))
        whole = self.job("motion_scene", pair([pose(0), pose(26, **lean), pose(50, **lean)], [pose(0), pose(28, **lean), pose(50, **lean)], frames=71,
                                              touches=[touch("a.right-hand", "b.right-hand", 28, 52)]))
        path = whole["result"]["scene"]
        joined = self.job("motion_compose", dict(clips=[dict(source=path, endFrame=44), dict(source=path, startFrame=34)], blendFrames=10))
        self.assertEqual(joined["result"]["frames"], 71)
        self.assertEqual([(row["startFrame"], row["endFrame"], row["passed"]) for row in joined["result"]["touches"]], [(28, 52, True)])
        self.assertLess(joined["result"]["touches"][0]["maxErrorMetres"], 1e-3)
        for k in (0, 1):
            one, two = (self.motion(status, k)["posed_joints"] for status in (joined, whole))
            np.testing.assert_allclose(one[:16], two[:16], atol=1e-5)
            np.testing.assert_allclose(one[64:], two[64:], atol=1e-5)
            # The arm that shakes hands across the cut is solved again, the hand itself is where it was.
            self.assertLess(np.linalg.norm(one-two, axis=2).max(), .05)
            self.assertLess(np.linalg.norm(one-two, axis=2)[28:52, NAMES.index("RightHand")].max(), 1e-3)
        fast = self.job("motion_compose", dict(clips=[dict(source=path, speed=2)]))
        np.testing.assert_allclose(self.motion(fast)["posed_joints"][::7], self.motion(whole)["posed_joints"][::14], atol=1e-5)
        walk = lambda: [dict(pose(0), move="walk", pelvis=dict(position=[0, 1, 0])), pose(80, pelvis=dict(position=[0, 1, 2.2]))]  # noqa: E731
        stroll = self.job("motion_scene", dict(performers=dict(a=dict(place=dict(position=[-.28, 0, 0]), poses=walk()), b=dict(place=dict(position=[.28, 0, 0]), poses=walk())), touches=[
            touch("a.left-hand", "b.right-hand", 0, 81)]))
        loop = self.job("motion_loop", dict(source=stroll["result"]["scene"], startFrame=20, endFrame=51, loopMode="travel"))
        self.assertIn("sidewaysDriftMetres", loop["result"]["loop"]["after"])
        self.assertTrue(loop["result"]["touches"][0]["passed"])
        ways = []
        for k in (0, 1):
            data = self.motion(loop, k)
            np.testing.assert_allclose(data["local_rot_mats"][0], data["local_rot_mats"][-1], atol=1e-6)
            ways.append(data["root_positions"][-1]-data["root_positions"][0])
        np.testing.assert_allclose(ways[0], ways[1], atol=1e-6)
        rounds = self.job("motion_compose", dict(clips=[dict(source=loop["result"]["scene"], repeat=3)]))
        self.assertEqual(rounds["result"]["frames"], 91)
        self.assertTrue(rounds["result"]["touches"][0]["passed"])
        with self.assertRaisesRegex(ValueError, "single motion among whole scenes"):
            files.admit("motion_compose", dict(clips=[dict(source=path), dict(source="inbox/a.npz")]))
        with self.assertRaisesRegex(ValueError, "lockFeet works on one performer"):
            files.admit("motion_loop", dict(source=path, loopMode="travel", lockFeet=True))

    def test_performers_of_different_size_meet_and_are_cut_alike(self):
        args = ThingTests().passing()
        args["performers"]["b"]["characterScale"] = .9
        for row in args["performers"]["b"]["poses"]:
            row["pelvis"] = dict(position=[0, .9, 0])
        args["performers"]["b"]["poses"][0]["head"] = dict(lookAt="a.head")
        args["performers"]["a"]["poses"][0]["head"] = dict(lookAt="cup")
        status = self.job("motion_scene", args)
        result, receipt = status["result"], status["rlink"]
        self.assertTrue(result["touches"][0]["passed"], result["warnings"])
        self.assertEqual([row.get("characterScale", 1) for row in result["performers"]], [1, .9])
        self.assertEqual([row["name"] for row in receipt["performers"]], ["a", "b"])
        # The master is in metres of the reference body, the cup in those of the scene.
        b = self.motion(status, 1)
        self.assertAlmostEqual(float(b["root_positions"][0, 1]), 1., delta=.01)
        cup = json.loads((self.home/"jobs"/status["id"]/"objects.json").read_text("utf8"))["objects"][0]
        hand = b["posed_joints"][60, NAMES.index("LeftHand")]*.9
        self.assertLess(np.linalg.norm(np.array(cup["positions"][60])-hand), .16)
        joined = self.job("motion_compose", dict(clips=[dict(source=result["scene"], endFrame=50), dict(source=result["scene"], startFrame=40)], blendFrames=10))
        self.assertTrue(joined["result"]["touches"][0]["passed"], joined["result"]["warnings"])
        np.testing.assert_allclose(self.motion(joined, 1)["posed_joints"][-1], b["posed_joints"][-1], atol=2e-3)

    def test_a_look_at_a_point_and_a_failure_in_the_write_out(self):
        """What is solved is delivered, whatever breaks after it, and it says what is missing."""
        args = pair([pose(0, head=dict(lookAt=[0, .6, 5.1])), pose(30, head=dict(lookAt="b.head"))], touches=[touch("a.right-hand", "b.right-hand", 24, 44)])
        self.assertTrue(self.job("motion_scene", args)["result"]["passed"])
        for module, name, text in (("motion_face", "act", "eyes and mouth"), ("motion_cast_check", "measure", "could not be measured"), ("motion_cast_files", "judge", "could not be judged"),
                                   ("motion_cast_files", "companions", "files beside the motions")):
            with self.subTest(name), patch(f"{module}.{name}", side_effect=TypeError("unhashable type: 'list'")):
                result = self.job("motion_scene", args)["result"]
                self.assertTrue(any(text in row and "unhashable type" in row for row in [*result["warnings"], *result["performers"][0]["warnings"]]), result["warnings"])
                self.assertEqual(result["passed"], name in ("act", "companions"))
                self.assertEqual(len(engine.arrays(self.home/result["performers"][1]["path"])["root_positions"]), 61)

    def test_things_come_along_into_the_next_scene(self):
        cup = self.job("motion_scene", ThingTests().passing())
        path = cup["result"]["scene"]
        joined = self.job("motion_compose", dict(clips=[dict(source=path, endFrame=30), dict(source=path, startFrame=22)], blendFrames=8))
        folder = self.home/"jobs"
        one, two = (json.loads((folder/x["id"]/"objects.json").read_text("utf8"))["objects"][0] for x in (cup, joined))
        np.testing.assert_allclose(one["positions"], two["positions"], atol=2e-3)
        self.assertEqual(one["held"], two["held"])
        # One of the two on another stage brings the cup that it has first.
        name = cup["result"]["performers"][0]["path"]
        again = self.job("motion_scene", dict(performers=dict(x=dict(source=name, place=dict(position=[0, 0, 1])), y=dict(place=dict(position=[2, 0, 0]), poses=[pose(0)]))))
        thing = json.loads((folder/again["id"]/"objects.json").read_text("utf8"))["objects"][0]
        self.assertEqual((thing["name"], thing["held"][0]["joint"]), ("cup", "x.left-hand"))
        np.testing.assert_allclose(np.array(thing["positions"])[:, 2], np.array(one["positions"])[:, 2]+1, atol=1e-5)

    def test_the_picture_shows_every_touch_and_all_performers(self):
        status = self.job("motion_scene", pair(touches=[touch("a.right-hand", "b.right-hand", 24, 44)]))
        folder, scene = files.opened(status["result"]["scene"])
        fps, film, sheet = picture.wanted({}, scene)
        self.assertEqual((fps, len(film), len(sheet), sheet[0]), (30, 61, 12, 0))
        self.assertIn(24, sheet)
        self.assertEqual(picture.wanted(dict(frames=[3, 60]), scene)[2], [3, 60])
        said = []
        self.assertEqual(picture.wanted(dict(frames=[3, 61]), scene, said)[2], [3, 60])
        self.assertIn("frame 61", said[0])
        self.assertEqual([(row["place"], row["frame"], row["bad"]) for row in picture.closeups(scene)], [("a.right-hand", 34, False)])
        # A scene in which a hand takes a thing is seen from the side of the hands as well.
        cup, passing = files.opened(self.job("motion_scene", ThingTests().passing())["result"]["scene"])
        self.assertEqual([row["place"] for row in picture.closeups(passing)], ["b.left-hand"])
        picture.Shown(cup).eye("front", [0, 30, 65])
        shown = picture.Shown(folder)
        for view in picture.VIEWS:
            eye = shown.eye(view, [0, 30, 60])
            self.assertAlmostEqual(abs(float(np.linalg.det(np.stack((eye["right"], eye["up"], eye["back"]))))), 1, places=6)
            for frame in (0, 60):
                away = shown.points[frame]-eye["at"](frame)
                self.assertLess(max(np.abs(away @ eye["right"]).max(), np.abs(away @ eye["up"]).max()), eye["span"]/2)

    def test_one_performer_is_judged_and_drawn_with_the_partner_and_their_things(self):
        import motion_around
        import motion_interaction
        import motion_picture
        status = self.job("motion_scene", ThingTests().passing())
        giver, taker = (row["path"] for row in status["result"]["performers"])
        stage = motion_around.of_source(taker, engine.arrays(self.home/taker))
        self.assertEqual((list(stage.partners), [row["name"] for row in stage.objects]), (["a"], ["cup"]))
        # Of the two holds only the own one is left, and the cup is where the scene has it.
        self.assertEqual([(hold["joint"], hold["startFrame"]) for hold in stage.objects[0]["held"]], [("left-hand", 34)])
        self.assertLess(np.linalg.norm(stage.moving["cup"][1][40]-stage.palms["left"][0][40]), .12)
        other = motion_around.of_source(giver, engine.arrays(self.home/giver))
        np.testing.assert_allclose(other.xyz, stage.partners["a"].xyz, atol=1e-9)
        self.assertEqual([hold["endFrame"] for hold in other.objects[0]["held"]], [34])
        found = motion_interaction.of_file(taker, engine.arrays(self.home/taker), dict(interaction={}))
        self.assertEqual((found["scene"]["partners"], found["withPartners"]["touches"][0]["on"]), (["a"], "cup"))
        self.assertFalse([row["text"] for row in found["worst"] if "by itself" in row["text"]])
        # Both are in the picture, and the partner never hides this person.
        cells = motion_picture.cells_of(stage, ["front", "side"], [10, 40])
        for cell in cells:
            self.assertGreater(cell["eye"]["wide"], 1.2)
            self.assertIn(motion_picture.seen_past(stage, stage.partners["a"], cell), (.25, 1.))

    def test_finished_takes_for_both_sides_of_a_car_meet_at_one_car(self):
        """The way to another car: fit one performance to its two sides, then put both takes on one stage."""
        stroke = dict(name="door", drive=dict(strokes=[dict(to=30, startFrame=18, endFrame=32)]))
        still = dict(layers=dict(alive=0), face=False)
        one = self.job("motion_keyframe", dict(frames=50, kits=[dict(preset="suv")], poses=KitTests.opening(), objects=[stroke], **still))
        path = f"jobs/{one['id']}/motion.npz"
        scene = dict(kits=[dict(preset="suv", sides="both", position=[1., 0, 2.], yawDegrees=40)], performers=dict(
            a=dict(source=path, kit="left"), b=dict(source=path, startFrame=12, place=dict(position=[6, 0, 0]))))
        status = self.job("motion_scene", scene)
        folder = self.home/"jobs"/status["id"]
        things = {row["name"]: row for row in json.loads((folder/"objects.json").read_text("utf8"))["objects"]}
        self.assertEqual(sorted(things), ["b-door", "door", "right-door"])                       # The left door is the one of the take.
        saved = json.loads((folder/"scene.json").read_text("utf8"))
        self.assertIn("left-roof", [row["name"] for row in saved["obstacles"]])
        self.assertNotIn("left-door-leaf", [row["name"] for row in saved["obstacles"]])
        turned, hinge = (np.array(things["door"][key][25]) for key in ("quaternions", "positions"))
        hand = body.frame(dict(posed_joints=(data := self.motion(status))["posed_joints"].astype(float), global_rot_mats=data["global_rot_mats"].astype(float)), "left-hand")[1]
        self.assertLess(np.linalg.norm(Rotation.from_quat(turned).inv().apply(hand[25]-hinge)-np.array(motion_kit_handle())), .03)
        with self.assertRaisesRegex(ValueError, "comes along with the finished take"):
            checked(dict(scene, objects=[dict(name="left-door", drive=stroke["drive"])]))

    def test_shipped_ride_opens_and_shuts_both_doors(self):
        """Without the default life, which only takes time here. The poses are the same."""
        request = quiet(plugin.call("motion_guide", dict(example="ride-together"))["example"]["request"])
        result = self.job("motion_scene", request)["result"]
        self.assertTrue(result["passed"], (result["warnings"], [row["warnings"] for row in result["performers"]]))
        self.assertEqual([[(part["name"], len(part["shutFrames"]), "flags" in part) for part in row["parts"]] for row in result["performers"]], [[("left-door", 2, False)], [("right-door", 2, False)]])
        self.assertEqual((result["between"], [row.get("clearance") for row in result["performers"]]), ([], [None, None]))
        self.assertGreaterEqual(len(result["looks"][0]["eyeContact"]), 3)
        # Nobody is blamed for the door of the other one, or for the other one's head.
        self.assertEqual([[at for at in row["interaction"]["worst"] if at["category"] == "parts" and at["severity"] == "error"] for row in result["performers"]], [[], []])

    def test_what_the_poses_do_by_themselves_does_not_cost_the_life(self):
        """The crate as 2.1.0 shipped it: the poses put all hands 4 cm into it. That is told, and holding back breath and sway would not change it."""
        request = plugin.call("motion_guide", dict(example="carry-crate-together"))["example"]["request"]
        for spec in request["performers"].values():
            spec["poses"] = [row for row in spec["poses"] if "beside the crate" not in row.get("name", "") and "to the sides" not in row.get("name", "")]
            for row in spec["poses"]:
                for key in ("leftHand", "rightHand"):
                    if row.get(key, {}).get("space") == "crate":
                        row[key].update(position=[np.sign(row[key]["position"][0])*.27, *row[key]["position"][1:]], fingers=dict(thumb=.35, index=.55, middle=.6, ring=.6, pinky=.6))
        stage = cast_solve.Stage(checked(request))
        stage.play()
        self.assertEqual([actor.eased for actor in stage.actors.values()], [[], []])
        self.assertTrue(all(actor.plain is not None for actor in stage.actors.values()))

    def test_shipped_scenes_are_clean(self):
        for name in ("handshake-pass-cup", "slip-hook-stagger", "carry-crate-together", "pull-up-from-bench"):
            with self.subTest(name):
                shipped = plugin.call("motion_guide", dict(example=name))["example"]
                self.assertEqual(shipped["tool"], "motion_scene")
                result = self.job("motion_scene", shipped["request"])["result"]
                self.assertTrue(result["passed"], (result["warnings"], [row["warnings"] for row in result["performers"]]))
                self.assertEqual((result["between"], [row["passed"] for row in result["performers"]]), ([], [True, True]))
                self.assertTrue(all(row["passed"] for row in result["touches"]))


class SchemaTests(unittest.TestCase):
    def test_documented_example_runs_as_written(self):
        asked = []
        for name, title in (("MOTION_2.md", "## 两个以上角色同台"), ("MOTION_2_EN.md", "## Several performers in one scene")):
            text = Path(__file__).with_name(name)
            if not text.is_file():
                continue                            # A release ships one language.
            section = text.read_text("utf8").split(title)[1].split("\n## ")[0]
            asked.append(checked(json.loads(section.split("```json\n")[1].split("```")[0])))
            self.assertTrue(all(f"`{kind}`" in section for kind in cast.KINDS))
            self.assertTrue(all(place.split("-", 1)[-1] in section for place in cast.PLACES))
        found = check.measure(play(asked[0]))
        self.assertTrue(found["passed"], found["warnings"])
        self.assertEqual(json.dumps([row["touches"] for row in asked[:1]]), json.dumps([row["touches"] for row in asked[-1:]]))

    def test_places_in_poses_are_those_of_motion_keyframe_and_more(self):
        own, more = motion_keys.POSE["properties"], cast.FULL["properties"]["performers"]["additionalProperties"]["properties"]["poses"]["items"]["properties"]
        self.assertEqual(own.keys()-{"way"}, more.keys())           # The engine finds the body for one person, not for a scene.
        with self.assertRaises(ValidationError):
            validate(dict(frame=0, head=dict(lookAt="b.head")), motion_keys.POSE)
        validate(dict(frame=0, head=dict(lookAt="b.head")), cast._pose())


if __name__ == "__main__":
    unittest.main()
