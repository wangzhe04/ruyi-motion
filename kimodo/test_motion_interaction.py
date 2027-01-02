"""Every check of the interaction report with a take that has the fault and the same take without it."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import engine
import motion_interaction as judge
import motion_keys
import motion_keys_solve as solver
import motion_rules
import motion_selfclip
import motion_skin
from motion_around import Stage, of_request
from motion_quality import pose_tracks
import plugin

SK = compose.skeleton(77)
NAMES = list(SK.bone_order_names)
FLOOR = ["left-foot@ground", "right-foot@ground"]


def pose(frame, pelvis, yaw=0., **more):
    return dict(more, frame=frame, pelvis=dict(position=pelvis, yawDegrees=yaw), support=more.get("support", FLOOR))


def on_door(**more):
    return dict(dict(position=[.83, 1.04, -.055], space="door", thumb=[0, 1, 0], fingers="grip"), **more)


# A person pulls a cupboard door open by its bar, with eyes, weight and fingers in order. Nothing is wrong with it.
DOOR = dict(
    frames=96,
    objects=[dict(name="door", origin=[-.5, 0, .8], keys=[dict(frame=0, degrees=0), dict(frame=32, degrees=0), dict(frame=62, degrees=48)])],
    obstacles=[dict(name="leaf", boxMin=[-.5, .1, .8], boxMax=[.4, 2., .83], object="door", kind="panel"),
               dict(name="handle", shape="capsule", radius=.012, object="door", kind="handle", **{"from": [.33, .92, .745], "to": [.33, 1.16, .745]})],
    contacts=[dict(joint="right-hand", object="door", startFrame=27, endFrame=64)],
    poses=[
        pose(0, [.50, .995, .16], -8, leftFoot=dict(position=[.60, 0, .12], yawDegrees=0), rightFoot=dict(position=[.40, 0, .20], yawDegrees=-14)),
        pose(9, [.50, .995, .17], -10, head=dict(lookAt=[.33, 1.04, .745])),
        pose(21, [.48, .985, .23], -14, rightHand=dict(position=[.38, 1.04, .68], thumb=[0, 1, 0], fingers="open"), spine=dict(leanDegrees=9, twistDegrees=5),
             leftHand=dict(space="pelvis", position=[.26, -.02, .10], fingers="relaxed")),
        pose(27, [.48, .98, .25], -14, rightHand=on_door()),
        pose(32, [.50, .975, .22], -14, rightHand=on_door(), spine=dict(leanDegrees=4, twistDegrees=0), head=dict(lookAt=[0, 1.2, 1.4])),
        pose(48, [.57, .98, .10], -22, leftHand=dict(space="pelvis", position=[.30, .06, .16], fingers="relaxed"), spine=dict(leanDegrees=2, twistDegrees=-8)),
        pose(62, [.60, .98, .08], -28, rightHand=dict(position=[.83, 1.04, -.055], space="door", fingers="grip"), spine=dict(leanDegrees=2, twistDegrees=-12)),
        # Back around the free edge of the leaf, not through it.
        pose(69, [.60, .985, .09], -28, rightHand=dict(space="door", position=[1.06, 1.03, -.09], fingers="open")),
        pose(75, [.59, .985, .10], -26, rightHand=dict(position=[.38, .97, .12], fingers="open")),
        pose(82, [.57, .99, .11], -24, rightHand=dict(position=[.38, .90, .14], fingers="relaxed"), leftHand=dict(space="pelvis", position=[.24, -.04, .06], fingers="relaxed"),
             spine=dict(leanDegrees=4, twistDegrees=-6)),
        pose(95, [.55, .995, .13], -18, rightHand=dict(relax=True), spine=dict(leanDegrees=2, twistDegrees=-2))])
CHAIR = dict(name="chair", boxMin=[-.3, .38, -.25], boxMax=[.3, .46, .2])
SIT = dict(frames=80, obstacles=[CHAIR], poses=[
    pose(0, [0, .55, 0], support=["pelvis@chair", *FLOOR], pose=dict(preset="seated"), leftFoot=dict(position=[.12, 0, .30]), rightFoot=dict(position=[-.12, 0, .26])),
    pose(16, [0, .55, .02], support=["pelvis@chair", *FLOOR], spine=dict(leanDegrees=42), leftFoot=dict(position=[.12, 0, .22]), rightFoot=dict(position=[-.12, 0, .20])),
    pose(26, [0, .66, .13], spine=dict(leanDegrees=40)),
    pose(44, [0, .985, .25], spine=dict(leanDegrees=4)),
    pose(79, [0, .995, .25], spine=dict(leanDegrees=2))])


def standing(frames=60, name="relaxed", at=(0., 1., 0.)):
    r = np.tile(np.asarray(solver.preset(name)["joints"], float), (frames, 1, 1, 1))
    return r, np.tile(np.asarray(at, float), (frames, 1))


def stage(r, p, **more):
    return Stage(pose_tracks(r, p, SK, 30), SK, **more)


def kinds(rows, category=None):
    return {row["kind"] for row in rows if category in (None, row["category"])}


def found(what):
    judge.KNOWN.clear()
    return judge.judge(what)[1]


class Interaction(unittest.TestCase):
    solved = {}

    def take(self, request):
        """Solve a request once and give its stage."""
        key = repr(request)
        if key not in self.solved:
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp).resolve()
                (home / "jobs/a").mkdir(parents=True)
                with patch.object(plugin, "HOME", home), patch.object(engine, "HOME", home):
                    motion_keys.validate(request)
                    result = motion_keys.keyframe(home / "jobs/a", copy.deepcopy(request), lambda stage: None)
                    self.solved[key] = result, engine.arrays(home / "jobs/a/motion.npz")
        return of_request(request, self.solved[key][1], SK), self.solved[key][0]["keys"]

    def door(self, **changed):
        """The clean take with other things around the same body."""
        self.take(DOOR)
        return of_request(dict(copy.deepcopy(DOOR), **changed), self.solved[repr(DOOR)][1], SK)

    def told(self, what, kind, words, *, severity=("error", "warning")):
        rows = [row for row in found(what) if row["kind"] == kind]
        self.assertTrue(rows, f"{kind} is not found: {[r['text'] for r in found(what)]}")
        self.assertIn(rows[0]["severity"], severity)
        self.assertRegex(rows[0]["text"], words)
        self.assertGreater(len(rows[0]["fix"]), 20)
        return rows[0]

    def test_a_clean_take_is_left_alone(self):
        clean, keys = self.take(DOOR)
        self.assertEqual([row["text"] for row in found(clean) if row["severity"] != "note"], [])
        self.assertTrue(keys["passed"], keys["warnings"])
        report = keys["interaction"]
        self.assertGreaterEqual(report["score"], 95)
        self.assertEqual(report["scores"]["parts"], 100)
        self.assertEqual(report["counts"]["error"], 0)
        self.assertIn("legs", report["margins"])

    # ------------------------------------------------ parts

    def keyed(self, *keys):
        return self.door(objects=[dict(DOOR["objects"][0], keys=[dict(frame=f, degrees=d, **more) for f, d, more in keys])])

    def test_a_door_does_not_move_before_the_hand_is_there(self):
        row = self.told(self.keyed((0, 0, {}), (4, 0, {}), (24, 20, {}), (62, 48, {})), "moves_alone", r"starts to move by itself.*frame")
        self.assertEqual(row["severity"], "error")
        self.assertIn("contacts with object door", row["fix"])

    def test_a_door_does_not_gain_speed_after_the_hand_has_gone(self):
        free = self.keyed((0, 0, {}), (32, 0, {}), (62, 48, dict(ease="linear")), (72, 52, dict(ease="linear")), (82, 90, {}))
        self.told(free, "moves_alone", "speeds up by itself")
        # What a hand has pushed runs on and slows down.
        coasting = self.keyed((0, 0, {}), (32, 0, {}), (62, 48, dict(ease="linear")), (90, 64, dict(ease="decelerate")))
        self.assertNotIn("moves_alone", kinds(found(coasting)))

    def test_a_mechanism_with_its_own_report_is_not_judged_twice(self):
        wild = self.keyed((0, 0, {}), (4, 0, {}), (10, 75, dict(ease="linear")), (30, 0, dict(ease="linear")))
        own = {"moves_alone", "part_too_fast", "stops_dead", "brakes_alone", "too_heavy", "hand_flies"}
        self.assertTrue(own & kinds(found(wild)))
        wild.measured = {"door": dict(name="door", peakFrame=8, flags=["gains speed without a hand at frame 6", "slams"])}
        rows = found(wild)
        self.assertFalse(own & kinds(rows))
        self.assertEqual([row["text"] for row in rows if row["kind"] == "mechanism"], ["door gains speed without a hand at frame 6", "door slams"])
        wild.measured = {"door": dict(name="door", peakFrame=8)}
        self.assertEqual(kinds(found(wild), "parts"), set())
        powered = self.keyed((0, 0, {}), (70, 0, {}), (90, 60, {}))
        powered.objects = [dict(powered.objects[0], mechanism=dict(kind="hinge", powered=True))]
        self.assertNotIn("moves_alone", kinds(found(powered)))
        powered.objects = [dict(powered.objects[0], mechanism=dict(kind="hinge", powered=False))]
        self.assertIn("moves_alone", kinds(found(powered)))
        # In a scene the other person's door is judged in the other person's report.
        from motion_around import foreign
        mine = [dict(object="door", joint="left-hand", startFrame=0, endFrame=9)]
        rows = [powered.objects[0], dict(name="b.head"), dict(name="touches[0]")]
        self.assertEqual([row.get("foreign") for row in foreign(rows, mine+[dict(object="b.head")])], [None, True, True])
        powered.objects = foreign(powered.objects, ())
        self.assertFalse(kinds(found(powered)) & {"moves_alone", "part_too_fast", "stops_dead", "part_jumps", "brakes_alone"})

    def test_a_spring_may_move_a_door(self):
        keys = [dict(frame=0, degrees=0), dict(frame=70, degrees=0), dict(frame=90, degrees=60)]
        alone = dict(DOOR["objects"][0], keys=keys)
        self.assertIn("moves_alone", kinds(found(self.door(objects=[alone]))))
        with_motor = self.door(objects=[alone])
        with_motor.objects = [dict(alone, spring=True)]
        self.assertNotIn("moves_alone", kinds(found(with_motor)))

    def test_a_free_door_does_not_stop_dead_and_a_latch_may_stop_it(self):
        self.told(self.keyed((0, 0, {}), (32, 0, {}), (62, 48, dict(ease="linear")), (74, 80, dict(ease="linear"))), "stops_dead", "stops dead at frame")
        shut = lambda frames: self.door(objects=[dict(DOOR["objects"][0], origin=[-.5, 0, .8], keys=[  # noqa: E731
            dict(frame=0, degrees=0), dict(frame=32, degrees=0), dict(frame=62, degrees=48), dict(frame=64, degrees=48), dict(frame=64+frames, degrees=0, ease="linear")])])
        gentle = [row for row in found(shut(26)) if row["kind"] == "stops_dead"]
        self.assertEqual(gentle, [])

    def test_nobody_throws_a_door_at_five_metres_a_second(self):
        fast = self.keyed((0, 0, {}), (32, 0, {}), (40, 70, {}))
        row = self.told(fast, "part_too_fast", "edge of door goes")
        self.assertGreater(row["value"], motion_rules.FINDINGS["part_too_fast"].warning)
        self.assertNotIn("part_too_fast", kinds(found(self.keyed((0, 0, {}), (32, 0, {}), (62, 48, {})))))

    def test_fingers_close_before_the_door_moves(self):
        self.told(self.keyed((0, 0, {}), (25, 0, {}), (62, 48, {})), "no_grip_first", "Fingers close first")

    def test_a_door_does_not_run_away_from_the_hand(self):
        row = self.told(self.keyed((0, 0, {}), (32, 0, {}), (62, 75, {})), "hand_left_behind", "runs away from the right hand")
        self.assertGreater(row["value"], .1)

    # ------------------------------------------------ grips

    def moved_handle(self, **change):
        return self.door(obstacles=[DOOR["obstacles"][0], dict(DOOR["obstacles"][1], **change)])

    def test_a_palm_beside_the_handle_is_told_with_its_place(self):
        aside = self.moved_handle(**{"from": [.33, .92, .66], "to": [.33, 1.16, .66]})
        row = self.told(aside, "grip_beside", "palm is . cm beside handle")
        self.assertIn("in space door", row["fix"])

    def test_a_handle_runs_across_the_fingers(self):
        along = self.moved_handle(**{"from": [.33, 1.04, .62], "to": [.33, 1.04, .84]})
        row = self.told(along, "grip_along", "runs along the fingers")
        self.assertIn("thumb", row["fix"])

    def test_open_fingers_do_not_pull(self):
        request = copy.deepcopy(DOOR)
        for row in request["poses"]:
            if row.get("rightHand", {}).get("fingers") == "grip":
                row["rightHand"]["fingers"] = "open"
        self.told(self.take(request)[0], "grip_open", "stay open on handle")

    def test_a_hand_opens_before_it_takes_something(self):
        request = copy.deepcopy(DOOR)
        for row in request["poses"][:3]:
            row["rightHand"] = dict(row.get("rightHand", dict(position=[.28, .85, .25])), fingers="grip")
        self.told(self.take(request)[0], "arrives_closed", "comes to handle as a closed fist")

    def test_a_palm_that_faces_away_holds_nothing(self):
        clean = self.door()
        hand = NAMES.index("RightHand")
        turned = clean.turned.copy()
        turned[:, hand:hand+25] = turned[:, hand:hand+25] @ Rotation.from_euler("x", 180, degrees=True).as_matrix()
        clean.turned = turned
        scene = judge.Scene(clean)
        self.assertGreater(len(scene.touches), 0)
        aside = clean.palms["right"][0]-self.door().palms["right"][0]
        self.assertLess(np.abs(np.linalg.norm(aside, axis=1)).max(), .1)

    def test_a_palm_on_the_panel_is_judged_on_the_panel_and_not_on_the_handle_beside_it(self):
        """The last push on a car door: a flat palm beside the handle. It stood first in the list of every shipped take, with advice that would break it."""
        def outside(frame, x, z, yaw, **more):
            return pose(frame, [f"door-panel+{x}", .985, f"door-panel-{z}"], yaw, **more)
        request = dict(kits=[dict(preset="sedan")], frames=48, objects=[dict(name="door", drive=dict(at=36, strokes=[dict(to="closed", startFrame=14, endFrame=30)]))], poses=[
            outside(0, .49, .28, -34, spine=dict(leanDegrees=7), leftHand=dict(anchor="door-panel", hover=.12), head=dict(lookAt="handle-outside")),
            outside(11, .49, .28, -34, spine=dict(leanDegrees=9, sideDegrees=6), leftHand=dict(anchor="door-panel")),
            outside(20, .41, .275, -44, spine=dict(leanDegrees=11, sideDegrees=6), leftHand=dict(anchor="door-panel")),
            outside(31, .47, .24, -40, spine=dict(leanDegrees=7), leftHand=dict(space="pelvis", position=[.25, .06, .3], fingers="relaxed")),
            outside(47, .49, .24, -36, spine=dict(leanDegrees=2), leftHand=dict(relax=True))])
        push = self.take(motion_keys.prepared(request))[0]
        scene = judge.Scene(push)
        self.assertEqual({t["solid"].name for t in scene.touches if t["side"] == "left"}, {"door-leaf"})
        self.assertFalse([row["text"] for row in found(push) if row["category"] == "grip" and row["severity"] != "note"])
        # The same hand half turned away from the door is told, against the door.
        turned, hand = push.local.copy(), NAMES.index("LeftHand")
        turned[:, hand] = turned[:, hand] @ Rotation.from_euler("x", 90, degrees=True).as_matrix()
        away = of_request(motion_keys.prepared(request), dict(local_rot_mats=turned, root_positions=push.root), SK)
        rows = [row for row in found(away) if row["category"] == "grip" and row["severity"] != "note"]
        self.assertTrue(rows)
        self.assertFalse([row["text"] for row in rows if "handle" in row["text"]])
        # A body too far off to reach it is told about the panel as well.
        far = copy.deepcopy(request)
        for row in far["poses"][:3]:
            row["pelvis"]["position"][2] = "door-panel-.62"
        texts = [row["text"] for row in found(self.take(motion_keys.prepared(far))[0]) if row["category"] == "grip"]
        self.assertFalse([text for text in texts if "handle" in text], texts)
        self.assertRegex(" ".join(row["text"] for row in rows), "its palm looks [0-9]+ degrees past it|palm [0-9]+ degrees away from the way it goes")

    # ------------------------------------------------ eyes and effort

    def test_the_eyes_go_to_the_handle_first(self):
        request = copy.deepcopy(DOOR)
        request["poses"][1]["head"] = dict(lookAt=[3., 1.6, .2])
        del request["poses"][4]["head"]
        row = self.told(self.take(request)[0], "never_looks", "eyes never go to handle", severity=("warning", "note"))
        self.assertIn("head.lookAt", row["fix"])

    def test_a_door_is_pulled_with_the_body(self):
        request = copy.deepcopy(DOOR)
        for row in request["poses"]:
            row["pelvis"] = dict(position=[.52, .98, .20], yawDegrees=-16)
            row["spine"] = dict(leanDegrees=6, twistDegrees=0)
        self.told(self.take(request)[0], "arm_alone", "right arm alone moves door")

    def test_who_rises_has_the_weight_over_the_feet(self):
        self.assertEqual(kinds(found(self.take(SIT)[0]), "effort"), set())
        request = copy.deepcopy(SIT)
        for row in request["poses"]:
            row["spine"] = dict(leanDegrees=0)
            row["pelvis"]["position"][2] = min(.02, row["pelvis"]["position"][2])
        for row in request["poses"][:2]:
            row.update(leftFoot=dict(position=[.12, 0, .52]), rightFoot=dict(position=[-.12, 0, .50]))
        row = self.told(self.take(request)[0], "rises_behind_feet", "away from the feet when the hips leave the seat")
        self.assertIn("spine.leanDegrees", row["fix"])

    def test_a_body_is_let_down_on_a_seat(self):
        def sit(frames):
            return dict(frames=70, obstacles=[CHAIR], poses=[
                pose(0, [0, .99, .22], leftFoot=dict(position=[.12, 0, .24]), rightFoot=dict(position=[-.12, 0, .22])),
                pose(14, [0, .985, .22]), pose(14+frames, [0, .55, .0], support=["pelvis@chair", *FLOOR], spine=dict(leanDegrees=24)),
                pose(69, [0, .55, -.02], support=["pelvis@chair", *FLOOR], spine=dict(leanDegrees=6))])
        self.told(self.take(sit(7))[0], "drops_on_seat", "hips hit the seat")
        self.assertNotIn("drops_on_seat", kinds(found(self.take(sit(32))[0])))

    # ------------------------------------------------ support

    def test_a_body_does_not_hang_in_the_air(self):
        box = [dict(name="far", boxMin=[3, 0, 3], boxMax=[4, 1, 4])]
        r, p = standing()
        self.assertEqual(kinds(found(stage(r, p, obstacles=box)), "support"), set())
        p[20:44, 1] += .25
        row = self.told(stage(r, p, obstacles=box), "floats", "Nothing carries the body in frames 20 to 43")
        self.assertEqual(row["severity"], "error")
        # A jump is no floating: it goes as gravity says.
        r, p = standing()
        t = np.arange(18)/30
        p[20:38, 1] += 2.85*t-4.905*t*t
        self.assertNotIn("floats", kinds(found(stage(r, p, obstacles=box))))
        # Without a scene nobody knows what the body sits on.
        r, p = standing()
        p[:, 1] += .25
        self.assertIn("unknown_support", kinds(found(stage(r, p))))

    def test_a_slow_body_keeps_its_weight_over_its_feet(self):
        box = [dict(name="far", boxMin=[3, 0, 3], boxMax=[4, 1, 4])]
        r, p = standing()
        tip = Rotation.from_euler("x", 24, degrees=True).as_matrix()
        r[:, 0] = tip @ r[:, 0]
        hips = pose_tracks(*standing(), SK, 30)["posed_joints"][:, NAMES.index("LeftFoot")].mean(axis=0)*[0, 1, 1]
        p = (p-hips) @ tip.T+hips
        self.told(stage(r, p, obstacles=box), "off_balance", "weight hangs")

    def test_who_stands_still_beside_the_own_soles_hears_it_early(self):
        """A body that hangs back from the ankles by 10 degrees. Before, nothing was said up to 10 cm, and the size of a foot came on top of that."""
        box, soles = [dict(name="far", boxMin=[3, 0, 3], boxMax=[4, 1, 4])], "beside the soles"
        hips = pose_tracks(*standing(), SK, 30)["posed_joints"][:, NAMES.index("LeftFoot")].mean(axis=0)*[0, 1, 1]

        def leaning(degrees):
            (r, p), tip = standing(), Rotation.from_euler("x", degrees, degrees=True).as_matrix()
            r[:, 0] = tip @ r[:, 0]
            return r, (p-hips) @ tip.T+hips
        said = lambda what: [row for row in found(what) if row["kind"] == "off_balance"]      # noqa: E731
        r, p = leaning(-10)
        row = self.told(stage(r, p, obstacles=box), "off_balance", soles)
        self.assertEqual(row["severity"], "warning")
        self.assertIn("towards +Z", row["fix"])
        self.assertEqual((row["expected"], row["unit"]), ([0, .04], "m"))
        # The old score compares old and new takes, so it knows nothing of this.
        new = judge.report(stage(r, p, obstacles=box))
        with motion_rules.by(63):
            self.assertEqual(said(stage(r, p, obstacles=box)), [])
            old = judge.report(stage(r, p, obstacles=box))
        self.assertEqual((new["score"], new["scores"]), (old["score"], old["scores"]))
        self.assertLess(new["scoreV2"], old["scoreV2"])
        # Who has the weight over the feet, goes on or holds on to something that stands there, hears nothing.
        self.assertEqual(said(stage(*leaning(0), obstacles=box)), [])
        self.assertEqual(said(stage(r, p+np.arange(len(p))[:, None]*[0., 0., .012], obstacles=box)), [])

    def test_balance_severity_uses_the_full_run(self):
        r, p = standing()
        tip = Rotation.from_euler("x", 32, degrees=True).as_matrix()
        hips = pose_tracks(r, p, SK, 30)["posed_joints"][:, NAMES.index("LeftFoot")].mean(axis=0)*[0, 1, 1]
        r[:, 0] = tip @ r[:, 0]
        what = stage(r, (p-hips) @ tip.T+hips+[0., .105, 0.], obstacles=[dict(name="far", boxMin=[3, 0, 3], boxMax=[4, 1, 4])])
        for end in (60, 13, 12):
            report = judge.report(what, every=True, window=(0, end))
            balance, = [row for row in report["findings"] if row["kind"] == "off_balance"]
            self.assertEqual((balance["frames"], balance["severity"], report["scoresV2"]["support"]), ([0, end], "error", 65))

    # ------------------------------------------------ joints and flow

    def test_opposing_bends_do_not_hide_a_folded_neck(self):
        r, p = standing()
        r[:, 5:7] = Rotation.from_euler("x", [[120], [-120]], degrees=True).as_matrix()
        what = stage(r, p)
        report = judge.report(what, every=True)
        with motion_rules.by(4):
            previous = judge.report(what, every=True)
        self.assertEqual(report["score"], previous["score"])
        self.assertLess(report["scoreV2"], previous["scoreV2"])
        self.assertEqual({one["part"] for one in report["findings"] if one["category"] == "joints" and one["severity"] == "error"}, {"Neck2", "Head"})

    def test_reducing_a_nod_does_not_create_a_local_bend(self):
        r, p = standing(30, "stand")
        r[:, 5] = Rotation.from_euler("x", 100., degrees=True).as_matrix()
        before = stage(r, p)
        args = dict(base=dict(degrees="added"), layers=dict(alive=0),
                    poses=[dict(frame=f, head=dict(pitchDegrees=-50)) for f in (0, 29)])
        stepped, _, sourced = motion_keys.walked(args, (r, p), 30)
        after = stage(*solver.solve(stepped, (r, p), 30, sourced)[:2])
        np.testing.assert_allclose(judge.angles(after)["neckBend", "Neck2"], 87.5, atol=.01)
        report = judge.report(after, before=before, every=True)
        self.assertEqual(report["findings"], [])
        self.assertEqual((report["score"], report["scoreV2"]), (100, 100))

    def test_an_unchanged_nod_can_hide_a_worse_local_bend(self):
        r, p = standing(30, "stand")
        r[:, 5] = Rotation.from_euler("x", 90., degrees=True).as_matrix()
        before = stage(r.copy(), p)
        r[:, 5:7] = Rotation.from_euler("x", [[150], [-60]], degrees=True).as_matrix()
        report = judge.report(stage(r, p), before=before, every=True)
        self.assertEqual([(row["kind"], row["part"]) for row in report["findings"]], [("joint_neckBend", "Neck2")])
        self.assertEqual(report["score"], 100)
        self.assertLess(report["scoreV2"], 100)

    def test_new_frames_exclude_the_gap_between_bends(self):
        r, p = standing(30, "stand")
        r[10:13, 5] = Rotation.from_euler("x", 90., degrees=True).as_matrix()
        before = stage(r.copy(), p)
        r[15:18, 5] = r[10, 5]
        report = judge.report(stage(r, p), before=before, every=True)
        nod, = [row for row in report["findings"] if row["kind"] == "joint_neckNod"]
        self.assertEqual(nod["newFrames"], [[15, 18]])
        self.assertNotIn("joint_neckBend", kinds(report["findings"]))
        before = stage(r.copy(), p)
        r[13:15, 5] = r[10, 5]
        report = judge.report(stage(r, p), before=before, every=True)
        nod, = [row for row in report["findings"] if row["kind"] == "joint_neckNod"]
        self.assertEqual(nod["newFrames"], [[13, 15]])

    def test_extended_bend_keeps_the_peak_but_targets_the_added_frames(self):
        r, p = standing(30, "stand")
        r[10:15, 5] = Rotation.from_euler("x", 120., degrees=True).as_matrix()
        before = stage(r.copy(), p)
        r[15:28, 5] = Rotation.from_euler("x", 90., degrees=True).as_matrix()
        report = judge.report(stage(r, p), before=before, every=True)
        nod, = [row for row in report["findings"] if row["kind"] == "joint_neckNod"]
        self.assertEqual((nod["frame"], nod["value"], nod["newFrames"]), (10, 120., [[15, 28]]))
        self.assertIn("frame 15", nod["fix"])

    def test_a_local_bend_inside_a_gap_in_a_nod_is_reported(self):
        r, p = standing(30, "stand")
        r[10:13, 5] = Rotation.from_euler("x", 90., degrees=True).as_matrix()
        before = stage(r.copy(), p)
        r[13:18, 5] = r[10, 5]
        r[13:15, 6] = Rotation.from_euler("x", -90., degrees=True).as_matrix()
        report = judge.report(stage(r, p), before=before, every=True)
        neck = {row["kind"]: row["newFrames"] for row in report["findings"] if row["kind"] == "joint_neckNod" or row.get("part") == "Neck2"}
        self.assertEqual(neck, dict(joint_neckNod=[[15, 18]], joint_neckBend=[[13, 18]]))

    def test_an_edit_cannot_inherit_a_worse_or_longer_bend(self):
        def bent(a, b):
            r, p = standing()
            r[a:b, 5] = Rotation.from_euler("x", 90., degrees=True).as_matrix()
            what = stage(r, p)
            return [row for row in judge.joints(judge.Scene(what), judge.Request(what)) if row["kind"] == "joint_neckNod"]
        old = bent(10, 13)
        self.assertEqual(old[0]["severity"], "warning")
        for a in (0, 16):
            new = bent(a, 60)
            self.assertEqual(new[0]["severity"], "error")
            changed, = judge.settled(new, old)
            self.assertEqual((changed["severity"], changed["frames"]), ("error", [a, 60]))
            if a == 0:
                self.assertEqual(changed["newFrames"], [[0, 10], [13, 60]])
        self.assertTrue(judge.settled(bent(13, 16), old))
        self.assertTrue(judge.settled([dict(old[0], severity="error")], old))
        self.assertFalse(judge.settled(old, old))
        r, p = standing()
        r[[10, 11, 12, 16, 17, 18], 5] = Rotation.from_euler("x", 90., degrees=True).as_matrix()
        repeat = stage(r, p)
        self.assertNotIn("joint_neckNod", kinds(judge.report(repeat, before=repeat, every=True)["findings"]))
        extended, = judge.settled(bent(0, 60), bent(10, 40))
        self.assertEqual(extended["newFrames"], [[0, 10], [40, 60]])

    def test_analysis_window_keeps_a_bend_and_measures_its_local_peak(self):
        r, p = standing()
        p[:, 1] += np.arange(len(p))*.0001  # Keep the end out of the separate dead_hold check.
        r[5:35, 5] = Rotation.from_euler("x", 120., degrees=True).as_matrix()
        r[10:25, 5] = Rotation.from_euler("x", 90., degrees=True).as_matrix()
        r[19, 5] = Rotation.from_euler("x", 105., degrees=True).as_matrix()
        what = stage(r, p)

        def read(a, b, every=True):
            with patch("motion_around.of_source", return_value=what):
                return judge.of_file("inbox/a.npz", {}, dict(startFrame=a, endFrame=b, interaction=dict(all=every)))
        whole = read(0, 60)
        for every in (True, False):
            report = read(10, 25, every)
            neck, = [row for row in report["findings" if every else "worst"] if row["kind"] == "joint_neckNod"]
            self.assertEqual((neck["frames"], neck["frame"], neck["value"]), ([10, 25], 19, 105.))
            self.assertIn("frame 19", neck["text"])
            self.assertLess(report["scoreV2"], 100)
            self.assertEqual(report["scoresV2"]["joints"], report["scores"]["joints"])
            self.assertEqual(report["counts"]["error"], 1)
        clean = read(40, 60)
        self.assertEqual((clean["score"], clean["scoreV2"], sum(clean["counts"].values()), clean["findings"]), (100, 100, 0, []))
        self.assertEqual(read(0, 60), whole)

    def test_a_later_warning_does_not_hide_a_selected_strain(self):
        r, p = standing(75, "stand")
        r[:, 5] = Rotation.from_euler("x", 55., degrees=True).as_matrix()
        r[70:, 5] = Rotation.from_euler("x", 90., degrees=True).as_matrix()
        what = stage(r, p)
        for end, severity, score in ((75, "error", 65), (71, "error", 65), (60, "note", 95)):
            report = judge.report(what, every=True, window=(10, end))
            rows = [row["severity"] for row in report["findings"] if row["kind"] == "joint_neckNod"]
            self.assertEqual((rows, report["scoresV2"]["joints"]), ([severity], score))

    def test_a_window_in_the_gap_between_folded_arm_poses(self):
        r, p = standing(60, "stand")
        arm, elbow = NAMES.index("LeftArm"), NAMES.index("LeftForeArm")
        r[:, arm] = Rotation.from_euler("x", 40., degrees=True).as_matrix() @ r[:, arm]
        r[:, elbow] = Rotation.from_euler("y", -60., degrees=True).as_matrix()
        r[25:31, elbow] = np.eye(3)
        what = stage(r, p)
        for end, frames in ((34, [31]), (30, [])):
            with self.subTest(end=end):
                report = judge.report(what, every=True, window=(26, end))
                self.assertEqual([row["frame"] for row in report["findings"] if row["kind"] == "arm_behind"], frames)
                if not frames:
                    self.assertEqual(report["scoresV2"]["flow"], 100)

    def test_window_keeps_one_frame_of_sustained_self_clipping(self):
        r, p = standing(30, "stand")
        r[10:20, NAMES.index("LeftLeg")] = Rotation.from_euler("z", -15., degrees=True).as_matrix()
        what = stage(r, p)
        whole = judge.report(what, every=True)
        hit, = [row for row in whole["findings"] if row["kind"] == "self_clipping"]
        self.assertEqual((hit["frame"], hit["value"]), (10, .034))
        report = judge.report(what, window=(0, 11), every=True)
        self.assertEqual(report["scores"]["selfClipping"], 85)
        self.assertEqual(report["score"], whole["score"])
        local, = [row for row in report["findings"] if row["kind"] == "self_clipping"]
        self.assertEqual((local["frames"], local["frame"], local["value"]), ([10, 11], 10, hit["value"]))

    def test_window_keeps_one_frame_of_sustained_contact_with_a_beam(self):
        r, p = standing(30, "stand")
        what = stage(r, p)
        crown = float(motion_skin.vertices(what.turned[:1], what.xyz[:1])[0, :, 1].max())
        beam = dict(name="beam", boxMin=[-1, crown-.031, -1], boxMax=[1, crown+.3, 1])
        p[15:, 1] += .03
        what = stage(r, p, obstacles=[beam])
        whole, = judge.measure(what)
        self.assertGreater(whole["depthMetres"], .05)
        report = judge.report(what, window=(10, 11), every=True)
        local, = [row for row in report["findings"] if row["kind"] == "clipping"]
        self.assertEqual((local["part"], local["frames"], local["frame"]), ("head", [10, 11], 10))
        self.assertAlmostEqual(local["value"], .031, delta=.005)
        self.assertEqual(local["severity"], "warning")
        self.assertLess(report["score"], 100)
        p[:, 1] = .95
        p[10, 1] = 1.
        self.assertFalse(judge.measure(stage(r, p, obstacles=[beam]), window=(10, 11)))

    def test_window_measures_clearance_inside_the_selected_frames(self):
        r, p = standing()
        head = stage(r, p).joint("Head")[0]
        obstacle = dict(name="beam", boxMin=(head-.14).tolist(), boxMax=(head+.14).tolist())
        what = stage(r, p, obstacles=[obstacle])
        with patch("motion_around.of_source", return_value=what):
            report = judge.of_file("inbox/a.npz", {}, dict(startFrame=17, endFrame=28, interaction=dict(all=True)))
        overlaps = [row for row in report["findings"] if row["kind"] == "clipping"]
        self.assertTrue(overlaps)
        for row in overlaps:
            self.assertEqual(row["frames"], [17, 28])
            self.assertIn(row["frame"], range(17, 28))

    def test_a_window_inside_a_slide_distinguishes_the_full_distance(self):
        r, p = standing(30, "stand")
        p[:, 0] = np.interp(np.arange(30), [5, 24], [0., .55])
        with patch("motion_around.of_source", return_value=stage(r, p)):
            report = judge.of_file("inbox/a.npz", {}, dict(startFrame=6, endFrame=10, interaction=dict(all=True)))
        slides = [row for row in report["findings"] if row["kind"] == "foot_slide"]
        self.assertEqual(len(slides), 2)
        for row in slides:
            self.assertEqual(row["frames"], [6, 10])
            self.assertEqual(row["eventFrames"], [5, 25])
            self.assertIn(row["frame"], range(6, 10))
            self.assertIn("full event", row["text"])

    def test_ground_runs_are_in_source_frames(self):
        from motion_quality import analyze_tracks
        r, p = standing()
        p[4:9, 1] -= .12
        args = dict(source="inbox/a.npz", groundMetres=0., limits=dict(maxPenetrationMetres=.01))
        report = analyze_tracks(pose_tracks(r, p, SK, 30, 0.), SK, 30, args, 100)
        metrics = report["metrics"]
        run, = metrics["penetrationRuns"]
        self.assertEqual((metrics["penetrationFrame"], report["issues"][0]["frames"]), (104, [104, 105]))
        self.assertEqual((run["firstFrame"], run["lastFrame"]), (104, 108))

    def test_verified_summary_and_guide_use_the_current_score(self):
        import json
        r, p = standing(30, "stand")
        p[:, 0] = np.interp(np.arange(30), [5, 24], [0., .55])
        args = dict(frames=30, poses=[dict(frame=0), dict(frame=29)])
        data = dict(local_rot_mats=r, root_positions=p)
        keys = motion_keys.assess(args, *motion_keys.walked(args, None, 30)[:2], data, SK, None, {}, [])
        keys["pins"], keys["segments"] = motion_keys.pins("a", args, 30)
        keys["fewerPins"] = motion_keys.fewer(keys["pins"], args, solver.replay(data, SK), SK)
        summary = motion_keys.verify(data, args, dict(keys=keys))
        self.assertLess(keys["interaction"]["scoreV2"], summary["score"])
        self.assertEqual(summary.get("scoreV2"), keys["interaction"]["scoreV2"])
        guide = json.loads((Path(__file__).parent/"guide/review.json").read_text("utf8"))
        loop = next(row for row in guide["entries"] if row["id"] == "loop-on-score")
        for key in ("scoreV2", "scoresV2", "counts.error"):
            self.assertIn(key, loop["do"])

    def bent(self, joint, axis, degrees, frames=slice(20, 32)):
        r, p = standing()
        k = NAMES.index(joint)
        r[frames, k] = r[frames, k] @ Rotation.from_euler(axis, degrees, degrees=True).as_matrix()
        return stage(r, p)

    def test_joints_that_no_person_has_are_named(self):
        for joint, axis, degrees, kind in (("LeftHand", "z", -110, "joint_wrist"), ("RightHand", "z", -110, "joint_wrist"), ("LeftHand", "y", 75, "joint_wristSide"),
                                           ("Head", "y", 110, "joint_neckTurn"), ("LeftFoot", "y", 75, "joint_foot"), ("RightFoot", "x", 95, "joint_ankle"),
                                           ("Spine2", "y", 75, "joint_spineTurn"), ("Spine2", "x", 100, "joint_spineBend")):
            with self.subTest(joint=joint, axis=axis):
                row = self.told(self.bent(joint, axis, degrees), kind, r"by \d+ degrees at frame")
                self.assertTrue(20 <= row["frame"] < 32)
                self.assertEqual(kinds(found(self.bent(joint, axis, degrees*.12)), "joints"), set())

    def test_an_ankle_is_told_the_way_that_the_toes_point(self):
        """Check the sign against toe height, independently of the solver."""
        toe = NAMES.index("LeftToeBase")
        down, up = self.bent("LeftFoot", "x", 40), self.bent("LeftFoot", "x", -40)
        self.assertLess(down.xyz[25, toe, 1], down.xyz[0, toe, 1]-.05)
        self.assertGreater(up.xyz[25, toe, 1], up.xyz[0, toe, 1]+.05)
        for what, degrees in ((down, -40.), (up, 40.)):
            track = judge.angles(what)["ankle", "left"]
            self.assertAlmostEqual(float(track[25]-track[0]), degrees, delta=.01)
        self.assertEqual((motion_rules.JOINTS["ankle"]["low"], motion_rules.JOINTS["ankle"]["high"], motion_rules.JOINTS["ankle"]["limit"]), ("stretched", "bent up", [-70, 45]))
        self.assertNotIn("joint_ankle", kinds(found(self.bent("LeftFoot", "x", 62))))
        for degrees, words, fix in ((-62, r"^The left ankle is bent up by \d+ degrees .*people reach about 45", r"^Raise the left heel \(pitchDegrees \+\)"),
                                    (95, r"^The left ankle is stretched by \d+ degrees .*people reach about 70", r"^Lower the left heel \(less pitchDegrees\)")):
            self.assertRegex(self.told(self.bent("LeftFoot", "x", degrees), "joint_ankle", words)["fix"], fix)

    def test_advice_for_an_added_part_goes_by_the_angle_there(self):
        r, p = standing()
        k, turn = NAMES.index("LeftFoot"), lambda degrees: Rotation.from_euler("x", degrees, degrees=True).as_matrix()
        own = r[32:44, k].copy()
        r[20:32, k] = r[20:32, k] @ turn(110)
        before = stage(r.copy(), p)
        r[32:44, k] = own @ turn(-58)
        ankle, = [row for row in judge.report(stage(r, p), before=before, every=True)["findings"] if row["kind"] == "joint_ankle"]
        self.assertEqual((ankle["value"] < 0, ankle["newFrames"]), (True, [[32, 44]]))
        self.assertRegex(ankle["fix"], r"^Raise the left heel .*frame 32")

    def test_a_foot_flat_under_a_knee_that_goes_far_ahead_is_bent_up(self):
        """The squat of somebody who keeps the heels down: the shins lean over the feet."""
        r, p = standing()
        lean = lambda degrees: Rotation.from_euler("x", degrees, degrees=True).as_matrix()  # noqa: E731
        for part, degrees in (("Leg", -75), ("Shin", 130), ("Foot", -55)):
            r[20:40, NAMES.index("Left"+part)] = lean(degrees)
        track = judge.angles(stage(r, p))["ankle", "left"]
        self.assertGreater(float(track[30]), 50.)
        self.assertIn("bent up", self.told(stage(r, p), "joint_ankle", "left ankle")["text"])

    def test_an_older_report_keeps_what_it_said_about_ankles(self):
        what = self.bent("LeftFoot", "x", -62)
        with motion_rules.by(3):
            track = judge.angles(what)["ankle", "left"]
            self.assertAlmostEqual(float(track[25]-track[0]), -62., delta=1.)
            self.assertNotIn("joint_ankle", kinds(found(what)))
            self.assertRegex(self.told(self.bent("LeftFoot", "x", 62), "joint_ankle", "is bent up by")["fix"], "^Raise the left heel")
        for take, worse in ((what, True), (self.bent("RightFoot", "x", 62), False)):
            now = judge.report(take)
            with motion_rules.by(3):
                saved = judge.report(take)
            self.assertEqual((now["score"], now["scores"]), (saved["score"], saved["scores"]))
            self.assertNotEqual(now["scoreV2"], saved["scoreV2"])
            self.assertEqual(now["scoreV2"] < saved["scoreV2"], worse)
            self.assertEqual(judge.report(take), now)

    def test_an_edit_that_reverses_an_ankle_is_a_new_finding(self):
        before = self.bent("LeftFoot", "x", 95)
        after = self.bent("LeftFoot", "x", -62)
        report = judge.report(after, before=before, every=True)
        self.assertIn("joint_ankle", kinds(report["findings"]))
        self.assertNotIn("joint_ankle", kinds(judge.report(after, before=after, every=True)["findings"]))

    def test_a_bent_wrist_is_read_as_the_request_writes_it(self):
        args = dict(frames=30, poses=[pose(0, [0, .995, 0], leftHand=dict(position=[.35, 1.15, .35], palm="down", wristDegrees=50, wristSideDegrees=-20),
                                           rightHand=dict(position=[-.35, 1.15, .35], palm="down", wristDegrees=-40, wristSideDegrees=15))])
        track = judge.angles(self.take(args)[0])
        for key, side, value in (("wrist", "left", 50), ("wristSide", "left", -20), ("wrist", "right", -40), ("wristSide", "right", 15)):
            self.assertAlmostEqual(float(track[key, side][5]), value, delta=6)

    def moved(self, steps, **more):
        """The clean take with its left hand led up by the shoulder, these degrees from frame to frame, from frame 80 on."""
        clean, _ = self.take(DOOR)
        r, k = clean.local.copy(), NAMES.index("LeftArm")
        turned = np.cumsum(np.r_[np.zeros(80), steps, np.zeros(clean.n)])[:clean.n]
        r[:, k] = r[80, k] @ Rotation.from_euler("z", turned[:, None], degrees=True).as_matrix()
        return of_request(dict(copy.deepcopy(DOOR), **more), dict(local_rot_mats=r, root_positions=clean.root), SK)

    def leaps(self, what):
        return [row for row in found(what) if row["kind"] == "pose_jump" and "travels" in row["text"]]

    def test_a_hand_that_travels_in_one_frame_is_an_error(self):
        still, there = judge.report(self.moved([0.])), self.moved([22.])
        rows = self.leaps(there)
        self.assertEqual(len(rows), 1, [row["text"] for row in found(there)])
        self.assertEqual((rows[0]["severity"], rows[0]["part"], rows[0]["frame"], rows[0]["unit"]), ("error", "left-hand", 80, "cm"))
        self.assertRegex(rows[0]["text"], r"^The left hand travels \d\d cm in one frame, from frame 79 to 80\b")
        self.assertRegex(rows[0]["fix"], r"at least \d+ frames")
        # Told once, although the turn of the arm is a finding of its own kind.
        self.assertEqual(len([row for row in found(there) if row["kind"] == "pose_jump"]), 1)
        self.assertLess(judge.report(there)["scores"]["flow"], still["scores"]["flow"])
        self.assertEqual(self.leaps(self.moved([0.])), [])

    def test_two_frames_are_as_bad_as_one(self):
        """As the driver of a shipped scene did between the wheel and the door: 1.3, 11.6, 12.2 and 1.5 cm."""
        rows = self.leaps(self.moved([2.5, 22., 23., 2.7]))
        self.assertEqual([(row["frames"], row["frame"]) for row in rows], [([80, 83], 81)])
        self.assertRegex(rows[0]["text"], r"^The left hand travels \d\d cm in 2 frames, from frame 80 to 82\b")
        self.assertEqual(self.leaps(self.moved([2.5, 10., 22., 23., 10., 2.7])), [])

    def test_a_strike_of_a_scene_is_a_blow_for_the_report_too(self):
        from motion_around import struck
        poses = [dict(frame=0), dict(frame=20, leftHand={}), dict(frame=40, hit="through")]
        rows = struck(poses, [dict(who="b.left-hand", startFrame=20), dict(who="b.right-hand", startFrame=30), dict(who="b.left-hand", startFrame=40)])
        self.assertEqual([(row["frame"], row.get("hit")) for row in rows], [(0, None), (20, dict(kind="stop", part="left-hand")), (30, dict(kind="stop", part="right-hand")), (40, "through")])
        self.assertNotIn("hit", poses[1])

    def test_a_rush_of_a_few_frames_that_stops_dead_is_one_too(self):
        rows = self.leaps(self.moved([10., 24., 30., 16.]))
        self.assertEqual(len(rows), 1)
        self.assertRegex(rows[0]["text"], r"^The left hand travels \d\d cm in 4 frames, from frame 79 to 83\b")

    def test_fast_is_not_a_jump(self):
        # The same way in twelve frames, a punch without `hit`, as fast as people are, and one that is written as a blow.
        ease = np.diff((lambda u: u*u*u*(10-15*u+6*u*u))(np.linspace(0., 1., 13)))*85.
        self.assertEqual(self.leaps(self.moved(ease)), [])
        self.assertEqual(self.leaps(self.moved([3., 7., 12., 17., 21., 14., 5.])), [])
        # It runs out after its peak, as the hand of the shipped sword combo does, and the same backwards.
        cut = 1.2*np.array([18., 12., 8., 5., 4., 3., 2., 1.])
        self.assertEqual(self.leaps(self.moved(cut)), [])
        self.assertEqual(self.leaps(self.moved(cut[::-1])), [])
        def struck(frame, **hit):
            return dict(poses=[p for p in DOOR["poses"] if p["frame"] != frame]+[dict(DOOR["poses"][-1], frame=frame, hit=dict(kind="stop", **hit))])
        dash = [10., 24., 30., 16.]                    # Frames 79 to 83.
        self.assertEqual(self.leaps(self.moved(dash, **struck(82, part="left-hand"))), [])
        self.assertEqual(self.leaps(self.moved(dash, **struck(74, part="right-hand", pauseFrames=6))), [])
        # A blow of the other hand, or one that is long over, excuses nothing.
        self.assertEqual(len(self.leaps(self.moved(dash, **struck(82, part="right-hand")))), 1)
        self.assertEqual(len(self.leaps(self.moved(dash, **struck(60, part="left-hand", pauseFrames=4)))), 1)

    def test_a_run_and_its_feet_do_not_jump(self):
        way = [pose(0, [0, 1., 0], move="run"), pose(60, [0, 1., 6.])]
        what, keys = self.take(dict(poses=way, frames=70))
        self.assertGreater(len(keys["steps"]), 4)
        self.assertEqual(self.leaps(what), [])

    def test_a_foot_that_is_down_does_not_travel(self):
        r, p = standing(90, "stand", (0., float(solver.preset("stand")["height"]), 0.))
        self.assertEqual(kinds(found(stage(r, p))) & {"foot_slide", "foot_skate"}, set())
        for metres, severity in ((.07, "warning"), (.30, "error")):
            q = p.copy()
            q[:, 0] += metres*np.clip((np.arange(90)-40)/12., 0., 1.)
            rows = [row for row in found(stage(r, q)) if row["kind"] == "foot_slide"]
            self.assertEqual({(row["part"], row["severity"], row["category"]) for row in rows}, {("left-foot", severity, "support"), ("right-foot", severity, "support")})
            self.assertAlmostEqual(rows[0]["value"], metres, delta=.015)
            self.assertTrue(36 <= rows[0]["frames"][0] <= rows[0]["frames"][1] <= 56, rows[0])
        # score says what it always said. scoreV2 counts the feet.
        judge.KNOWN.clear()
        told = judge.report(stage(r, q))
        self.assertEqual(told["scores"]["support"], 100)
        self.assertLess(told["scoresV2"]["support"], 50)
        self.assertLess(told["scoreV2"], told["score"])
        with motion_rules.by(motion_rules.OLD):
            old = judge.report(stage(r, q))
        self.assertEqual((old["score"], old["scores"], "scoreV2" in old), (told["score"], told["scores"], False))
        # Two clips that stand at slightly different heights: the foot is never lifted, and never as low as it stood before.
        q = p.copy()
        q[:, 0] += .16*np.clip((np.arange(90)-40)/4., 0., 1.)
        q[41:, 1] += .018
        self.assertIn("foot_skate", kinds(found(stage(r, q))))
        # A walk on the spot has the floor running under it.
        what, _ = self.take(dict(poses=[pose(0, [0, 1., 0], move="walk"), pose(60, [0, 1., 1.6])], frames=70))
        self.assertEqual(kinds(found(what)) & {"foot_slide", "foot_skate"}, set())

    def test_feet_that_a_thing_takes_along_do_not_slide(self):
        board = dict(name="board", origin=[0, 0, 0], keys=[dict(frame=10, position=[0, 0, 0]), dict(frame=60, position=[0, 0, 1.6])])
        deck = dict(name="deck", object="board", boxMin=[-.2, -.10, -.4], boxMax=[.2, 0., .4], kind="floor")
        on = lambda f, z, back=0.: dict(frame=f, pelvis=dict(position=[0, .97, z]), leftFoot=dict(position=[.1, 0, back], space="board"), rightFoot=dict(position=[-.1, 0, 0], space="board"))  # noqa: E731
        ride = dict(frames=75, objects=[board], poses=[on(0, 0), on(10, 0), on(60, 1.6), on(74, 1.6)])
        slid = lambda rows: [(row["kind"], row["part"]) for row in rows if row["kind"].startswith("foot_")]  # noqa: E731
        holds = [dict(joint=s+"-foot", startFrame=0, endFrame=75, object="board") for s in ("left", "right")]
        for name, more in dict(space={}, contact=dict(contacts=holds), solid=dict(obstacles=[deck])).items():
            with self.subTest(name):
                self.assertEqual(slid(found(self.take(dict(ride, **more))[0])), [])
        # A step on the board is a step.
        steps = dict(ride, poses=[on(0, 0), on(10, 0), on(30, .64, 0.), on(42, 1.02, -.12), on(60, 1.6, -.12), on(74, 1.6, -.12)])
        self.assertEqual(slid(found(self.take(steps)[0])), [])
        # Feet that slide over it are told, with their own way and not that of the board.
        r, p = standing(90, "stand", (0., float(solver.preset("stand")["height"]), 0.))
        way = np.zeros((90, 3))
        way[:, 2] = 1.6*np.clip((np.arange(90)-10)/50., 0., 1.)
        moving = dict(board=(np.tile(np.eye(3), (90, 1, 1)), way))
        there = lambda own: stage(r, p+way+own[:, None]*[1., 0., 0.], objects=[dict(name="board")], moving=moving, homes=dict(board=np.zeros(3)),  # noqa: E731
                                  contacts=[dict(joint=s+"-foot", startFrame=0, endFrame=90, object="board") for s in ("left", "right")])
        self.assertEqual(slid(found(there(np.zeros(90)))), [])
        rows = [row for row in found(there(.12*np.clip((np.arange(90)-40)/12., 0., 1.))) if row["kind"] == "foot_slide"]
        self.assertEqual(sorted(row["part"] for row in rows), ["left-foot", "right-foot"])
        self.assertAlmostEqual(rows[0]["value"], .12, delta=.02)

    def test_a_slide_is_told_when_the_contact_with_a_thing_ends_before_it(self):
        r, p = standing(90, "stand", (0., float(solver.preset("stand")["height"]), 0.))
        ramp = lambda a, b, metres: (metres*np.clip((np.arange(90)-a)/(b-a), 0., 1.))[:, None]*[0., 0., 1.]  # noqa: E731
        def slid(own, thing, *held):
            what = stage(r, p+own, objects=[dict(name="cart")], moving=dict(cart=(np.tile(np.eye(3), (90, 1, 1)), thing)), homes=dict(cart=np.zeros(3)),
                         contacts=[dict(joint=s+"-foot", startFrame=a, endFrame=b, object="cart") for s in ("left", "right") for a, b in held])
            return [(row["part"], round(row["value"], 1)) for row in found(what) if row["kind"].startswith("foot_")]
        both, still = [("left-foot", .3), ("right-foot", .3)], np.zeros((90, 3))
        for a, b in ((40, 48), (40, 70)):
            own = ramp(a, b, .30)
            for held in ((0, 90), (0, b+1), (0, b), (0, b-1), (0, b-3), (a+1, 90), (a+3, 90), (0, a)):
                with self.subTest(slide=(a, b), contact=held):
                    self.assertEqual(slid(own, still, held), both)
        # The cart takes the feet along, and they are said to be on it for all but the first or the last frames of the way.
        way = ramp(20, 60, 1.)
        for held in ((0, 90), (0, 58), (0, 56), (22, 90)):
            with self.subTest(ride=held):
                self.assertEqual(slid(way, way, held), [])
        # They slip on it: their own way counts, not that of the cart.
        for held in ((0, 90), (0, 58)):
            with self.subTest(slip=held):
                self.assertEqual(slid(way+ramp(20, 60, .30), way, held), both)

    def test_what_passes_beside_a_planted_foot_does_not_carry_it(self):
        height = float(solver.preset("stand")["height"])
        r, p = standing(90, "stand", (0., height, 0.))
        sole = motion_skin.all_of("left-foot", stage(r, p).turned, stage(r, p).xyz)[0]
        heel, toes, floor = sole[:, 2].min(), sole[:, 2].max(), sole[:, 1].min()
        way = np.zeros((90, 3))
        way[:, 0] = np.clip((np.arange(90)-30)/30., 0., 1.)
        def slid(box, own=0., raised=0.):
            what = stage(r, p+own*way+[0., raised, 0.], objects=[dict(name="crate")], moving=dict(crate=(np.tile(np.eye(3), (90, 1, 1)), way)), homes=dict(crate=np.zeros(3)),
                         obstacles=[dict(name="side", object="crate", kind="panel", **box)])
            return sorted(row["part"] for row in found(what) if row["kind"].startswith("foot_"))
        for gap in (.01, .03):
            for name, (a, b) in dict(behind=(heel-gap-.4, heel-gap), ahead=(toes+gap, toes+gap+.4)).items():
                for low, high in ((floor+.005, floor+.5), (floor+.005, floor+.03), (floor-.05, floor+.5)):
                    with self.subTest(place=name, gap=gap, low=low, high=high):
                        self.assertEqual(slid(dict(boxMin=[-2., low, a], boxMax=[2., high, b])), [])
        # The same crate under the feet carries them, also when they sink a little into it.
        for deep in (0., .015, -.02):
            deck = dict(boxMin=[-2., floor, -1.], boxMax=[2., floor+.2+deep, 1.])
            with self.subTest(deep=deep):
                self.assertEqual(slid(deck, 1., .2), [])
                self.assertEqual(slid(deck, 0., .2), ["left-foot", "right-foot"])

    def test_a_foot_that_stood_on_the_floor_is_seen_sliding_on_a_platform(self):
        height = float(solver.preset("stand")["height"])
        r, p = standing(120, "stand", (0., height, 0.))
        floor = motion_skin.all_of("left-foot", stage(r, p).turned, stage(r, p).xyz)[0][:, 1].min()
        ramp = lambda a, b: np.clip((np.arange(120)-a)/(b-a), 0., 1.)  # noqa: E731
        for top in (.08, .25, .6):
            for own in (0., .10):
                # On the floor, up and over in half a second, then it stands there and slides.
                way = np.zeros((120, 3))
                way[:, 1], way[:, 2] = (top+.1)*ramp(40, 48)-.1*ramp(60, 66), .6*ramp(48, 60)
                way[:, 0] = own*ramp(80, 92)
                what = stage(r, p+way, obstacles=[dict(name="deck", boxMin=[-2., floor-.01, .3], boxMax=[2., floor+top, 2.])])
                for number in (2, 3):
                    with self.subTest(top=top, own=own, rules=number), motion_rules.by(number):
                        rows = [row for row in found(what) if row["kind"] == "foot_slide"]
                        self.assertEqual(sorted(row["part"] for row in rows), ["left-foot", "right-foot"] if own and number == 3 else [])
                        for row in rows:
                            self.assertAlmostEqual(row["value"], own, delta=.01)

    def test_somebody_who_sits_may_shift_a_foot_over_the_floor(self):
        """Only continuous travel with the foot down counts toward the seated threshold."""
        still = pose(0, [0, .55, 0], support=["pelvis@chair", *FLOOR], pose=dict(preset="seated"), leftFoot=dict(position=[.12, 0, .30]), rightFoot=dict(position=[-.12, 0, .16]))
        seated, _ = self.take(dict(frames=60, obstacles=[CHAIR], layers=dict(alive=0), poses=[still, dict(still, frame=59)]))
        moved, high = np.clip((np.arange(60)-20)/12., 0., 1.), np.sin(np.pi*np.clip((np.arange(60)-20)/12., 0., 1.))
        foot = [k for k, name in enumerate(NAMES) if name.startswith(("RightFoot", "RightToe"))]
        # A 16 mm lift leaves four of twelve intervals down on each side, giving 8.3 or 12 cm per slide.
        for way, lift, wanted in ((.25, 0., ["warning"]), (.13, 0., ["note"]), (.07, 0., []),
                                  (.25, .016, []), (.36, .016, ["note"]), (.25, .06, [])):
            what = copy.copy(seated)
            what.__dict__.pop("tracks", None)
            what.xyz = seated.xyz.copy()
            what.xyz[:, foot] += (way*moved[:, None]*[0., 0., 1.]+lift*high[:, None]*[0., 1., 0.])[:, None]
            with self.subTest(way=way, lift=lift):
                self.assertEqual([row["severity"] for row in found(what) if row["kind"] in ("foot_slide", "foot_skate")], wanted)

    def spun(self, r, bone, end, degrees, alone=True):
        """The bone turned about itself, and the next one back, as a fit to a film does it. Or with all that hangs on it, as people turn an arm."""
        one, next_ = NAMES.index(bone), NAMES.index(end)
        along = SK.neutral_joints.numpy().astype(float)[next_]-SK.neutral_joints.numpy().astype(float)[SK.joint_parents.tolist()[next_]]
        turn = Rotation.from_rotvec(np.radians(np.broadcast_to(np.asarray(degrees, float), len(r)))[:, None]*along/np.linalg.norm(along)).as_matrix()
        q = r.copy()
        q[:, one] = r[:, one] @ turn
        if alone:
            q[:, next_] = turn.swapaxes(1, 2) @ r[:, next_]
        return q

    # Turned to and fro, 40 degrees in every other frame. There is no calm frame before a jump, and no frame that is alone, so nothing else tells.
    RESTLESS = np.array([0., 40., 52., 12.])[np.arange(90) % 4]*(np.arange(90) > 20)

    def test_a_bone_that_spins_about_itself_is_seen_though_every_joint_is_in_place(self):
        names = NAMES
        r, p = standing(90, "relaxed", (0., float(solver.preset("relaxed")["height"]), 0.))
        spun = lambda *a, **k: self.spun(r, *a, **k)  # noqa: E731
        jitter, throw, slow = np.zeros(90), np.zeros(90), 60*np.sin(np.arange(90)/8.)
        for f, v in ((30, 40), (31, -20), (33, 50), (34, 5), (36, -35)):
            jitter[f] = v
        throw[40:] = np.clip(np.arange(50)*30., 0, 90)
        for bone, end, part in (("LeftArm", "LeftForeArm", "left-arm"), ("RightForeArm", "RightHand", "right-arm"), ("LeftLeg", "LeftShin", "left-leg")):
            q = spun(bone, end, jitter)
            np.testing.assert_allclose(pose_tracks(q, p, SK, 30)["posed_joints"][:, names.index(end)], pose_tracks(r, p, SK, 30)["posed_joints"][:, names.index(end)], atol=1e-9)
            told = [row for row in found(stage(q, p)) if row["kind"] in ("bone_spins", "single_frame_pop", "pose_jump") and row.get("part") == part]
            self.assertTrue(told, bone)
            for calm in (throw, slow):
                self.assertNotIn("bone_spins", kinds(found(stage(spun(bone, end, calm), p))), bone)
            with motion_rules.by(2):
                self.assertNotIn("bone_spins", kinds(found(stage(q, p))))
        spins = lambda q: [row for row in found(stage(q, p)) if row["kind"] == "bone_spins"]  # noqa: E731
        # One frame that is told as something else does not hide the others.
        popped = np.where(np.arange(90) == 50, 50., self.RESTLESS*(abs(np.arange(90)-50) > 1))
        for way in (self.RESTLESS, popped):
            rows = spins(spun("LeftArm", "LeftForeArm", way))
            self.assertEqual([(row["part"], row["severity"]) for row in rows], [("left-arm", "error")])
            self.assertIn("leftHand.swivelDegrees", rows[0]["fix"])
            self.assertIn("The forearm does not come along", rows[0]["text"])
        # The whole arm turned about itself while the hand stays: the forearm tells.
        whole = self.spun(r, "LeftArm", "LeftForeArm", self.RESTLESS, alone=False)
        hand = NAMES.index("LeftHand")
        held, now = pose_tracks(r, p, SK, 30)["global_rot_mats"][:, hand], pose_tracks(whole, p, SK, 30)["global_rot_mats"]
        whole[:, hand] = now[:, SK.joint_parents.tolist()[hand]].swapaxes(1, 2) @ held
        self.assertEqual([row["part"] for row in spins(whole)], ["left-arm"])

    def test_an_arm_that_turns_with_all_that_hangs_on_it_is_no_fault(self):
        """People shake a hand, wave and wind up for a throw as fast as that, and there the next bone comes along."""
        r, p = standing(90, "relaxed", (0., float(solver.preset("relaxed")["height"]), 0.))
        for bone, end in (("LeftArm", "LeftForeArm"), ("RightForeArm", "RightHand"), ("LeftLeg", "LeftShin")):
            with self.subTest(bone):
                self.assertNotIn("bone_spins", kinds(found(stage(self.spun(r, bone, end, self.RESTLESS, alone=False), p))))

    def test_checks_that_came_later_leave_the_old_score_alone(self):
        r, p = standing(90, "relaxed", (0., float(solver.preset("relaxed")["height"]), 0.))
        r = self.spun(self.spun(r, "LeftArm", "LeftForeArm", self.RESTLESS), "RightShin", "RightFoot", 60., alone=False)
        now = judge.report(stage(r, p), every=True)
        self.assertLessEqual({"bone_spins", "joint_kneeTurn"}, kinds(now["findings"]))
        with motion_rules.by(motion_rules.OLD):
            old = judge.report(stage(r, p), every=True)
        self.assertEqual((now["score"], now["scores"]), (old["score"], old["scores"]))
        self.assertLess(now["scoreV2"], now["score"])
        self.assertLess(now["scoresV2"]["joints"], now["scores"]["joints"])

    def test_a_knee_is_no_joint_that_turns(self):
        r, p = standing(60, "relaxed", (0., float(solver.preset("relaxed")["height"]), 0.))
        for degrees, told in ((0, []), (15, []), (-15, []), (70, [("left-knee", "error")]), (-70, [("left-knee", "error")])):
            q = self.spun(r, "LeftShin", "LeftFoot", degrees, alone=False)
            rows = [row for row in found(stage(q, p)) if row["kind"] == "joint_kneeTurn"]
            with self.subTest(degrees=degrees):
                self.assertEqual([(row["part"], row["severity"]) for row in rows], told)
        with motion_rules.by(2):
            self.assertNotIn("joint_kneeTurn", kinds(found(stage(q, p))))

    def test_two_places_one_frame_apart_are_named(self):
        """As a car take did: one pose lets go of the wheel, the next reaches for the door in the following frame."""
        near, far = dict(position=[.25, 1.1, .35]), dict(position=[.25, 1.25, .20])
        what, keys = self.take(dict(frames=50, layers=dict(alive=0), poses=[pose(0, [0, 1., 0], leftHand=near), pose(24, [0, 1., 0], leftHand=near), pose(25, [0, 1., 0], leftHand=far), pose(49, [0, 1., 0], leftHand=far)]))
        rows = self.leaps(what)
        self.assertEqual([row["frame"] for row in rows], [25])
        self.assertRegex(rows[0]["fix"], r"leftHand is written at frames 24 and 25")
        # It costs the score, not `passed`: every place is met.
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertEqual(keys["interaction"]["counts"]["error"], 1)

    def test_a_joint_that_flicks_or_jumps_is_told(self):
        clean, _ = self.take(DOOR)
        r = clean.local.copy()
        k = NAMES.index("LeftForeArm")
        r[50, k] = r[50, k] @ Rotation.from_euler("y", 30, degrees=True).as_matrix()
        broken = of_request(DOOR, dict(local_rot_mats=r, root_positions=clean.root), SK)
        row = self.told(broken, "single_frame_pop", "left arm flicks out and back")
        self.assertEqual(row["frame"], 50)

    def test_a_wooden_arm_is_told(self):
        clean, _ = self.take(DOOR)
        r = clean.local.copy()
        for name in ("LeftArm", "LeftForeArm", "LeftHand"):
            r[:, NAMES.index(name)] = r[0, NAMES.index(name)]
        stiff = of_request(DOOR, dict(local_rot_mats=r, root_positions=clean.root), SK)
        self.told(stiff, "frozen_part", "left arm stays stiff", severity=("warning", "note"))

    # ------------------------------------------------ clipping

    def test_a_free_arm_is_not_left_bent_behind_the_trunk(self):
        """What came of the advice to give a stiff arm a target: the score rose, and the hand stood on the hip like on a teapot."""
        def shuts(hand):
            """Somebody watches a door fall shut, one hand on it, and the other has nothing to do."""
            return dict(frames=72, poses=[pose(0, [0, .99, 0], rightHand=hand(0), leftHand=dict(position=[.35, 1.1, .4])),
                                          pose(24, [.03, .985, .02], -8, rightHand=hand(1), leftHand=dict(position=[.25, 1.15, .5]), spine=dict(leanDegrees=8, twistDegrees=-6)),
                                          pose(48, [0, .99, .03], -14, rightHand=hand(2), leftHand=dict(position=[.1, 1.1, .45]), spine=dict(leanDegrees=4)),
                                          pose(71, [0, .99, 0], -6, rightHand=hand(3), leftHand=dict(position=[.25, .95, .3]))])
        beside = shuts(lambda k: dict(space="pelvis", position=[-.27, [-.13, -.12][k % 2], [-.04, -.08][k % 2]], fingers="relaxed"))
        row = self.told(self.take(beside)[0], "arm_behind", "right arm has nothing to do and stays bent behind the trunk")
        self.assertIn('rightHand {"relax": true}', row["fix"])
        self.assertIn("[-0.22, -0.20, 0.10]", row["fix"])
        # The same arm that reaches back for something has a reason, and so has one that balances a throw.
        idle = self.take(beside)[0]
        idle.objects = [dict(name="ball", held=[dict(joint="right-hand", startFrame=idle.n-1, endFrame=idle.n)])]
        self.assertNotIn("arm_behind", kinds(judge._folded(judge.Scene(idle), None)))
        hanging = self.take(shuts(lambda k: dict(relax=True)))[0]
        self.assertNotIn("arm_behind", kinds(found(hanging)))
        # The advice gives the true place of a hand that hangs.
        still = stage(*standing(30, "stand"))
        palm = still.turn("Hips")[0].T @ (still.palms["right"][0][0]-still.joint("Hips")[0])
        self.assertLess(np.abs(palm-np.array([-.22, -.2, .1])).max(), .02)

    def test_clipping_names_the_limb_and_a_field_to_write(self):
        shelf = dict(name="shelf", boxMin=[.45, .70, .42], boxMax=[.9, .74, .8])
        what = self.door(obstacles=[*DOOR["obstacles"], dict(name="post", boxMin=[.34, 1.0, .47], boxMax=[.40, 1.4, .50])])
        rows = [row for row in found(what) if row["kind"] == "clipping"]
        self.assertTrue(rows)
        self.assertRegex(rows[0]["text"], r"(cm inside|right through) post at frame \d+")
        self.assertRegex(rows[0]["fix"], r"rightHand\.(position|swivelDegrees)")
        self.assertNotIn("clipping", kinds(found(self.door(obstacles=[*DOOR["obstacles"], shelf]))))

    def test_the_change_that_is_advised_takes_the_knee_out(self):
        lean = dict(frames=30, obstacles=[dict(name="table", boxMin=[-.4, .45, .30], boxMax=[.4, .52, .9])], poses=[
            pose(0, [0, .80, 0], leftFoot=dict(position=[.11, 0, .02]), rightFoot=dict(position=[-.11, 0, .02]))])
        rows = [row for row in found(self.take(lean)[0]) if row["kind"] == "clipping"]
        self.assertTrue({"left-leg", "right-leg"} & {row["part"] for row in rows}, rows)

    def test_one_part_in_another_is_measured_on_the_skin(self):
        r, p = standing(40, "stand")
        self.assertEqual(motion_selfclip.measure(*self.tracks(r, p)), [])
        k = NAMES.index("LeftLeg")
        crossed = r.copy()
        crossed[10:20, k] = crossed[10:20, k] @ Rotation.from_euler("z", -14, degrees=True).as_matrix()
        rows = motion_selfclip.measure(*self.tracks(crossed, p))
        self.assertTrue(any({row["part"].split("-")[0], row["other"].split("-")[0]} == {"left", "right"} for row in rows), rows)
        self.assertTrue(all(8 <= row["startFrame"] <= row["peakFrame"] < row["endFrame"] <= 21 for row in rows), rows)
        # What the clip did before it was edited is not the fault of the edit.
        self.assertEqual(motion_selfclip.measure(*self.tracks(crossed, p), before=self.tracks(crossed, p)), [])

    @staticmethod
    def tracks(r, p):
        t = pose_tracks(r, p, SK, 30)
        return t["global_rot_mats"], t["posed_joints"]

    def test_a_raised_arm_is_not_in_its_own_shoulder(self):
        for pitch in range(-60, 170, 23):
            for side in (0, 50, 90):
                r, p = standing(4, "stand")
                k = NAMES.index("RightArm")
                r[:, k] = Rotation.from_euler("xz", [-pitch, 90-side], degrees=True).as_matrix()
                rows = [row for row in motion_selfclip.measure(*self.tracks(r, p)) if {row["part"], row["other"]} == {"right-arm", "torso"}]
                self.assertTrue(all(row["where"] != "right upper arm" or row["depthMetres"] < .05 for row in rows), (pitch, side, rows))

    # ------------------------------------------------ the answer

    def test_an_edit_does_not_answer_for_its_base(self):
        r, p = standing()
        k = NAMES.index("LeftHand")
        r[20:32, k] = r[20:32, k] @ Rotation.from_euler("z", -110, degrees=True).as_matrix()
        base = stage(r, p)
        judge.KNOWN.clear()
        self.assertNotIn("joint_wrist", kinds(judge.judge(stage(r, p), before=base)[1]))
        judge.KNOWN.clear()
        self.assertIn("joint_wrist", kinds(judge.judge(stage(r, p), before=stage(*standing()))[1]))

    def test_the_answer_is_short_and_the_rest_is_there_on_demand(self):
        import json
        bad = self.keyed((0, 0, {}), (4, 0, {}), (10, 75, dict(ease="linear")), (30, 0, dict(ease="linear")))
        short = judge.report(bad)
        self.assertLess(len(json.dumps(short)), 4200)
        self.assertLessEqual(len(short["worst"]), judge.TOP)
        self.assertLess(short["score"], 75)
        whole = judge.report(bad, every=True)["findings"]
        self.assertGreaterEqual(len(whole), len(short["worst"])+len(short["next"]))
        self.assertTrue(all({"kind", "severity", "frames", "frame", "text", "fix"} <= row.keys() for row in whole))
        only = judge.report(bad, every=True, category="parts")["findings"]
        self.assertEqual({row["category"] for row in only}, {"parts"})
        scores = short["scores"]
        self.assertEqual(set(scores), set(judge.CATEGORIES))
        self.assertTrue(all(value is None or 0 <= value <= 100 for value in scores.values()))

    def test_a_hand_in_a_leaf_lowers_only_the_new_score(self):
        # The leaf comes nearer to the bar, and the fingers around that are 4 cm in it.
        thick = [dict(DOOR["obstacles"][0], boxMin=[-.5, .1, .765]), DOOR["obstacles"][1]]
        judge.KNOWN.clear()
        now = judge.report(self.door(obstacles=thick))
        with motion_rules.by(motion_rules.OLD):
            then = judge.report(self.door(obstacles=thick))
        self.assertEqual((now["score"], now["scores"]), (then["score"], then["scores"]))
        self.assertLess(now["scoresV2"]["clearance"], now["scores"]["clearance"])

    def test_old_receipts_without_the_report_stay_valid(self):
        self.take(DOOR)
        result, data = self.solved[repr(DOOR)]
        self.assertIn("score", motion_keys.verify(data, copy.deepcopy(DOOR), result))
        old = copy.deepcopy(result)
        del old["keys"]["interaction"]
        self.assertNotIn("score", motion_keys.verify(data, copy.deepcopy(DOOR), old))
        forged = copy.deepcopy(result)
        forged["keys"]["interaction"]["score"] = 7
        with self.assertRaisesRegex(ValueError, "Interaction does not match"):
            motion_keys.verify(data, copy.deepcopy(DOOR), forged)


if __name__ == "__main__":
    unittest.main()
