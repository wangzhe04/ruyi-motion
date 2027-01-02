"""Movement drawn between key poses. The model is replaced by a drawing that is made here, everything else is real."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import compose
import engine
import motion_between as between
import motion_between_request as request
import motion_findings
import motion_fit
import motion_hyperlink as rlink
import motion_keys
import motion_keys_solve as solver
import motion_trunk
import plugin

SK = compose.skeleton(77)
SAID = dict(text="A person reaches out with the right hand.")
REACH = dict(frames=91, poses=[dict(frame=0), dict(frame=30, rightHand=[-.25, 1.2, .45]), dict(frame=50, rightHand=[-.25, 1.2, .45]), dict(frame=90, rightHand=dict(relax=True))])
WALK = dict(poses=[dict(frame=0, move="walk", pelvis=dict(position=[0, 1., 0])), dict(frame=75, pelvis=dict(position=[0, 1., 1.6])), dict(frame=100)])


def take(args, job, draw=None):
    """The job as the worker does it, with the summary that the receipt gets."""
    args = plugin.typed_arguments(copy.deepcopy(args), plugin.TOOLS["motion_keyframe"]["inputSchema"])
    args = motion_keys.prepared(args)
    motion_keys.validate(args)
    job.mkdir(parents=True)
    with mock.patch.object(engine, "run_model", draw or mock.Mock(side_effect=AssertionError("The model must not be asked"))):
        report = motion_keys.keyframe(job, args, lambda *_: None)
    data = engine.arrays(job/"motion.npz")
    return args, report, data, motion_keys.verify(data, args, json.loads(json.dumps(report)), new=True)


RAIL = dict(frames=101, obstacles=[dict(name="rail", kind="handle", shape="cylinder", **{"from": [-.55, .7, .15]}, to=[-.55, 1.3, .15], radius=.02)], poses=[
    dict(frame=0), *[dict(frame=f, rightHand=dict(position=[-.55, 1., .15], thumb=[0, 1, 0], fingers="grip")) for f in (40, 70)], dict(frame=100, rightHand=dict(relax=True))])
DRAWER = dict(frames=101, objects=[dict(name="drawer", origin=[-.2, 1., .5], keys=[dict(frame=30, position=[-.2, 1, .5]), dict(frame=65, position=[-.2, 1, .35])])], poses=[
    dict(frame=0), *[dict(frame=f, rightHand=dict(space="drawer", position=[0, 0, 0])) for f in (30, 65)], dict(frame=100, rightHand=dict(relax=True))])
BOTTLE = dict(frames=121, objects=[dict(name="bottle", origin=[.05, 1., .38], points=[0, .1, 0], held=[dict(joint="left-hand", startFrame=30, endFrame=100)])], poses=[
    dict(frame=0), dict(frame=30, leftHand=dict(position=[.05, 1., .38], thumb=[0, 1, 0], fingers="grip")),
    *[dict(frame=f, rightHand=dict(space="bottle", position=[-.02, .16, 0])) for f in (45, 85)],
    dict(frame=100, leftHand=dict(position=[0., 1.2, .4], thumb=[0, 1, 0], fingers="grip")), dict(frame=120, leftHand=dict(relax=True), rightHand=dict(relax=True))])
WIPE = dict(frames=121, obstacles=[dict(name="table", boxMin=[-.8, .8, .32], boxMax=[.8, .85, .9])],
            surfaceChecks=[dict(part="right-hand", surface="table", face="top", toleranceMetres=.03, startFrame=30, endFrame=91)], poses=[
                dict(frame=0), dict(frame=15, rightHand=dict(position=[-.38, 1.12, .3], palm="down", fingers="open")),
                *[dict(frame=f, rightHand=dict(position=[x, .905, .4], palm="down", fingers="open")) for f, x in ((30, -.35), (50, -.12), (70, -.35), (90, -.12))],
                dict(frame=105, rightHand=dict(position=[-.2, 1.12, .3], palm="down", fingers="open")), dict(frame=120, rightHand=dict(relax=True))])


def drawing(home, name="k", sway=9., off=0., seen=None):
    """A clip like the ones of the model: it meets the pins and in between its trunk sways, its hips drift and its feet slide."""
    def run(spec, progress, _):
        if seen is not None:
            seen.append(spec)
        pin = spec["pins"][0]
        data = engine.arrays(home/pin["source"])
        r, p = data["local_rot_mats"].astype(float), data["root_positions"].astype(float)
        n, knots = len(p), np.array(sorted({f for row in spec["pins"] for f in row["frames"]}))
        near = np.clip(np.abs(np.arange(n)[:, None]-knots).min(axis=1)/8., 0., 1.)
        batch = []
        for i in range(spec["samples"]):
            wave = near*np.sin(np.arange(n)/7.+i)
            q, at = r.copy(), p.copy()
            for j in (1, 2, 3):
                q[:, j] = q[:, j] @ solver.matrix(np.radians(sway)*wave[:, None]*[.4, .2, .8])
            at += wave[:, None]*[.03, .01, .02]+[off, 0., 0.]
            batch.append(dict(local_rot_mats=q.astype(np.float32), root_positions=at.astype(np.float32),
                              **{k: v.numpy() for k, v in compose.derive(q, at, SK, 0., torch.float32).items() if k not in ("local_rot_mats", "root_positions")}))
        return dict(batch=batch)
    return run


class Between(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.home = Path(folder.name).resolve()
        for module in (plugin, engine):
            patch = mock.patch.object(module, "HOME", cls.home)
            patch.start()
            cls.addClassCleanup(patch.stop)
        cls.n = 0

    def take(self, args, draw=None):
        type(self).n += 1
        return take(args, self.home/"jobs"/f"k{self.n}", draw)

    def test_the_drawing_moves_the_trunk_and_leaves_places_and_feet(self):
        _, plain, before, _ = self.take(REACH)
        seen = []
        _, report, after, _ = self.take(dict(REACH, between=SAID), drawing(self.home, seen=seen))
        told = report["keys"]["between"]
        self.assertTrue(report["keys"]["passed"] and told["kept"], told)
        self.assertEqual((len(told["tried"]), len(told["drawn"]), told["solvedScore"]), (2, 2, plain["keys"]["interaction"]["score"]))
        a, b = solver.replay(before, SK), solver.replay(after, SK)
        self.assertGreater(np.linalg.norm(a["posed_joints"][:, 6]-b["posed_joints"][:, 6], axis=1).max(), .02, "The trunk has to move with the drawing")
        for side in ("left", "right"):
            end = solver.SIDES[side]["leg"][2]
            self.assertLess(np.abs(a["posed_joints"][:, end]-b["posed_joints"][:, end]).max(), .002, "Feet stay where the poses had them")
            self.assertLess(np.abs(a["global_rot_mats"][:, end]-b["global_rot_mats"][:, end]).max(), 1e-3)
        hand = solver.points(b, SK, "right-hand")
        self.assertLess(np.linalg.norm(hand[30:51]-[-.25, 1.2, .45], axis=1).max(), .027, "It stays there between two poses with the same place. Life may move it by 2.6 cm at most")
        # One sentence over the whole take, and pins at both ends of the hold.
        self.assertEqual([row["text"] for row in seen[0]["segments"]], [SAID["text"]])
        pins = {row["type"]: set(row["frames"]) for row in seen[0]["pins"]}
        self.assertEqual(set(pins), {"fullbody", "right-hand", "left-foot", "right-foot"})
        self.assertLessEqual({30, 50}, pins["right-hand"])
        self.assertEqual(pins["fullbody"], {0, 90}, "Nobody wrote how the trunk is held there, so the model may find it")

    def test_a_written_trunk_is_pinned_and_kept(self):
        seen = []
        poses = [dict(row, **(dict(spine=dict(leanDegrees=20)) if row["frame"] == 30 else {})) for row in REACH["poses"]]
        _, plain, before, _ = self.take(dict(REACH, poses=poses))
        _, report, after, _ = self.take(dict(REACH, poses=poses, between=SAID), drawing(self.home, seen=seen))
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        self.assertIn(30, next(row["frames"] for row in seen[0]["pins"] if row["type"] == "fullbody"))
        a, b = (solver.replay(data, SK)["global_rot_mats"][30, 3] for data in (before, after))
        self.assertLess(np.degrees(np.linalg.norm(solver.vector((a.T @ b)[None]))), 12.)

    def test_steps_stay_and_the_drawing_walks_in_their_time(self):
        _, _, before, _ = self.take(WALK)
        seen = []
        _, report, after, _ = self.take(dict(WALK, between=dict(text="A person walks and stops.")), drawing(self.home, seen=seen))
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        a, b = solver.replay(before, SK), solver.replay(after, SK)
        for end in (69, 74):
            self.assertLess(np.abs(a["posed_joints"][:, end]-b["posed_joints"][:, end]).max(), .002)
        frames = np.array(sorted({f for row in seen[0]["pins"] for f in row["frames"]}))
        self.assertLessEqual(np.diff(frames[frames <= 75]).max(), 20, "Every step is pinned")
        self.assertGreaterEqual(np.diff(frames).min(), 5)

    def test_a_thing_in_the_hand_goes_along(self):
        cup = dict(frames=120, objects=[dict(name="cup", origin=[-.25, 1., .45], points=[0, .08, 0], held=[dict(joint="right-hand", startFrame=30, endFrame=100)])], poses=[
            dict(frame=0), dict(frame=30, rightHand=dict(position=[-.25, 1., .45], thumb=[0, 1, 0], fingers="grip")), dict(frame=70, rightHand=dict(position=[-.2, 1.3, .35], thumb=[0, 1, 0], fingers="grip")),
            dict(frame=100, rightHand=dict(position=[-.25, 1., .45], thumb=[0, 1, 0], fingers="grip")), dict(frame=119, rightHand=dict(relax=True))])
        _, _, before, _ = self.take(cup)
        _, report, after, _ = self.take(dict(cup, between=dict(text="A person lifts a cup and puts it back.")), drawing(self.home))
        self.assertTrue(report["keys"]["passed"] and report["keys"]["between"]["kept"], report["keys"]["between"])
        a, b = solver.replay(before, SK)["global_rot_mats"][30:100, 42], solver.replay(after, SK)["global_rot_mats"][30:100, 42]
        self.assertLess(np.degrees(np.linalg.norm(solver.vector(a.swapaxes(-1, -2) @ b), axis=1)).max(), 1., "A cup that stood upright still does")

    def test_poses_that_do_not_pass_never_ask_the_model(self):
        far = dict(frames=60, poses=[dict(frame=0), dict(frame=30, rightHand=[-.2, 1.2, 2.5], leftFoot=[.1, 0, 0], rightFoot=[-.1, 0, 0], pelvis=[0, .95, 0]), dict(frame=59)])
        _, plain, before, _ = self.take(far)
        self.assertFalse(plain["keys"]["passed"])
        _, report, after, _ = self.take(dict(far, between=SAID))
        self.assertFalse(report["keys"]["between"]["kept"])
        self.assertIn("do not pass yet", report["keys"]["between"]["why"])
        np.testing.assert_array_equal(before["local_rot_mats"], after["local_rot_mats"])
        self.assertTrue(any(text.startswith("between:") for text in report["keys"]["warnings"]))

    def test_a_small_fault_does_not_keep_the_drawing_away(self):
        """An agent that gives up 3 cm short of passing handed in the stiffest take of all. The fault stays, and is told, but the rest may move."""
        shelf = dict(name="shelf", kind="body", boxMin=[-.5, .8, .3], boxMax=[.1, .915, .8])
        low = dict(frames=121, obstacles=[shelf], poses=[dict(frame=0), dict(frame=35, rightHand=dict(position=[-.25, 1.15, .35])), dict(frame=50, rightHand=dict(position=[-.25, .95, .5], palm="down")), dict(frame=70, rightHand=dict(position=[-.25, 1.2, .4])),
                                                         dict(frame=120, rightHand=dict(relax=True))])
        _, plain, before, _ = self.take(low)
        old = between.faults(plain["keys"])
        self.assertFalse(plain["keys"]["passed"])
        self.assertLess(max(size for _, size, _ in old), between.SMALL, old)
        _, report, after, _ = self.take(dict(low, between=dict(SAID, samples=1)), drawing(self.home))
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        self.assertEqual((report["keys"]["passed"], report["keys"]["between"]["passed"]), (False, False))
        new = between.faults(report["keys"])
        self.assertTrue(new and all(between._known(row, old) for row in new), (new, old))
        self.assertGreater(np.abs(before["local_rot_mats"]-after["local_rot_mats"]).max(), .02)

    def test_what_counts_as_the_same_small_fault(self):
        hand = lambda depth, a, b: dict(part="right-hand", obstacle="shelf", depthMetres=depth, startFrame=a, endFrame=b)  # noqa: E731
        old = between.faults(dict(clearance=[hand(.03, 45, 55)]))
        fine = lambda **keys: between._fine(dict(keys, passed=False), old)  # noqa: E731
        self.assertTrue(fine(clearance=[hand(.031, 43, 57)]))
        self.assertFalse(fine(clearance=[hand(.04, 45, 55)]))
        self.assertFalse(fine(clearance=[hand(.03, 45, 55), hand(.03, 90, 100)]))
        self.assertFalse(fine(clearance=[hand(.03, 45, 55)], warnings=["The left forearm is 0.14 m inside the torso."+motion_keys.motion_readback.FAILS]))
        self.assertFalse(fine(clearance=[hand(.03, 45, 55)], reach=[dict(joint="leftHand", startFrame=45, endFrame=55, maxShortfallMetres=.03)]))
        # A limb that gave up less than the tolerance is no fault. A palm that faces the wrong way is none of a few centimetres.
        self.assertEqual(between.faults(dict(reach=[dict(joint="leftHand", startFrame=4, endFrame=9, maxShortfallMetres=.01)])), [])
        turned = dict(frame=50, joint="right-hand", errorMetres=.004, toleranceMetres=.02, passed=False, palmDegrees=70)
        self.assertGreater(between.faults(dict(targets=[turned]))[0][1], between.SMALL)

    def test_a_drawing_of_something_else_is_not_used(self):
        _, _, before, _ = self.take(REACH)
        _, report, after, _ = self.take(dict(REACH, between=SAID), drawing(self.home, off=.6))
        told = report["keys"]["between"]
        self.assertFalse(told["kept"])
        self.assertIn("away from the poses", told["tried"][0]["why"])
        np.testing.assert_array_equal(before["local_rot_mats"], after["local_rot_mats"])

    def test_harm_is_taken_back_where_it_happens(self):
        # The sway of the drawing brings the trunk into a post beside the body.
        post = dict(REACH, obstacles=[dict(name="post", boxMin=[.31, 0, -.1], boxMax=[.36, 1.9, .1])])
        _, plain, _, _ = self.take(post)
        self.assertTrue(plain["keys"]["passed"], plain["keys"]["warnings"])
        _, report, after, _ = self.take(dict(post, between=dict(SAID, samples=1)), drawing(self.home, sway=40.))
        self.assertTrue(report["keys"]["passed"], report["keys"]["warnings"])
        told = report["keys"]["between"]
        if told["kept"]:
            self.assertLess(told["share"], 1.)

    def apart(self, args, thing, side, before, after, frames):
        """How far the hand is from where the solved take had it, seen from this thing."""
        def seen(data):
            tracks = solver.replay(data, SK)
            turned, at = solver.tracks_of(motion_keys.fit(args), len(tracks["root_positions"]), solver.carried_by(tracks, SK))[thing]
            return np.einsum("nji,nj->ni", turned, solver.points(tracks, SK, side+"-hand")-at)[slice(*frames)]
        return float(np.linalg.norm(seen(before)-seen(after), axis=1).max())

    def test_a_hand_stays_at_a_thing_that_moves(self):
        for request_, thing, side, frames in ((DRAWER, "drawer", "right", (30, 66)), (BOTTLE, "bottle", "right", (45, 86))):
            with self.subTest(thing):
                _, _, before, _ = self.take(request_)
                args, report, after, _ = self.take(dict(request_, between=dict(SAID, samples=1)), drawing(self.home, sway=12.))
                self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
                self.assertGreater(np.abs(before["posed_joints"][:, 6]-after["posed_joints"][:, 6]).max(), .01)
                self.assertLess(self.apart(args, thing, side, before, after, frames), .01)

    def test_hands_that_a_pose_puts_on_something_stay_there(self):
        """support in a pose ties a hand as a contact does. Nobody writes that contact down, only the report of the solved take has it."""
        bicycle = json.loads((Path(motion_keys.__file__).parent/"guide/examples/get-on-bicycle.json").read_text("utf-8"))["request"]
        _, report, _, _ = self.take(dict(bicycle, between=dict(SAID, samples=1)), drawing(self.home, sway=12.))
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        self.assertGreater(report["keys"]["between"]["share"], .3)
        self.assertTrue([row for row in report["keys"]["contacts"] if row["joint"].endswith("hand")])

    def test_windows_in_which_a_hand_is_not_free(self):
        """A contact, a throw and a touch say themselves when the hand is not to move with the drawing."""
        n, keyed = 91, solver.replay(self.take(REACH)[2], SK)
        free = dict(poses=REACH["poses"][:1])
        ball = dict(name="ball", held=[dict(joint="right-hand", startFrame=10, endFrame=40)], flights=[dict(startFrame=40, endFrame=60)])
        for more, first, last in ((dict(contacts=[dict(joint="right-hand", startFrame=20, endFrame=30)]), 20, 29), (dict(objects=[ball]), 37, 63),
                                  # Without endFrame it flies on as it is thrown.
                                  (dict(objects=[dict(ball, flights=[dict(startFrame=40, velocity=[0, 2, 5])])]), 37, 43),
                                  (dict(taskChecks=dict(touches=[dict(joint="right-hand", object="ball", startFrame=5, endFrame=9)])), 5, 8)):
            with self.subTest(more):
                place = np.flatnonzero(between.hand_plan(dict(free, **more), keyed, SK, "right", n)[0])
                self.assertEqual((place.min(), place.max()), (first, last))
                self.assertFalse(between.hand_plan(dict(free, **more), keyed, SK, "left", n)[0].any())

    def test_a_hand_at_a_thing_that_the_chest_carries_goes_along_with_the_chest(self):
        # The contact is written in the world, but the box is not at rest there: it goes wherever the chest goes, and so does the hand on it.
        box = lambda holder: dict(poses=[dict(frame=0), dict(frame=40)], objects=[dict(name="box", held=[dict(joint=holder, startFrame=10, endFrame=30)])],  # noqa: E731
                                  contacts=[dict(joint="right-hand", object="box", startFrame=0, endFrame=41)])
        keyed = dict(posed_joints=np.zeros((41, 77, 3)))
        for holder, spaces in (("chest", {"chest"}), ("pelvis", {"pelvis"}), ("left-hand", {"world"})):
            with self.subTest(holder):
                place, _, space = between.hand_plan(box(holder), keyed, SK, "right", 41)
                self.assertTrue(place.all())
                self.assertEqual(set(space[10:30]), spaces)
                self.assertEqual({*space[:10], *space[30:]}, {"world"})

    def test_a_hand_that_rests_on_a_thigh_stays_on_it(self):
        _, _, data, _ = self.take(dict(frames=61, poses=[dict(frame=f, pose=dict(preset="seated"), leftHand=dict(space="pelvis", position=[.11, 0., .3])) for f in (0, 60)]))
        drawn = solver.replay(data, SK)
        r, p, (hip, knee, _) = drawn["local_rot_mats"].copy(), drawn["root_positions"].copy(), solver.SIDES["left"]["leg"]

        def off(tracks):
            palm, a, b = solver.points(tracks, SK, "left-hand"), tracks["posed_joints"][:, hip], tracks["posed_joints"][:, knee]
            t = np.clip(np.einsum("ni,ni->n", palm-a, b-a)/np.einsum("ni,ni->n", b-a, b-a), 0., 1.)
            return np.linalg.norm(palm-a-t[:, None]*(b-a), axis=1)
        self.assertLess(off(drawn).max(), between.LAP[0]+.02, "The hand has to lie on the thigh for this test to say anything")
        r[:, hip] = r[:, hip] @ solver.matrix(np.radians([[12., 12., 0.]]))
        moved = off(solver.pose_tracks(r, p, SK, 30))
        between.resting(r, p, drawn, SK, np.ones(len(p)))
        self.assertLess(np.abs(off(solver.pose_tracks(r, p, SK, 30))-off(drawn)).max(), .02)
        self.assertGreater(np.abs(moved-off(drawn)).max(), .03)

    def test_hips_do_not_turn_round_over_standing_feet(self):
        straight = drawing(self.home, sway=2.)

        def round_once(spec, progress, _):
            made = straight(spec, progress, _)
            r = made["batch"][0]["local_rot_mats"]
            turn = np.zeros((len(r), 3))
            turn[50:91, 1] = np.linspace(0., 2*np.pi, 41)
            r[:, 0] = solver.matrix(turn) @ r[:, 0]
            return made
        _, report, _, _ = self.take(dict(REACH, between=dict(SAID, samples=1)), round_once)
        self.assertFalse(report["keys"]["between"]["kept"])
        self.assertIn("degrees", report["keys"]["between"]["why"])

    def test_a_written_elbow_stays(self):
        poses = [dict(frame=0), dict(frame=30, rightHand=dict(position=[-.25, 1.2, .45], swivelDegrees=50)), dict(frame=60, rightHand=dict(position=[-.3, 1.1, .4])), dict(frame=90, rightHand=dict(relax=True))]
        _, _, before, _ = self.take(dict(frames=91, poses=poses))
        _, report, after, _ = self.take(dict(frames=91, poses=poses, between=dict(SAID, samples=1)), drawing(self.home, sway=20.))
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        _, top, mid, end = solver.SIDES["right"]["arm"]

        def out(data):
            """The side to which the elbow points, seen along the arm."""
            a, b, c = (data["posed_joints"][30, j] for j in (top, mid, end))
            way = np.cross(b-a, c-a)
            return way/np.linalg.norm(way)
        self.assertLess(np.degrees(np.arccos(np.clip(out(before) @ out(after), -1, 1))), 10.)

    def test_the_short_summary_knows_what_was_kept(self):
        """A sample that was refused is no fault of the take that was kept."""
        good = drawing(self.home)

        def one_lost(spec, progress, _):
            made = good(spec, progress, _)
            made["batch"][0]["root_positions"] = made["batch"][0]["root_positions"]+np.array([.8, 0., 0.], np.float32)
            return made
        for draw, codes in ((one_lost, []), (mock.Mock(side_effect=RuntimeError("no")), ["between_not_used"])):
            _, report, _, _ = self.take(dict(REACH, between=SAID), draw)
            report["keys"]["next"] = "send it again"
            answer = motion_findings.build(dict(id="a"*32, state="done", files=[], result=json.loads(json.dumps(report)), rlink=dict(operation="motion_keyframe", checks=[], artifacts=[], seams=[])))
            self.assertEqual([row["code"] for row in answer["findings"] if row["status"] == "failed" or row["code"].startswith("between")], codes)
            self.assertFalse([name for name in answer["findingsInfo"].get("missing", ()) if "between" in name or "next" in name])

    def test_a_setting_of_the_caller_does_not_stop_the_model(self):
        """Kimi Code starts its servers with [::1] in NO_PROXY. httpx cannot read that, and the model was reported as missing."""
        import os
        import plugin
        with mock.patch.dict(os.environ, {"NO_PROXY": "localhost,[::1]", "https_proxy": "http://127.0.0.1:9"}):
            plugin.offline()
            self.assertFalse([name for name in os.environ if name.upper().endswith("_PROXY")])

    def test_too_little_memory_is_called_that(self):
        with mock.patch.object(between, "_left", lambda: 2.):
            _, report, _, _ = self.take(dict(REACH, between=SAID), mock.Mock(side_effect=ValueError("Can't find 'adapter_config.json'")))
        self.assertIn("2 GiB of memory left", report["keys"]["between"]["why"])
        self.assertIn("Close other programs", report["keys"]["between"]["why"])

    def test_a_goal_that_was_reached_stays_reached(self):
        _, plain, _, _ = self.take(WIPE)
        self.assertTrue(plain["keys"]["surfaceChecks"]["passed"])
        _, report, _, _ = self.take(dict(WIPE, between=dict(SAID, samples=1)), drawing(self.home))
        self.assertTrue(report["keys"]["surfaceChecks"]["passed"])
        lost = dict(plain["keys"], surfaceChecks=dict(passed=False, checks=[dict(plain["keys"]["surfaceChecks"]["checks"][0], passed=False)]))
        self.assertEqual(between._offences(lost, [], [], plain["keys"], 121)[-1], (30, 91))
        # A drawing that costs the goal is no choice, however well it scores.
        solved = solver.replay(self.take(WIPE)[2], SK)
        at = between.ties(WIPE, WIPE, [0, 120], None, 121)
        best, tried = between.choose(solved, [solved], WIPE, [0, 120], at, SK, (plain["keys"], []), lambda r, p: (lost, []))
        self.assertIsNone(best)
        self.assertFalse(tried[0]["passed"])

    def test_every_written_angle_stays(self):
        leans = {f: 20. if f//12 % 2 else -5. for f in range(12, 96, 12)}
        poses = [dict(frame=0), *[dict(frame=f, spine=dict(leanDegrees=v)) for f, v in leans.items()], dict(frame=100)]
        _, _, before, _ = self.take(dict(frames=101, poses=poses))
        _, report, after, _ = self.take(dict(frames=101, poses=poses, between=dict(SAID, samples=1)), drawing(self.home, sway=25.))
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        a, b = (solver.replay(data, SK)["global_rot_mats"][list(leans), 3] for data in (before, after))
        self.assertLess(np.degrees(np.linalg.norm(solver.vector(a.swapaxes(-1, -2) @ b), axis=1)).max(), 4.)

    def test_a_head_looks_where_a_pose_turns_it(self):
        poses = [dict(row, **(dict(head=dict(yawDegrees=40)) if row["frame"] in (30, 50) else {})) for row in REACH["poses"]]
        _, _, before, _ = self.take(dict(REACH, poses=poses))
        _, report, after, _ = self.take(dict(REACH, poses=poses, between=dict(SAID, samples=1)), drawing(self.home, sway=20.))
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        a, b = (solver.replay(data, SK)["global_rot_mats"][[30, 50], 6] for data in (before, after))
        self.assertLess(np.degrees(np.linalg.norm(solver.vector(a.swapaxes(-1, -2) @ b), axis=1)).max(), 4.)

    def test_a_delivery_with_open_advice_is_accepted(self):
        """The report lists what was tried for the worst findings. Left out, the receipt of a good take was refused, and the take was lost."""
        _, report, _, receipt = self.take(dict(RAIL, between=dict(SAID, samples=1)), drawing(self.home))
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        self.assertTrue(report["keys"]["repairTrials"])
        self.assertTrue(receipt["passed"])

    def test_nothing_that_goes_wrong_costs_the_poses(self):
        _, _, before, _ = self.take(REACH)
        broken = drawing(self.home)

        def holes(spec, progress, _):
            made = broken(spec, progress, _)
            for clip in made["batch"]:
                clip["local_rot_mats"][40] = np.nan
            return made
        for draw, told in ((mock.Mock(side_effect=RuntimeError("CUDA out of memory")), "could not draw: CUDA out of memory"), (holes, "could not"), (mock.Mock(side_effect=MemoryError()), "MemoryError")):
            with self.subTest(told):
                _, report, after, _ = self.take(dict(REACH, between=dict(SAID, samples=1)), draw)
                self.assertFalse(report["keys"]["between"]["kept"])
                self.assertIn(told, report["keys"]["between"]["why"])
                np.testing.assert_array_equal(before["local_rot_mats"], after["local_rot_mats"])
        with mock.patch.object(motion_keys, "verify", side_effect=[ValueError("Reach does not match the delivered motion"), mock.DEFAULT], return_value={}):
            _, report, after, _ = self.take(dict(REACH, between=dict(SAID, samples=1)), drawing(self.home))
        self.assertIn("Reach does not match", report["keys"]["between"]["why"])
        np.testing.assert_array_equal(before["local_rot_mats"], after["local_rot_mats"])
        with self.assertRaises(InterruptedError):
            self.take(dict(REACH, between=SAID), mock.Mock(side_effect=InterruptedError()))

    def test_the_model_knows_the_floor_and_the_way_the_person_faces(self):
        seen, high = [], .8
        poses = [dict(frame=f, pelvis=dict(position=[0, high+1., 0], yawDegrees=180)) for f in (0, 45, 90)]
        _, report, data, _ = self.take(dict(frames=91, groundMetres=high, poses=poses, between=dict(SAID, samples=1)), drawing(self.home, seen=seen))
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        self.assertAlmostEqual(abs(np.degrees(seen[0]["heading"])), 180., delta=3.)
        given = engine.arrays(self.home/seen[0]["pins"][0]["source"])
        self.assertAlmostEqual(float(data["root_positions"][0, 1]-given["root_positions"][0, 1]), high, delta=.01)
        kept = engine.arrays(self.home/report["keys"]["between"]["drawn"][0])
        self.assertAlmostEqual(float(kept["root_positions"][0, 1]), float(data["root_positions"][0, 1]), delta=.05)

    def test_a_clip_that_was_drawn_before(self):
        args, report, data, _ = self.take(REACH)
        made = drawing(self.home)(dict(pins=[dict(report["keys"]["fewerPins"][0])], samples=1), None, None)["batch"][0]
        folder = self.home/"jobs/other/01"
        folder.mkdir(parents=True)
        np.savez(folder/"motion.npz", **made)
        again = dict(REACH, between=dict(source="jobs/other/01/motion.npz"))
        _, report, _, _ = self.take(again)
        self.assertTrue(report["keys"]["between"]["kept"], report["keys"]["between"])
        self.assertIn("jobs/other/01/motion.npz", motion_keys.sources(again))
        with self.assertRaisesRegex(ValueError, "91 frames and the poses have 81"):
            self.take(dict(REACH, frames=81, poses=REACH["poses"][:3], between=again["between"]))

    def test_an_open_trunk_is_filled_and_a_written_one_is_not(self):
        class Bent:
            def __call__(self, hips, yaw, ends, given, seconds):
                turned = np.tile(np.eye(3), (len(hips), 2, 1, 1))
                turned[:, 0], turned[:, 1] = solver.body(0., 12., 0.), solver.body(0., 34., 0.)
                return turned
        weights = mock.patch.object(request, "WEIGHTS", Path(__file__)), mock.patch.object(motion_trunk, "Trunk", Bent)
        for patch in weights:
            patch.start()
            self.addCleanup(patch.stop)
        body = dict(position=[0, .95, 0])
        far = dict(frames=91, poses=[dict(frame=0), dict(frame=30, pelvis=body, rightHand=[-.2, 1., .5]), dict(frame=60, pelvis=body, spine=dict(leanDegrees=2), rightHand=[-.2, 1.2, .4]), dict(frame=90)])
        # What the schema shows depends on the file, so this goes past it.
        with mock.patch.dict(plugin.TOOLS["motion_keyframe"]["inputSchema"]["properties"], dict(between=dict(type="object"))):
            _, _, before, _ = self.take(far)
            _, report, after, _ = self.take(dict(far, between=dict(trunk=True)))
        told = report["keys"]["between"]
        self.assertTrue(told["kept"], told)
        self.assertEqual(told["trunk"], [30])
        self.assertNotIn("drawn", told)
        tilt = lambda data, f: float(np.degrees(np.arccos(np.clip(solver.replay(data, SK)["global_rot_mats"][f, 3, 1, 1], -1, 1))))  # noqa: E731
        self.assertGreater(tilt(after, 30)-tilt(before, 30), 10.)
        self.assertLess(abs(tilt(after, 60)-tilt(before, 60)), 4.)
        hand = solver.points(solver.replay(after, SK), SK, "right-hand")
        np.testing.assert_allclose(hand[[30, 60]], [[-.2, 1., .5], [-.2, 1.2, .4]], atol=.01)
        # With a text it joins in without being asked for, and stays away when told to.
        for spec, filled in ((SAID, [30]), (dict(SAID, trunk=False), None)):
            seen = []
            with mock.patch.dict(plugin.TOOLS["motion_keyframe"]["inputSchema"]["properties"], dict(between=dict(type="object"))):
                _, report, _, _ = self.take(dict(far, between=spec), drawing(self.home, seen=seen))
            self.assertEqual(report["keys"]["between"].get("trunk"), filled)
            self.assertEqual(Path(seen[0]["pins"][0]["source"]).name, "motion.npz" if filled is None else "leaning.npz")

    def test_a_receipt_has_to_match_the_file_and_the_request(self):
        args, report, data, _ = self.take(dict(REACH, between=SAID), drawing(self.home))
        stated = json.loads(json.dumps(report))
        stated["keys"]["targets"][0]["errorMetres"] = .5
        with self.assertRaises(ValueError):
            motion_keys.verify(data, args, stated, new=True)
        stated = json.loads(json.dumps(report))
        del stated["keys"]["between"]
        with self.assertRaisesRegex(ValueError, "between"):
            motion_keys.verify(data, args, stated, new=True)
        plain = {k: v for k, v in args.items() if k != "between"}
        with self.assertRaisesRegex(ValueError, "between"):
            motion_keys.verify(data, plain, json.loads(json.dumps(report)), new=True)

HOVERS = ("The left hand stays 0.05 m over the thigh in frames 40 to 99 while the person sits, with nothing under it. Lower it by that much: at frame 72 the palm would be at [0.12, 0.60, 0.31]. "
          "Or layers.lapFit \"left\" lays it down.")

class Request(unittest.TestCase):
    def test_what_does_not_go_together(self):
        for more, told in ((dict(base=dict(source="jobs/a/motion.npz")), "Leave out base"), (dict(between={}), "needs text"),
                           (dict(between=dict(text="x", source="jobs/a/motion.npz")), "needs text"), (dict(between=dict(source="jobs/a/motion.npz", seed=3)), "belong to text"),
                           (dict(between=dict(trunk=True)), "not part of this installation"), (dict(between=dict(trunk=False)), "needs text"),
                           (dict(between=dict(text=[dict(frame=0, text="a"), dict(frame=80, text="b")])), "at least 30 frames"),
                           (dict(between=dict(text=[dict(frame=5, text="a")])), "starts at frame 0")):
            with self.subTest(told), self.assertRaisesRegex(ValueError, told):
                motion_keys.validate(dict(dict(REACH, between=SAID), **more))

    def test_fitting_and_planning_know_it(self):
        self.assertEqual(motion_fit._whole(dict(REACH, between=SAID)), REACH)
        with mock.patch.object(plugin, "ready_models", return_value=["Kimodo-SOMA-RP-v1.2"]):
            poses = [dict(frame=f, name=str(f), support=["left-foot@ground", "right-foot@ground"]) for f in range(0, 121, 20)]
            for more, said in ((dict(between=SAID), True), (dict(base=dict(source="inbox/x.npz")), False)):
                steps = " ".join(plugin.call("motion_plan", dict(poses=poses, **more))["method"]["steps"])
                self.assertEqual("with between" in steps, said, steps)

    def test_sentences_cover_the_take(self):
        rows = between.segments("A person dances.", 700)
        self.assertEqual((len(rows), round(sum(row["seconds"] for row in rows)*30)), (3, 700))
        self.assertLessEqual(max(row["seconds"] for row in rows), 10)
        rows = between.segments([dict(frame=0, text="a"), dict(frame=84, text="b")], 250)
        self.assertEqual([(row["text"], round(row["seconds"]*30)) for row in rows], [("a", 84), ("b", 166)])

    def test_only_a_drawing_leaves_the_short_queue(self):
        self.assertTrue(rlink.cpu_task("motion_keyframe", REACH))
        self.assertFalse(rlink.cpu_task("motion_keyframe", dict(REACH, between=SAID)))
        self.assertFalse(rlink.host_task("motion_keyframe", dict(REACH, between=SAID)))
        for more in (dict(between=dict(source="jobs/a/motion.npz")), dict(between=SAID, draft=True)):
            self.assertTrue(rlink.cpu_task("motion_keyframe", dict(REACH, **more)))

    def test_without_the_model_it_says_so_at_once(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(plugin, "HOME", Path(folder).resolve()), mock.patch.object(plugin, "ready_models", return_value=[]):
            with self.assertRaisesRegex(ValueError, "Leave between out"):
                plugin.call("motion_keyframe", dict(REACH, between=SAID))

    def test_the_answer_of_a_passed_take_says_what_is_left(self):
        with tempfile.TemporaryDirectory() as folder:
            jobs = Path(folder)
            (jobs/"a").mkdir()
            for more, keys, model, said in (({}, {}, True, True), ({}, {}, False, False), (dict(base=dict(source="x")), {}, True, False), ({}, dict(passed=False), True, False),
                                            ({}, dict(draft=True), True, False)):
                with self.subTest(more=more, keys=keys, model=model):
                    (jobs/"a/request.json").write_text(json.dumps(dict(name="motion_keyframe", args=dict(REACH, **more))), "utf-8")
                    status = dict(id="a", state="done", result=dict(frames=91, keys=dict(dict(schema="k", passed=True, warnings=[]), **keys)))
                    request.offer(status, jobs, lambda: model)
                    self.assertEqual("next" in status["result"]["keys"], said)
                    if said:
                        self.assertIn("optional", status["result"]["keys"]["next"].lower())
                        self.assertEqual(list(status["result"]["keys"])[:3], ["schema", "passed", "next"])
                        self.assertIn('between {"text"', status["result"]["keys"]["next"])

    def test_a_reminder_is_named_before_an_agent_stops(self):
        from motion_said import said
        self.assertEqual(said(HOVERS)["code"], "hand_in_air")
        for keys, begins in ((dict(warnings=[HOVERS]), "Optional review of the first warning"), (dict(warnings=["Look at the whole."]), "The poses pass")):
            self.assertTrue(self.next_of({}, keys).startswith(begins))
        self.assertIn("The poses pass", self.next_of({}, dict(warnings=[HOVERS])), "What else is left is told as well.")

    def test_a_take_with_a_drawing_says_to_keep_it(self):
        """Twice an agent changed a pose afterwards, left between out, and delivered the stiff take."""
        keep = "Keep between in the request whenever you change a pose"
        for keys, begins in ((dict(between=dict(kept=True)), "Keep between"), (dict(between=dict(kept=False, why="x"), passed=False), "Keep between"),
                             (dict(between=dict(kept=True), warnings=[HOVERS]), "Optional review of the first warning")):
            with self.subTest(keys=keys):
                told = self.next_of(dict(between=SAID), keys)
                self.assertTrue(told.startswith(begins), told)
                self.assertIn(keep, told)
        self.assertNotIn(keep, self.next_of({}, {}))

    def next_of(self, more, keys):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/"a").mkdir()
            (Path(folder)/"a/request.json").write_text(json.dumps(dict(name="motion_keyframe", args=dict(REACH, **more))), "utf-8")
            status = dict(id="a", state="done", result=dict(frames=91, keys=dict(dict(passed=True, warnings=[]), **keys)))
            request.offer(status, Path(folder), lambda: True)
            return status["result"]["keys"]["next"]

    def test_a_take_with_small_faults_hears_of_it_too(self):
        hand = dict(part="right-hand", obstacle="shelf", depthMetres=.03, startFrame=45, endFrame=55)
        cup = dict(name="cup", held=[dict(joint="right-hand", startFrame=9, endFrame=60)])
        solid = dict(name="cupBody", object="cup", kind="body", boxMin=[-.04, 0, -.04], boxMax=[.04, .1, .04])

        def answer(args, **keys):
            with tempfile.TemporaryDirectory() as folder:
                (Path(folder)/"a").mkdir()
                (Path(folder)/"a/request.json").write_text(json.dumps(dict(name="motion_keyframe", args=dict(REACH, **args))), "utf-8")
                status = dict(id="a", state="done", result=dict(frames=91, keys=dict(dict(passed=False, warnings=[]), **keys)))
                request.offer(status, Path(folder), lambda: True)
                return status["result"]["keys"]
        told = answer({}, clearance=[hand])
        self.assertTrue(told["next"].startswith("One small fault is left"), told["next"])
        self.assertIn('between {"text"', told["next"])
        self.assertIn("2 small faults are", answer({}, clearance=[hand, dict(hand, part="left-hand")])["next"])
        self.assertNotIn("next", answer({}, clearance=[dict(hand, depthMetres=.06)]))
        self.assertNotIn("next", answer({}, clearance=[hand], warnings=["The left forearm is 0.14 m inside the torso."+motion_keys.motion_readback.FAILS]))
        # What is held without a body was never measured. The answer says so, whether the take passes or not.
        told = answer(dict(objects=[cup]), passed=True)
        self.assertEqual(list(told)[:3], ["passed", "unmeasured", "next"])
        self.assertIn("cup has no body", told["unmeasured"])
        self.assertNotIn("unmeasured", answer(dict(objects=[cup], obstacles=[solid]), passed=True))
        self.assertIn("unmeasured", answer(dict(objects=[cup]), passed=True, between=dict(kept=True)))
        self.assertEqual(request.TARGET, motion_keys.TARGET)
        # The short view shows the sentence and does not count it as something that it could not read.
        import motion_focus
        seen = motion_focus.show(dict(id="a"*32, state="done", stage="done", rlink=dict(checks=[], artifacts=[]), result=dict(frames=91, fps=30, keys=dict(told, targets=[], contacts=[], reach=[], reviewFrames=[]))), "focus")
        self.assertEqual((seen["unmeasured"], seen["next"]), (told["unmeasured"], told["next"]))
        self.assertNotIn("unmeasured", json.dumps(seen.get("unreadFields", [])))

    def test_the_words_an_agent_reads(self):
        self.assertIs(motion_keys.PROPERTIES["between"], request.SCHEMA)
        shown = plugin.hosted().shown["motion_keyframe"]
        self.assertRegex(shown["inputSchema"]["properties"]["between"]["description"], "[Rr]esend with {text")
        with mock.patch.object(plugin, "ready_models", return_value=["Kimodo-SOMA-RP-v1.2"]):
            steps = " ".join(plugin.call("motion_plan", dict(poses=[dict(frame=f, name=str(f), support=["left-foot@ground", "right-foot@ground"]) for f in range(0, 121, 20)]))["method"]["steps"])
        self.assertIn("between", steps)


if __name__ == "__main__":
    unittest.main()
