"""Key poses on a finished clip: what is written comes out, what is left out stays, a foot goes by the steps of the clip, and what does not fit is told with what to write instead."""
import copy
import json
import math
import re
import unittest

import numpy as np

import engine
import motion_cast
import motion_cast_solve
import motion_fit
import motion_keys
import motion_keys_solve as solver
import motion_on_clip as clip
import motion_readback
import motion_said
import plugin
from motion_quality import pose_tracks
from test_motion_keys import KeyTests, SK, rotation_steps

STAND = solver.preset("stand")["joints"]
FEET = {side: spec["leg"][2] for side, spec in solver.SIDES.items()}
CLIPS = {}


def solved(name, **request):
    """The rotations and the pelvis of a request without a job, once for all tests."""
    if name not in CLIPS:
        args = motion_keys.prepared(plugin.typed_arguments(dict(layers=dict(alive=0), **request), plugin.TOOLS["motion_keyframe"]["inputSchema"]))
        n = motion_keys.length(args)
        stepped, _, sourced = motion_keys.walked(args, None, n)
        CLIPS[name] = tuple(np.asarray(track, np.float32) for track in solver.solve(stepped, None, n, sourced)[:2])
    return CLIPS[name]


def bent():
    """Somebody who bends down for a second, turned and tilted, with bent wrists, and stands up again."""
    low = dict(pelvis=dict(position=[0, .85, -.05], pitchDegrees=20), spine=dict(leanDegrees=40, sideDegrees=5, twistDegrees=10), head=dict(yawDegrees=10, pitchDegrees=20),
               leftHand=dict(position=[.3, .8, .4], wristDegrees=30, swivelDegrees=35), rightHand=dict(position=[-.3, .8, .4], wristDegrees=-30, swivelDegrees=20),
               leftFoot=dict(position=[.12, 0, .05], yawDegrees=20, swivelDegrees=25), rightFoot=dict(position=[-.12, 0, -.05], yawDegrees=-15, swivelDegrees=15))
    return solved("bent", frames=90, poses=[dict(frame=0), dict(low, frame=30), dict(low, frame=60), dict(frame=89, pose=dict(preset="stand"))])


def walk():
    """Two metres and a half ahead, a turn to the left and a little way on."""
    at = lambda f, x, z, yaw, **more: dict(frame=f, pelvis=dict(position=[x, 1., z], yawDegrees=yaw), support=["left-foot@ground", "right-foot@ground"], **more)  # noqa: E731
    return solved("walk", poses=[at(0, 0, 0, 0, move="walk"), at(80, 0, 2.5, 0, move="turn"), at(115, 0, 2.5, 90, move="walk"), at(150, 1.1, 2.5, 90)])


def step():
    poses = [dict(frame=f, pelvis=dict(position=[0, .92, 0]), leftFoot=dict(position=[.12, y, z], swivelDegrees=turn))
             for f, y, z, turn in ((0, 0, -.12, 0), (20, 0, -.12, 0), (30, .1, 0, 40), (40, 0, .12, 0), (60, 0, .12, 0))]
    return solved("step", frames=61, poses=poses)


def left_knee(tracks):
    """Outward turn about the hip-to-ankle axis, measured from the solved joints."""
    hip, knee, ankle = (tracks["posed_joints"][:, j] for j in solver.SIDES["left"]["leg"])
    axis = solver._unit(ankle-hip, [0., -1., 0.])
    field, lead = (solver.apply(tracks["global_rot_mats"][:, 0], v) for v in solver.LEG_BEND)
    forward = solver.apply(solver._swing(field, axis), lead)
    return -np.degrees(solver.signed(axis, forward, knee-hip))


def between(tracks, upper, lower, still):
    """Yaw, pitch and roll of a part against the one below it, 0 as somebody stands."""
    turned = solver.inv(tracks["global_rot_mats"][:, lower]) @ tracks["global_rot_mats"][:, upper]
    return clip.least_twist(turned @ (still[0] @ still[1] @ still[2]).T)


def trunk(tracks):
    return between(tracks, 3, 0, STAND[1:4])


def head(tracks):
    return between(tracks, 6, 3, STAND[4:7])


def heading(tracks, side):
    ahead = tracks["global_rot_mats"][:, FEET[side], :, 2]
    return np.degrees(np.arctan2(ahead[:, 0], ahead[:, 2]))


def shins(tracks, side):
    return np.abs(motion_readback._rolled(tracks, SK, side.capitalize()+"Foot", side.capitalize()+"Foot"))


class ClipTests(KeyTests):
    def put(self, name, clip):
        r, p = clip
        np.savez(self.home/"inbox"/f"{name}.npz", local_rot_mats=np.asarray(r, np.float32), root_positions=np.asarray(p, np.float32))
        return f"inbox/{name}.npz", pose_tracks(np.asarray(r, float), np.asarray(p, float), SK, 30)

    def asked(self, source, poses, *, base=None, old=False, **more):
        """The stored request. An unmarked request uses additive angles."""
        schema = plugin.TOOLS["motion_keyframe"]["inputSchema"]
        args = plugin.typed_arguments(dict(dict(layers=dict(alive=0)), **({"base": dict(source=source, **(base or {}))} if source else {}), poses=poses, **more), schema)
        motion_keys.validate(args)
        args = motion_keys.prepared(args)
        for row in (args.get("base", {}), *(pose.get("pose", {}) for pose in args["poses"])) if old else ():
            row.pop("degrees", None)
        return args

    def edit(self, source, poses, **more):
        """(rotations, tracks) of a request, solved and no more: no file and no report, which take most of the time."""
        args = self.asked(source, poses, **more)
        base, _ = solver.read_base(args)
        n = motion_keys.length(args) or len(base[1])
        stepped, _, sourced = motion_keys.walked(args, base, n)
        r, p = (track.astype(np.float32) for track in solver.solve(stepped, base, n, sourced)[:2])
        return r, pose_tracks(r.astype(float), p.astype(float), SK, 30)

    def run_job(self, source, poses, **more):
        """(report, data, tracks) of a whole job, whose receipt holds."""
        self.args = args = self.asked(source, poses, **more)
        self.count += 1
        job = self.home/"jobs"/f"{self.count:032x}"
        job.mkdir()
        result = motion_keys.keyframe(job, args, lambda stage: None)
        data = engine.arrays(job/"motion.npz")
        motion_keys.verify(data, args, json.loads(json.dumps(result)), new=True)
        return result["keys"], data, pose_tracks(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), SK, 30)


class DegreeTests(ClipTests):
    def test_a_straight_spine_keeps_its_exact_curves(self):
        source, _ = self.put("still", solved("still", frames=52, poses=[dict(frame=0)]))
        poses = [dict(frame=f, spine=dict(leanDegrees=lean, twistDegrees=twist), head=dict(yawDegrees=0))
                 for f, lean, twist in ((12, 30, -20), (25, 0, 15), (40, -10, 0))]
        r, _ = self.edit(source, poses)
        np.testing.assert_array_equal(r, self.edit(source, poses, old=True)[0])

    def test_editing_the_spine_leaves_the_neck_and_the_rest_of_the_clip_alone(self):
        source, _ = self.put("bent", bent())
        r, _ = self.edit(source, [dict(frame=45, spine=dict(leanDegrees=10))], layers=dict(alive=0, settle=True))
        np.testing.assert_array_equal(r[:, 4:7], bent()[0][:, 4:7])
        np.testing.assert_array_equal(r[55:], bent()[0][55:])

    def test_the_pose_can_override_the_base_and_a_preset_still_adds_its_bend(self):
        source, _ = self.put("bent", bent())
        poses = [dict(frame=30, pose=dict(source=source, frame=45, degrees="added"), spine=dict(leanDegrees=10)),
                 dict(frame=45, spine=dict(leanDegrees=15)),
                 dict(frame=60, pose=dict(preset="crouch"), spine=dict(leanDegrees=10))]
        _, after = self.edit(source, poses)
        _, added = self.edit(source, poses, base=dict(degrees="added"))
        np.testing.assert_allclose(trunk(after)[30], trunk(added)[30], atol=.01)
        np.testing.assert_allclose(trunk(after)[[45, 60], 1], [15., 24.], atol=.01)

    def test_editing_a_deep_lean_preserves_the_other_angles(self):
        source, _ = self.put("bent", bent())
        r, before = self.edit(source, [dict(frame=45, spine=dict(leanDegrees=78, twistDegrees=40, sideDegrees=-20))])
        source, _ = self.put("low", (r, before["root_positions"]))
        _, after = self.edit(source, [dict(frame=45, spine=dict(leanDegrees=50))])
        np.testing.assert_allclose(trunk(after)[45], [40., 50., -20.], atol=.05)

    def test_what_is_written_of_the_trunk_comes_out(self):
        """It was added to the bend of the clip: 50 on 40 gave 90 degrees, and a trunk that was written again bent twice."""
        source, before = self.put("bent", bent())
        np.testing.assert_allclose(trunk(before)[45], [10, 40, 5], atol=.05)
        for spine, wanted in ((dict(leanDegrees=50), [10, 50, 5]), (dict(leanDegrees=0), [10, 0, 5]), (dict(leanDegrees=25, sideDegrees=-10, twistDegrees=0), [0, 25, -10]), (dict(twistDegrees=-30), [-30, 40, 5])):
            with self.subTest(spine=spine):
                r, after = self.edit(source, [dict(frame=45, spine=spine)])
                np.testing.assert_allclose(trunk(after)[45], wanted, atol=.05)
                # The clip comes back within ten frames on either side, and beyond them nothing has changed by a bit.
                np.testing.assert_array_equal(np.delete(r, np.s_[36:55], 0), np.delete(bent()[0], np.s_[36:55], 0))
                self.assertLess(rotation_steps(r).max(), 9.)
        # The pelvis has always been as it is written.
        _, after = self.edit(source, [dict(frame=45, pelvis=dict(position=[0, .85, -.05], pitchDegrees=30))])
        self.assertAlmostEqual(solver.attitude(after["global_rot_mats"][:, 0])[0][45, 1], 30., delta=.05)

    def test_every_part_of_the_trunk_goes_its_own_way_between_the_poses_that_write_it(self):
        source, before = self.put("bent", bent())
        r, after = self.edit(source, [dict(frame=34, spine=dict(leanDegrees=20)), dict(frame=45, spine=dict(twistDegrees=-20)), dict(frame=56, spine=dict(leanDegrees=30))])
        found, was = trunk(after), trunk(before)
        self.assertAlmostEqual(found[34, 1], 20, delta=.05)
        self.assertAlmostEqual(found[34, 2], was[34, 2], delta=1.)
        self.assertAlmostEqual(found[45, 0], -20, delta=.05)
        self.assertAlmostEqual(found[45, 1], 25, delta=2.)                      # On its way from 20 to 30, though this pose says nothing of it.
        self.assertAlmostEqual(found[56, 1], 30, delta=.05)
        self.assertLess(rotation_steps(r).max(), 9.)

    def test_what_is_written_of_the_head_comes_out(self):
        source, before = self.put("bent", bent())
        np.testing.assert_allclose(head(before)[45], [10, 20, 0], atol=.05)
        for spec, wanted in ((dict(yawDegrees=30), [30, 20, 0]), (dict(yawDegrees=0, pitchDegrees=0, rollDegrees=0), [0, 0, 0]), (dict(pitchDegrees=-15, rollDegrees=10), [10, -15, 10])):
            with self.subTest(head=spec):
                np.testing.assert_allclose(head(self.edit(source, [dict(frame=45, head=spec)])[1])[45], wanted, atol=.05)
        # Together with the trunk, whose lean the neck does not take back then.
        _, after = self.edit(source, [dict(frame=45, head=dict(pitchDegrees=5), spine=dict(leanDegrees=10))])
        np.testing.assert_allclose(head(after)[45], [10, 5, 0], atol=.05)

    def test_what_is_written_of_a_wrist_comes_out(self):
        source, before = self.put("bent", bent())
        place = solver.points(before, SK, "left-hand")[45].round(4).tolist()
        self.assertAlmostEqual(solver.wrist_angles(before, SK, "left", 45)[0], 30., delta=.1)
        for spec, wanted in ((dict(wristDegrees=30), (30, 0)), (dict(wristDegrees=0), (0, 0)), (dict(wristDegrees=-20, wristSideDegrees=10), (-20, 10)),
                             (dict(wristSideDegrees=-15), (30, -15)), (dict(wristDegrees=80, wristSideDegrees=25), (80, 25))):
            with self.subTest(hand=spec):
                _, after = self.edit(source, [dict(frame=45, leftHand=dict(position=place, **spec))])
                np.testing.assert_allclose(solver.wrist_angles(after, SK, "left", 45), wanted, atol=.3)

    def test_degrees_can_still_be_added(self):
        """An unmarked stored request adds 10 degrees to a 40 degree lean."""
        source, _ = self.put("bent", bent())
        poses = [dict(frame=45, spine=dict(leanDegrees=10), head=dict(yawDegrees=20), leftHand=dict(position=[.3, .8, .4], wristDegrees=10, swivelDegrees=35))]
        keys, data, after = self.run_job(source, poses, base=dict(degrees="added"))
        self.assertAlmostEqual(trunk(after)[45, 1], 50., delta=.6)
        self.assertGreater(head(after)[45, 0], 28.)
        self.assertAlmostEqual(solver.wrist_angles(after, SK, "left", 45)[0], 40., delta=.5)
        self.assertFalse([text for text in keys["warnings"] if "wrist" in text])
        self.assertNotIn("degrees", self.asked(source, poses, old=True)["base"])
        np.testing.assert_array_equal(self.edit(source, poses, old=True)[0], data["local_rot_mats"])

    def test_a_back_that_was_bent_twice_can_be_put_right(self):
        """At a right angle twist and side are one turn. Read apart they came out as 93 and -82 degrees, and a lean that was written alone gave a wound up body."""
        r, p = (track.copy() for track in bent())
        for f in range(90):
            r[f, 1] = solver.body(0, 48*min(1., f/30., (89-f)/29.), 0) @ r[f, 1]
        source, before = self.put("twice", (r, p))
        self.assertGreater(np.abs(trunk(before)[45, 1]), 80.)
        r, after = self.edit(source, [dict(frame=30, spine=dict(leanDegrees=40)), dict(frame=60, spine=dict(leanDegrees=40))])
        for f in (30, 60):
            twist, lean, side = trunk(after)[f]
            self.assertAlmostEqual(lean, 40., delta=.1)
            self.assertLess(max(abs(twist), abs(side)), 30.)
        self.assertLess(np.abs(trunk(after)[30:61, 1]-40.).max(), 3.)
        self.assertLess(rotation_steps(r).max(), 12.)

    def test_a_borrowed_pose_is_written_over_in_the_same_way(self):
        source, _ = self.put("bent", bent())
        poses = [dict(frame=0), dict(frame=30, pose=dict(source=source, frame=45), spine=dict(leanDegrees=50), head=dict(pitchDegrees=0))]
        self.assertEqual(self.asked(None, poses)["poses"][1]["pose"]["degrees"], "written")
        _, after = self.edit(None, poses)
        np.testing.assert_allclose(trunk(after)[30], [10, 50, 5], atol=.05)
        np.testing.assert_allclose(head(after)[30], [10, 0, 0], atol=.05)
        self.assertGreater(np.abs(trunk(self.edit(None, poses, old=True)[1])[30, 1]), 80.)

    def test_a_request_says_what_its_degrees_mean(self):
        new = motion_keys.prepared(dict(base=dict(source="inbox/a.npz"), poses=[dict(frame=3, spine=dict(leanDegrees=5))]))
        self.assertEqual(new["base"], dict(source="inbox/a.npz", degrees="written"))
        self.assertEqual(motion_keys.prepared(new), new)
        added = dict(base=dict(source="inbox/a.npz", degrees="added"), poses=[dict(frame=3, pose=dict(source="inbox/b.npz", bodyPart="upper-body"), spine=dict(leanDegrees=5)), dict(frame=9, pose=dict(source="inbox/b.npz"))])
        found = motion_keys.prepared(added)
        self.assertEqual([row["pose"].get("degrees") for row in found["poses"]], ["added", None])
        # Without a clip there is nothing to say, and the request stays as it was.
        plain = dict(layers=dict(alive=0), poses=[dict(frame=0, pose=dict(preset="seated"), spine=dict(leanDegrees=5)), dict(frame=9, pose=dict(source="inbox/b.npz", frame=2))])
        self.assertEqual(motion_keys.prepared(plain), plain)
        with self.assertRaisesRegex(ValueError, "degrees belongs to source"):
            motion_keys.validate(dict(frames=9, poses=[dict(frame=0, pose=dict(preset="stand", degrees="added"))]))

    def test_a_finished_job_that_is_fitted_keeps_its_meaning(self):
        poses = [dict(frame=0), dict(frame=9, pose=dict(source="inbox/b.npz"), spine=dict(leanDegrees=5))]
        saved = dict(name="motion_keyframe", args=dict(poses=poses))
        (self.home/"jobs/a").mkdir()
        (self.home/"jobs/a/request.json").write_text("{}", "utf8")
        told = lambda **args: motion_fit.told(args, lambda file: saved, self.home)[0][1]["poses"][1]["pose"].get("degrees")  # noqa: E731
        self.assertEqual(told(source="jobs/a/motion.npz"), "added")
        saved["args"] = motion_keys.prepared(dict(poses=poses))
        self.assertEqual(told(source="jobs/a/motion.npz"), "written")
        saved["authored"] = dict(poses=poses)                                   # The request before its places became numbers.
        self.assertEqual(told(source="jobs/a/motion.npz"), "written")
        self.assertEqual(told(request=dict(poses=poses)), "written")
        saved["args"]["poses"][1]["pose"]["degrees"] = "added"
        saved["args"]["poses"].append(dict(frame=20, pose=dict(source="inbox/c.npz", degrees="written")))
        self.assertEqual(told(source="jobs/a/motion.npz"), "added")

    def test_a_performer_on_a_finished_take_is_written_in_the_same_way(self):
        a = dict(source="inbox/a.npz", poses=[dict(frame=3, spine=dict(leanDegrees=5))])
        contact = dict(source="inbox/a.npz", contacts=[dict(joint="left-foot", startFrame=2, endFrame=10)])
        people = motion_cast.prepared(dict(performers=dict(a=a, b=dict(source="inbox/a.npz"), c=dict(poses=[dict(frame=0)]), d=dict(a, degrees="added"), e=contact)))["performers"]
        self.assertEqual([people[name].get("degrees") for name in "abcde"], ["written", None, None, "added", "written"])
        with self.assertRaisesRegex(ValueError, "degrees belong to source"):
            motion_cast.validate(dict(performers=dict(a=dict(poses=[dict(frame=0)], degrees="added"), b=dict(place=dict(position=[0, 0, 1]), poses=[dict(frame=0)]))))
        # In the scene itself.
        source, _ = self.put("bent", bent())
        there = dict(place=dict(position=[0, 0, 3], yawDegrees=180), poses=[dict(frame=0)], layers=dict(alive=0))
        a = dict(source=source, poses=[dict(frame=45, spine=dict(leanDegrees=50))], layers=dict(alive=0))
        stage = motion_cast_solve.Stage(motion_cast.prepared(dict(performers=dict(a=a, b=there, c=dict(a, degrees="added", place=dict(position=[3, 0, 0]))))))
        stage.play()
        lean = lambda name: trunk(pose_tracks(stage.actors[name].r.astype(float), stage.actors[name].p.astype(float), SK, 30))[45, 1]  # noqa: E731
        self.assertAlmostEqual(lean("a"), 50., delta=.05)
        self.assertGreater(abs(lean("c")), 80.)


class FootTests(ClipTests):
    def test_explicit_knee_turns_control_the_step_of_the_clip(self):
        source, _ = self.put("step", step())
        for turns in ((0, 0), (15, 15), (0, 30), None):
            with self.subTest(turns=turns):
                poses = [dict(frame=f, leftFoot=dict(position=[.12, 0, z])) for f, z in ((20, -.12), (40, .12))]
                if turns:
                    for pose, turn in zip(poses, turns):
                        pose["leftFoot"]["swivelDegrees"] = turn
                    if turns[0] != turns[1]:
                        poses[0]["ease"] = "linear"
                _, after = self.edit(source, poses)
                self.assertAlmostEqual(solver.points(after, SK, "left-foot")[30, 1], .1, delta=.001)
                if turns:
                    np.testing.assert_allclose(left_knee(after)[20:41], np.linspace(*turns, 21), atol=.1)
                else:
                    self.assertAlmostEqual(left_knee(after)[30], 40, delta=.1)

    def test_repeated_placement_follows_the_board_unless_contacts_are_separate(self):
        source, _ = self.put("step", step())
        board = dict(name="board", keys=[dict(frame=f, position=[0, 0, z]) for f, z in ((0, -.12), (20, -.12), (40, .12), (60, .12))])
        poses = [dict(frame=f, leftFoot=dict(space="board", position=[.12, 0, 0], yawDegrees=5)) for f in (20, 40)]
        expected = solver.object_tracks([board], 61)["board"][1]+[.12, 0, 0]
        for degrees in ("written", "added"):
            with self.subTest(degrees=degrees):
                _, after = self.edit(source, poses, objects=[board], base=dict(degrees=degrees))
                way = solver.points(after, SK, "left-foot")
                np.testing.assert_allclose(way[20:41], expected[20:41], atol=.001)
        holds = [dict(joint="left-foot", object="board", startFrame=a, endFrame=b) for a, b in ((10, 21), (40, 51))]
        _, after = self.edit(source, poses, objects=[board], contacts=holds)
        self.assertAlmostEqual(solver.points(after, SK, "left-foot")[30, 1], .1, delta=.001)

    def test_two_holds_keep_the_moving_knee_even_after_an_explicit_turn(self):
        source, before = self.put("bent", bent())
        place = [.12, 0., .05]
        poses = [dict(frame=10, leftFoot=dict(position=place, swivelDegrees=0)),
                 dict(frame=15, leftFoot=dict(position=place)), dict(frame=45, leftFoot=dict(position=place))]
        holds = [dict(joint="left-foot", startFrame=f, endFrame=f+16) for f in (10, 45)]
        _, after = self.edit(source, poses, contacts=holds)
        knee = solver.SIDES["left"]["leg"][1]
        change = np.linalg.norm(after["posed_joints"][:, knee]-before["posed_joints"][:, knee], axis=1)
        self.assertGreater(change[10], .02)
        self.assertLess(change[np.r_[15:26, 45:61]].max(), .004)

    def test_a_walk_can_start_with_a_placed_foot_on_a_clip(self):
        source, _ = self.put("bent", bent())
        poses = [dict(frame=0, move="walk", pelvis=dict(position=[0, 1, 0]), leftFoot=dict(position=[.12, 0, .05])),
                 dict(frame=60, pelvis=dict(position=[0, 1, 1.5]))]
        _, after = self.edit(source, poses)
        np.testing.assert_allclose(solver.points(after, SK, "left-foot")[0], [.12, 0, .05], atol=.01)

    def stands(self, tracks, side):
        """[(first, end, place, yaw)] of a foot that stands flat in the clip."""
        point = solver.points(tracks, SK, side+"-foot")
        still = np.linalg.norm(np.gradient(point, axis=0), axis=1)*30 < .05
        return [(a, b, point[(a+b)//2], heading(tracks, side)[(a+b)//2]) for a, b in clip.runs(still & (point[:, 1] < .01)) if b-a >= 6]

    def placed(self, tracks, off=(0., 0., 0.), **more):
        """Every stand of both feet in one request, moved by `off`."""
        poses, contacts = {}, []
        for side in FEET:
            for a, b, place, yaw in self.stands(tracks, side):
                for f in (a, b-1):
                    poses.setdefault(f, dict(frame=f))[side+"Foot"] = dict(position=(place*[1, 0, 1]+off).round(4).tolist(), yawDegrees=round(float(yaw), 1), **more)
                contacts.append(dict(joint=side+"-foot", startFrame=a, endFrame=b))
        return dict(poses=[poses[f] for f in sorted(poses)], contacts=contacts)

    def test_a_place_alone_keeps_the_elbow_the_knee_and_the_toes_of_the_clip(self):
        """The knee went 6 to 27 cm aside on real clips, and the foot pointed where the pelvis did."""
        source, before = self.put("bent", bent())
        limbs = {limb+kind: solver.points(before, SK, f"{limb}-{kind.lower()}")[45].round(4).tolist() for limb in ("left", "right") for kind in ("Hand", "Foot")}
        _, after = self.edit(source, [dict(frame=45, **{name: dict(position=place) for name, place in limbs.items()})])
        moved = np.linalg.norm(after["posed_joints"][45]-before["posed_joints"][45], axis=1)
        for side, spec in solver.SIDES.items():
            self.assertLess(moved[[*spec["arm"], *spec["leg"], spec["toe"]]].max(), .004, side)
        # Written, it is as it is written.
        _, straight = self.edit(source, [dict(frame=45, leftFoot=dict(position=limbs["leftFoot"], swivelDegrees=0, yawDegrees=0), leftHand=dict(position=limbs["leftHand"], swivelDegrees=0))])
        self.assertLess(abs(heading(straight, "left")[45]), .1)
        for joint in ("leg", "arm"):
            self.assertGreater(np.linalg.norm(straight["posed_joints"][45]-before["posed_joints"][45], axis=1)[solver.SIDES["left"][joint][-2]], .05)

    def test_between_two_places_a_foot_takes_the_step_of_the_clip(self):
        """All stands in one request. The engine drew the swings anew, up to 17 cm beside those of a clip, and one motion took up to nine requests."""
        source, before = self.put("walk", walk())
        off = np.array([.03, 0., .02])
        keys, _, after = self.run_job(source, **self.placed(before, off))
        self.assertEqual([row for row in keys["contacts"] if not row["passed"]], [])
        old = self.edit(source, **self.placed(before, off), old=True)[1]
        count = seen = 0
        for side in FEET:
            stands = self.stands(before, side)
            way, was, drawn = (solver.points(tracks, SK, side+"-foot") for tracks in (after, before, old))
            for (_, a, _, _), (b, *_) in zip(stands, stands[1:]):
                span = slice(a-1, b+1)
                if len(clip.within(clip.steps(was), (), a-1, b)) != 1:
                    continue
                count += 1
                np.testing.assert_allclose((way-was)[span], np.tile(off, (b+2-a, 1)), atol=.012)
                self.assertLess(np.abs(heading(after, side)[span]-heading(before, side)[span]).max(), 3.)
                seen = max(seen, np.linalg.norm((drawn-was)[span]-off, axis=1).max())
            self.assertGreaterEqual(way[:, 1].min(), -.002)
            for a, b, place, _ in stands:
                np.testing.assert_allclose(way[a:b, ::2], np.tile((place+off)[::2], (b-a, 1)), atol=.004)
        self.assertGreater(count, 2)
        self.assertGreater(seen, .03)                                           # What the engine draws by itself is another step.

    def test_what_a_foot_is_off_the_clip_changes_only_in_the_air(self):
        """Two places far apart in time: in the stands between them the foot is where the clip has it, and it does not slide there."""
        source, before = self.put("walk", walk())
        stands = self.stands(before, "left")
        self.assertGreater(len(stands), 3)
        (_, a, first, _), (b, _, last, _) = stands[0], stands[-1]
        put = lambda f, place, x: dict(frame=f, leftFoot=dict(position=(place*[1, 0, 1]+[x, 0, 0]).round(4).tolist()))  # noqa: E731
        poses = [put(a-1, first, .06), put(b, last, -.06)]
        r, after = self.edit(source, poses)
        np.testing.assert_array_equal(r[45:100], walk()[0][45:100])
        way = solver.points(after, SK, "left-foot")-solver.points(before, SK, "left-foot")
        for f, end, *_ in stands[1:-1]:
            np.testing.assert_allclose(way[f:end], 0., atol=.002)
        np.testing.assert_allclose(way[a-1], [.06, 0, 0], atol=.004)
        np.testing.assert_allclose(way[b], [-.06, 0, 0], atol=.004)
        for pose in poses:
            pose["leftFoot"]["swivelDegrees"] = 15
        _, turned = self.edit(source, poses)
        np.testing.assert_allclose(left_knee(turned)[a-1:b+1], 15, atol=.1)

    def test_a_foot_that_only_stands_in_the_clip_takes_a_step_of_the_engine(self):
        """There is no step to take over, and a foot that slides back to the clip and out again would be worse."""
        source, before = self.put("bent", bent())
        place = solver.points(before, SK, "left-foot")[40]*[1, 0, 1]
        _, after = self.edit(source, [dict(frame=34, leftFoot=dict(position=place.round(4).tolist())), dict(frame=54, leftFoot=dict(position=(place+[.2, 0, .1]).round(4).tolist()))])
        way = solver.points(after, SK, "left-foot")
        self.assertGreater(way[35:54, 1].max(), .02)
        np.testing.assert_allclose(way[54], place+[.2, 0, .1], atol=.01)

    def test_the_same_place_written_again_keeps_a_foot_there(self):
        source, before = self.put("walk", walk())
        a, b, place, yaw = self.stands(before, "left")[1]
        poses = [dict(frame=f, leftFoot=dict(position=(place*[1, 0, 1]).round(4).tolist(), yawDegrees=round(float(yaw), 1))) for f in (a, b+14)]
        _, after = self.edit(source, poses)
        way = solver.points(after, SK, "left-foot")[a:b+15]
        self.assertLess(np.ptp(way, axis=0).max(), .02)

    def test_a_foot_put_down_in_the_middle_of_a_swing_goes_its_own_way(self):
        source, before = self.put("walk", walk())
        way = solver.points(before, SK, "left-foot")
        (_, a, *_), (b, *_) = self.stands(before, "left")[1:3]
        k = (a+b)//2
        off = np.array([0., .3, 0.])
        # Keep the foot flat so automatic heel lift cannot move the point under the ankle.
        _, after = self.edit(source, [dict(frame=k, leftFoot=dict(position=(way[k]+off).round(4).tolist(), pitchDegrees=0))])
        np.testing.assert_allclose(solver.points(after, SK, "left-foot")[k], way[k]+off, atol=.01)
        self.assertTrue(clip.elsewhere(off, np.eye(3)))
        self.assertLess(rotation_steps(after["global_rot_mats"][:, [FEET["left"]]]).max(), 45.)


class AlongTests(ClipTests):
    def test_the_body_comes_down_for_a_hand_and_returns_to_the_clip(self):
        source, before = self.put("stand", solved("stand61", frames=61, poses=[dict(frame=0)]))
        goal = solver.points(before, SK, "left-hand")[30]-[0, .10, 0]
        cup = dict(name="cup", origin=solver.points(before, SK, "left-hand")[0].tolist(), held=[dict(joint="left-hand", startFrame=0, endFrame=61)])
        keys, data, after = self.run_job(source, [dict(frame=30, leftHand=dict(position=goal.tolist()))], objects=[cup])
        carried = json.loads(next((self.home/"jobs").glob("*/objects.json")).read_text("utf8"))
        np.testing.assert_allclose(carried["objects"][0]["positions"], solver.points(after, SK, "left-hand"), atol=1e-6)
        self.assertLess(np.linalg.norm(solver.points(after, SK, "left-hand")[30]-goal), .02)
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertEqual(motion_said.said(keys["warnings"][0])["code"], "pelvis_followed")
        self.assertGreater(keys["along"]["beforeMetres"], .02)
        self.assertLess(keys["along"]["afterMetres"], .02)
        self.assertLess(data["root_positions"][30, 1], .98)
        lo, hi = keys["along"]["startFrame"], keys["along"]["endFrame"]
        self.assertEqual((lo, hi), (20, 41))
        self.assertLess(np.abs(np.diff(data["root_positions"][:, 1])).max(), .015)
        outside = (np.arange(61) <= lo) | (np.arange(61) >= hi-1)
        for name in ("root_positions", "local_rot_mats"):
            np.testing.assert_array_equal(data[name][outside], before[name][outside])
        for spec in solver.SIDES.values():
            feet = [spec["leg"][2], spec["toe"]]
            np.testing.assert_allclose(after["posed_joints"][:, feet], before["posed_joints"][:, feet], atol=.001)
        # A reader without the edit settings can use the delivered clip as its next base.
        saved = f"jobs/{self.count:032x}/motion.npz"
        rotations, replay = self.edit(saved, [dict(frame=0)], old=True)
        np.testing.assert_array_equal(replay["root_positions"], data["root_positions"])
        np.testing.assert_array_equal(rotations, data["local_rot_mats"])
        forged = data["local_rot_mats"].copy()
        forged[30, 68] = before["local_rot_mats"][30, 68]
        with self.assertRaisesRegex(ValueError, "Pelvis movement"):
            motion_keys.verify(dict(data, local_rot_mats=forged), self.args, dict(keys=keys), new=True)
        keys["along"]["beforeMetres"] += .1
        with self.assertRaisesRegex(ValueError, "Along"):
            motion_keys.verify(data, self.args, dict(keys=keys), new=True)

    def test_two_reaches_leave_the_clip_between_them_untouched(self):
        source, before = self.put("two", solved("stand91", frames=91, poses=[dict(frame=0)]))
        poses, contacts, size = [], [], 1.5
        for side, frame in (("left", 20), ("right", 70)):
            goal = solver.points(before, SK, side+"-hand")[frame]-[0., .10, 0.]
            poses.append(dict(frame=frame, **{side+"Hand": dict(position=(goal*size).tolist())}))
            contacts.append(dict(joint=side+"-hand", startFrame=frame-1, endFrame=frame+2))
        keys, data, _ = self.run_job(source, poses, contacts=contacts, characterScale=size)
        self.assertTrue(keys["passed"], (keys["targets"], keys["contacts"], keys["warnings"]))
        notes = [keys["along"], *keys["along"]["others"]]
        self.assertEqual({row["joint"] for row in notes}, {"left-hand", "right-hand"})
        for row in notes:
            span = slice(row["startFrame"], row["endFrame"])
            distance = np.linalg.norm((data["root_positions"]-before["root_positions"])[span], axis=1).max()
            self.assertAlmostEqual(row["pelvisMetres"], distance*size, places=4)
        self.assertTrue(np.all(data["root_positions"][[20, 70], 1] < .98))
        for name in ("root_positions", "local_rot_mats"):
            np.testing.assert_array_equal(data[name][41:50], before[name][41:50])

    def test_authored_trunk_support_flights_drafts_and_partners_keep_the_first_solve(self):
        base = solved("stand61", frames=61, poses=[dict(frame=0)])
        source, clip = self.put("stand", base)
        goal = solver.points(clip, SK, "left-hand")[30]-[0, .10, 0]
        for part, option in ((dict(pelvis=dict(yawDegrees=0)), {}), (dict(spine=dict(leanDegrees=0)), {}),
                             (dict(pose=dict(preset="stand")), {}), (dict(pose=dict(source=source, frame=0)), {}),
                             (dict(support=["pelvis@seat"]), {}), ({}, dict(ballistic=[dict(startFrame=15, endFrame=45)])),
                             ({}, dict(old=True)), ({}, dict(draft=True)), ({}, dict(partners=True))):
            with self.subTest(part=part, option=option):
                pose = dict(frame=30, leftHand=dict(position=goal.tolist()), **part)
                args = self.asked(source, [pose], **option)
                stepped, _, sourced = motion_keys.walked(args, base, 61)
                _, result, found = motion_keys.solved(args, stepped, base, 61, sourced, SK, self.fail)
                self.assertNotIn("along", result)
                if "ballistic" not in option:
                    np.testing.assert_allclose(found[1], base[1], rtol=0, atol=1e-7)

    def test_a_preset_stand_keeps_the_feet_on_the_floor(self):
        """It is as high as a stand of today. With the knees of before the soles came off by 3 mm there."""
        source, before = self.put("stand", solved("stand61", frames=61, poses=[dict(frame=0)]))
        keys, data, _ = self.run_job(source, [dict(frame=30, pose=dict(preset="stand"))])
        self.assertTrue(keys["passed"], keys["warnings"])
        after = pose_tracks(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), SK, 30)
        for side in ("left", "right"):
            one, other = (solver.points(row, SK, side+"-foot")[:, 1] for row in (before, after))
            self.assertLess(np.abs(other-one).max(), .001)

    def test_the_body_stays_when_the_hand_would_still_not_get_there(self):
        source, clip = self.put("stand", solved("stand61", frames=61, poses=[dict(frame=0)]))
        far = [dict(frame=24, leftHand=dict(position=[.219194, .761890, .445808])), dict(frame=30, leftHand=dict(position=[.219194, .761890, -.434192]))]
        keys, data, _ = self.run_job(source, far)
        self.assertFalse(keys["passed"])
        self.assertFalse(keys["along"]["kept"])
        self.assertGreater(keys["along"]["triedShortfallMetres"], .02)
        np.testing.assert_array_equal(data["root_positions"], clip["root_positions"])

    def test_a_correction_that_snaps_the_knees_is_rejected(self):
        source, clip = self.put("stand", solved("stand61", frames=61, poses=[dict(frame=0)]))
        goal = solver.points(clip, SK, "left-hand")[30]-[0, .10, 0]
        keys, data, _ = self.run_job(source, [dict(frame=30, leftHand=dict(position=goal.tolist()))], base=dict(blendFrames=1))
        self.assertFalse(keys["along"]["kept"])
        np.testing.assert_array_equal(data["root_positions"], clip["root_positions"])

    def test_a_foot_can_reach_in_a_step_but_must_not_slide(self):
        for name, base, offset, keep in (("step", step(), .60, True), ("stand", solved("stand61", frames=61, poses=[dict(frame=0)]), .30, False)):
            source, before = self.put(name, base)
            place = solver.points(before, SK, "left-foot")[30]+[0., 0., offset]
            keys, _, _ = self.run_job(source, [dict(frame=30, leftFoot=dict(position=place.tolist()))])
            self.assertEqual(keys["along"]["kept"], keep)
            if not keep:
                self.assertTrue(any("step or another clip" in w for w in keys["warnings"]))

    def test_an_obstacle_a_lost_contact_or_lost_balance_stops_the_edit(self):
        base = solved("stand61", frames=61, poses=[dict(frame=0)])
        source, clip = self.put("stand", base)
        block = dict(name="block", boxMin=[-.4, .35, .15], boxMax=[.4, .6, .25])
        holds = [dict(joint="left-hand", startFrame=20, endFrame=40), dict(joint="right-hand", startFrame=30, endFrame=35)]
        for why, shift, size, extra in (("obstacle", [0, -.1, 0], 1., dict(obstacles=[block])),
                                        ("contact", [0, -.1, 0], 1., dict(contacts=holds)),
                                        ("weight", [.67, 0, 0], 2.5, {})):
            goal = (solver.points(clip, SK, "left-hand")[30]+shift)*size
            args = self.asked(source, [dict(frame=30, leftHand=dict(position=goal.tolist()))], characterScale=size, **extra)
            stepped, _, sourced = motion_keys.walked(args, base, 61)
            _, result, found = motion_keys.solved(args, stepped, base, 61, sourced, SK, lambda stage: None)
            self.assertIn(why, result["along"]["blockedBy"])
            np.testing.assert_array_equal(found[1], base[1])

    def test_stopping_a_trial_leaves_no_edit_in_the_next_job(self):
        base = solved("stand61", frames=61, poses=[dict(frame=0)])
        source, clip = self.put("stand", base)
        hand = solver.points(clip, SK, "left-hand")[30]
        args = self.asked(source, [dict(frame=30, leftHand=dict(position=(hand-[0, .1, 0]).tolist()))])
        original = copy.deepcopy(args)
        job = self.home/"jobs"/"interrupted"
        job.mkdir()

        def stop(stage):
            if stage == "giving the body room":
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            motion_keys.keyframe(job, args, stop)
        self.assertEqual(args, original)
        self.assertFalse(list(job.iterdir()))
        poses = [dict(frame=30, leftHand=dict(position=hand.tolist()))]
        expected, _ = self.edit(source, poses)
        keys, data, _ = self.run_job(source, poses)
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertNotIn("along", keys)
        np.testing.assert_array_equal(data["local_rot_mats"], expected)
        np.testing.assert_array_equal(data["root_positions"], base[1])


class TellTests(ClipTests):
    def test_a_small_change_can_cross_an_ankle_limit(self):
        source, _ = self.put("still", solved("stand", frames=22, poses=[dict(frame=0)]))
        pose = lambda yaw: [dict(frame=10, leftFoot=dict(position=[.1, 0., 0.], yawDegrees=yaw))]  # noqa: E731
        for initial, final, fails in ((49, 55, False), (119, 125, True), (145, 125, False)):
            with self.subTest(initial=initial):
                r, before = self.edit(source, pose(initial))
                base, _ = self.put("turn", (np.repeat(r[10:11], len(r), axis=0), before["root_positions"]))
                keys, _, after = self.run_job(base, pose(final))
                limit = 120 if final > 120 else 50
                self.assertEqual(shins(before, "left").max() > limit, initial > limit)
                self.assertGreater(shins(after, "left").max(), limit)
                note = next(text for text in keys["warnings"] if "about its shin" in text)
                self.assertEqual(motion_said.said(note)["code"], "ankle_wrung_in_clip" if initial > limit else "ankle_wrung")
                self.assertEqual(note.endswith(motion_readback.FAILS), fails)
                self.assertEqual(keys["passed"], not fails)

    def with_offer(self, request, offer):
        """The request with one of the ways that the report gives, merged in as it is."""
        poses = {row["frame"]: copy.deepcopy(row) for row in request["poses"]}
        for row in offer.get("poses", ()):
            mine = poses.setdefault(row["frame"], dict(frame=row["frame"]))
            for name, spec in row.items():
                mine[name] = dict(mine.get(name, {}), **spec) if isinstance(spec, dict) else spec
        contacts = [dict(row, **next((new for new in offer.get("contacts", ()) if (new["joint"], new["startFrame"]) == (row["joint"], row["startFrame"])), {})) for row in request.get("contacts", ())]
        return dict(request, poses=[poses[f] for f in sorted(poses)], **({"contacts": contacts} if contacts else {}))

    def told(self, request, source, joint, code):
        keys, _, _ = self.run_job(source, **request)
        text = next(text for text in keys["warnings"] if motion_said.said(text).get("code") == code)
        found, row = motion_said.said(text), next(row for row in keys["reach"] if row["joint"] == joint and row["maxShortfallMetres"] > .02)
        self.assertFalse(keys["passed"])
        self.assertEqual(found["part"], joint)
        self.assertAlmostEqual(found["value"], row["maxShortfallMetres"], delta=.0051)
        self.assertEqual(row["atSeconds"], round(row["peakFrame"]/30, 2))
        self.assertIn(f"(frames {row['startFrame']} to {row['endFrame']-1}, {clip.seconds(row['startFrame'], row['endFrame']-1)})", text)
        self.assertIn(f"At frame {row['peakFrame']} try ", text)
        self.assertTrue(row["write"])
        for offer in row["write"]:
            with self.subTest(offer=offer):
                args = self.asked(source, **self.with_offer(request, offer))
                base, _ = solver.read_base(args)
                again = solver.Solver(args, base, len(base[1]), {})
                again.run()
                self.assertLess(again.clamps[joint].max(), .02)
        return text, row

    def test_a_foot_out_of_reach_is_told_with_what_helps(self):
        """Nothing sinks and nothing goes along on a clip. "Move the pelvis or the target" said neither where to nor when."""
        source, before = self.put("walk", walk())
        a, b, place, _ = FootTests.stands(self, before, "left")[0]
        # The foot stays down longer than the leg can bear.
        request = dict(poses=[dict(frame=a, leftFoot=dict(position=(place*[1, 0, 1]).round(4).tolist()))], contacts=[dict(joint="left-foot", startFrame=a, endFrame=b+13)])
        text, row = self.told(request, source, "left-foot", "out_of_reach_note")
        self.assertRegex(text, r"^leftFoot is 0\.\d\d m out of reach at frame \d+ ")
        self.assertRegex(text, r"pelvis\.position \[[^]]+\]|pitchDegrees \d+")
        self.assertTrue([offer for offer in row["write"] if "contacts" in offer])

    def test_a_low_foot_in_pelvis_space_is_offered_a_reachable_place(self):
        source, _ = self.put("stand", solved("standing", frames=41, poses=[dict(frame=0)]))
        request = dict(poses=[dict(frame=20, leftFoot=dict(space="pelvis", position=[.12, -1, .5]))])
        text, row = self.told(request, source, "left-foot", "out_of_reach_note")
        self.assertIn("in space pelvis", text)
        self.assertEqual(len(row["write"]), 1)
        self.assertEqual(row["write"][0]["poses"][0]["leftFoot"]["space"], "pelvis")

    def test_a_hand_out_of_reach_or_too_close_is_told_with_what_helps(self):
        source, before = self.put("bent", bent())
        text, row = self.told(dict(poses=[dict(frame=45, rightHand=dict(position=[-.3, .7, .95]))]), source, "right-hand", "out_of_reach_note")
        self.assertIn("rightHand.position", text)
        # The place in the space in which it was written.
        text, row = self.told(dict(poses=[dict(frame=45, rightHand=dict(position=[-.2, .1, .9], space="chest"))]), source, "right-hand", "out_of_reach_note")
        self.assertIn("in space chest", text)
        self.assertEqual(row["write"][0]["poses"][0]["rightHand"]["space"], "chest")
        self.assertEqual(len(row["write"]), 1)                                  # Hips that move take that place along.
        shoulder = before["posed_joints"][45, solver.SIDES["left"]["arm"][1]]
        pose = dict(frame=45, leftHand=dict(position=(shoulder+[.03, -.02, .06]).round(3).tolist()))
        keys, _, _ = self.run_job(source, [pose], surface=False)
        self.assertTrue(keys["passed"], keys["warnings"])
        text, _ = self.told(dict(poses=[dict(pose, spine=dict(leanDegrees=40))], surface=False), source, "left-hand", "too_close_to_fold")
        self.assertIn("leftHand.position", text)

    def test_a_foot_turned_too_far_is_told_with_the_direction_that_is_not(self):
        """In the trial feet were turned by 74 to 178 degrees. The first request said so, the next one on its result did not: then the clip had it already."""
        source, before = self.put("walk", walk())
        a, b, place, yaw = FootTests.stands(self, before, "left")[1]
        poses = lambda turn: [dict(frame=f, leftFoot=dict(position=(place*[1, 0, 1]).round(4).tolist(), yawDegrees=round(float(yaw)+turn, 1))) for f in (a, b-1)]  # noqa: E731
        for turn in (-80, 140):
            with self.subTest(turn=turn):
                keys, data, after = self.run_job(source, poses(turn))
                text = next(text for text in keys["warnings"] if "about its shin" in text)
                self.assertEqual(motion_said.said(text)["code"], "ankle_wrung")
                self.assertRegex(text, r"frames \d+ to \d+, \d\.\d\d to \d\.\d\d s, most at \d+")
                self.assertEqual(text.endswith(motion_readback.FAILS), shins(after, "left").max() > 120)
                self.assertEqual(shins(after, "left").max() > 120, turn == 140)
                better, peak = map(int, re.search(r"yawDegrees (-?\d+) at frame (\d+)", text).groups())
                _, mended = self.edit(source, [dict(pose, leftFoot=dict(pose["leftFoot"], yawDegrees=better)) for pose in poses(turn)])
                self.assertLess(shins(mended, "left")[peak], 40.)
        # Another edit of the result, which has nothing to do with that foot.
        twisted, _ = self.put("twisted", (data["local_rot_mats"], data["root_positions"]))
        keys, _, _ = self.run_job(twisted, [dict(frame=20, head=dict(yawDegrees=10))])
        text = next(text for text in keys["warnings"] if "about its shin" in text)
        self.assertEqual((motion_said.said(text)["code"], motion_said.said(text)["part"]), ("ankle_wrung_in_clip", "left-foot"))
        self.assertFalse(text.endswith(motion_readback.FAILS))
        self.assertTrue(keys["passed"], keys["warnings"])

    def test_an_older_report_is_told_in_its_own_words(self):
        source, _ = self.put("bent", bent())
        keys, _, _ = self.run_job(source, [dict(frame=45, rightHand=dict(position=[-.3, .7, .95]))], old=True)
        self.assertTrue([text for text in keys["warnings"] if text.endswith("Move the pelvis or the target.")])
        self.assertFalse([row for row in keys["reach"] if "write" in row or "atSeconds" in row])


class GeometryOfClips(unittest.TestCase):
    def test_a_spine_correction_can_cross_half_a_turn(self):
        base = solved("deep", frames=61, poses=[dict(frame=0, spine=dict(twistDegrees=60, leanDegrees=80, sideDegrees=45))])
        poses = [dict(frame=30, spine=dict(twistDegrees=-60, leanDegrees=-40, sideDegrees=-45))]
        for layers in (dict(alive=0), dict(alive=0, breath={})):
            with self.subTest(layers=layers):
                args = dict(base=dict(degrees="written"), poses=poses, layers=layers)
                r, p = solver.Solver(args, base, 61, {}).run()
                self.assertLess(rotation_steps(r[:, 1:4]).max(), 11.)
                if "breath" not in layers:
                    np.testing.assert_allclose(trunk(pose_tracks(r, p, SK, 30))[30], [-60, -40, -45], atol=.01)

    def test_a_held_hand_cannot_be_placed_again_after_its_anchor(self):
        base = np.tile(STAND, (31, 1, 1, 1)), np.tile([0., 1., 0.], (31, 1))
        base[1][10:, 2] = np.linspace(0., -.5, 21)
        args = dict(base=dict(degrees="written"), layers=dict(alive=0), poses=[dict(frame=10, leftHand=dict(position=[.3, 1.3, .4]))],
                    contacts=[dict(joint="left-hand", startFrame=10, endFrame=31)])
        r, p = solver.Solver(args, base, 31, {}).run()
        trace = solver.trace(args, base, 31, {}, pose_tracks(r, p, SK, 30))
        report = solver.report(args, dict(local_rot_mats=r, root_positions=p), SK, trace)
        row = next(row for row in report["reach"] if row["joint"] == "left-hand")
        self.assertEqual(row["peakFrame"], 30)
        self.assertNotIn("leftHand.position", " ".join(report["warnings"]))
        self.assertEqual({key for offer in row["write"] for pose in offer.get("poses", ()) for key in pose}, {"frame", "pelvis"})
        self.assertTrue(any("contacts" in offer for offer in row["write"]))

    def test_a_reading_gives_the_turn_back(self):
        rng = np.random.default_rng(3)
        angles = rng.uniform([-60, -40, -45], [60, 60, 45], (200, 3))
        np.testing.assert_allclose(clip.reading(solver.body(*angles.T)), angles, atol=1e-6)
        # Upright or bent over, the reading that twists less.
        self.assertLess(np.abs(clip.least_twist(solver.body(np.array([5.]), np.array([120.]), np.array([-4.]))) - [5, 120, -4]).max(), 1e-6)
        twist, lean, side = clip.reading(solver.body(np.array([10.]), np.array([89.5]), np.array([3.])))[0]
        self.assertAlmostEqual(lean, 89.5, delta=.01)
        self.assertLess(max(abs(twist), abs(side)), 12.)

    def test_the_turn_on_top_brings_a_part_to_where_it_should_be(self):
        rng = np.random.default_rng(5)
        for weights in (solver.SPINE.values(), solver.NECK.values()):
            for _ in range(40):
                local, goal = solver.body(*rng.uniform(-25, 25, (3, 3))), solver.body(*rng.uniform(-60, 60, 3))
                np.testing.assert_allclose(clip.stacked(weights, clip.on_top(weights, local, goal), local), goal, atol=1e-6)

    def test_the_steps_of_a_foot(self):
        t, point = np.arange(60), np.zeros((60, 3))
        x = np.clip((t-20)/15, 0, 1)
        point[:, 2] = .6*x*x*(3-2*x)
        glide = point.copy()
        point[:, 1] = .06*np.sin(np.pi*x)
        (a, b), = clip.steps(point)
        self.assertTrue(19 <= a <= 23 and 32 <= b <= 36, (a, b))
        self.assertEqual(clip.steps(glide), [])                                 # It slides along the floor. That is nothing to go by.
        self.assertEqual(clip.within([(a, b)], (), 0, 59), [(a, b)])
        self.assertEqual(clip.within([(a, b)], (), 0, a+2), [])
        # A foot that turns on its heel takes no step, but it is on its way.
        tips = .04*np.sin(np.pi*x)
        self.assertEqual(clip.within([], tips, 15, 40), [(15, 40)])
        self.assertEqual(clip.within([], tips, 40, 59), [])

    def test_a_foot_that_is_led_meets_both_ends(self):
        n = 30
        t = np.arange(n)/(n-1)
        way = np.stack((.1*t, .08*np.sin(np.pi*t), t), axis=1)
        turned, knee = solver.body(40*t, 20*np.sin(2*np.pi*t)), .3*t
        ends = (way[0]+[.05, 0, 0], solver.body(10) @ turned[0], .2), (way[-1]+[0, 0, -.1], solver.body(-15) @ turned[-1], -.1)
        point, facing, bend = clip.led((way, turned, knee), ends, [(0, n-1)], 0, n-1)
        for k, (place, rotation, swivel) in zip((0, -1), ends):
            np.testing.assert_allclose(point[k], place, atol=1e-9)
            np.testing.assert_allclose(facing[k], rotation, atol=1e-9)
            self.assertAlmostEqual(math.remainder(bend[k]-swivel, 2*math.pi), 0., delta=1e-9)
        low = way*[1, .1, 1]                                                    # 0.8 cm in a step of a metre
        self.assertGreater(clip.led((low, turned, knee), ends, [(0, n-1)], 0, n-1)[0][:, 1].max(), .04)
        # A foot that stands at both ends leaves and arrives slowly, and the lift is that of the clip.
        speed = np.linalg.norm(np.diff(point[:, ::2], axis=0), axis=1)
        self.assertLess(max(speed[0], speed[-1]), .35*speed.max())
        np.testing.assert_allclose(point[:, 1], way[:, 1], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
