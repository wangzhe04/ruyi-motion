"""Bounded clearance of a hand that is still free after reaching and grip selection."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

import compose
import motion_arm_clearance as ease
import motion_keys
import motion_keys_solve as solver
import motion_rules
import motion_skin
import motion_solids


def fixture():
    """A small, tired pivot beside the end of an angled panel. No pose library."""
    poses = []
    for i, (yaw, lean) in enumerate(((-9, 10), (8, 18), (17, 23), (-4, 14), (-10, 12))):
        poses.append(dict(frame=i*29, pelvis=dict(position=[0., .965 if i in (1, 2) else .99, 0.], yawDegrees=yaw),
                          spine=dict(leanDegrees=lean), leftHand=dict(relax=True), rightHand=dict(relax=True),
                          support=["left-foot@ground", "right-foot@ground"]))
    panel = dict(name="side", kind="panel", boxMin=[-.172, .635, .171], boxMax=[-.140, .761, .273], turn=[0., -55., -8.])
    return dict(frames=117, poses=poses, obstacles=[panel], layers=dict(alive=dict(sway=.35, breath=.45)),
                style=dict(tired=.45), flow=dict(start=False, end=False), draft=True)


def solve(args, rule):
    with motion_rules.by(rule):
        chosen, _ = motion_keys.chosen(copy.deepcopy(args))
        step, _, loaded = motion_keys.walked(chosen, None, args["frames"])
        _, _, (r, p, contacts, _, _) = motion_keys.solved(chosen, step, None, args["frames"], loaded, compose.skeleton(77), lambda _: None)
        return r, p, contacts


class ArmClearanceTests(unittest.TestCase):
    def test_nearest_hull_inside_and_just_past_an_edge(self):
        rng = np.random.default_rng(2051)
        for size in (4, 8, 32):
            vertices = rng.normal(size=(size, 3))
            vertices *= .08/np.linalg.norm(vertices, axis=1)[:,None]
            solid = motion_solids.known(dict(name="edge", shape="convex", points=vertices.tolist()))
            pts = rng.uniform(-.05,.05,(15,187,3))+rng.uniform(-.15,.15,(15,1,3))
            pts[0] = vertices.mean(axis=0)
            pts[1] = vertices[0]
            pts[2] += .8
            pts[3] = (vertices[0]+vertices[1])*.5+1.e-7
            exact = np.minimum(solid.distance(pts).min(axis=1), .151)
            np.testing.assert_allclose(ease.nearest(solid,pts,1.),exact,atol=1.e-11,rtol=0.)

    def test_nearest_box_keeps_the_sign_inside_and_is_exact_after_rotation(self):
        rng = np.random.default_rng(8912)
        for angles in ([0., 0., 0.], [31., -72., 18.]):
            box = motion_solids.known(dict(name="pad", boxMin=[-.22, .4, -.21], boxMax=[.22, .45, .21], turn=angles))
            pts = rng.uniform(-.4,.4,(17,201,3))+box.middle
            pts[0] = box.middle
            pts[1] += 1.
            pts[2] = box.middle+box.turned[:,1]*box.half[1]
            exact = box.distance(pts).min(axis=1)
            self.assertLess(exact[0], 0.)
            self.assertGreater(exact[1], 0.)
            np.testing.assert_allclose(ease.nearest(box,pts,1.),exact,atol=1.e-13,rtol=0.)

    def test_linear_or_reserved_stays_put(self):
        t = np.arange(39, dtype=float)
        p = t[:, None, None]*np.array([.2, .4, -.3])
        direction = np.ones_like(p)
        free = np.ones(len(t), bool)
        np.testing.assert_allclose(ease.proposal(p, direction, free), 0., atol=1.e-12)
        p[16] += 1.
        np.testing.assert_array_equal(ease.proposal(p, direction, ~free), 0.)
        free[15] = False
        u = ease.proposal(p, direction, free)
        self.assertGreater(u.max(), .05)
        self.assertLessEqual(u.max(), .5)
        self.assertEqual(u.min(), 0.)
        self.assertTrue(np.all(u[[0, 1, 2, 15, -3, -2, -1]] == 0.))
        np.testing.assert_allclose(u, ease.proposal(p[::-1], direction[::-1], free[::-1])[::-1], atol=1.e-9)

    def test_reject_new_turn_next_to_a_clean_segment(self):
        p = np.zeros((20, 2, 3))
        p[:, 0, 0] = np.arange(20)*.01
        candidate = p.copy()
        candidate[9, 1, 2] += .002
        locks, better = ease.assess(p, candidate)
        self.assertTrue(locks[9])
        self.assertFalse(better)

    def test_angular_panel_clearance_keys_and_wrist_motion(self):
        case = fixture()
        reference, candidate = (solve(case, rule) for rule in (42, 43))
        self.assertTrue(np.array_equal(reference[0], solve(case, 39)[0]))
        self.assertEqual(reference[2], candidate[2])
        np.testing.assert_array_equal(reference[1], candidate[1])
        a, b = reference[0], candidate[0]
        np.testing.assert_array_equal(a[:, np.r_[0:40, 42:77]], b[:, np.r_[0:40, 42:77]])
        keys = [q["frame"] for q in case["poses"]]
        np.testing.assert_array_equal(a[keys], b[keys])
        sk = compose.skeleton(77)
        world, xyz = zip(*(solver.forward(x[0], x[1], sk, solver.offsets_of(sk)) for x in (reference, candidate)))
        changed = np.linalg.norm(xyz[1]-xyz[0], axis=2).max(axis=1)
        self.assertGreater(changed.max(), .0005)
        self.assertLessEqual(changed.max(), .005)
        for order in (2, 3):
            before, after = (np.linalg.norm(np.diff(p[:, 42], n=order, axis=0)) for p in xyz)
            self.assertLess(after, before)
        panel = motion_solids.known(case["obstacles"][0])
        def signed(turn, pos):
            return np.minimum.reduce([panel.distance(motion_skin.all_of("right-"+part, turn, pos)).min(axis=1)
                                      for part in ("arm", "hand")])
        old, new = (signed(r, p) for r, p in zip(world, xyz))
        self.assertTrue(np.all(new >= old-1.e-7))

    def test_with_no_skin_a_close_pass_keeps_the_old_solution(self):
        args = fixture()
        a = solve(args, 42)
        with patch.object(motion_skin, "all_of", side_effect=FileNotFoundError) as fetch:
            b = solve(args, 43)
        self.assertTrue(fetch.called)
        np.testing.assert_array_equal(a[0], b[0])

    def test_no_retiming_tricks_and_no_occupied_hand_moves(self):
        for kind in ("ghost", "loop", "hold", "point", "sweep", "touch"):
            with self.subTest(kind=kind):
                args = fixture()
                if kind == "ghost":
                    args["obstacles"][0]["ghost"] = True
                elif kind == "loop":
                    args["poses"][-1] = dict(args["poses"][0], frame=116)
                elif kind == "hold":
                    args["poses"][1]["ease"] = "hold"
                elif kind == "point":
                    for key in args["poses"]:
                        key["rightHand"]["fingers"] = "point"
                elif kind == "sweep":
                    for i, key in enumerate(args["poses"]):
                        key["rightHand"] = dict(position=[-.3-.15*(i % 2), .78+.34*(i % 2), .27])
                elif kind == "touch":
                    args["taskChecks"] = dict(touches=[dict(object="side", joint="right-hand", startFrame=0, endFrame=117)])
                a, b = (solve(args, rule) for rule in (42, 43))
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])

    def test_a_reach_keeps_its_approach_and_hold(self):
        args = fixture()
        for i in (2, 3, 4):
            args["poses"][i]["rightHand"] = dict(position=[-.32, .78, .28], palm="inward")
        args["contacts"] = [dict(joint="right-hand", startFrame=58, endFrame=117)]
        a, b = (solve(args, rule) for rule in (42, 43))
        self.assertEqual(a[2], b[2])
        np.testing.assert_array_equal(a[0][29:], b[0][29:])
        np.testing.assert_array_equal(a[1], b[1])
