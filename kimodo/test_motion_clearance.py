"""Clipping measured on the skin, between two frames and against every shape of a solid."""
import unittest

import numpy as np

import compose
import motion_clearance
import motion_keys
import motion_keys_solve as solver
import motion_readback as back
import motion_rules
import motion_skin
import motion_solids
from motion_quality import pose_tracks
from test_motion_keys import KeyTests

SK = compose.skeleton(77)
NAMES = list(SK.bone_order_names)


def body(frames=12, at=(0., 1., 0.), name="stand"):
    r = np.tile(np.asarray(solver.preset(name)["joints"], float), (frames, 1, 1, 1))
    return pose_tracks(r, np.tile(np.asarray(at, float), (frames, 1)), SK, 30)


def door(angles, hinge):
    """A leaf that turns about the vertical through its hinge, degrees per frame."""
    spin = np.stack([motion_solids.turned((0., angle, 0.)) for angle in angles])
    return dict(door=(spin, np.tile(np.asarray(hinge, float), (len(angles), 1)))), dict(door=np.asarray(hinge, float))


def parts(rows):
    return {row["part"] for row in rows}


class ClearanceTest(unittest.TestCase):
    def test_a_fast_door_edge_does_not_jump_over_a_shin(self):
        t = body()
        shin = t["posed_joints"][0, NAMES.index("LeftShin")]
        hinge = [shin[0]-.7, 0., shin[2]]
        leaf = dict(name="leaf", object="door", boxMin=[hinge[0], .05, hinge[2]-.012], boxMax=[hinge[0]+.75, .42, hinge[2]+.012])
        # 26 degrees a frame: before the leg in one frame, behind it in the next.
        angles = 13.+26.*np.arange(12)-26.*6
        moving, homes = door(angles, hinge)
        rows = [row for row in back.clearance(t, SK, [leaf], objects=moving, homes=homes) if row["part"] == "left-leg"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["betweenFrames"], [5, 6])
        self.assertGreater(rows[0]["depthMetres"], .04)
        self.assertIn(rows[0]["where"], ("left shin", "left thigh"))
        still, homes = door(np.minimum(angles, -13.), hinge)
        self.assertNotIn("left-leg", parts(back.clearance(t, SK, [leaf], objects=still, homes=homes)))

    def test_a_head_is_as_high_as_its_skin(self):
        t = body(4)
        crown = float(motion_skin.vertices(t["global_rot_mats"][:1], t["posed_joints"][:1])[0, :, 1].max())
        roof = lambda y, thick=.05: dict(name="roof", boxMin=[-1, y, -1], boxMax=[1, y+thick, 1])  # noqa: E731
        for thick in (.02, .05, .4):
            self.assertEqual(back.clearance(t, SK, [roof(crown+.005, thick)]), [], thick)
            row, = back.clearance(t, SK, [roof(crown-.045, thick)])
            self.assertEqual(row["part"], "head")
            self.assertAlmostEqual(row["depthMetres"], .045, delta=.008)
            self.assertLess(row["moveMetres"][1], -.03)

    def test_a_thin_rod_through_a_limb_is_as_deep_as_it_goes(self):
        t = body(4)
        hip, knee = (t["posed_joints"][0, NAMES.index(name)] for name in ("LeftLeg", "LeftShin"))
        spot = (hip+knee)/2
        rod = dict(name="rod", shape="capsule", radius=.003, **{"from": (spot-[0, 0, .4]).tolist(), "to": (spot+[0, 0, .4]).tolist()})
        row = next(row for row in back.clearance(t, SK, [rod]) if row["part"] == "left-leg")
        self.assertGreater(row["depthMetres"], .055)
        self.assertEqual(row["where"], "left thigh")
        beside = dict(rod, **{key: (np.array(rod[key])+[.13, 0, 0]).tolist() for key in ("from", "to")})
        self.assertNotIn("left-leg", parts(back.clearance(t, SK, [beside])))

    def test_a_slanted_pillar_is_no_upright_box(self):
        t = body(4)
        head = t["posed_joints"][0, NAMES.index("Head")]
        pillar = dict(name="pillar", boxMin=[-.03, head[1]-.6, head[2]+.16], boxMax=[.03, head[1]+.6, head[2]+.22])
        # Leaning away from the head at its top and towards the feet at its foot.
        self.assertEqual(back.clearance(t, SK, [dict(pillar, turn=[30, 0, 0])], ground=None) and
                         [row for row in back.clearance(t, SK, [dict(pillar, turn=[30, 0, 0])]) if row["part"] == "head"], [])
        self.assertIn("head", parts(back.clearance(t, SK, [dict(pillar, turn=[-30, 0, 0])])) | parts(back.clearance(t, SK, [dict(pillar, boxMin=[-.03, head[1]-.6, head[2]+.02], boxMax=[.03, head[1]+.6, head[2]+.08])])))
        points = [[x, y, z] for x in (-.03, .03) for y, z in ((head[1]-.6, head[2]-.1), (head[1]+.6, head[2]+.5), (head[1]-.6, head[2]-.04), (head[1]+.6, head[2]+.56))]
        self.assertNotIn("head", parts(back.clearance(t, SK, [dict(name="hull", shape="convex", points=points)])))

    def test_a_wheel_is_open_in_its_middle(self):
        t = body(4)
        at = t["posed_joints"][0, NAMES.index("Spine1")]
        wide = dict(name="ring", shape="ring", center=at.tolist(), axis=[0, 1, 0], radius=.6, thickness=.03)
        self.assertEqual(back.clearance(t, SK, [wide]), [])
        self.assertTrue({"left-arm", "right-arm", "left-hand", "right-hand", "torso"} & parts(back.clearance(t, SK, [dict(wide, radius=.2)])))

    def test_cushions_give_way_and_ghosts_are_only_drawn(self):
        t = body(20)
        hips = float(t["posed_joints"][0, 0, 1])
        seat = dict(name="seat", boxMin=[-.3, .5, -.3], boxMax=[.3, hips-.115, .3])
        self.assertIn("torso", parts(back.clearance(t, SK, [seat])))
        self.assertNotIn("torso", parts(back.clearance(t, SK, [dict(seat, soft=.06)])))
        self.assertEqual(back.clearance(t, SK, [dict(seat, ghost=True)]), [])

    def test_a_seat_speaks_for_itself_only_where_nobody_wrote_poses(self):
        t = body(20)
        seat = dict(name="driver-seat", boxMin=[-.3, .5, -.3], boxMax=[.3, float(t["posed_joints"][0, 0, 1])-.10, .3])
        self.assertIn("torso", parts(back.clearance(t, SK, [seat])))
        with motion_rules.by(63):
            self.assertNotIn("torso", parts(back.clearance(t, SK, [seat], None)))
        self.assertIn("torso", parts(back.clearance(t, SK, [seat], None)))
        self.assertIn("torso", parts(back.clearance(t, SK, [dict(seat, name="crate")], None)))
        self.assertIn("soft", " ".join(back.warn(back.clearance(t, SK, [seat]))))
        declared = back.clearance(t, SK, [seat], [dict(frame=0, support=["pelvis@driver-seat"])])
        self.assertNotIn("no pose", " ".join(back.warn(declared)))

    def test_a_hand_on_a_surface_sinks_in_less_than_one_around_a_bar(self):
        t = body(20)
        palm = solver.points(t, SK, "left-hand")[0]
        skin = float(motion_skin.all_of("left-hand", t["global_rot_mats"][:1], t["posed_joints"][:1])[0, :, 0].min())
        shelf = lambda deep, **more: dict(dict(name="shelf", boxMin=[skin-.6, palm[1]-.3, palm[2]-.3], boxMax=[skin+deep, palm[1]+.3, palm[2]+.3]), **more)  # noqa: E731
        ask = lambda solid, **more: [row for row in back.clearance(t, SK, [solid], **more) if row["part"] == "left-hand"]  # noqa: E731
        for touches in (None, [], [("shelf", "left", 0, 20)], [("shelf", "right", 0, 20)]):
            with self.subTest(touches=touches):
                self.assertEqual(ask(shelf(.018), touches=touches), [])
                row, = ask(shelf(.035), touches=touches)
                self.assertAlmostEqual(row["depthMetres"], .035, delta=.004)
        # A cushion gives way as far as it is soft.
        self.assertEqual(ask(shelf(.035, soft=.05), touches=[("shelf", "left", 0, 20)]), [])
        # What a contact or a support says does not make a table soft. By the rules of 2.1.0 it did.
        held = dict(poses=[dict(frame=0, support=["left-hand@shelf"])], touches=[("shelf", "left", 0, 20)])
        self.assertTrue(ask(shelf(.035), **held))
        with motion_rules.by(motion_rules.OLD):
            self.assertEqual(ask(shelf(.035), **held), [])

    def test_every_point_of_a_hand_is_asked(self):
        """A few hundred spots miss the deepest one by a millimetre or two, and a limit of two centimetres means what it says."""
        t = body(3)
        every, some = (get("left-hand", t["global_rot_mats"][:1], t["posed_joints"][:1])[0] for get in (motion_skin.all_of, motion_skin.spots))
        self.assertEqual(len(motion_skin.owners("left-hand")), len(every))
        self.assertGreater(len(every), 4*len(some))
        low, high = every.min(axis=0), every.max(axis=0)
        wall = dict(name="wall", boxMin=[high[0]-.03, low[1]-.2, low[2]-.2], boxMax=[high[0]+.3, high[1]+.2, high[2]+.2])
        row, = [row for row in back.clearance(t, SK, [wall]) if row["part"] == "left-hand"]
        self.assertAlmostEqual(row["depthMetres"], .03, delta=1e-3)
        with motion_rules.by(motion_rules.OLD):
            self.assertEqual([row for row in back.clearance(t, SK, [wall]) if row["part"] == "left-hand"], [])

    def test_a_hand_sunk_in_a_firm_leaf_at_the_last_frame(self):
        t = body(3)
        skin = motion_skin.all_of("left-hand", t["global_rot_mats"][-1:], t["posed_joints"][-1:])[0]
        x, y, z = skin.max(axis=0)
        # Only the last sample goes beyond 22 mm. The preceding swept segment ends
        # at a shallower sample before that final frame.
        leaf = dict(name="leaf", object="door", boxMin=[x-.0244, y-.45, z-.45], boxMax=[x+.05, y+.2, z+.2])
        moving, homes = door([0, 0, 0], [0., 0., 0.])
        moving["door"][1][:2, 0] += .075
        def hits(**extra):
            rows = back.clearance(t, SK, [dict(leaf, **extra)], objects=moving, homes=homes)
            return [r for r in rows if r["part"] == "left-hand"]
        with motion_rules.by(27):
            self.assertFalse(hits(kind="panel"))
        for kind in ("panel", "glass"):
            row, = hits(kind=kind)
            self.assertEqual((row["startFrame"], row["endFrame"]), (2, 3))
        self.assertFalse(hits(kind="panel", soft=.01))
        self.assertFalse(hits(kind="handle"))
        self.assertFalse(hits())

    def test_the_room_of_a_hand_goes_by_what_it_is_on(self):
        solid = lambda **row: motion_solids.Solid(dict(name="s", **row))  # noqa: E731
        leaf = solid(boxMin=[0, 0, 0], boxMax=[.06, .7, 1.], kind="panel", object="door")
        pane, bar, rim = solid(boxMin=[0, 0, 0], boxMax=[.01, .7, 1.]), solid(shape="capsule", radius=.02, **{"from": [0, 0, 0], "to": [0, 1, 0]}), solid(
            shape="ring", center=[0, 0, 0], axis=[0, 1, 0], radius=.19, thickness=.032, kind="wheel")
        for flat in (leaf, pane, solid(shape="convex", points=[[x, y, z] for x in (0, .3) for y in (0, .4) for z in (0, .5)])):
            self.assertEqual({motion_clearance.hand_room(flat, touched) for touched in (True, False)}, {motion_clearance.PALM})
        self.assertEqual((motion_clearance.hand_room(bar), motion_clearance.hand_room(bar, False), motion_clearance.hand_room(rim)), (.05, .03, .07))
        # A grown body closes its fist around what is a post to a child.
        post = solid(shape="cylinder", radius=.045, **{"from": [0, 0, 0], "to": [0, 1, 0]})
        self.assertEqual((motion_clearance.hand_room(post, True, 1.), motion_clearance.hand_room(post, True, 1.3)), (motion_clearance.PALM, .05))

    def test_the_way_out_leaves_every_shape(self):
        t, rng = body(3), np.random.default_rng(5)
        for k in range(24):
            at = rng.uniform([-.25, .75, -.12], [.25, 1.6, .12])
            row = [dict(shape="capsule", radius=.04, **{"from": at.tolist(), "to": (at+rng.uniform(-.3, .3, 3)).tolist()}),
                   dict(boxMin=(at-.06).tolist(), boxMax=(at+rng.uniform(.05, .3, 3)).tolist(), turn=rng.uniform(-60, 60, 3).tolist()),
                   dict(shape="convex", points=(at+rng.uniform(-.15, .15, (7, 3))).tolist())][k % 3]
            solid = dict(row, name="s")
            for hit in back.clearance(t, SK, [solid]):
                moved = dict(t, posed_joints=t["posed_joints"]+np.array(hit["moveMetres"])*1.02)
                self.assertNotIn(hit["part"], parts(back.clearance(moved, SK, [solid])), (solid, hit))

    def test_another_skeleton_is_measured_with_round_limbs(self):
        t = body(4)
        bones = {key: value for key, value in t.items() if key != "global_rot_mats"}
        wall = dict(name="wall", boxMin=[-2, 0, -.05], boxMax=[2, 2, .05])
        self.assertIn("torso", parts(back.clearance(bones, SK, [wall])))



class ThinTest(unittest.TestCase):
    """What is thinner than a hand is never deep in the skin of it, so it is asked where the hand came in and whether it comes out again."""

    def setUp(self):
        self.t = body()
        at = lambda name: self.t["posed_joints"][0, NAMES.index(name)]  # noqa: E731
        self.wrist, self.knuckle, self.tip = at("RightHand"), at("RightHandMiddle1"), at("RightHandMiddleEnd")

    def top(self, low, thick, **more):
        """A plate under the hanging right hand, its upper face at this height."""
        x, _, z = self.knuckle
        return dict(dict(name="top", boxMin=[x-.4, low, z-.4], boxMax=[x+.12, low+thick, z+.4]), **more)

    def hand(self, solid, **more):
        return [row for row in back.clearance(self.t, SK, [solid], **more) if row["part"] == "right-hand"]

    def test_a_hand_right_through_a_thin_solid_is_told_however_thin_it_is(self):
        self.assertGreater(self.knuckle[1]-self.tip[1], .08)                 # It hangs down.
        for thick in (.004, .01, .03, .045, .09):
            for touches in (None, [], [("top", "right", 0, 12)]):
                with self.subTest(thick=thick, touches=touches):
                    row, = self.hand(self.top(self.knuckle[1]-.02-thick, thick), touches=touches)
                    self.assertTrue(row["through"])
                    self.assertGreaterEqual(row["depthMetres"], min(thick, .04))
                    # The way out is the way it came, not on through the plate.
                    self.assertGreater(row["moveMetres"][1], .04)
                    self.assertLess(np.abs(np.array(row["moveMetres"])[[0, 2]]).max(), .01)

    def test_a_turned_leaf_that_moves_is_asked_the_same_way(self):
        leaf = self.top(self.knuckle[1]-.055, .035, object="door", turn=[0, 35, 0])
        moving = dict(door=(np.tile(motion_solids.turned((8., 20., 0.)), (12, 1, 1)), np.tile(self.knuckle, (12, 1))))
        row, = self.hand(leaf, objects=moving, homes=dict(door=self.knuckle))
        self.assertTrue(row["through"])

    def test_fingers_deep_in_a_door_that_is_thicker_than_that_are_told(self):
        # 7 cm into a leaf of 9 is 2 cm from its other side, and that was the depth which counted.
        deep, = self.hand(self.top(self.tip[1]+.07-.09, .09), touches=[("top", "right", 0, 12)])
        self.assertAlmostEqual(deep["depthMetres"], .07, delta=.015)
        self.assertNotIn("through", deep)
        self.assertEqual(self.hand(self.top(self.tip[1]+.015-.09, .09), touches=[("top", "right", 0, 12)]), [])   # A palm that presses on it.
        self.assertEqual(self.hand(self.top(self.tip[1]-.10, .09)), [])

    def test_a_handle_and_what_the_hand_holds_may_be_in_the_hand(self):
        plate = self.top(self.knuckle[1]-.05, .03)
        for kind in ("handle", "wheel"):
            self.assertEqual(self.hand(dict(plate, kind=kind)), [])
        still = dict(thing=(np.tile(np.eye(3), (12, 1, 1)), np.zeros((12, 3))))
        self.assertEqual(self.hand(dict(plate, object="thing"), objects=still, homes=dict(thing=np.zeros(3)), fists=[("thing", "right", 0, 12)]), [])

    def test_a_hand_beside_an_edge_is_not_through_it(self):
        x, y, z = self.knuckle
        self.assertEqual(self.hand(dict(name="edge", boxMin=[x-.5, y-.06, z-.4], boxMax=[x-.045, y-.03, z+.4])), [])

    def test_a_hand_that_sweeps_through_a_pane_between_two_frames(self):
        way = np.tile([0., 1., 0.], (12, 1))
        way[:, 2] = np.where(np.arange(12) < 6, 0., .3)
        r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (12, 1, 1, 1))
        self.t = pose_tracks(r, way, SK, 30)
        x, y, z = self.knuckle
        row, = self.hand(dict(name="pane", boxMin=[x-.1, y-.2, z+.15], boxMax=[x+.1, y+.02, z+.158]), touches=[])
        self.assertEqual((row["betweenFrames"], row["through"]), ([5, 6], True))

    def test_a_long_wall_is_as_solid_as_a_short_one(self):
        elbow, wrist = (self.t["posed_joints"][0, NAMES.index(name)] for name in ("RightForeArm", "RightHand"))
        x, y, z = (elbow+wrist)/2
        found = {}
        for wide in (.3, 1., 20.):
            for name, solid in dict(pane=dict(boxMin=[x-wide, y-.005, z-wide], boxMax=[x+wide+.013, y+.005, z+wide]),
                                    turned=dict(boxMin=[x-wide, y-.005, z-wide], boxMax=[x+wide, y+.005, z+wide], turn=[0, 40, 12]),
                                    wire=dict(shape="capsule", radius=.004, **{"from": [x-wide, y, z], "to": [x+wide*1.1, y, z]}),
                                    slab=dict(shape="convex", points=[[x+a*wide, y+b*.006, z+c*wide] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])).items():
                rows = [row for row in back.clearance(self.t, SK, [dict(solid, name=name)]) if row["part"] == "right-arm"]
                self.assertEqual(len(rows), 1, (name, wide))
                found.setdefault(name, []).append(rows[0]["depthMetres"])
        for name, depths in found.items():
            self.assertGreater(min(depths), .02, name)
            self.assertLess(np.ptp(depths), .004, (name, depths))


class HeadTest(unittest.TestCase):
    def test_a_forearm_in_the_head_counts_as_clipping(self):
        import motion_selfclip
        t = body()
        head = t["posed_joints"][0, NAMES.index("Head")]
        # The left forearm laid through the head: the arm keeps its shape and moves as one piece.
        ids = [k for k, name in enumerate(NAMES) if name.startswith("LeftForeArm") or name.startswith("LeftHand")]
        elbow, wrist = (t["posed_joints"][0, NAMES.index(name)] for name in ("LeftForeArm", "LeftHand"))
        way, wish = (wrist-elbow)/np.linalg.norm(wrist-elbow), np.array([-1., 0., 0.])
        axis = np.cross(way, wish)
        from scipy.spatial.transform import Rotation
        spin = Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.arccos(way @ wish)).as_matrix()
        x, g = t["posed_joints"].copy(), t["global_rot_mats"].copy()
        x[:, ids] = (x[:, ids]-elbow) @ spin.T+head+[.12, .06, .02]
        g[:, ids] = spin @ g[:, ids]
        rows = [(row["part"], row["other"]) for row in motion_selfclip.measure(g, x)]
        self.assertIn(("left-arm", "head"), rows)
        self.assertNotIn("head", {row["other"] for row in motion_selfclip.measure(t["global_rot_mats"], t["posed_joints"])})



class LegTest(KeyTests):
    """One leg in the other by more than 2 cm of skin fails a take, whichever parts of them it is."""

    def crossed(self, left, right, **more):
        both = ["left-foot@ground", "right-foot@ground"]
        feet = dict(leftFoot=dict(position=left, yawDegrees=0, swivelDegrees=0), rightFoot=dict(position=right, yawDegrees=0, swivelDegrees=0))
        return dict(poses=[dict(frame=0, support=both, pelvis=dict(position=[0, .98, 0]), **feet), dict(frame=20, support=both, **feet)], layers=dict(alive=0), **more)

    def test_a_leg_in_a_leg_fails_and_says_so(self):
        keys = self.author(**self.crossed([-.1, 0, .02], [.1, 0, -.02]))[0]["keys"]
        self.assertFalse(keys["passed"])
        self.assertTrue(keys["warnings"][0].endswith(back.FAILS))
        self.assertRegex(keys["warnings"][0], r"(left|right) .+ is 0\.\d\d m inside the (left|right) ")
        self.assertLess(keys["interaction"]["scores"]["selfClipping"], 100)
        keys = self.author(**self.crossed([.1, 0, 0], [-.1, 0, 0]))[0]["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])

    def test_what_fails_the_take_is_told_first(self):
        # Many notes on how it looks, and one foot 4 cm out of reach that fails it.
        both = ["left-foot@ground", "right-foot@ground"]
        far = dict(position=[-.1, 0, 0])
        poses = [dict(frame=f, support=both, pelvis=dict(position=[.02*(k % 2), 1.0, .6*(k % 2)], yawDegrees=25*(k % 2)), head=dict(lookAt=[0, 0, -3]), rightFoot=far,
                      rightHand=dict(space="chest", position=[-.2, .3*(k % 3)-.2, .35], wristDegrees=-70, palm="up")) for k, f in enumerate(range(0, 91, 9))]
        keys = self.author(poses=poses, layers=dict(alive=0))[0]["keys"]
        self.assertFalse(keys["passed"])
        self.assertGreater(len(keys["warnings"]), 3)
        kinds = [motion_keys.decisive(text) for text in keys["warnings"]]
        self.assertTrue(kinds[0], keys["warnings"])
        self.assertEqual(kinds, sorted(kinds, reverse=True))

    def test_two_thighs_count_like_any_other_pair(self):
        t = body()
        shift = np.zeros(77)
        shift[[k for k, name in enumerate(NAMES) if name.startswith(("LeftLeg", "LeftShin", "LeftFoot", "LeftToe"))]] = 1.
        xyz = t["posed_joints"]+shift[None, :, None]*[-.11, 0, 0]
        rows = back.legs_through(dict(t, posed_joints=xyz), SK)
        self.assertTrue(any("thigh" in row["where"] and "thigh" in row["in"] for row in rows), rows)
        self.assertEqual(back.legs_through(t, SK), [])

    def test_the_repair_of_a_fitted_take_sees_legs(self):
        from motion_fit_repair import Look, problems
        look = Look(self.crossed([-.1, 0, .02], [.1, 0, -.02]))
        self.assertFalse(look.fine)
        found = [row for row in problems(look) if row["kind"] == "overlap"]
        self.assertEqual({row["part"] for row in found}, {"left-leg", "right-leg"})
        # Each goes to its own side.
        self.assertTrue(all(row["way"][0]*(1 if row["part"].startswith("right") else -1) > 0 for row in found if abs(row["way"][0]) > .7), found)
        self.assertTrue(Look(self.crossed([.1, 0, 0], [-.1, 0, 0])).fine)


if __name__ == "__main__":
    unittest.main()
