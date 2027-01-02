import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import motion_keys_solve as solver
import motion_readback as back
import motion_rules
from motion_quality import pose_tracks

SK = compose.skeleton(77)


def body(frames=20, at=(0., 1., 0.), yaw=0., to=None):
    r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (frames, 1, 1, 1))
    r[:, 0] = Rotation.from_euler("y", yaw, degrees=True).as_matrix() @ r[:, 0]
    p = np.linspace(at, at if to is None else to, frames)
    return pose_tracks(r, p, SK, 30)


def box(name, lo, hi, **extra):
    return dict(name=name, boxMin=list(lo), boxMax=list(hi), **extra)


class ReadbackTest(unittest.TestCase):
    def test_a_stand_reads_as_a_stand(self):
        row = back.describe(body(), SK, [5], names=["stand"], supports=[["left-foot@ground", "right-foot@ground"]])[0]
        self.assertEqual((row["frame"], row["name"]), (5, "stand"))
        for words in ("pelvis 1.00 high", "faces 0", "weight over left foot and right foot", "L foot on floor", "R hand hip height"):
            self.assertIn(words, row["body"])
        self.assertRegex(row["body"], r"L foot on floor [^;]*left")
        self.assertRegex(row["body"], r"R hand [^;]*right")
        self.assertLess(len(row["body"]), 420)

    def test_left_stays_left_when_the_body_turns(self):
        a = back.describe(body(), SK, [0])[0]["body"]
        for yaw in (90, 180, -135):
            b = back.describe(body(yaw=yaw), SK, [0])[0]["body"]
            self.assertEqual(a.split("; ")[2:], b.split("; ")[2:], yaw)
            self.assertIn(f"faces {yaw}", b.replace("faces -180", "faces 180"))

    def test_weight_names_what_carries_it(self):
        moved = back.describe(body(), SK, [0], supports=[["right-foot@step"]])[0]["body"]
        self.assertIn("outside right foot", moved)
        self.assertIn("sits on seat", back.describe(body(), SK, [0], supports=[["pelvis@seat"]])[0]["body"])
        self.assertIn("nothing carries the body", back.describe(body(), SK, [0], supports=[[]])[0]["body"])

    def test_head_in_the_roof_is_found_and_a_free_body_is_not(self):
        tracks = body()
        top = float(tracks["posed_joints"][0, :, 1].max())
        rows = back.clearance(tracks, SK, [box("roof", (-1, top-.1, -1), (1, top+.2, 1))])
        self.assertEqual({r["part"] for r in rows}, {"head"})
        self.assertEqual((rows[0]["startFrame"], rows[0]["endFrame"]), (0, 20))
        self.assertIn("head is", back.warn(rows)[0])
        self.assertRegex(back.warn(rows)[0], r"shortest way out is 0\.\d\d m down")
        low, clear = body(at=(0., 1.+rows[0]["moveMetres"][1]-.001, 0.)), [box("roof", (-1, top-.1, -1), (1, top+.2, 1))]
        self.assertEqual(back.clearance(low, SK, clear), [])
        self.assertEqual(back.clearance(tracks, SK, [box("roof", (-1, top+.15, -1), (1, top+.3, 1))]), [])
        self.assertEqual(back.clearance(tracks, SK, [box("wall", (2, 0, -1), (2.2, 2, 1))]), [])

    def test_walking_through_a_wall_gives_its_frames(self):
        rows = back.clearance(body(61, (0, 1, 0), to=(0, 1, 3)), SK, [box("wall", (-2, 0, 1.4), (2, 2, 1.6))])
        torso = next(r for r in rows if r["part"] == "torso")
        self.assertTrue(20 < torso["startFrame"] < torso["peakFrame"] < torso["endFrame"] < 40)

    @motion_rules.by(63)
    def test_old_declared_seat_may_give_way_but_not_hold_the_body_inside(self):
        tracks, hips = body(), 1.
        poses = [dict(frame=0, support=["pelvis@seat"])]
        soft = [box("seat", (-.3, .5, -.3), (.3, hips-.08, .3))]
        torso = lambda rows: [r for r in rows if r["part"] == "torso"]  # noqa: E731
        self.assertTrue(torso(back.clearance(tracks, SK, soft)))
        self.assertFalse(torso(back.clearance(tracks, SK, soft, poses)))
        self.assertTrue(torso(back.clearance(tracks, SK, [box("seat", (-.3, .5, -.3), (.3, hips+.1, .3))], poses)))
        # An agent that left the support out was told to raise the body, and bent it under the roof instead.
        line, = [t for t in back.warn(back.clearance(tracks, SK, soft)) if t.startswith("torso")]
        self.assertIn('"support": ["pelvis@seat"]', line)
        self.assertNotIn("way out", line)
        deep = [box("seat", (-.3, .5, -.3), (.3, hips+.1, .3))]
        self.assertIn("way out", back.warn(back.clearance(tracks, SK, deep, poses))[0])
        # A body 12 percent bigger is also thicker there.
        edge = [box("seat", (-.3, .5, -.3), (.3, hips-.082, .3))]
        self.assertFalse(torso(back.clearance(tracks, SK, edge, poses, scale=1.12)))
        passing = back.clearance(body(20, (0, 1, -1), to=(0, 1, 1)), SK, soft)
        self.assertTrue(passing and not any(r.get("seat") for r in passing))
        # Bent over a table from the side is not sitting on it.
        r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (20, 1, 1, 1))
        r[:, 0] = Rotation.from_euler("x", 88, degrees=True).as_matrix() @ r[:, 0]
        bent = pose_tracks(r, np.tile([0, 1.02, 0], (20, 1)), SK, 30)
        table = back.clearance(bent, SK, [box("table", (-.6, .7, .3), (.6, hips-.02, 1.2))])
        self.assertTrue(torso(table))
        self.assertFalse(any(r.get("seat") for r in table))

    def test_a_turning_door_is_checked_where_it_is(self):
        door = [dict(name="door", origin=[.9, 0, .5], keys=[dict(frame=0, degrees=0), dict(frame=19, degrees=90)])]
        moving = solver.object_tracks(door, 20)
        # Closed it stands in front of the body. Open it has left to the side.
        leaf = box("leaf", (-.9, 0, .45), (.9, 2, .5), object="door")
        rows = back.clearance(body(20, (0, 1, .45)), SK, [leaf], objects=moving)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["startFrame"], 0)
        self.assertLess(max(r["endFrame"] for r in rows), 20)
        self.assertRegex(" ".join(back.warn(rows)), r"shortest way out is (0\.\d\d m towards [+-][XZ]|by \[)")

    def test_a_joint_that_turns_too_far_is_named(self):
        names = list(SK.bone_order_names)

        def turned(bone, axis, angle, frames=slice(8, 14)):
            tracks = body(30)
            r = tracks["local_rot_mats"].astype(float).copy()
            r[frames, names.index(bone)] = r[frames, names.index(bone)] @ Rotation.from_euler(axis, angle, degrees=True).as_matrix()
            return pose_tracks(r, tracks["root_positions"], SK, 30)
        self.assertEqual(back.bodily(body(30), SK), ([], []))
        for bone, axis, angle, words in (("LeftHand", "x", 65, "left hand is turned"), ("RightHand", "x", -65, "right hand is turned"),
                                         ("RightForeArm", "x", 120, "right hand is turned"), ("LeftFoot", "y", 70, "left foot is turned")):
            with self.subTest(bone):
                texts, frames = back.bodily(turned(bone, axis, angle), SK)
                self.assertEqual(len(texts), 1, texts)
                self.assertIn(words, texts[0])
                self.assertIn("(frames 8 to 13,", texts[0])
                self.assertIn(frames[0], range(8, 14))
                # Half of it is what people do, and two frames nobody sees.
                self.assertEqual(back.bodily(turned(bone, axis, angle/2), SK)[0], [])
                self.assertEqual(back.bodily(turned(bone, axis, angle, slice(8, 10)), SK)[0], [])
                # An edit does not answer for its base.
                self.assertEqual(back.bodily(turned(bone, axis, angle), SK, before=turned(bone, axis, angle))[0], [])
        # A bend of the wrist is not a roll.
        self.assertEqual(back.bodily(turned("LeftHand", "z", 65), SK)[0], [])

    def test_a_leg_in_the_other_is_named_with_its_parts(self):
        names = list(SK.bone_order_names)

        def leaning(angle, last=20):
            tracks = body(30)
            r = tracks["local_rot_mats"].astype(float).copy()
            r[10:last, names.index("LeftLeg")] = Rotation.from_euler("z", -angle, degrees=True).as_matrix() @ r[10:last, names.index("LeftLeg")]
            return pose_tracks(r, tracks["root_positions"], SK, 30)
        row, = back.crossed(leaning(12), SK)
        self.assertEqual((row["startFrame"], row["endFrame"]), (10, 20))
        self.assertTrue({row["left"], row["right"]} <= {"thigh", "shin", "foot"})
        self.assertRegex(back.bodily(leaning(12), SK)[0][0], r"The left \w+ is 0\.\d\d m inside the right \w+ \(frames 10 to 19, most at 1\d\)")
        self.assertEqual(back.crossed(leaning(2), SK), [])
        # A quick step is through the other leg in two frames, and people see it. One that only brushes past stays unsaid.
        row, = back.crossed(leaning(18, 12), SK)
        self.assertEqual((row["startFrame"], row["endFrame"]), (10, 12))
        self.assertTrue(back.crossed(leaning(12), SK)[0]["metres"] < .055)
        self.assertEqual(back.crossed(leaning(12, 12), SK), [])
        self.assertEqual(back.crossed(leaning(12), SK, planned=[(5, 25)]), [])
        self.assertEqual(back.crossed(leaning(12), SK, before=leaning(12)), [])

    def test_arm_oscillation_keeps_moving_between_turns(self):
        for fps in (50, 100):
            with self.subTest(fps=fps):
                t = np.arange(3*fps)/fps
                turn = sum(np.clip(t-start, 0., .5) for start in (0., .8, 1.6, 2.4))*120
                angle = turn+2*np.sin(2*np.pi*20*t)
                r = np.tile(np.eye(3), (len(t), len(SK.bone_order_names), 1, 1))
                r[:, list(SK.bone_order_names).index("RightArm")] = Rotation.from_euler("y", angle[:, None], degrees=True).as_matrix()
                self.assertEqual(back.stops(dict(local_rot_mats=r), SK, fps=fps), [])

    def test_a_body_that_stops_between_its_moves_is_told(self):
        names = list(SK.bone_order_names)

        def moves(rest, flow=0.):
            """Four moves of the arms and the chest with that many frames of rest between them. The head may go on."""
            at = np.concatenate([np.r_[i+(1-np.cos(np.pi*np.arange(15)/15))/2, np.full(rest, i+1.)] for i in range(4)])
            tracks = body(len(at))
            r = tracks["local_rot_mats"].astype(float).copy()
            for bone, size in (("LeftArm", 45.), ("RightArm", 45.), ("Chest", 12.)):
                r[:, names.index(bone)] = Rotation.from_euler("y", size*at[:, None], degrees=True).as_matrix() @ r[:, names.index(bone)]
            r[:, names.index("Head")] = Rotation.from_euler("y", flow*np.arange(len(at))[:, None], degrees=True).as_matrix() @ r[:, names.index("Head")]
            return pose_tracks(r, tracks["root_positions"], SK, 30)
        self.assertEqual(len(back.stops(moves(6), SK)), 3)
        texts, frames = back.bodily(moves(6), SK)
        self.assertIn("comes to rest 3 times", texts[0])
        self.assertEqual(frames, [])
        self.assertEqual(back.stops(moves(6, flow=2.), SK), [])
        # A pose that is held is meant, and one stop can be.
        self.assertEqual(back.stops(moves(25), SK), [])
        self.assertEqual([*back.resting(back.stops(moves(6), SK)[:1])], [])

    def test_a_crab_is_told_to_turn(self):
        crab = back.sideways(body(61, (0, 1, 0), to=(1.5, 1, 0)), SK)
        self.assertEqual([(r["facing"], r["heading"]) for r in crab], [(0, 90)])
        for yaw, to in ((90, (1.5, 1, 0)), (0, (0, 1, 1.5)), (0, (0, 1, -1.5)), (0, (.2, 1, 0))):
            self.assertEqual(back.sideways(body(61, (0, 1, 0), yaw=yaw, to=to), SK), [], (yaw, to))
        self.assertIn("walks sideways", back.acting(body(61, (0, 1, 0), to=(1.5, 1, 0)), SK)[0][0])

    def test_even_beats_are_named_and_uneven_ones_are_not(self):
        def swing(frames):
            """The whole body stops at each frame."""
            at = np.interp(np.arange(frames[-1]+1), frames, np.arange(len(frames)))
            at = np.floor(at)+(1-np.cos(np.pi*(at % 1)))/2
            p = np.zeros((len(at), 3))
            p[:, 1], p[:, 2] = 1., .12*at
            r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (len(at), 1, 1, 1))
            return pose_tracks(r, p, SK, 30)
        even, uneven = swing(range(0, 210, 15)), swing([0, 8, 44, 52, 66, 112, 121, 160, 168, 180, 226, 234, 250])
        self.assertLess(back.rhythm(even, SK)["spread"], .2)
        self.assertGreater(back.rhythm(uneven, SK)["spread"], .45)
        self.assertIn("rhythm may be too even", " ".join(back.acting(even, SK)[0]))
        # The same pulse on a body that travels at 1 m/s is a walk and has no beats of acting.
        walk = {key: np.array(value, copy=True) for key, value in even.items() if key in ("posed_joints", "global_rot_mats", "local_rot_mats", "root_positions")}
        way = np.arange(len(walk["posed_joints"]))/30.
        walk["posed_joints"][..., 2] += way[:, None]
        walk["root_positions"][:, 2] += way
        self.assertIsNone(back.rhythm(walk, SK))
        with motion_rules.by(63):
            self.assertIsNotNone(back.rhythm(walk, SK))
        self.assertNotIn("rhythm", " ".join(back.acting(uneven, SK)[0]))
        # Few beats prove nothing, and walking is even by nature.
        self.assertIsNone(back.rhythm(swing([0, 15, 30, 45, 60, 75, 90, 105]), SK))
        stroll = swing(range(0, 210, 15))
        stroll["posed_joints"] = stroll["posed_joints"]+np.linspace(0, 6, 196)[:, None, None]*np.array([0, 0, 1.])
        self.assertFalse(back.acting(stroll, SK)[0])

    def test_sideways_leaves_out_flight_and_seats_but_not_what_comes_before_a_jump(self):
        crab = body(90, (0, 1, 0), to=(1.5, 1, 0))
        up = body(30, (1.5, 1.8, 0))
        both = {k: np.concatenate([crab[k], up[k]]) for k in ("posed_joints", "global_rot_mats")}
        self.assertEqual(len(back.sideways(both, SK)), 1)
        lifted = dict(crab, posed_joints=crab["posed_joints"].copy())
        lifted["posed_joints"][20:80, :, 1] += .5
        self.assertEqual(back.sideways(lifted, SK), [])
        low = dict(crab, posed_joints=crab["posed_joints"].copy())
        hips = list(SK.bone_order_names).index("Hips")
        low["posed_joints"][:, hips, 1] -= .45
        self.assertEqual(back.sideways(low, SK), [])
        self.assertEqual(back.acting(crab, SK, scale=2.)[0][0].split(" for ")[1][:5], "3.0 m")

    def test_the_way_out_frees_the_whole_part(self):
        head = list(SK.bone_order_names).index("HeadEnd")
        t = body(5)
        top = float(t["posed_joints"][0, head, 1])
        thin = box("roof", (-1, top-.06, -1), (1, top-.01, 1))
        hit = [r for r in back.clearance(t, SK, [thin]) if r["part"] == "head"][0]
        self.assertLess(hit["moveMetres"][1], 0)
        rng = np.random.default_rng(3)
        for _ in range(60):
            lo = rng.uniform(-.4, .2, 3)+[0, .9, 0]
            wall = box("b", lo, lo+rng.uniform(.04, .5, 3))
            for row in back.clearance(t, SK, [wall]):
                moved = dict(t, posed_joints=t["posed_joints"]+np.array(row["moveMetres"]))
                self.assertNotIn(row["part"], [r["part"] for r in back.clearance(moved, SK, [wall])], (wall, row))
        self.assertGreater(back.clearance(t, SK, [thin], scale=1.5)[0]["depthMetres"], hit["depthMetres"]-1e-9)

    def test_someone_who_never_stands_up_is_told(self):
        def stand(height):
            foot = {s: np.tile([x, 0., 0.], (60, 1)) for s, x in (("left", .1), ("right", -.1))}
            t = body(60, (0, height, 0))
            names, xyz = list(SK.bone_order_names), t["posed_joints"].copy()
            for side, x in (("Left", .1), ("Right", -.1)):
                hip = xyz[:, names.index(side+"Leg")]
                ankle = foot[side.lower()]+[0, .09, 0]
                thigh, shin = .41, .41
                gap = np.linalg.norm(ankle-hip, axis=1)
                bend = np.sqrt(np.maximum(0, ((thigh+shin)/2)**2-(np.minimum(gap, .8199)/2)**2))
                xyz[:, names.index(side+"Shin")] = (hip+ankle)/2+np.array([0, 0, 1.])*bend[:, None]
                xyz[:, names.index(side+"Foot")] = ankle
                xyz[:, names.index(side+"ToeBase")] = ankle+[0, -.07, .1]
            return " ".join(back.acting(dict(t, posed_joints=xyz), SK)[0])
        self.assertIn("never stands up", stand(.94))
        self.assertNotIn("never stands up", stand(1.))

    def test_lying_and_hanging_read_right(self):
        t = body(3)
        for pitch in (85, 95, -85, -95):
            r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (3, 1, 1, 1))
            r[:, 0] = Rotation.from_euler("x", pitch, degrees=True).as_matrix() @ r[:, 0]
            text = back.describe(pose_tracks(r, np.tile([0, .3, 0.], (3, 1)), SK, 30), SK, [0])[0]["body"]
            self.assertIn("faces 0", text)
            self.assertRegex(text, r"L hand [^;]* left", text)
        text = back.describe(t, SK, [0], supports=[["left-hand@bar", "right-hand@bar"]])[0]["body"]
        self.assertIn("hangs or leans on left hand and right hand", text)

    def test_a_body_upside_down_is_called_that(self):
        for angles, faces in ((dict(pitch=180), 180), (dict(roll=180), 0)):
            r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (3, 1, 1, 1))
            r[:, 0] = solver.body(**angles)
            text = back.describe(pose_tracks(r, np.tile([0, 1.2, 0.], (3, 1)), SK, 30), SK, [0], supports=[[]])[0]["body"]
            self.assertIn("upside down", text)
            self.assertNotIn("leans", text)
            self.assertIn(f"faces {faces}", text.replace("-180", "180"))
            self.assertRegex(text, r"L hand [^;]* left", text)
            self.assertRegex(text, r"R foot 2[^;]* right", text)

    def test_planned_steps_answer_for_the_legs_themselves(self):
        t = body(20)
        names, xyz = list(SK.bone_order_names), t["posed_joints"].copy()
        for part in ("Leg", "Shin", "Foot", "ToeBase"):
            xyz[:, names.index("Left"+part)] = xyz[:, names.index("Right"+part)]+[.005, 0, 0]
        crossed = dict(t, posed_joints=xyz)
        self.assertRegex(back.tangled(crossed, SK)[0][0], r"left (thigh|shin) is 0\.1\d m inside the right .* \(frames 0 to 19\)")
        self.assertEqual(back.tangled(crossed, SK, planned=[(0, 19)]), ([], []))
        self.assertIn("(frames 11 to 19)", back.tangled(crossed, SK, planned=[(0, 10)])[0][0])
        self.assertEqual(back.tangled(crossed, SK, before=xyz), ([], []))

    def test_a_limb_in_the_trunk_shows_sooner_than_one_in_a_limb(self):
        for part, goal, inside, frames, seen in (("LeftHand", "Chest", "torso", 1, True), ("LeftHand", "RightLeg", "right thigh", 2, False),
                                                 ("LeftHand", "RightLeg", "right thigh", 3, True)):
            t = body(20)
            names, xyz = list(SK.bone_order_names), t["posed_joints"].copy()
            middle = xyz[:, names.index(goal)]-[0, .1, 0]
            for i, name in enumerate(names):
                if name.startswith(part):
                    xyz[8:8+frames, i] = middle[8:8+frames]+[0, .002*(i-names.index(part)), 0]
            with self.subTest(goal, frames=frames):
                texts = [x for x in back.tangled(dict(t, posed_joints=xyz), SK)[0] if f"inside the {inside}" in x]
                self.assertEqual(bool(texts), seen)

    def lying(self, travel=0., turn=0., height=.12, frames=20):
        """On the back, or turning along the floor about the long axis of the body."""
        r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (frames, 1, 1, 1))
        angles = np.linspace(0, turn, frames)
        r[:, 0] = Rotation.from_euler("z", -angles[:, None]).as_matrix() @ Rotation.from_euler("x", -90, degrees=True).as_matrix() @ r[:, 0]
        return pose_tracks(r, np.linspace([0, height, 0], [travel, height, 0], frames), SK, 30)

    @motion_rules.by(63)
    def test_old_parts_below_the_floor_and_a_sliding_body_are_named(self):
        self.assertEqual(back.grounded(body(20), SK), ([], []))
        self.assertEqual(back.grounded(self.lying(height=.14), SK), ([], []))
        texts, frames = back.grounded(self.lying(height=.02), SK)
        self.assertRegex(" ".join(texts), r"The torso is 0\.1\d m below the floor at frame \d+ \(frames 0 to 19\)")
        self.assertEqual(len(texts), len(frames))
        # The floor has the height that was named, in the metres of the character.
        self.assertEqual(back.grounded(self.lying(height=.02), SK, ground=-.2), ([], []))
        self.assertIn("0.2", back.grounded(self.lying(height=.02), SK, scale=2.)[0][0])
        low = self.lying(height=.02)
        self.assertEqual(back.grounded(low, SK, before=low), ([], []))
        slides = self.lying(travel=.6, height=.14)
        self.assertRegex(back.grounded(slides, SK)[0][0], r"The body slides 0\.6\d? m over the floor between frames 0 and 19")
        self.assertEqual(back.grounded(slides, SK, before=slides), ([], []))
        self.assertEqual(back.grounded(self.lying(travel=.6, height=.4), SK), ([], []))
        # Rolling over the floor covers the same way without sliding.
        rolls = self.lying(travel=.12*5, turn=5, height=.14)
        self.assertEqual([x for x in back.grounded(rolls, SK)[0] if "slides" in x], [])

    @motion_rules.by(63)
    def test_old_climb_down_has_a_lower_floor(self):
        self.assertEqual(back.grounded(body(20, at=(0, 1, 0), to=(0, -.5, 0)), SK), ([], []))
        # But only there: the same take has been in the floor long before.
        low, down = self.lying(height=.02), body(60, at=(0, .5, 0))
        both = {k: np.concatenate((low[k], np.repeat(down[k][:1], 20, axis=0), down[k])) for k in ("posed_joints", "global_rot_mats")}
        both["posed_joints"][20:40, :, 1] += .5
        self.assertIn("The torso is", " ".join(back.grounded(both, SK)[0]))

    def test_a_back_that_curls_over_a_resting_chest_does_not_slide(self):
        t = self.lying(height=.4)
        names, xyz, turned = list(SK.bone_order_names), t["posed_joints"].copy(), t["global_rot_mats"].copy()
        chest, hips = names.index("Chest"), names.index("Hips")
        # The chest lies still on the floor while the hips, lifted, turn by four degrees a frame.
        xyz[:, :, 1] += 1.
        xyz[:, chest] = [0, .1, 0]
        xyz[:, hips] = [0, .3, .2]
        for f in range(20):
            turned[f, hips] = Rotation.from_euler("x", 4*f, degrees=True).as_matrix() @ turned[f, hips]
        self.assertEqual([x for x in back.grounded(dict(posed_joints=xyz, global_rot_mats=turned), SK)[0] if "slides" in x], [])

    def test_a_take_longer_than_its_base_is_compared_as_far_as_that_goes(self):
        t = body(20)
        self.assertEqual(back.tangled(t, SK, before=t["posed_joints"][:10]), ([], []))
        self.assertEqual(back.grounded(t, SK, before={k: t[k][:10] for k in ("posed_joints", "global_rot_mats")}), ([], []))

    def test_mistakes_get_one_line(self):
        for rows, text in (([box("a", (0, 0, 0), (0, 1, 1))], "smaller"), ([box("a", (0, 0, 0), (1, 1, 1))]*2, "twice"),
                           ([box("a", (0, 0, 0), (1, 1, 1), object="door")], "not in objects")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                back.validate(rows)


if __name__ == "__main__":
    unittest.main()
