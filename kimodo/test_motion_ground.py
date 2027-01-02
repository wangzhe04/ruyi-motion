"""Check the delivered surface, independently of the solver's contact points."""
import json
from pathlib import Path
import unittest

import numpy as np

import motion_keys
import motion_keys_solve as solver
import motion_rules
import motion_skin
import test_motion_idle
import test_motion_keys


def sit(height=.14, place="ground", feet=.87):
    return dict(pelvis=dict(position=[0, height, 0]), support=["pelvis@"+place, "left-foot@ground", "right-foot@ground"],
                leftHand=dict(position=[.32, .36, .24]), rightHand=dict(position=[-.32, .36, .24]),
                leftFoot=dict(position=[.15, 0, feet]), rightFoot=dict(position=[-.15, 0, feet]))


def hold(pose, **kw):
    return dict(poses=[dict(pose, frame=f) for f in (0, 15)], layers=dict(alive=0), **kw)


def low(tracks, part):
    return motion_skin.all_of(part, tracks["global_rot_mats"], tracks["posed_joints"])[..., 1].min(axis=1)


class GroundTests(test_motion_keys.KeyTests):
    def test_sitting_back_over_the_heels(self):
        def kneel(f, height, z):
            return dict(frame=f, pelvis=dict(position=[0, height, z]),
                        leftFoot=dict(position=[.12, 0, -.6], pitchDegrees=72),
                        rightFoot=dict(position=[-.12, 0, -.6], pitchDegrees=72),
                        support=["left-knee@ground", "right-knee@ground"])

        for h in (.36, .43):
            with self.subTest(height=h):
                poses = [kneel(0, .53, -.08), kneel(32, h, -.515), kneel(115, h, -.515)]
                result, _, tracks = self.author(poses=poses, layers=dict(alive=.6))
                if h == .36:
                    self.assertIn("raised the pelvis", str(result["keys"]["supportNotes"]))
                turn = test_motion_keys.rotation_steps(tracks["local_rot_mats"])
                self.assertLess(turn[:, [67, 72]].max(), 12.)
                for side in ("left", "right"):
                    _, knee, ankle = test_motion_keys.LEG[side]
                    xyz = tracks["posed_joints"]
                    self.assertLess(abs(xyz[:, knee, 0]).max(), .2)
                    self.assertLess(abs(low(tracks, side+"-leg")[32:]).max(), .01)
                    self.assertLess(np.ptp(xyz[32:, ankle], axis=0).max(), .005)

    def test_approaching_the_first_knee_contact(self):
        stand = dict(frame=0, pelvis=dict(position=[0, 1.008, 0]), leftFoot=dict(position=[.11, 0, 0]),
                     rightFoot=dict(position=[-.11, 0, 0]), support=["left-foot@ground", "right-foot@ground"])
        down = dict(frame=30, pelvis=dict(position=[0, .53, -.08]), leftFoot=dict(position=[.12, 0, .3]),
                    rightFoot=dict(position=[-.12, .09, -.5], pitchDegrees=72),
                    support=["left-foot@ground", "right-knee@ground"])
        _, _, tracks = self.author(poses=[stand, down], layers=dict(alive=.6))
        y = tracks["root_positions"][:, 1]
        self.assertLess(abs(np.diff(y)).max(), .03)
        self.assertLess(abs(np.diff(y, n=2)).max(), .01)

    def test_floor(self):
        args = hold(sit())
        with motion_rules.by(63):
            old, _, before = self.author(**args)
        self.assertLess(low(before, "left-leg").min(), -.04)
        self.assertTrue(old["keys"]["passed"])
        result, data, now = self.author(**args)
        self.assertLess(abs(low(now, "left-leg")).max(), .01)
        self.assertIn("0.140 m", str(result["measured"]))
        self.assertTrue(motion_keys.verify(data, args, result)["passed"])
        for side in ("left", "right"):
            foot = solver.SIDES[side]["leg"][-1]
            np.testing.assert_allclose(now["posed_joints"][:, foot], before["posed_joints"][:, foot], atol=.001)

    def test_not_there(self):
        result, _, tracks = self.author(**hold(sit(.36, feet=.49)))
        self.assertAlmostEqual(tracks["root_positions"][0, 1], .36, places=4)
        self.assertNotIn("sits on ground", str(result["keys"]["body"]))
        self.assertIn("does not touch", str(result["measured"]))

    def test_crossed_knees_explain_how_to_open_them(self):
        pose = sit(.12)
        pose.update(leftFoot=dict(position=[-.12, .05, .32], yawDegrees=-60),
                    rightFoot=dict(position=[.12, .05, .44], yawDegrees=60),
                    support=["pelvis@ground", "left-knee@ground"])
        result, _, _ = self.author(**hold(pose))
        self.assertRegex(str(result["keys"]["supportNotes"]), r"left knee does not touch.*m above.*leftFoot.swivelDegrees")

    def test_back_of_the_head_has_a_measured_correction(self):
        import re
        pose = sit(.08, feet=.42)
        pose["pelvis"]["pitchDegrees"] = -86
        pose["head"] = dict(pitchDegrees=8)
        result, _, tracks = self.author(**hold(pose))
        notes = result["keys"]["supportNotes"]
        gap = low(tracks, "head")[0]
        self.assertGreater(gap, .08)
        line, = [s for s in notes if "head.pitchDegrees" in s]
        self.assertIn(f"{gap:.3f} m", line)
        pose["head"]["pitchDegrees"] = int(re.search(r"head.pitchDegrees (-?\d+)", line)[1])
        _, _, corrected = self.author(**hold(pose))
        self.assertLess(abs(low(corrected, "head")[0]), .01)

    def test_plane_is_fixed_even_without_support(self):
        for height, passed in ((.14, False), (.155, True)):
            result, _, tracks = self.author(**hold(dict(sit(height), support=[])))
            self.assertEqual(result["keys"]["passed"], passed)
            self.assertRegex(str(result["keys"]["warnings"]), r"below the floor at frame \d+ .frames 0 to 15.*Write")

    def test_seat(self):
        for soft in (0., .08):
            seat = dict(name="bench", kind="seat", boxMin=[-.5, .25, -.3], boxMax=[.5, .4, .25])
            if soft:
                seat["soft"] = soft
            pose = sit(.54, "bench", .42)
            for side in ("left", "right"):
                pose[side+"Hand"]["position"][1] = .7
            result, _, tracks = self.author(**hold(pose, obstacles=[seat]))
            self.assertEqual(result["keys"]["clearance"], [])
            if soft:
                self.assertAlmostEqual(tracks["root_positions"][0, 1], .54, places=4)
            else:
                import motion_seat_support
                seat_skin = motion_seat_support.patch().points_at(tracks["global_rot_mats"], tracks["posed_joints"])
                self.assertLess(abs(seat_skin[..., 1].min(axis=1)-.4).max(), .01)

    def test_straddling_a_beam(self):
        import motion_ground
        from motion_solids import Placed

        beam = dict(name="beam", boxMin=[-.075, 0., -.6], boxMax=[.075, .8, .6])
        pose = sit(.98, "beam", .1)
        for side, sign in (("left", 1), ("right", -1)):
            pose[side+"Foot"]["position"][0] = sign*.30
            pose[side+"Hand"] = dict(relax=True)
        _, _, tracks = self.author(**hold(pose, obstacles=[beam]))
        np.testing.assert_allclose(tracks["root_positions"][:, 1], .98, atol=.01)

        # Hold the pose fixed so a reach limit cannot hide a wrong contact.
        def gap(solid):
            return motion_ground._seat_gap(tracks["global_rot_mats"], tracks["posed_joints"],
                                           "beam", Placed([solid]), 1., 0.)

        np.testing.assert_allclose(gap(beam), 0., atol=.01)
        self.assertLess(gap(dict(beam, boxMin=[-.4, 0., -.6], boxMax=[.4, .8, .6])).max(), -.04)

    def test_kit_seat_keeps_its_fitted_height(self):
        pose = sit(.56, "seat", .42)
        pose.update(pelvis=dict(anchor="seat"), leftHand=dict(relax=True), rightHand=dict(relax=True))
        args = motion_keys.prepared(hold(pose, kits=[dict(preset="chair")]))
        _, _, tracks = self.author(**args)
        np.testing.assert_allclose(tracks["root_positions"][:, 1], args["poses"][0]["pelvis"]["position"][1], atol=.001)

    def test_planted_foot_limits_the_lift(self):
        seat = dict(name="ledge", boxMin=[-.5, .65, -.2], boxMax=[.5, .84, .2])
        pose = dict(sit(.94, "ledge", .25), leftHand=dict(relax=True), rightHand=dict(relax=True))
        result, _, tracks = self.author(**hold(pose, obstacles=[seat]))
        self.assertGreater(tracks["root_positions"][0, 1], .96)
        self.assertLess(max(t["errorMetres"] for t in result["keys"]["targets"]), .002)
        self.assertIn("reach", str(result["keys"].get("supportNotes")))

    def test_hand_on_a_fixed_grip_limits_the_whole_hold(self):
        seat = dict(name="ledge", boxMin=[-.2, .25, -.2], boxMax=[.2, .43, .2])
        pose = dict(sit(.54, "ledge", .42), leftHand=dict(position=[.32, .38, .1]), rightHand=dict(relax=True))
        pose["support"].append("left-hand@grip")
        grip = dict(name="grip", boxMin=[.30, .34, .08], boxMax=[.34, .36, .12], ghost=True)
        result, _, tracks = self.author(**hold(pose, obstacles=[seat, grip]))
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        self.assertGreater(tracks["root_positions"][:, 1].min(), .55)
        self.assertLess(np.linalg.norm(palm-pose["leftHand"]["position"], axis=1).max(), .001)
        self.assertIn("reach", str(result["keys"].get("supportNotes")))

    def test_seated_examples(self):
        import motion_recipes
        for name, frame, height in (("climb-through-window", 56, .98), ("get-on-bicycle", 67, .93),
                                    ("enter-tight-gap", 91, .612)):
            with self.subTest(name=name):
                args = motion_keys.prepared(motion_recipes.example(name)["request"])
                result, data, tracks = self.author(**args)
                keys = result["keys"]
                self.assertTrue(keys["passed"], keys["warnings"])
                self.assertAlmostEqual(tracks["root_positions"][frame, 1], height, delta=.01)
                self.assertLess(max(t["errorMetres"] for t in keys["targets"]), .02)
                self.assertTrue(motion_keys.verify(data, args, result)["passed"])

    def test_rising_past_the_edge_does_not_start_by_sinking(self):
        bench = dict(name="bench", boxMin=[-.5, .25, -.4], boxMax=[.5, .5, 0.])
        poses = []
        for f, y, z in ((0, .60, -.01), (24, .60, -.01), (28, .635, .045), (36, .75, .105), (56, .985, .23)):
            p = sit(y, "bench", .35)
            p["pelvis"]["position"][2] = z
            if f > 24:
                p["support"] = p["support"][1:]
            poses.append(dict(p, frame=f, leftHand=dict(relax=True), rightHand=dict(relax=True)))
        _, _, tracks = self.author(poses=poses, obstacles=[bench], layers=dict(alive=0))
        y = tracks["root_positions"][:, 1]
        self.assertGreaterEqual(y[24:37].min(), y[24]-.001)
        self.assertLess(abs(np.diff(y, n=2)).max(), .01)

    def test_sliding_onto_a_narrow_seat(self):
        seat = dict(name="rail", boxMin=[-.075, .58, -.2], boxMax=[.075, .84, .2])
        poses = []
        for f, x in ((0, .4), (12, .32), (18, .17), (24, .06), (28, 0.), (45, 0.)):
            p = sit(.94, "rail", .25)
            p["pelvis"]["position"][0] = x
            if f < 28:
                p["support"] = []
            poses.append(dict(p, frame=f, leftHand=dict(relax=True), rightHand=dict(relax=True)))
        _, _, tracks = self.author(poses=poses, obstacles=[seat], layers=dict(alive=0))
        y = tracks["root_positions"][:, 1]
        self.assertGreater(y[28], .97)
        self.assertLess(abs(np.diff(y)).max(), .025)
        self.assertLess(abs(np.diff(y, n=2)).max(), .012)

    def test_slow_rise_keeps_the_lift_until_the_hips_clear(self):
        import motion_ground
        y = np.linspace(.60, .75, 46)
        gap = np.full(len(y), np.inf)
        gap[:3] = y[:3]-.70
        rows = [dict(frame=0, support=["pelvis@seat"]), dict(frame=6), dict(frame=45)]
        height = y+motion_ground._seat_lift(rows, "pelvis@seat", gap, 1., y)
        self.assertGreaterEqual(height.min(), .699)
        self.assertGreaterEqual(np.diff(height).min(), -.001)
        self.assertAlmostEqual(height[-1], y[-1])

    def test_a_level_slide_does_not_lift_the_distant_approach(self):
        import motion_ground
        y = np.full(70, .60)
        gap = np.full(len(y), np.inf)
        gap[40:] = -.08
        rows = [dict(frame=0), dict(frame=40, support=["pelvis@seat"]), dict(frame=69, support=["pelvis@seat"])]
        lift = motion_ground._seat_lift(rows, "pelvis@seat", gap, 1., y)
        self.assertAlmostEqual(lift[:30].max(), 0.)
        self.assertGreater(lift[40], .078)
        self.assertLess(abs(np.diff(lift)).max(), .015)

    def test_motion_without_a_hand(self):
        obj = dict(name="crate", origin=[1., .6, .5], keys=[dict(frame=0, position=[1., .6, .5]), dict(frame=15, position=[1.05, .6, .5])])
        result, _, _ = self.author(**hold({}, objects=[obj]))
        self.assertTrue(result["keys"]["passed"])
        self.assertRegex(str(result["measured"]), r"crate.*frame \d+.*nearest hand.*m away")
        obj["keys"] = [dict(frame=0, degrees=0), dict(frame=15, degrees=30)]
        result, _, _ = self.author(**hold({}, objects=[obj]))
        self.assertIn("nearest hand", str(result["measured"]))

    def test_picking_up_a_book_from_a_low_seat(self):
        seat = dict(name="stool", kind="seat", boxMin=[-.19, .33, -.18], boxMax=[.19, .38, .18], soft=.02)
        pose = sit(.495, "stool", .28)
        pose.update(pelvis=dict(position=[.02, .495, 0], pitchDegrees=5),
                    spine=dict(leanDegrees=50, sideDegrees=12, twistDegrees=11),
                    shoulders=dict(left=dict(forwardDegrees=20, raiseDegrees=-8)))
        book = dict(name="book", origin=[.42, .05, .38],
                    held=[dict(joint="left-hand", startFrame=16, endFrame=43, hangs=True)])
        poses = [dict(pose, frame=f, leftHand=dict(position=[.42, y, .38], fingers="grip", palm=[0, -1, 0]))
                 for f, y in ((0, .16), (16, .06), (30, .19), (44, .24))]
        _, _, tracks = self.author(poses=poses, obstacles=[seat], objects=[book], layers=dict(alive=0))
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        self.assertGreater(tracks["root_positions"][16, 1], .54)
        self.assertLess(np.linalg.norm(palm[16]-poses[1]["leftHand"]["position"]), .01)
        _, held = solver.object_tracks([book], len(palm), solver.carried_by(tracks, test_motion_keys.SK))["book"]
        self.assertLess(np.linalg.norm(palm[16:43]-held[16:43], axis=1).max(), .02)

        # A grip above a thin cover can meet its position tolerance yet miss the solid.
        cover = dict(name="cover", object="book", boxMin=[.2, 0., .28], boxMax=[.49, .018, .49])
        book["origin"] = [.48, .052, .4]
        poses[1]["leftHand"] = dict(position=[.505, .075, .4], fingers="grip", palm=[-1, 0, 0],
                                    swivelDegrees=20, thumb=[0, 1, 0])
        result, _, tracks = self.author(poses=poses, obstacles=[seat, cover], objects=[book], layers=dict(alive=0))
        self.assertLess(result["keys"]["grasp"]["holds"][0]["closestMetres"], .005)
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        self.assertLess(np.linalg.norm(palm[16]-poses[1]["leftHand"]["position"]), .02)

    def test_hand_stays_down_through_a_sit_and_rise(self):
        pose = sit(.11, feet=.44)
        pose["support"].append("left-hand@ground")
        pose["leftHand"] = dict(position=[.39, .02, .05], palm=[0, -1, 0], fingers="open")
        stand = dict(pelvis=dict(position=[0, 1.008, .44]), leftHand=dict(relax=True), rightHand=dict(relax=True),
                     leftFoot=pose["leftFoot"], rightFoot=pose["rightFoot"], support=pose["support"][1:3])
        poses = [dict(p, frame=f) for f, p in ((0, stand), (50, pose), (80, pose), (130, stand))]
        result, _, tracks = self.author(poses=poses, layers=dict(alive=0))
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        palm = solver.points(tracks, test_motion_keys.SK, "left-hand")
        self.assertLess(np.ptp(palm[50:81], axis=0).max(), .001)
        self.assertLess(abs(low(tracks, "left-hand")[50:81]).max(), .01)
        self.assertGreater(low(tracks, "left-hand").min(), -.02)
        self.assertLess(abs(np.diff(tracks["root_positions"][:, 1], n=2)).max(), .01)

    def test_knees_and_elbows_are_supports_without_hand_or_foot_pins(self):
        pose = sit(.24, feet=-.20)
        pose["support"] = ["left-knee@ground", "right-knee@ground"]
        for side in ("left", "right"):
            pose[side+"Foot"]["pitchDegrees"] = 55
        result, _, tracks = self.author(**hold(pose))
        self.assertTrue(result["keys"]["passed"])
        for side in ("left", "right"):
            self.assertLess(abs(low(tracks, side+"-leg")).max(), .01)
        pose = sit(.18, feet=-.81)
        pose["pelvis"]["pitchDegrees"] = 90
        pose["support"] = [side+"-"+part+"@ground" for side in ("left", "right") for part in ("hand", "elbow")]
        for side in ("left", "right"):
            pose[side+"Foot"]["pitchDegrees"] = 70
            pose[side+"Hand"] = dict(position=[.3 if side == "left" else -.3, 0, .68], palm=[0, -1, 0], fingers="open")
        _, _, tracks = self.author(**hold(pose))
        for side in ("left", "right"):
            for part in ("hand", "arm"):
                self.assertLess(abs(low(tracks, side+"-"+part)).max(), .01)

    def test_idle_hand_checks_the_way_between_keys(self):
        from motion_solids import Solid
        edge = dict(name="edge", boxMin=[.16, .66, .185], boxMax=[.48, .84, .295])
        args = dict(test_motion_idle.bend(), obstacles=[edge])
        _, _, tracks = self.author(**args)
        skin = motion_skin.all_of("left-hand", tracks["global_rot_mats"], tracks["posed_joints"])
        self.assertGreaterEqual(Solid(edge).distance(skin).min(), 0.)

    def test_free_arm_hangs_beside_an_opening_drawer(self):
        poses = []
        for f, height, tilt, lean in ((0, 1., 0, 3), (48, .87, 25, 16), (80, .69, 40, 24),
                                      (92, .69, 40, 24), (140, .69, 36, 22)):
            z = {48: .01, 80: .04, 92: .04}.get(f, 0.)
            poses.append(dict(frame=f, pelvis=dict(position=[-.02, height, z], pitchDegrees=tilt),
                              spine=dict(leanDegrees=lean), leftFoot=dict(position=[.15, 0, .03]),
                              rightFoot=dict(position=[-.18, 0, .17]),
                              leftHand=dict(relax=True) if f < 80 else dict(position=[.24, .61, .26]),
                              rightHand=dict(position=[-.1, .32, .5], fingers="grip") if f >= 80 else dict(relax=True)))
        edge = dict(name="panel", boxMin=[-.47, .41, .62], boxMax=[.27, .88, .8])
        drawer = dict(name="drawer", origin=[0, .3, .66], keys=[dict(frame=92, position=[0, .3, .66]),
                                                                dict(frame=140, position=[0, .3, .42])])
        face = dict(name="front", object="drawer", boxMin=[-.43, .19, .645], boxMax=[.23, .41, .67])
        result, _, tracks = self.author(poses=poses, obstacles=[edge, face], objects=[drawer], layers=dict(alive=.6))
        xyz = tracks["posed_joints"]
        arm = xyz[:, 13]-xyz[:, 12]
        angle = np.degrees(np.arccos(-arm[:, 1]/np.linalg.norm(arm, axis=1)))
        self.assertLess(angle[80:].max(), 55.)
        self.assertFalse(any(hit["part"].startswith("left-") for hit in result["keys"]["clearance"]))

    def test_a_foot_that_is_planted_later_does_not_pull_the_hips_down_at_once(self):
        """Somebody on a narrow wall puts a foot down at frame 55. The hips may not be higher than that leg allows, and came down by 12 cm in that one frame."""
        for wide, high in ((.1, .9), (.07, .8)):
            for more in (dict(support=["left-foot@ground"]), dict(contacts=[dict(joint="left-foot", startFrame=55, endFrame=91)])):
                there = dict(position=[0, round(high+.12, 3), 0])
                foot = more.get("support", [])
                poses = [dict(frame=0, pelvis=dict(position=[0, 1.008, 0])), dict(frame=30, pelvis=there, support=["pelvis@perch"]),
                         *(dict(frame=f, pelvis=there, support=["pelvis@perch", *foot]) for f in (55, 90))]
                args = dict(frames=91, layers=dict(alive=0), poses=poses, obstacles=[dict(name="perch", boxMin=[-wide, 0, -.2], boxMax=[wide, high, .2])], contacts=more.get("contacts", []))
                _, _, tracks = self.author(**{key: value for key, value in args.items() if value})
                with self.subTest(wide=wide, by=next(iter(more))):
                    self.assertLess(np.abs(np.diff(tracks["root_positions"][:, 1], n=2)).max(), .012)

    def test_released_hands_of_somebody_on_the_floor_lie_on_it(self):
        """relax was taken for a written place, so these arms were not held up, and the take failed for hands that the engine had put 4 to 7 cm into the floor itself."""
        for said in (dict(relax=True), None):
            for pitch in (-15, 0, 15):
                feet = {side+"Foot": dict(position=[x, 0, .45]) for side, x in (("left", .13), ("right", -.13))}
                sitting = dict(support=["pelvis@ground", "left-foot@ground", "right-foot@ground"], pelvis=dict(position=[0, .2, 0], pitchDegrees=pitch), spine=dict(leanDegrees=25), **feet,
                               **({"leftHand": said, "rightHand": said} if said else {}))
                result, _, tracks = self.author(**motion_keys.prepared(dict(frames=46, poses=[dict(sitting, frame=f) for f in (0, 45)])))
                with self.subTest(said=said, pitch=pitch):
                    self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
                    self.assertGreater(min(low(tracks, side+"-hand").min() for side in ("left", "right")), -.02)
        # A hand that somebody puts too low stays there, and is told.
        low_hand = dict(sitting, rightHand=dict(position=[-.35, -.02, .1]))
        result, _, _ = self.author(**motion_keys.prepared(dict(frames=46, poses=[dict(low_hand, frame=f) for f in (0, 45)])))
        self.assertIn("The right hand is", str(result["keys"]["warnings"]))

    def test_a_shoulder_roll_keeps_its_hands_and_sets_them_down_without_a_jolt(self):
        """The hips came down to the floor by 3.6 cm, and hands and feet that are written from the hips stayed behind. The left hand rose by 2 cm in one frame, which turned its arm by 24 degrees."""
        request = json.loads((Path(motion_keys.__file__).parent/"guide/examples/combat-roll-forward.json").read_text("utf8"))["request"]
        result, data, _ = self.author(**motion_keys.prepared(request))
        keys = result["keys"]
        self.assertTrue(keys["passed"], keys["warnings"])
        self.assertLess(max(row["errorMetres"] for row in keys["targets"]), .01)
        self.assertEqual([row for row in keys["reach"] if row["maxShortfallMetres"] > .02], [])
        self.assertNotIn("left-arm", [row["part"] for row in keys["interaction"]["worst"] if row["kind"] in ("single_frame_pop", "pose_jump")])
        self.assertTrue(motion_keys.verify(data, motion_keys.prepared(request), result)["passed"])

    def test_lying_on_back_side_and_belly(self):
        for pitch, roll in ((-90, 0), (0, 90), (90, 0)):
            row = sit(.08, feet=.79 if pitch < 0 else -.79)
            row.pop("leftHand")
            row.pop("rightHand")
            row["pelvis"].update(pitchDegrees=pitch, rollDegrees=roll)
            if roll:
                row.update(leftFoot=dict(position=[-.76, 0, .17]), rightFoot=dict(position=[-.76, .24, .17]),
                           support=["pelvis@ground"])
            result, _, tracks = self.author(**hold(row))
            self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
            self.assertIn("lies on ground", result["keys"]["body"][0]["body"])
            bottom = np.minimum.reduce([low(tracks, p) for p in ("torso", "left-arm", "right-arm", "left-leg", "right-leg")])
            self.assertLess(abs(bottom).max(), .01)

    def test_whole_skin_and_duration(self):
        import motion_readback
        from test_motion_readback import body
        tracks = body(10)
        xyz = tracks["posed_joints"]
        # Translate a standing skeleton a little below its measured sole.
        y = min(low(tracks, side+"-foot").min() for side in ("left", "right"))
        xyz[:3, :, 1] -= y+.03
        self.assertEqual(motion_readback.grounded(tracks, test_motion_keys.SK)[0], [])
        xyz[3, :, 1] -= y+.03
        words = motion_readback.grounded(tracks, test_motion_keys.SK)[0]
        self.assertIn("frames 0 to 3", words[0])
        self.assertFalse(words[0].endswith(motion_readback.FAILS))
        self.assertTrue(motion_readback.grounded(tracks, test_motion_keys.SK, scale=1.5)[0][0].endswith(motion_readback.FAILS))
        self.assertEqual(motion_readback.grounded(tracks, test_motion_keys.SK, scale=.6)[0], [])
        xyz[8, :, 1] -= y+.045
        words = motion_readback.grounded(tracks, test_motion_keys.SK)[0]
        self.assertIn("frames 8 to 8", words[0])
        self.assertTrue(words[0].endswith(motion_readback.FAILS))
        # Who edits a clip hears what it brought along, and fails only for what the edit adds. Generated clips often have their feet in the floor.
        brought = dict(tracks, posed_joints=xyz.copy())
        words = motion_readback.grounded(tracks, test_motion_keys.SK, before=brought)[0]
        self.assertIn("frames 8 to 8", words[0])
        self.assertFalse(any(text.endswith(motion_readback.FAILS) for text in words))
        xyz[6, :, 1] -= y+.06
        words = motion_readback.grounded(tracks, test_motion_keys.SK, before=brought)[0]
        self.assertIn("frames 6 to 6", words[0])
        self.assertTrue(words[0].endswith(motion_readback.FAILS))

    def test_pass_with_a_low_score(self):
        from pathlib import Path
        from types import SimpleNamespace
        import motion_summary
        interaction = dict(scoreV2=48, scoresV2=dict(joints=17, flow=61, grip=None))
        status = dict(state="done", id="123456", result=dict(keys=dict(rules=64, passed=True, interaction=interaction)))
        verdict = motion_summary.answer(status, SimpleNamespace(ids=[], folder=Path("nowhere")))["verdict"]
        self.assertEqual(verdict, "Geometry passed (FINAL 123456). Interaction scored 48/100. The lowest mark was joints at 17/100.")

    def test_high_and_low_with_a_raised_floor_and_scale(self):
        for h in (.14, .24):
            args = hold(sit(h), characterScale=1.2, groundMetres=.35)
            for row in args["poses"]:
                for key in ("pelvis", *motion_keys.LIMBS):
                    x, y, z = row[key]["position"]
                    row[key] = dict(row[key], position=[1.2*x, .35+1.2*y, 1.2*z])
            _, _, tracks = self.author(**args)
            self.assertLess(abs(low(tracks, "left-leg")*1.2-.35).max(), .01)


if __name__ == "__main__":
    unittest.main()
