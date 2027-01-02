"""Automatic approaches, measured from the delivered skeleton."""
from copy import deepcopy

import numpy as np

import motion_keys
import motion_keys_solve as solver
import motion_rules
from test_motion_keys import KeyTests, SK


def box(name, low, high):
    return dict(name=name, boxMin=low, boxMax=high)


def scene(point, frame, side, *obstacles):
    hand = side+"Hand"
    poses = [dict(frame=0, way="auto", rightHand=dict(relax=True), leftHand=dict(relax=True)),
             dict(frame=frame, **{hand: dict(position=point)}),
             dict(frame=frame+30, **{hand: dict(relax=True)})]
    return dict(poses=poses, **(dict(obstacles=list(obstacles)) if obstacles else {}))


def scenes():
    for side, sign in (("left", 1), ("right", -1)):
        x = sign*.17
        yield "round", scene([x, .94, 3.64], 188, side,
                             box("screen", [-1.3+.26*sign, 0, 1.25], [1.3+.26*sign, 1.62, 2.31]),
                             box("rack", [-.73, .77, 3.5], [.73, .83, 4.21]))
        yield "low", scene([x, .09 if sign > 0 else .27, 2.55], 126, side)
        yield "short", scene([x, .12, 2.55], 57, side)
        width = .29+.02*sign
        yield "gap", scene([x, .93, 3.37], 176, side,
                           box("port", [-2.4, 0, .82], [-width, 2., 2.2]),
                           box("starboard", [width, 0, .82], [2.4, 2., 2.2]))
        yield "wall", scene([sign*.72, .91, 4.1], 168, side,
                            box("wall", [min(sign*.24, sign*1.27), 0, .67], [max(sign*.24, sign*1.27), 1.75, 3.13]))
        counter = box("counter", [-2.45, 0, .48], [2.45, .8, 1.1])
        a = scene([sign*1.56, .9, .61], 182, side, counter)
        a["poses"][1:1] = [dict(frame=48, **{side+"Hand": dict(position=[x, .9, .61])}),
                            dict(frame=78, **{side+"Hand": dict(relax=True)})]
        yield "along", a
        a = scene([x, .88, -1.79], 220, side)
        a["poses"].insert(1, dict(frame=39, **{side+"Hand": dict(position=[x, .93, .49])}))
        a["contacts"] = [dict(joint=side+"-hand", startFrame=39, endFrame=88)]
        yield "hold", a
        yield "edge", scene([x, .23, 2.2], 123, side, box("ledge", [-1, .61, 2.12], [1, .99, 2.74]))
        a = scene([x, .89, .54], 40, side)
        a["objects"] = [dict(name="flask", origin=[x, .8, .12], held=[dict(joint=side+"-hand", startFrame=0, endFrame=66)])]
        yield "busy", a


def palms(tracks):
    return np.stack([tracks["posed_joints"][:, j]+tracks["global_rot_mats"][:, j] @ solver.SIDES[side]["palm"]
                     for side, j in (("left", 14), ("right", 42))], axis=1)


def successive(side, frame, x, z, pause=0, third=None, obstacle=None):
    hand = side+"Hand"
    args = scene([x, .94, z], frame, side)
    poses = args["poses"]
    poses.insert(1, dict(frame=36, **{hand: dict(position=[.16 if side == "left" else -.16, .94, .5])}))
    if pause:
        poses.insert(2, dict(frame=36+pause, **{hand: dict(relax=True)}))
    if third:
        x, z, frame = third
        poses.insert(-1, dict(frame=frame, **{hand: dict(position=[x, .94, z])}))
    poses[-1]["frame"] = frame+32
    if obstacle:
        args["obstacles"] = [obstacle]
    return args


class SuccessiveTests(KeyTests):
    def test_two_and_three_work_sites(self):
        desk = box("desk", [-3, .71, .43], [3, .8, 1.2])
        for args in (
                successive("right", 119, -.16, 2.2),
                successive("left", 128, .16, 2.5, third=(0., 4.3, 222)),
                successive("right", 105, -.16, 2.2),
                successive("left", 175, .16, 2.2, third=(.16, 4.2, 320)),
                successive("right", 108, -.16, 1.3, 18),
                successive("left", 134, .16, -1.65),
                successive("right", 207, -.16, -1.5, third=(1., -2.2, 310)),
                successive("left", 136, 1.86, .5, 20, obstacle=desk),
                successive("right", 185, -2.16, .5, 20, (-.46, .5, 315), desk),
                successive("right", 225, -.16, 3.5, 18, obstacle=box("post", [-.5, 0, 1.25], [.7, 1.55, 2])),
                successive("left", 167, .16, 3.3, obstacle=box("post", [-.4, 0, 1.25], [.4, 1.55, 2])),
                successive("right", 116, -1.86, .5, third=(-3.56, .5, 210))):
            with self.subTest(target=args["poses"][-2]):
                result, _, tracks = self.author(**args, draft=True)
                rows = result["keys"]["ways"]
                self.assertTrue(all(row["done"] for row in rows), rows)
                when = {r["delayedFrom"]: r["startFrame"] for r in rows if "delayedFrom" in r}
                hands = palms(tracks)
                for pose in args["poses"]:
                    for k, hand in enumerate(("leftHand", "rightHand")):
                        if "position" in pose.get(hand, {}):
                            f = pose["frame"]
                            self.assertLess(np.linalg.norm(hands[when.get(f, f), k]-pose[hand]["position"]), .05)
                            self.assertLess(np.linalg.norm(hands[f, k]-pose[hand]["position"]), .06)
                path = tracks["root_positions"][:, [0, 2]]
                self.assertLessEqual(30*np.linalg.norm(np.diff(path, axis=0), axis=1).max(), 1.6)
                self.assertLess(30*np.linalg.norm(np.diff(hands, axis=0), axis=2).max(), 2.8)

    def test_pickup_and_release_move_together_and_replay(self):
        args = successive("right", 90, -.16, 2.2)
        args["poses"][1]["frame"] = 25
        args["objects"] = [dict(name="cup", origin=[-.16, .94, 2.2],
                                held=[dict(joint="right-hand", startFrame=90, endFrame=106)])]
        original = deepcopy(args)
        filled, rows = motion_keys.chosen(args)
        self.assertEqual(args, original)
        self.assertEqual(filled["objects"][0]["held"][0], dict(joint="right-hand", startFrame=99, endFrame=115))
        self.assertEqual(rows[-1]["why"], "They need 0.3 s more: the cup is taken at frame 99 instead of 90. Write frame 99 or later to have it as planned.")
        result, data, tracks = self.author(**args)
        self.assertLess(np.linalg.norm(palms(tracks)[99, 1]-args["objects"][0]["origin"]), .05)
        motion_keys.verify(data, args, result)

    def test_whoever_reads_the_take_again_has_its_own_times(self):
        import json
        from unittest.mock import patch
        import engine
        import motion_around
        import motion_take
        import plugin
        from test_motion_way_walk import drawer
        cup = successive("right", 90, -.16, 2.2)
        cup["poses"][1]["frame"] = 25
        cup["objects"] = [dict(name="cup", origin=[-.16, .94, 2.2], held=[dict(joint="right-hand", startFrame=90, endFrame=106)])]
        for args, name, said in ((cup, "cup", "the cup is taken at frame 99 instead of 90"), (drawer(18), "drawer", "waits from frame 10 to frame 18")):
            with self.subTest(name), patch.object(plugin, "HOME", self.home), patch.object(engine, "HOME", self.home):
                job = self.home/"jobs"/(("a" if name == "cup" else "b")*32)
                job.mkdir(parents=True)
                args = motion_keys.prepared(deepcopy(args))
                report = motion_keys.keyframe(job, args, lambda stage: None)
                # What was changed in the author's times comes before everything else.
                self.assertIn(said, report["measured"][0])
                plugin.save(job/"request.json", dict(name="motion_keyframe", args=args))
                plugin.save(job/"edit.json", report)
                self.assertEqual(json.loads((job/"request.json").read_text("utf8"))["args"], args)
                stage = motion_around.of_source(f"jobs/{job.name}/motion.npz", engine.arrays(job/"motion.npz"))
                saved = motion_take.load(job/"motion.npz", folder=job, args=args, result=report)
                thing, = (row for row in saved["things"] if row["name"] == name)
                np.testing.assert_allclose(stage.moving[name][1], thing["at"], atol=1e-4)
                if name == "cup":
                    self.assertEqual([hold[2:4] for hold in stage.holds()], [(99, 115)])
                    self.assertEqual([(hold["startFrame"], hold["endFrame"]) for hold in thing["held"]], [(99, 115)])

    def test_the_program_that_answers_stays_small(self):
        import subprocess
        import sys
        from pathlib import Path
        code = ("import sys; from motion_own_times import as_solved; hand = dict(position=[0, 1, .5]); "
                "args = dict(poses=[dict(frame=0), dict(frame=90, rightHand=hand), dict(frame=120, rightHand=dict(relax=True))], objects=[dict(name='cup', origin=[0, 1, .5], held=[dict(joint='right-hand', startFrame=90, endFrame=100)])]); "
                "row = dict(part='right-hand', startFrame=99, endFrame=100, delayedFrom=90); "
                "moved = as_solved(args, dict(rules=64, ways=[row])); assert moved['objects'][0]['held'][0]['startFrame'] == 99, moved; raise SystemExit('numpy' in sys.modules)")
        self.assertEqual(subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(motion_keys.__file__).parent).returncode, 0)

    def test_a_jar_that_stands_there_puts_nothing_in_the_way(self):
        args = successive("right", 102, -.16, 2.2)
        args["objects"] = [dict(name="jar", origin=[1, .8, 2], keys=[dict(frame=0, position=[1, .8, 2])])]
        self.assertIn("delayedFrom", str(motion_keys.chosen(args)[1]))
        args["objects"][0]["keys"].append(dict(frame=102, position=[1, .9, 2]))
        self.assertNotIn("delayedFrom", str(motion_keys.chosen(args)[1]))

    def test_a_drawing_goes_on_the_same_times(self):
        """The same request is sent once more with between, and its text has no frames."""
        from test_motion_way_walk import drawer
        for args in (successive("right", 102, -.16, 2.2), drawer(18)):
            want = motion_keys.chosen(deepcopy(args))[0]
            for spec in (dict(text="They take it."), dict(trunk=True), dict(source="jobs/a/drawing-1.npz")):
                got = motion_keys.chosen(dict(deepcopy(args), between=spec))[0]
                self.assertEqual([p["frame"] for p in got["poses"]], [p["frame"] for p in want["poses"]])
                self.assertEqual(got.get("objects"), want.get("objects"))
            parts = [dict(frame=0, text="They go there."), dict(frame=60, text="They take it.")]
            self.assertNotEqual(motion_keys.chosen(dict(deepcopy(args), between=dict(text=parts)))[0], dict(want, between=dict(text=parts)))

    def test_fixed_timing_and_too_little_time(self):
        for frame, more in ((70, {}), (102, dict(tempo=dict(bpm=120))), (102, dict(frames=103))):
            args = successive("right", frame, -.16, 2.2)
            args.update(more)
            if "frames" in args:
                args["poses"].pop()
            filled, rows = motion_keys.chosen(args)
            self.assertFalse(rows[-1]["done"])
            self.assertIn("They need 2.47 s", rows[-1]["why"])
            self.assertFalse(any(p.get("move") for p in filled["poses"]))
        with motion_rules.by(63):
            old = successive("right", 105, -.16, 2.2)
            self.assertNotIn("delayedFrom", str(motion_keys.chosen(old)))

    def test_overlap_is_measured_from_the_last_footfall(self):
        for frame in (119, 175):
            args = successive("right", frame, -.16, 2.2)
            filled, rows = motion_keys.chosen(args)
            stepped, notes, _ = motion_keys.walked(filled, None, motion_keys.length(filled))
            self.assertFalse(notes)
            walk = rows[-1]["walk"]
            if frame == 175:
                self.assertNotIn("overlap", walk)
                continue
            gait, = stepped["gait"]
            land = gait["falls"][-1][1]
            self.assertLessEqual(walk["overlap"], 10)
            at = {p["frame"]: p for p in stepped["poses"]}
            self.assertTrue(at[land-10]["rightHand"]["swings"])
            self.assertEqual(at[land-4]["spine"]["leanDegrees"], 0)
            self.assertNotIn("leanDegrees", at[gait["endFrame"]]["spine"])

    def test_side_step_with_one_hand_still_in_contact(self):
        for k, side, other, sign in ((1, "right", "left", 1), (0, "left", "right", -1)):
            fixed, new = [-.16*sign, .94, .46], [.79*sign, .94, .46]
            args = dict(poses=[dict(frame=0, way="auto"), dict(frame=38, **{side+"Hand": dict(position=fixed)}),
                               dict(frame=90, **{other+"Hand": dict(position=new)}),
                               dict(frame=126, leftHand=dict(relax=True), rightHand=dict(relax=True))],
                        contacts=[dict(joint=side+"-hand", startFrame=38, endFrame=96)])
            _, _, tracks = self.author(**args, draft=True)
            hands = palms(tracks)
            self.assertLess(np.linalg.norm(hands[38:96, k]-fixed, axis=1).max(), .025)
            self.assertLess(np.linalg.norm(hands[90, 1-k]-new), .025)

    def test_head_under_a_deep_ledge(self):
        for height, depth in ((.15, .16), (.25, .22), (.32, .18)):
            args = scene([-.16, height, 2.2], 128, "right", box("ledge", [-1, .65, 2.2-depth], [1, 1.14, 2.7]))
            _, _, tracks = self.author(**args, draft=True)
            self.assertLess(np.linalg.norm(palms(tracks)[128, 1]-[-.16, height, 2.2]), .05)
            self.assertFalse([r for r in motion_keys.overlaps(args, tracks, SK) if r["part"] == "head"])


class ArrivalTests(KeyTests):
    def test_one_hand_already_carrying_something(self):
        for side in ("left", "right"):
            a = scene([0., 0., 0.], 54, side)
            a["poses"][1][side+"Hand"].update(space="notebook", fingers="grip")
            hold = dict(joint=side+"-hand", startFrame=2, endFrame=76)
            a["objects"] = [dict(name="cup", origin=[.2, .76, .11], held=[hold]),
                            dict(name="notebook", origin=[.03, .96, .55])]
            _, rows = motion_keys.chosen(a)
            self.assertIn(f"At frame 54 the {side} hand still holds 'cup'. Put it down first or carry it with the other hand.", rows[0]["why"])
            hold["endFrame"] = 54
            self.assertNotIn("still holds", str(motion_keys.chosen(a)[1]))

    def test_turn_and_walk_along_a_long_counter(self):
        counter = box("counter", [-3.9, .64, .48], [1.2, .8, 1.08])
        a = scene([-3.37, .9, .61], 264, "right", counter)
        a["poses"][1:1] = [dict(frame=48, rightHand=dict(position=[-.17, .9, .61])),
                            dict(frame=78, rightHand=dict(relax=True))]
        filled, _ = motion_keys.chosen(a)
        stepped, notes, _ = motion_keys.walked(filled, None, 295)
        self.assertFalse(notes)
        before, walk, after = stepped["gait"]
        self.assertLessEqual(sum(len(g["falls"]) for g in (before, walk, after)), 12)
        self.assertLess(max(walk["heading"]), -50.)
        landings = [walk["feet"][foot][frame-walk["startFrame"]] for foot, frame in walk["falls"]]
        stride = np.linalg.norm(np.diff(np.array(landings[:-1])[:, [0, 2]], axis=0), axis=1)
        self.assertTrue(.5 <= stride.mean() <= .7, stride)

    def test_tight_passage(self):
        for width in (.48, .50, .55):
            with self.subTest(width=width):
                a = scene([.16, .87, 3.08], 245, "left",
                          box("left", [width/2, 0, .81], [2.8, 1.82, 1.94]),
                          box("right", [-2.8, 0, .81], [-width/2, 1.82, 1.94]))
                _, rows = motion_keys.chosen(a)
                self.assertTrue(rows[0]["done"], rows)
                _, _, tracks = self.author(**a, draft=True)
                self.assertLess(abs(tracks["root_positions"][:, 0]).max(), .08)
                self.assertGreater(tracks["root_positions"][-1, 2], 2.4)
                self.assertEqual(abs(tracks["global_rot_mats"][:, 0, 0, 2]).max() > .9, width < .50)
                self.assertFalse(motion_keys.overlaps(a, tracks, SK))

    def test_no_time_after_release(self):
        for side in ("right", "left"):
            a = scene([0., .88, -1.46], 113, side)
            a["poses"].insert(1, dict(frame=41, **{side+"Hand": dict(position=[0., .92, .49])}))
            a["contacts"] = [dict(joint=side+"-hand", startFrame=41, endFrame=106)]
            filled, rows = motion_keys.chosen(a)
            self.assertFalse(rows[-1]["done"])
            self.assertIn("106", rows[-1]["why"])
            self.assertFalse(any("move" in p for p in filled["poses"] if p["frame"] >= 41))

    def test_automatic_approaches(self):
        for kind, args in scenes():
            target = args["poses"][-2]
            i = int("rightHand" in target)
            hand = ("leftHand", "rightHand")[i]
            with self.subTest(kind=kind, hand=hand):
                filled, rows = motion_keys.chosen(args)
                if kind == "busy":
                    self.assertIn("still holds 'flask'", rows[0]["why"])
                    continue
                if kind == "short":
                    self.assertFalse(rows[0]["done"])
                    self.assertIn("more", rows[0]["why"])
                    continue
                self.assertTrue(all(row["done"] for row in rows), rows)
                poses = filled["poses"]
                moves = [k for k, p in enumerate(poses) if p.get("move")]
                start, end = poses[moves[0]]["frame"], poses[moves[-1]+1]["frame"]
                _, _, tracks = self.author(**args, draft=True)
                rot = tracks["global_rot_mats"]
                xyz, hands = tracks["posed_joints"], palms(tracks)
                f, goal = target["frame"], target[hand]["position"]
                way = xyz[start:end+1, 0][:, [0, 2]]
                steps = np.linalg.norm(np.diff(way, axis=0), axis=1)
                direction = (goal-xyz[f, 0])[[0, 2]]
                facing = rot[f, 0, [0, 2], 2]
                self.assertGreater(facing @ direction, np.cos(np.radians(30))*np.linalg.norm(direction)*np.linalg.norm(facing))
                self.assertLess(np.linalg.norm(hands[f, i]-goal), .05)
                if kind == "gap":
                    self.assertLess(steps.sum(), 3.)
                if kind == "along":
                    self.assertGreater(np.abs(rot[start:end, 0, 0, 2]).max(), .9)
                if kind == "hold":
                    error = hands[39:88, i]-args["poses"][1][hand]["position"]
                    self.assertLess(np.linalg.norm(error, axis=1).max(), .025)
                    yaw = np.degrees(np.arctan2(rot[:, :, 0, 2], rot[:, :, 2, 2]))
                    self.assertLess(np.abs((yaw[:, [69, 74]]-yaw[:, :1]+180) % 360-180).max(), 46.)
                if kind in ("edge", "wall"):
                    obj = args["obstacles"][0]
                    points = xyz[:, 6] if kind == "edge" else hands[:end]
                    gap = np.maximum(obj["boxMin"]-points, points-obj["boxMax"]).max(axis=-1)
                    self.assertGreater(gap.min(), .09 if kind == "edge" else .035)
                self.assertLess(30*steps.max(), 1.62)
                self.assertGreater(rot[start:end+1, 3, 1, 1].min(), np.cos(np.radians(10)))
                self.assertLess(np.linalg.norm(np.diff(hands, axis=0), axis=2).max()*30, 2.5)
                if kind == "low":
                    self.assertTrue(2.8 <= (end-start)/30 <= 5.1)
                    self.assertGreater(np.ptp(hands[20:end-10, i, 2]-xyz[20:end-10, 0, 2]), .15)
