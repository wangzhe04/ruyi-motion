"""Numerical regressions for edits across scenes, fitted performances and takes."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from motion_cast_join import Joined, Part


class MotionMath(unittest.TestCase):
    def test_prop_fade(self):
        def part(degrees):
            track = Rotation.from_euler("y", degrees[:, None], degrees=True).as_matrix(), np.zeros((33, 3))
            return SimpleNamespace(n=33, things=dict(bar=track), rows=dict(bar=dict(origin=[0, 0, 0])), scene=dict(obstacles=[]), holds=lambda _: ())

        stage = SimpleNamespace(parts=[part(np.zeros(33)), part(np.arange(33)+165.5)], starts=[0, 2],
                                n=35, windows=[(0, 17), (17, 35)], props=[], boxes=[], actors={})
        Joined.carry_things(stage, None)
        r, _ = stage.props[0]["track"]
        steps = Rotation.from_matrix(r[:-1].transpose(0, 2, 1) @ r[1:]).magnitude()
        self.assertAlmostEqual(np.degrees(steps.max()), 9.58, places=2)

    def test_prop_loop(self):
        part = SimpleNamespace(name="dance", repeat=2)
        p = np.zeros((13, 3))
        for degrees in (120, 360):
            r = Rotation.from_euler("y", np.linspace(0, degrees, 13)[:, None], degrees=True).as_matrix()
            stage = SimpleNamespace(props=[dict(name="bar", track=(r, p))])
            with self.subTest(loop=degrees):
                self.assertEqual(bool(Joined.open_things(stage, p[0])), degrees == 120)
            with self.subTest(repeat=degrees):
                repeated = Part.lapped(part, (r[:, None], p), p[0], "bar")[0][:, 0]
                self.assertEqual(len(repeated), 25)
                if degrees == 120:
                    steps = Rotation.from_matrix(repeated[:-1].transpose(0, 2, 1) @ repeated[1:]).magnitude()
                    self.assertLess(np.degrees(steps.max()), 11.)
                else:
                    np.testing.assert_array_equal(repeated[:12], r[:12])

    def test_repeated_scene_handoffs(self):
        part = Part.__new__(Part)
        part.first, part.last, part.lap, part.repeat, part.speed, part.n = 0, 11, 10, 2, .5, 41
        part.step = part.speed
        hands = [dict(joint=hand, startFrame=a, endFrame=b) for hand, a, b in
                 (("a.left-hand", 0, 5), ("b.right-hand", 5, 11))]
        track = np.tile(np.eye(3), (41, 1, 1)), np.zeros((41, 3))
        part.things, part.rows = dict(cup=track), dict(cup=dict(origin=[0, 0, 0], held=hands))
        part.scene = dict(obstacles=[], frames=11)
        stage = SimpleNamespace(parts=[part], starts=[0], n=41, windows=[(0, 41)], props=[], boxes=[], actors={}, frame=lambda _: track)
        Joined.carry_things(stage, None)
        self.assertEqual([(h["joint"], h["startFrame"], h["endFrame"]) for h in stage.props[0]["held"]],
                         [("a.left-hand", 0, 10), ("b.right-hand", 10, 20), ("a.left-hand", 20, 30),
                          ("b.right-hand", 30, 40), ("a.left-hand", 40, 41)])

    def test_fit_height(self):
        import motion_fit
        from unittest.mock import patch

        for preset, size, ground, expected in (("seated", 1, 0, .55), ("crouch", 1, 0, .62),
                                               ("stand", 1.25, 0, 1.25), ("stand", 1, .25, 1.25)):
            args = dict(poses=[dict(frame=0, pose=dict(preset=preset))], characterScale=size, groundMetres=ground)
            with self.subTest(preset=preset, size=size):
                out = motion_fit.moved(args, [2, 0, 0], 0)
                self.assertEqual(out["poses"][0]["pelvis"]["position"], [2., expected, 0.])
        args["poses"][0]["pose"] = dict(source="pose")
        with patch("motion_keys_solve.read_poses", return_value={0: (None, [0., .7, 0.], None)}):
            self.assertEqual(motion_fit.moved(args, [2, 0, 0], 0)["poses"][0]["pelvis"]["position"][1], .7)

    def test_handoff(self):
        from motion_fit_solve import retimed
        from motion_keys import validate

        def path(length):
            xyz = np.zeros((21, 5, 3))
            xyz[:, :, 0] = np.linspace(0., length, 21)[:, None]
            return SimpleNamespace(names="Hips LeftHand RightHand LeftFoot RightFoot".split(), xyz=xyz)

        holds = [dict(joint="left-hand", startFrame=0, endFrame=10), dict(joint="right-hand", startFrame=10, endFrame=21)]
        args = dict(frames=21, poses=[dict(frame=0), dict(frame=20)], contacts=[dict(h, joint="left-foot") for h in holds],
                    objects=[dict(name="cup", origin=[0., 1., 0.], held=holds)])
        for length, boundary, end in ((1., 10, 21), (.5, 8, 18), (2., 14, 28)):
            out, _ = retimed(args, path(1), path(length))
            for rows in (out["objects"][0]["held"], out["contacts"]):
                with self.subTest(length=length, joint=rows[0]["joint"]):
                    self.assertEqual([(r["startFrame"], r["endFrame"]) for r in rows], [(0, boundary), (boundary, end)])
            with self.subTest(validate=length):
                validate(out)
        # A two-frame throw or a hold cannot be squeezed into one frame.
        for thing in (dict(held=[dict(holds[0], startFrame=8), holds[1]]),
                      dict(held=[dict(holds[0], endFrame=3), dict(holds[1], startFrame=5)],
                           flights=[dict(startFrame=3, endFrame=5)])):
            request = dict(args, objects=[dict(name="cup", origin=[0., 1., 0.], **thing)])
            validate(request)
            with self.subTest(thing=thing):
                self.assertEqual(retimed(request, path(1), path(.5)), (request, {}))

    def test_late_keys(self):
        from motion_keys_solve import object_tracks
        from motion_throw import home_of

        cup = dict(name="cup", origin=[0, 1, 0], held=[dict(joint="left-hand", startFrame=5, endFrame=10)],
                   keys=[dict(frame=20, position=[1, 1, 0], degrees=90)])
        hand = np.tile(np.eye(3), (21, 1, 1)), np.tile([0., 1., 0.], (21, 1))
        r, p = object_tracks([cup], 21, lambda _: hand)["cup"]
        with self.subTest(channel="position"):
            np.testing.assert_allclose(p[[0, 5, 9, 14, 20], 0], [0, 0, 0, 575/1331, 1])
        with self.subTest(channel="angle"):
            np.testing.assert_allclose(np.degrees(Rotation.from_matrix(r[[0, 5, 9, 20]]).magnitude()), [0, 0, 0, 90])
        np.testing.assert_array_equal(home_of(cup), cup["origin"])
        explicit = dict(cup, keys=[dict(frame=0, position=cup["origin"], degrees=0), *cup["keys"]])
        for a, b in zip((r, p), object_tracks([explicit], 21, lambda _: hand)["cup"]):
            self.assertEqual(a.tobytes(), b.tobytes())
        split = dict(cup, keys=[dict(frame=12, degrees=90), dict(frame=20, position=[1, 1, 0])])
        turned, moved = object_tracks([split], 21, lambda _: hand)["cup"]
        np.testing.assert_array_equal(moved, p)
        np.testing.assert_allclose(turned[12], r[20], atol=1e-12)

    def test_bent_rail_and_turns_in_report(self):
        from motion_drive import expand, opening
        from motion_keys_solve import object_tracks

        path = [[0, 0, 0], [1, 0, 0], [1, 0, 2]]
        for at, mechanism in ((3.125, dict(kind="slider", path=path)), (-270, {}), (720, {})):
            row, = expand([dict(name="part", mechanism=mechanism, drive=dict(at=at))], [], [], 5)["objects"]
            r, p = object_tracks([row], 5)["part"]
            with self.subTest(at=at):
                np.testing.assert_allclose(opening(row, p, r), abs(at))

    def test_continue_drive(self):
        import motion_drive
        from motion_continue import _opening
        from motion_keys_solve import object_report

        path = [[0, 0, 0], [1, 0, 0], [1, 0, 2]]
        for at, mechanism in [(a, {}) for a in (90, 210, 270, -270, 360, 720)] + [
                (3, dict(kind="slider")), (1.01, dict(kind="slider", limit=8)), (1.137, dict(kind="slider", path=path))]:
            with self.subTest(at=at):
                source = dict(name="door", origin=[1., .2, 1.], mechanism=mechanism, drive=dict(at=at))
                row = motion_drive.expand([source], [], [], 5)["objects"][0]
                state = object_report([row], 5)["objects"][0]
                value = _opening(row, state, 3)
                self.assertAlmostEqual(value, abs(at))
                again = dict(row, drive=dict(at=value))
                del again["keys"]
                rebuilt = motion_drive.expand([again], [], [], 5)["objects"][0]
                self.assertEqual(rebuilt["keys"], row["keys"])

    def test_continue_default_origin(self):
        import json
        from pathlib import Path
        import tempfile
        import motion_drive
        from motion_continue import _things
        from motion_keys_solve import object_report

        named = dict(objects=[dict(name="rail", mechanism=dict(kind="slider"), drive=dict(at=3))])
        plain = motion_drive.expand(named["objects"], [], [], 5)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/"objects.json").write_text(json.dumps(object_report(plain["objects"], 5)), "utf8")
            out = _things({}, named, plain, Path(folder), 3)
            self.assertEqual(out["objects"], named["objects"])

    def test_continue_between_hinge_keys(self):
        from motion_continue import _opening
        from motion_keys_solve import object_report

        # A kit hinge can also have ordinary, sparse keys. The saved pose decides where it is between them.
        row = dict(name="door", mechanism=dict(opens=-1), keys=[dict(frame=0, degrees=0), dict(frame=10, degrees=-90)])
        state = object_report([row], 11)["objects"][0]
        self.assertEqual(_opening(row, state, 5), 45.)

    def test_composed_scale(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import compose
        import motion_cast_files
        import motion_perform
        import motion_glb
        import motion_take

        with tempfile.TemporaryDirectory() as folder, patch("plugin.HOME", Path(folder)):
            jobs = Path(folder)/"jobs"
            first = jobs/"first"
            first.mkdir(parents=True)
            (first/"request.json").write_text(json.dumps(dict(name="motion_keyframe", args=dict(characterScale=1.25))), "utf8")
            r = np.tile(np.eye(3), (31, 77, 1, 1))
            p = np.tile([2., .8, 0.], (31, 1))
            p[:, 2] = np.linspace(0., 3.6, len(p))
            np.savez(first/"motion.npz", local_rot_mats=r, root_positions=p)
            for source, name in (("first", "second"), ("second", "third")):
                job = jobs/name
                job.mkdir()
                args = dict(clips=[dict(source=f"jobs/{source}/motion.npz")], unreal=False, blender=False)
                (job/"request.json").write_text(json.dumps(dict(name="motion_compose", args=args)), "utf8")
                result = compose.compose(job, args, lambda _: None)
                take = motion_take.load(job/"motion.npz", folder=job, args=args, result=result)
                xyz = motion_glb.places(motion_glb.build(take), [0, 30])[0]
                with self.subTest(job=name):
                    np.testing.assert_allclose(xyz[:, 0], [[2.5, 1., 0.], [2.5, 1., 4.5]], atol=1e-6)
                    self.assertEqual(take["bodies"][0]["size"], 1.25)
                    self.assertFalse((job/"objects.json").exists())
                    self.assertEqual(motion_cast_files.context(f"jobs/{name}/motion.npz"), dict(characterScale=1.25))
            play = jobs/"play"
            play.mkdir()
            played = motion_perform.perform(play, dict(source="jobs/third/motion.npz", style=dict(proud=.2)), lambda _: None)
            self.assertEqual(played.get("characterScale", 1.), 1.25)
            (first/"request.json").write_text(json.dumps(dict(name="motion_keyframe", args={})), "utf8")
            args["clips"].append(dict(source="jobs/first/motion.npz"))
            mixed_job = jobs/"mixed"
            mixed_job.mkdir()
            chains = dict(chains=[dict(name="braid", kind="hair")], characterScale=1., groundMetres=0.)
            (first/"chains.json").write_text(json.dumps(dict(made=chains)), "utf8")
            mixed = compose.compose(mixed_job, args, lambda _: None)
            self.assertEqual(mixed["characterScale"], 1.25)
            self.assertTrue(any("different sizes" in item for item in mixed["warnings"]))
            self.assertTrue(any("loose parts" in item for item in mixed["warnings"]))
            self.assertFalse((mixed_job/"chains.json").exists())

    def test_off_grid_pose_and_hand(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import compose
        import motion_around

        with tempfile.TemporaryDirectory() as folder, patch("plugin.HOME", Path(folder)):
            job = Path(folder)
            source = job/"jobs"/"turn"
            source.mkdir(parents=True)
            args = dict(poses=[dict(frame=0), dict(frame=3, name="reach")])
            (source/"request.json").write_text(json.dumps(dict(name="motion_keyframe", args=args)), "utf8")
            hands = [dict(joint="left-hand", startFrame=29, endFrame=30)]
            (source/"edit.json").write_text(json.dumps(dict(hands=hands)), "utf8")
            np.savez(source/"motion.npz", local_rot_mats=np.tile(np.eye(3), (30, 22, 1, 1)), root_positions=np.zeros((30, 3)))
            clip = dict(source="jobs/turn/motion.npz", speed=2)
            result = compose.compose(job, dict(clips=[clip], unreal=False, blender=False), lambda _: None)
            self.assertEqual(result.get("hands", []), [dict(joint="left-hand", startFrame=14, endFrame=15)])
            self.assertEqual(motion_around.joined(job/"edit.json", 15)[0][-1], dict(frame=1, name="reach"))

    def test_saved_speed_length(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import compose

        with tempfile.TemporaryDirectory() as folder, patch("plugin.HOME", Path(folder)):
            job = Path(folder)
            (job/"inbox").mkdir()
            p = np.arange(31)[:, None]*[0., 0., .04]
            np.savez(job/"inbox/test.npz", local_rot_mats=np.tile(np.eye(3), (31, 22, 1, 1)), root_positions=p)
            clip = dict(source="inbox/test.npz", sourceFps=15, speed=.25)
            for options, count in ((dict(expectedFrames=245), 245), ({}, 241)):
                report = compose.compose(job, dict(clips=[clip], unreal=False, blender=False, **options), lambda _: None)
                self.assertEqual(report["frames"], count)
                with np.load(job/"motion.npz") as data:
                    np.testing.assert_allclose(data["root_positions"][:, 2], np.linspace(0, 1.2, count), atol=1e-7)
            # A saved blend can be longer than the new first clip.
            clips = [dict(clip, endFrame=5, speed=1.5), dict(source=clip["source"], blendFrames=6)]
            report = compose.compose(job, dict(clips=clips, expectedFrames=32, unreal=False, blender=False), lambda _: None)
            self.assertEqual(report["frames"], 32)
            # Stop a retry before export. The next edit still gets the normal count.
            stopped = job/"stopped"
            stopped.mkdir()
            steps = []

            def stop(step):
                if step == "reading clip 1":
                    steps.append(step)
                    if len(steps) == 2:
                        raise InterruptedError

            with self.assertRaises(InterruptedError):
                compose.compose(stopped, dict(clips=[clip], expectedFrames=245, unreal=False), stop)
            self.assertFalse((stopped/"motion.npz").exists())
            self.assertEqual(compose.compose(stopped, dict(clips=[clip], unreal=False, blender=False), lambda _: None)["frames"], 241)

    def test_speed(self):
        import compose
        from compose_objects import window
        from motion_carry import shown
        from pathlib import Path
        from unittest.mock import patch

        for n, fps, speed, count in ((30, 30, 2, 15), (31, 15, .25, 241), (11, 10, .25, 121), (61, 60, .25, 121)):
            r = np.tile(np.eye(3), (n, 22, 1, 1))
            r[:, 0] = Rotation.from_euler("y", np.linspace(0, 360, n)[:, None], degrees=True).as_matrix()
            p = np.arange(n)[:, None]*[0., 0., .04]
            data = dict(local_rot_mats=r, root_positions=p, ue_root_xy_yaw=p)
            native = {}
            with patch("compose.source", return_value=Path("turn.npz")), patch("compose.arrays", return_value=data):
                v, q, clip = compose.load_clip(dict(source="turn.npz", speed=speed, sourceFps=fps), native=native)
            with self.subTest(n=n, channel="body"):
                self.assertEqual(len(q), count)
                self.assertAlmostEqual(compose.closure(v, q)[0], 0.)
                np.testing.assert_array_equal(q[-1], p[-1])
                self.assertEqual(len(compose.cycles(v, q, 2, "turn")[0]), 2*count-1)
            with self.subTest(n=n, channel="travel"):
                self.assertEqual(float(q[-1, 2]), float(p[-1, 2]))
                self.assertEqual(np.count_nonzero(q[:, 2] == p[-1, 2]), 1)
            for name, times in (("objects", window(0, [clip], [], len(q), None)[1]), ("face", shown(0, [clip], [], len(q))[1]),
                                ("native", native["ue_root_xy_yaw"][:, 2]/.04)):
                with self.subTest(n=n, channel=name):
                    np.testing.assert_allclose(times, np.linspace(0., n-1, count), atol=1e-12)

    def test_exact_speed_bytes(self):
        import compose
        from compose_objects import window
        from motion_carry import shown
        p = np.arange(183, dtype=float).reshape(61, 3)*.017
        r = Rotation.from_rotvec(p).as_matrix()[:, None]
        t = np.arange(51)*(30*1.2)/30
        i = t.astype(int)
        j = np.minimum(i+1, 60)
        w = (t-i)[:, None]
        before = compose.mix(r[i], r[j], w[:, None]), p[i]+(p[j]-p[i])*w
        for a, b in zip(before, compose.resample(r, p, 30, 1.2)):
            self.assertEqual(a.tobytes(), b.tobytes())
        clip = dict(sourceFps=30, speed=1.2, startFrame=0, endFrame=61, frames=51)
        np.testing.assert_array_equal(window(0, [clip], [], 51, None)[1], np.arange(51)*1.2)
        np.testing.assert_array_equal(shown(0, [clip], [], 51)[1], np.arange(51)*30*1.2/30)

    def test_hinge_side(self):
        import motion_fit
        import motion_drive
        from motion_keys_solve import object_tracks

        for axis in ({}, dict(axis=[0, 1, 0])):
            args = dict(poses=[dict(frame=0)], objects=[dict(name="door", drive=dict(at=90), **axis)])
            mirrored = motion_fit.mirror(args)
            rows = motion_drive.expand(mirrored["objects"], [], [], 5)["objects"]
            r, _ = object_tracks(rows, 5)["door"]
            np.testing.assert_allclose(r[0, :, 2], [-1, 0, 0], atol=1e-12)
        keyed = dict(name="door", keys=[dict(frame=0, degrees=90)])
        moved = motion_fit.moved(dict(poses=[dict(frame=0)], objects=[keyed]), [2, 0, 1], 0)
        np.testing.assert_array_equal(object_tracks(moved["objects"], 5)["door"][1][0], [2, 0, 1])

    def test_slider_axis(self):
        import motion_fit
        import motion_drive
        import motion_mirror
        from motion_keys_solve import object_tracks

        row = dict(name="drawer", mechanism=dict(kind="slider"), drive=dict(at=.4))
        args = dict(poses=[dict(frame=0)], objects=[row])
        moved = motion_fit.moved(args, [0, 0, 0], 90)["objects"][0]
        for label, obj, end in (("plain", row, [0, 0, .4]), ("fit", moved, [.4, 0, 0]),
                                ("mirror", motion_mirror.thing(row), [0, 0, .4])):
            with self.subTest(label=label):
                expanded = motion_drive.expand([obj], [], [], 21)["objects"]
                r, p = object_tracks(expanded, 21)["drawer"]
                np.testing.assert_allclose(p[-1], end, atol=1e-12)
                self.assertEqual(motion_drive.opening(obj, p, r)[-1], .4)
        keys = [dict(frame=0, position=[0, 0, 0]), dict(frame=20, position=[0, 0, .4])]
        moving = dict(name="drawer", mechanism=row["mechanism"], keys=keys)
        tracks = object_tracks([moving], 21)
        parts, _ = motion_drive.report([moving], tracks, {}, [])
        self.assertEqual([part["peakSpeed"] for part in parts], [.9])

    def test_strike(self):
        from unittest.mock import patch
        import motion_cast_body as body
        from motion_cast_solve import Stage, SIDES

        def strike(limb, size, shift, moving=False):
            xyz = np.tile(body.rest(), (8, 1, 1))
            xyz[:, :, 0] += shift/size
            tracks = dict(posed_joints=xyz, global_rot_mats=np.tile(np.eye(3), (8, 77, 1, 1)))
            tip = np.zeros((8, 3))
            if moving:
                tip[:, 0] = np.arange(8)*.01
            actor = SimpleNamespace(tracks=tracks, size=size, frame=lambda _: (None, tip))
            blow = dict(performer="b", by="a."+limb, frame=2 if moving else 0, part="chest", strength=.2)
            stage = SimpleNamespace(actors=dict(a=actor, b=actor), blows=[blow], n=8, ways={}, round=0, frame=actor.frame)
            place = np.tile([shift, 1.4, .5], (8, 1))
            with patch.object(body, "skin", return_value=(place, None)):
                Stage.impulses(stage)
            side = limb.split("-")[0]
            start = body.shoulder(tracks, side, size)[0] if limb.endswith("hand") else xyz[0, SIDES[side]["leg"][0]]*size
            way = place[0]-start
            return stage.ways[0][0], way/np.linalg.norm(way)

        for limb in ("left-hand", "right-hand", "left-foot", "right-foot"):
            for size in (1., 1.25):
                with self.subTest(limb=limb, size=size):
                    actual, expected = strike(limb, size, 0.)
                    np.testing.assert_allclose(actual, expected, atol=1e-12)
                    np.testing.assert_allclose(strike(limb, size, 10.)[0], actual, atol=1e-12)
        np.testing.assert_array_equal(strike("left-hand", 1.25, 10., True)[0], [1., 0., 0.])

    def test_crossed_obstacles(self):
        import motion_take
        import motion_glb

        part = motion_take.box("bar", [-1., -.1, -.1], [1., .1, .1])
        turn = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        bar = dict(name="rail", fixed=True, held=[], turned=np.eye(3)[None], at=np.zeros((1, 3)), parts=[part])
        body = motion_take.body(dict(local_rot_mats=np.tile(np.eye(3), (3, 77, 1, 1)), root_positions=np.zeros((3, 3))))

        def combine(a, b):
            return motion_take.together([dict(frames=3, fps=30, bodies=[body], things=[row], cameras=[], marks=[], notes=[],
                                              loop=False, ground=0., sha256=None, name="take") for row in (a, b)])

        self.assertEqual(len(combine(bar, bar)["things"]), 1)
        crossed = combine(bar, dict(bar, turned=turn[None]))
        with self.subTest(geometry="object"):
            doc, _ = motion_glb.read(motion_glb.build(crossed))
            self.assertEqual(sum(node.get("name") == "rail" for node in doc["nodes"]), 2)
        with self.subTest(geometry="part"):
            self.assertEqual(len(combine(bar, dict(bar, parts=[dict(part, turn=turn)]))["things"]), 2)
        with self.subTest(geometry="moving"):
            self.assertEqual(len(combine(dict(bar, fixed=False), bar)["things"]), 2)
        with self.subTest(geometry="convex"):
            points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
            hull = dict(part, type="convex", points=points, size=[1., 1., 1.])
            self.assertEqual(len(combine(dict(bar, parts=[hull]), dict(bar, parts=[dict(hull, points=1.-points)]))["things"]), 2)


if __name__ == "__main__":
    unittest.main()
