"""A GPU is optional. The two paths share camera geometry, colours and receipt checks."""
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import motion_hyperlink
import motion_picture as picture
import motion_picture_fast as fast
import motion_picture_issues as issues
import motion_skin
import motion_views
import plugin
import test_motion_picture as fixtures


class Quick(unittest.TestCase):
    def test_auto_seat_uses_only_disposable_frames_and_one_peak(self):
        from types import SimpleNamespace
        stage = SimpleNamespace(args={}, contacts=[], holds=lambda: [], objects=[], poses=[], moving={})
        frames = [0, 8, 17, 23, 42, 65]
        swings = [(5, 8, 12), (13, 16, 19)]
        found = [dict(frame=23), dict(frame=42)]
        pick = lambda rows: issues.include_seat(stage, {}, frames, rows, swings)
        with patch.object(issues, "_sit", return_value=(51, 39)):
            self.assertEqual(pick([]), [0, 8, 17, 39, 51, 65])
            self.assertEqual(pick(found[:1]), [0, 8, 17, 23, 51, 65])
            only = pick(found)
            self.assertTrue({0, 23, 42, 51, 65} <= set(only))
            self.assertEqual(len(set(only) & {8, 17}), 1)
            stage.contacts = [dict(joint="left-hand", startFrame=8, endFrame=18)]
            self.assertEqual(pick(found), frames)
            stage.contacts = []
            stage.poses = [dict(frame=8, rightHand=dict(anchor="rail"))]
            stage.objects = [dict(keys=[dict(frame=17)])]
            self.assertEqual(pick(found), frames)
        with patch.object(issues, "_sit", side_effect=AssertionError):
            self.assertEqual(issues.include_seat(stage, dict(frames=frames), frames, [], swings), frames)

    def test_auto_seat_needs_a_real_drop_and_support_in_window(self):
        from types import SimpleNamespace
        seat = SimpleNamespace(kind="seat", carrier=None, ghost=False)
        y = np.ones((50, 3))
        y[12:21, 1] = np.linspace(1., .6, 9)
        y[21:, 1] = .6
        stage = SimpleNamespace(placed=[seat], size=1., joint=lambda name: y)
        evidence = SimpleNamespace(seated=np.arange(50) >= 20)
        with patch("motion_seat_support.measure", return_value=evidence):
            self.assertEqual(issues._sit(stage, 0, 49, 30), (20, 16))
            for a, b in ((0, 19), (0, 24), (18, 35), (20, 49)):
                self.assertEqual(issues._sit(stage, a, b, 30), ())
            seat.carrier = "car"
            self.assertEqual(issues._sit(stage, 0, 49, 30), ())
            seat.carrier, seat.ghost = None, True
            self.assertEqual(issues._sit(stage, 0, 49, 30), ())
            seat.ghost = False
            y[:] = 1.
            self.assertEqual(issues._sit(stage, 0, 49, 30), ())

    def test_swings_preserve_issue_priority_and_coverage(self):
        frames = [0, 42, 84, 126, 168, 210]
        swings = [(152, 158, 163), (178, 183, 187)]
        chosen = issues.include_peaks(frames, [dict(frame=f) for f in (45, 120, 137)], swings)
        self.assertEqual(chosen, [0, 45, 120, 158, 183, 210])
        self.assertEqual(issues.include_peaks(chosen, [dict(frame=45)], swings), chosen)
        # A complete swing must be visible. Never sample beyond the selected piece.
        self.assertEqual(issues.include_peaks(frames, [], [(-1, 1, 8), (195, 203, 211)]), frames)
        self.assertEqual(issues.include_peaks(frames, [], [(75, 83, 90)]), frames)
        self.assertEqual(issues.include_peaks([0, 1, 2], [], swings), [0, 1, 2])

    def test_swings_follow_measured_feet_not_a_turn_or_changing_support(self):
        from test_motion_landings import synthetic
        for scale in (.4, 1., 2.5):
            measured = synthetic(scale=scale, ground=1.8)
            self.assertEqual(measured.swings, ((4, 4, 10),))
            self.assertNotIn("apex", measured.events[0])
        for options in (dict(level=.12), dict(support=False), dict(lift=.0), dict(toe=True),
                        dict(yaw=75., delta=(.0, .0), pelvis=(0., 0.))):
            self.assertEqual(synthetic(**options).swings, (), options)

    def test_forearm_pair_needs_local_rotation_and_a_quiet_wrist(self):
        from scipy.spatial.transform import Rotation
        stage = fixtures.stage(frames=4)
        self.assertEqual(issues.hand_turns(stage), [])
        j = stage.names.index("RightForeArm")
        spin = Rotation.from_euler("y", 86., degrees=True).as_matrix()
        stage.local[2:, j] = stage.local[2:, j] @ spin
        self.assertEqual(issues.hand_turns(stage), [])
        stage.palms["right"][0][2:, 0] += .065
        pair = issues.hand_turns(stage)
        self.assertEqual([r["frame"] for r in pair], [1, 2])
        cells, _ = picture.trouble(stage, pair)
        self.assertEqual(cells[0]["row"], cells[1]["row"])
        self.assertGreaterEqual(picture.layout(cells, picture.LINES)[0], 2)
        for key in ("target", "back", "right", "up"):
            np.testing.assert_allclose(cells[0]["eye"][key], cells[1]["eye"][key])
        stage.xyz[2:, stage.names.index("RightHand"), 1] += .10
        self.assertEqual(issues.hand_turns(stage), [])

    def test_segment_names_in_capsule_findings_map_to_real_skin(self):
        import motion_readback
        stage = fixtures.stage(frames=4)
        for side in ("left", "right"):
            for segment in motion_readback._SEGMENT.values():
                target = picture.region(f"{side} {segment}")
                self.assertIn(target, motion_skin.PARTS)
                self.assertEqual(target, picture.region(target))
        self.assertIsNone(picture.region("not a body segment"))
        at = stage.joint("LeftLeg")[2]
        labels = picture.paint(stage, 2, [dict(part="left-hand", into="left thigh", at=at, startFrame=1, endFrame=4)])
        self.assertEqual(len(labels), len(motion_skin.body()["faces"]))

    def test_camera_matches_annotation_coordinates(self):
        stage = fixtures.stage()
        for view in ("side", "front", "section", "top", "left-hand", dict(position=[1, 2, 1], target=[0, 1, 0])):
            cell, = picture.cells_of(stage, [view], [2])
            eye = picture.place(cell["eye"], .8)
            points = stage.xyz[2]
            xy, depth = picture.project(points, eye, [300, 240])
            keep = depth > eye["near"]
            matrix = fast.camera(eye, 300, 240)
            q = points @ matrix[:, :3].T+matrix[:, 3]
            screen = q[:, :2]/q[:, 3:4]*[150, -120]+[150, 120]
            np.testing.assert_allclose(screen[keep], xy[keep], atol=1.e-6)

    def test_occlusion_and_translucency(self):
        p = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])
        mesh = lambda z, rgb: np.column_stack((p+[0., 0., z], np.tile(rgb, (3, 1))))
        zbuf = np.ones(80*64)
        pixels = np.zeros((80*64, 3))
        red, green, blue = np.eye(3)
        fast.raster(np.concatenate([mesh(.2, red), mesh(.8, blue)]), np.eye(4), 80, 64, zbuf, pixels, 1.)
        self.assertTrue(np.allclose(pixels[32*80+40], red))
        fast.raster(mesh(-.2, green), np.eye(4), 80, 64, zbuf, pixels, .25)
        np.testing.assert_allclose(pixels[32*80+40], [.75, .25, 0.])
        off = mesh(-1.2, red)
        off[0, 2] = -.3
        fast.raster(off, np.eye(4), 80, 64, zbuf, pixels, 1.)
        self.assertTrue(np.isfinite(pixels).all())
        self.assertTrue(np.all(pixels[0] == 0.))

    def test_admission(self):
        args = dict(quick=True, source="inbox/a.npz", views=["front"])
        motion_views.validate(args, ".npz")
        self.assertTrue(motion_hyperlink.cpu_task("kimodo_review", args))
        self.assertFalse(motion_hyperlink.host_task("kimodo_review", args))
        motion_views.validate(dict(args, film=True), ".npz")
        motion_views.validate(dict(quick=True, film=True, source=args["source"]), ".npz")
        for bad in (dict(quick=True), dict(args, film=True, rig="hero"), dict(args, viewOnly=True)):
            with self.assertRaisesRegex(ValueError, "quick"):
                motion_views.validate(bad, ".npz")
        with self.assertRaisesRegex(ValueError, "motion.npz"):
            motion_views.validate(args, ".mp4")

    def test_software_renders_and_marks_exact_peak(self):
        stage = fixtures.stage([fixtures.WALL], frames=8, args=dict(surfaceChecks=[
            dict(part="right-hand", surface="ground", startFrame=2, endFrame=6)]))
        cells = picture.cells_of(stage, ["top", "section"], [2])
        notes = issues.contacts(stage)
        self.assertEqual(notes[0]["frame"], 2)
        self.assertLessEqual(abs(float(notes[0]["at"][1])-float(stage.skin(2)[
            motion_skin.body()["part"] == motion_skin.PARTS.index("right-hand"), 1].min())), 1.e-6)
        spots, labels = picture.trouble(stage, notes)
        self.assertTrue(spots[0]["eye"]["flat"])
        results = {}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, RUYI_MOTION_SOFTWARE="1"), patch.object(picture, "run", side_effect=AssertionError()):
            images = picture.draw(stage, cells+spots, Path(tmp), [160]*3, fast=results)
        self.assertEqual(results["renderer"], "software")
        self.assertEqual(len(images), 3)
        sheet = picture.sheet(stage, spots, images[-1:], 1, 160, title=picture.TITLE, captions=labels)
        self.assertGreater(sheet.std(), 5.)
        for image in images:
            self.assertGreater(image.std(), 5.)
        self.assertEqual(issues.include_peaks([0, 1, 3, 5, 7, 9], [dict(frame=t) for t in (6, 6, 8, 12)]), [0, 1, 3, 6, 8, 9])

    def test_mcp_returns_only_own_opted_in_sheets_matching_the_receipt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(plugin, "HOME", Path(tmp).resolve()):
            job = "a"*32
            home = plugin.HOME
            rel = f"motions/{job}/views.png"
            sheet, request = home/rel, home/"jobs"/job/"request.json"
            sheet.parent.mkdir(parents=True)
            request.parent.mkdir(parents=True)
            request.write_text(json.dumps(dict(name="kimodo_review", args={"quick": True})), encoding="utf8")
            raw = cv2.imencode(".png", np.zeros((24, 24, 3), np.uint8))[1].tobytes()
            sheet.write_bytes(raw)
            file = dict(type="image", path=rel, sha256=hashlib.sha256(raw).hexdigest())
            state = dict(id=job, state="done", result=dict(quick={}, files=["views.png"]), rlink=dict(artifacts=[file]))
            block, = plugin.image_blocks(state)
            self.assertEqual((block["mimeType"], block["type"], base64.b64decode(block["data"])), ("image/png", "image", raw))
            for rejected in (dict(state, state="running"), dict(state, id="../escape"), dict(state, result=dict(files=["views.png"])),
                             dict(state, rlink=dict(artifacts=[dict(file, path="other.png")]))):
                self.assertEqual(plugin.image_blocks(rejected), [])
            sheet.write_bytes(raw+b"edited")
            self.assertEqual(plugin.image_blocks(state), [])
            sheet.write_bytes(raw)
            request.write_text(json.dumps(dict(name="kimodo_review", args={})), encoding="utf8")
            self.assertEqual(plugin.image_blocks(state), [])
