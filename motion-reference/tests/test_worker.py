"""Real CPU Blender and MediaPipe round trip with an original synthetic 22-joint clip."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from ruyi_motion_reference.reference import FRONT, SIDE, framing, load_kimodo, pixels, stabilize_video, view_basis


def wave():
    a = np.zeros((30,22,3))
    for i,p in enumerate(a):
        theta = i/30*math.pi*2
        p[0]=[0,1,0]
        p[9]=[0,1.55,0]
        p[15]=[0,1.78,0]
        for s in range(2):
            sign=1-s*2
            p[1+s]=[sign*.105,.99,0]
            p[4+s]=[sign*.13,.5,.05]
            p[7+s]=[sign*.16,.06,0]
            p[10+s]=[sign*.17,.02,.13]
            p[16+s]=[sign*.19,1.55,0]
            ang=.23 if s else 1.25+.92*math.cos(theta)
            p[18+s]=p[16+s]+np.array([sign*.31*math.sin(ang),-.31*math.cos(ang),.02])
            ang += .08 if s else .7+.58*math.sin(theta*2)
            p[20+s]=p[18+s]+np.array([sign*.28*math.sin(ang),-.28*math.cos(ang),.03])
    return a


def run_worker(root, **options):
    params = dict(source='input.npz', fps=24, seconds=1, start=0, rig='reference', sourceFps=30,
                  step=6, passes=2, description='Wave', focusSeconds=.5)
    params.update(options)
    (root / 'request.json').write_text(json.dumps(params))
    result = subprocess.run([sys.executable, '-I', '-m', 'ruyi_motion_reference', 'run'],
                            input=json.dumps(dict(directory=str(root))).encode(), capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stdout, result.stderr)
    return json.loads((root / 'report.json').read_text(encoding='utf-8'))['summary']


class WorkerTests(unittest.TestCase):
    def test_projection_uses_anatomical_midpoints_not_spine_pivot(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.npz"
            for n, left, right, hip_l, hip_r in [(77, 12, 40, 67, 72), (30, 11, 17, 22, 26),
                                               (22, 16, 17, 1, 2), (34, 18, 26, 1, 8)]:
                a = np.zeros((3, n, 3))
                a[:, 0] = [0, 1.08, 2]
                a[:, 3] = [0, 1.28, 2]
                a[:, [left, right]] = [[.17, 1.52, 2], [-.17, 1.52, 2]]
                a[:, [hip_l, hip_r]] = [[.1, 1, 2], [-.1, 1, 2]]
                np.savez(path, posed_joints=a)
                eyes = [b for b in FRONT.get(n, (None,)*4)[:2] if b is not None]
                if eyes:
                    a[:, eyes] = [[.03, 1.8, 2.1], [-.03, 1.8, 2.1]]
                    np.savez(path, posed_joints=a)
                out, ways = load_kimodo(path)
                self.assertEqual(sorted(ways), sorted((["head"] if eyes else []) + (["ankle.L", "ankle.R"] if n in FRONT else []) + ["feet"]))
                if eyes:
                    np.testing.assert_allclose(ways["head"][0], [.06, 0, 0])
                np.testing.assert_allclose(out[0, 0], [0, -2, 1])
                np.testing.assert_allclose(out[0, 1], [0, -2, 1.52])
                self.assertAlmostEqual(np.linalg.norm(out[0, 1]-out[0, 0]), .52)
                if n == 34:
                    self.assertGreater(out[0, 2, 2], out[0, 1, 2])

    def test_tracking_and_reference_share_a_fixed_scale_and_all_frames(self):
        xyz = np.zeros((240, 15, 3))
        xyz[:, :, 2] = np.linspace(0, 1.9, 15)
        self.assertIsNone(framing(xyz, fixed=False)[1])
        xyz[:, :, 0] += np.linspace(0, 18, 240)[:, None]
        orig = xyz.copy()
        self.assertIsNone(framing(xyz, fixed=True)[1])
        view, centers = framing(xyz, fixed=False)
        self.assertEqual(len(centers), 240)
        self.assertLess(view[2], 3.2)
        projected = pixels(xyz, view, centers)
        self.assertGreater(projected.min(), 12)
        self.assertLess(projected.max(), SIDE-12)
        up = view_basis(view[3], view[4])[2]
        np.testing.assert_allclose(projected[:, 0, 1]-projected[:, -1, 1], SIDE*1.9*up[2]/view[2])
        np.testing.assert_allclose(xyz, orig)

    def test_cross_camera_plane_and_lateral_travel_in_blender(self):
        with tempfile.TemporaryDirectory(prefix='ruyi-motion-') as d:
            root = Path(d)
            clip = wave()
            clip[:, :, 2] += np.linspace(0, 42, len(clip))[:, None]
            clip[:, :, 0] += np.linspace(0, 14, len(clip))[:, None]
            np.savez(root / "input.npz", posed_joints=clip)
            summary = run_worker(root, fps=30, passes=0, step=1)
            self.assertEqual(summary["frameCount"], 30)
            self.assertEqual(summary["framing"], "tracking")
            self.assertTrue(summary["pathInset"])
            motion = json.loads((root / "motion.json").read_text(encoding="utf8"))
            self.assertLess(motion["positions"][-1][0][1], -25)
            self.assertEqual(len(motion["viewCenters"]), 30)
            self.assertGreater(summary["silhouetteIoU"], .25)

    def test_skeleton_formats(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'input.npz'
            for n in (77, 30, 22, 34):
                a = np.zeros((2, n, 3))
                a[0, 0] = [1, 2, 3]
                np.savez_compressed(path, posed_joints=a)
                xyz, _ = load_kimodo(path)
                self.assertEqual(xyz.shape, (2, 15, 3))
                self.assertEqual(xyz[0, 0].tolist(), [1, -3, 2])
            for a in (np.zeros((2, 3, 3)), np.empty((2, 22, 3), dtype=object)):
                np.savez(path, posed_joints=a)
                with self.assertRaisesRegex(ValueError, 'npz_skeleton'):
                    load_kimodo(path)

    def test_the_feet_of_the_film_follow_the_foot_joints(self):
        with tempfile.TemporaryDirectory(prefix='ruyi-motion-') as d:
            root = Path(d)
            pose, turns = wave(), np.tile(np.eye(3), (30, 22, 1, 1))
            # The left toes point down by 30 degrees. The right foot stays flat, however its shin leans.
            c, s = np.cos(np.pi/6), np.sin(np.pi/6)
            turns[:, 7] = [[1, 0, 0], [0, c, -s], [0, s, c]]
            pose[:, 8] += [0, .1, .3]
            np.savez(root / "input.npz", posed_joints=pose, global_rot_mats=turns)
            _, ways = load_kimodo(root / "input.npz")
            np.testing.assert_allclose(ways["sole.L"][0], [[0, -c, -s], [0, -s, c]], atol=1e-9)
            np.testing.assert_allclose(ways["sole.R"][0], [[0, -1, 0], [0, 0, 1]], atol=1e-9)
            self.assertEqual(ways["feet"].shape, (30, 2, 2, 3))
            run_worker(root, fps=30, passes=0, step=6)
            code = ("import bpy,json;bpy.ops.wm.open_mainfile(filepath=r'%s');r=bpy.data.objects['Reference Rig'];o=[]\n"
                    "for f in (1,4,15,30):\n bpy.context.scene.frame_set(f);o.append([[*(r.pose.bones[n].tail-r.pose.bones[n].head).normalized()] for n in ('sole.L','sole.R')])\n"
                    "print('OUT',json.dumps(o))") % (root / "animation.blend")
            out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True).stdout
            rows = json.loads(out.split("OUT", 1)[1].splitlines()[0])
            for left, right in rows:
                np.testing.assert_allclose(left, [0, -c, -s], atol=1e-3)
                np.testing.assert_allclose(right, [0, -1, 0], atol=1e-3)

    def test_side_flip(self):
        poses = np.arange(45.).reshape(1, 15, 3).repeat(3, axis=0)
        poses[1] = poses[1, [0, 1, 2, 6, 7, 8, 3, 4, 5, 12, 13, 14, 9, 10, 11]]
        self.assertEqual(stabilize_video(poses, np.ones((3, 15))), 1)
        np.testing.assert_equal(poses[1], poses[0])

    def test_round_trip(self):
        import imageio_ffmpeg
        with tempfile.TemporaryDirectory(prefix='ruyi-motion-') as d:
            root = Path(d)
            np.savez(root / 'input.npz', posed_joints=wave())
            box = np.array([[-1. if k & 1 else -.6, .4 if k & 2 else 0., .3 if k & 4 else -.3] for k in range(8)])
            np.savez(root / 'scene.npz', corners=np.tile(box, (1, 30, 1, 1)), points=np.zeros((0, 30, 3)))
            first = run_worker(root)
            self.assertTrue((root / 'scene.json').is_file())
            film = imageio_ffmpeg.read_frames(str(root / 'review.mp4'))
            self.assertEqual(next(film)['size'], (768, 384))
            boxed = np.frombuffer(next(film), np.uint8).astype(int)
            film.close()
            (root / 'scene.npz').unlink()
            run_worker(root)
            film = imageio_ffmpeg.read_frames(str(root / 'review.mp4'))
            next(film)
            changed = np.abs(boxed - np.frombuffer(next(film), np.uint8)).reshape(384, 768, 3).max(axis=2) > 25
            film.close()
            # The box is drawn in both halves.
            self.assertGreater(changed[:, :384].sum(), 100)
            self.assertGreater(changed[:, 384:].sum(), 100)
            self.assertEqual(first['frameCount'], 24)
            self.assertNotIn('facingEvidence', first)
            self.assertLess(first['afterPx'], first['beforePx'])
            self.assertEqual(first['focusFrame'], 13)
            # The film counts as its sheet does: the numbers of the source, from 0.
            numbers = [row['frame'] for row in json.loads((root / 'report.json').read_text('utf8'))['frames']]
            self.assertEqual((numbers[0], len(numbers)), (round(first['start']*30), 24))
            self.assertLessEqual(set(first['sheet']['frames']), set(numbers))
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-f', 'lavfi', '-i',
                            'color=c=0xb1c2ce:s=384x384:r=24:d=1', '-framerate', '24', '-i', 'render-%d.png',
                            '-filter_complex', '[0:v][1:v]overlay=shortest=1', '-pix_fmt', 'yuv420p', 'input.mp4'],
                           cwd=root, check=True, timeout=30)
            second = run_worker(root, source='input.mp4')
            self.assertEqual(second['silhouetteTarget'], 'segmentation')
            self.assertFalse((root / 'scene.json').exists())
            evidence = second['facingEvidence']
            self.assertEqual(evidence['requested'], 'auto')
            self.assertEqual(evidence['correctionFrames'], second['sideCorrections'])
            self.assertEqual(evidence, json.loads((root / 'motion.json').read_text('utf8'))['facingEvidence'])
            self.assertGreater(second['silhouetteIoU'], .3)
            self.assertLessEqual(second['afterPx'], second['beforePx'])
            (root / 'motion.json').rename(root / 'input.json')
            third = run_worker(root, source='input.json', rig='compact', fps=30, passes=0)
            self.assertNotIn('facingEvidence', third)
            self.assertEqual(third['rig'], 'compact')
            self.assertEqual(third['frameCount'], 30)
            self.assertEqual(third['finalKeys'], third['initialKeys'])
            script = Path(__file__).with_name('verify_blend.py')
            subprocess.run([sys.executable, '-I', str(script)], cwd=root, check=True, timeout=60)


if __name__ == '__main__':
    unittest.main()
