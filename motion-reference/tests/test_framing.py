"""Pure framing calculation: scale and camera path for representative clips."""
import math
import unittest

import numpy as np

from ruyi_motion_reference.reference import SIDE, VIEW_PITCH, VIEW_TURN, framing, pixels, smooth_path, view_basis


def standing(frames=24, turn=0., travel=(0., 0.), jump=0., seated=False, jitter=0.):
    """Normalized 15-joint body facing -Y before rotation, torso 0.52 units."""
    body = np.zeros((15, 3))
    if seated:
        body[0] = [0., .05, .58]
        body[1] = [0., 0., 1.10]
        body[2] = [0., 0., 1.28]
        body[3], body[4], body[5] = [.19, 0., 1.10], [.22, -.15, .82], [.20, -.35, .60]
        body[6], body[7], body[8] = [-.19, 0., 1.10], [-.22, -.15, .82], [-.20, -.35, .60]
        body[9], body[10], body[11] = [.10, .05, .58], [.12, -.42, .60], [.12, -.48, .02]
        body[12], body[13], body[14] = [-.10, .05, .58], [-.12, -.42, .60], [-.12, -.48, .02]
    else:
        body[0] = [0., 0., .92]
        body[1] = [0., 0., 1.44]
        body[2] = [0., 0., 1.62]
        body[3], body[4], body[5] = [.19, 0., 1.44], [.22, 0., 1.16], [.24, 0., .88]
        body[6], body[7], body[8] = [-.19, 0., 1.44], [-.22, 0., 1.16], [-.24, 0., .88]
        body[9], body[10], body[11] = [.10, 0., .92], [.11, -.06, .48], [.12, 0., 0.]
        body[12], body[13], body[14] = [-.10, 0., .92], [-.11, -.06, .48], [-.12, 0., 0.]
    c, s = math.cos(turn), math.sin(turn)
    body = body @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]).T
    xyz = np.tile(body, (frames, 1, 1))
    t = np.linspace(0., 1., frames)
    xyz[:, :, 0] += (travel[0] * t)[:, None]
    xyz[:, :, 1] += (travel[1] * t)[:, None]
    if jump:
        xyz[:, :, 2] += (jump * np.sin(math.pi * t))[:, None]
    if jitter:
        xyz[:, :, 0] += (jitter * np.where(np.arange(frames) % 2, 1., -1.))[:, None]
    return xyz


class FramingTests(unittest.TestCase):
    def assert_fits(self, xyz, view, centers):
        projected = pixels(xyz, view, centers)
        self.assertGreater(projected.min(), 0.)
        self.assertLess(projected.max(), SIDE)
        return projected

    def test_in_place_clip_fills_seventy_to_eighty_percent_and_never_crops(self):
        xyz = standing(frames=24, travel=(.08, .04))
        view, centers = framing(xyz, fixed=False)
        self.assertIsNone(centers)
        projected = self.assert_fits(xyz, view, centers)
        fill = np.ptp(projected[:, :, 1]) / SIDE
        self.assertGreaterEqual(fill, .70)
        self.assertLessEqual(fill, .80)
        self.assertAlmostEqual(view[3], VIEW_TURN)
        self.assertAlmostEqual(view[4], VIEW_PITCH)

    def test_travelling_clip_follows_smoothed_pelvis_without_vertical_motion(self):
        xyz = standing(frames=60, travel=(8., 0.), jitter=.06)
        view, centers = framing(xyz, fixed=False)
        self.assertIsNotNone(centers)
        centers = np.asarray(centers)
        self.assertEqual(centers.shape, (60, 3))
        np.testing.assert_allclose(centers[:, :2], smooth_path(xyz[:, 0, :2]))
        self.assertLess(np.ptp(centers[:, 2]), 1e-9)
        self.assertLess(np.ptp(centers[:, 1]), 1e-9)
        raw_step = np.abs(np.diff(xyz[:, 0, 0], 2)).max()
        camera_step = np.abs(np.diff(centers[:, 0], 2)).max()
        self.assertLess(camera_step, .2 * raw_step)
        projected = self.assert_fits(xyz, view, centers)
        fill = np.ptp(projected[:, :, 1]) / SIDE
        self.assertGreaterEqual(fill, .70)
        self.assertLessEqual(fill, .80)
        fixed_view, fixed_centers = framing(xyz, fixed=True)
        self.assertIsNone(fixed_centers)
        self.assertLess(view[2], fixed_view[2] * .5)
        again, path = framing(xyz, fixed=False)
        self.assertEqual(again, view)
        self.assertEqual(path, centers.tolist())

    def test_jump_is_framed_but_camera_does_not_follow_vertical_motion(self):
        xyz = standing(frames=48, travel=(3., 0.), jump=.7)
        view, centers = framing(xyz, fixed=False)
        centers = np.asarray(centers)
        self.assertLess(np.ptp(centers[:, 2]), 1e-9)
        projected = self.assert_fits(xyz, view, centers)
        top, base = int(np.argmax(xyz[:, 0, 2])), int(np.argmin(xyz[:, 0, 2]))
        self.assertGreater(np.ptp(xyz[:, 0, 2]), .5)
        self.assertLess(projected[top, 0, 1], projected[base, 0, 1] - .2 * .7 * SIDE / view[2])
        in_place, path = framing(standing(frames=48, jump=.7), fixed=False)
        self.assertIsNone(path)
        self.assert_fits(standing(frames=48, jump=.7), in_place, path)

    def test_seated_clip_uses_all_joint_bounds(self):
        xyz = standing(frames=30, seated=True)
        view, centers = framing(xyz, fixed=False)
        self.assertIsNone(centers)
        projected = self.assert_fits(xyz, view, centers)
        fill = np.ptp(projected[:, :, 1]) / SIDE
        self.assertGreaterEqual(fill, .70)
        self.assertLessEqual(fill, .80)
        self.assertAlmostEqual(view[3], VIEW_TURN)

    def test_video_reference_keeps_its_own_camera(self):
        # The tilt of a source video is unknown. A tilted render would not overlap its silhouette.
        from pathlib import Path
        from ruyi_motion_reference import reference
        view, _ = framing(standing(), fixed=False, yaw=0., pitch=0.)
        self.assertEqual(view[3:], [0., 0.])
        self.assertIn("dict(yaw=0., pitch=0.) if images is not None", Path(reference.__file__).read_text("utf8"))

    def test_three_quarter_view_follows_initial_facing_and_mirrored_labels(self):
        for turn in (0., math.radians(70.), math.radians(-120.)):
            xyz = standing(frames=12, turn=turn)
            view, _ = framing(xyz, fixed=False)
            expected = (turn + VIEW_TURN + math.pi) % (2 * math.pi) - math.pi
            self.assertAlmostEqual(view[3], expected, places=9)
            _, toward, _ = view_basis(view[3], VIEW_PITCH)
            facing = np.array([math.sin(turn), -math.cos(turn)])
            self.assertAlmostEqual(float(toward[:2] @ facing), math.cos(VIEW_TURN), places=9)
            swapped = xyz[:, [0, 1, 2, 6, 7, 8, 3, 4, 5, 12, 13, 14, 9, 10, 11], :]
            mirrored, _ = framing(swapped, fixed=False)
            self.assertAlmostEqual(mirrored[3], view[3], places=9)


if __name__ == "__main__":
    unittest.main()
