"""Views of the body half, and the frames of the sheet."""
import math
import unittest

import numpy as np

from ruyi_motion_reference.reference import (SIDE, SKELETON_YAW, VIEW_PITCH, VIEW_TURN, VIEWS, axes, choose_view, facing_yaw, grid, heading_yaws,
                                             make_sheet, pixels, sheet_pick, sheet_request, view_basis, with_carried, wrap)
from test_framing import standing

FPS = 30


def turning(frames, degrees, wobble=0., travel=0.):
    """The standing body turning about its pelvis by `degrees` in all, walking `travel` metres in its first direction."""
    base = standing(frames)
    result = base.copy()
    for i in range(frames):
        a = math.radians(degrees) * i / (frames - 1) + math.radians(wobble) * math.sin(2 * math.pi * i / 15)
        c, s = math.cos(a), math.sin(a)
        pelvis = base[i, 0].copy()
        result[i] = (base[i] - pelvis) @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]).T + pelvis
        result[i, :, 0] += travel * i / (frames - 1)
    return result


def reaching(xyz, tip=1.1):
    """Both hands forward and a thing in the right hand far out to the side."""
    xyz = xyz.copy()
    xyz[:, 5] = xyz[:, 3] + [0., -.5, .2]
    scene = dict(carried=np.stack([xyz[:, 8] + [tip, 0., .3]]).tolist())
    return xyz, scene


class SheetPickTests(unittest.TestCase):
    def test_an_even_spread_holds_the_first_and_last_frame(self):
        index, labels = sheet_pick(70, 30, 0., 30, 0)
        self.assertEqual((len(index), index[0], index[-1]), (12, 0, 69))
        self.assertEqual(labels, index)
        self.assertTrue(all(b - a in (6, 7) for a, b in zip(index, index[1:])))
        self.assertEqual(sheet_pick(5, 30, 0., 30, 0)[0], [0, 1, 2, 3, 4])

    def test_given_frames_are_the_source_frames_of_the_film(self):
        self.assertEqual(sheet_pick(70, 30, 0., 30, 0, [40, 3, 40, 69]), ([3, 40, 69], [3, 40, 69]))
        # A film from second 2 of a cut copy that starts 100 frames in: frame 160 is the 60th of the film.
        index, labels = sheet_pick(30, 30, 2., 30, 100, [160, 188])
        self.assertEqual((index, labels), ([0, 28], [160, 188]))
        # At 24 fps a source frame goes to the nearest film frame, and the label tells which frame that is.
        index, labels = sheet_pick(48, 24, 0., 30, 0, [10])
        self.assertEqual((index, labels), ([8], [10]))
        self.assertEqual(sheet_pick(48, 24, 0., 30, 0, [11])[1], [11])

    def test_frames_outside_the_film_are_refused(self):
        for wanted in ([70], [-1], [0, 200]):
            with self.assertRaisesRegex(ValueError, "frames_outside"):
                sheet_pick(70, 30, 0., 30, 0, wanted)
        with self.assertRaisesRegex(ValueError, "frames_outside"):
            sheet_pick(30, 30, 2., 30, 100, [159])
        self.assertTrue(sheet_request(None) and sheet_request([0, 5]) and sheet_request(list(range(16))))
        self.assertFalse(any(sheet_request(v) for v in ([], list(range(17)), [1.5], [-1], "3", [True])))

    def test_the_sheet_is_narrow_enough_and_every_cell_has_room(self):
        for count in (3, 8, 12, 16):
            cells = [np.full((SIDE, SIDE * 2, 3), 40, np.uint8) for _ in range(count)]
            sheet = make_sheet(cells, list(range(count)), [i / 30 for i in range(count)], 30, "front", True)
            self.assertLessEqual(sheet.shape[1], 1600)
            self.assertGreater(sheet.shape[1], 1400)
            self.assertEqual(sheet.shape[2], 3)
        self.assertEqual(make_sheet(cells[:12], range(12), range(12), 30, "front", True).shape[0] < 1200, True)


class ViewTests(unittest.TestCase):
    def test_a_yaw_per_frame_gives_the_same_vectors_as_one_yaw(self):
        for single, many in zip(view_basis(1.2, VIEW_PITCH), view_basis(np.full(4, 1.2), VIEW_PITCH)):
            np.testing.assert_allclose(many, np.tile(single, (4, 1)))
        xyz = standing(4)
        view, _, _ = choose_view(xyz, "side", FPS)
        np.testing.assert_allclose(pixels(xyz, view), pixels(xyz, view, None, np.full(4, view[3])))

    def test_each_view_looks_from_where_it_says(self):
        xyz = standing(12, turn=.6)
        forward = np.array([math.sin(.6), -math.cos(.6), 0.])
        seen = {}
        for mode in VIEWS[:4]:
            view, centers, yaws = choose_view(xyz, mode, FPS)
            self.assertIsNone(yaws)
            seen[mode] = view
            _, toward, up = view_basis(view[3], view[4])
            seen[mode, "toward"], seen[mode, "up"] = toward, up
        self.assertAlmostEqual(abs(seen["side", "toward"] @ forward), math.cos(math.pi / 2), places=6)
        self.assertAlmostEqual(seen["back", "toward"] @ forward, -math.cos(VIEW_TURN), places=6)
        self.assertAlmostEqual(seen["front", "toward"] @ forward, math.cos(VIEW_TURN), places=6)
        self.assertEqual(seen["top"][4], math.pi / 2)
        # From above the head of the picture is the way the body faces.
        np.testing.assert_allclose(seen["top", "up"], [*forward[:2], 0.], atol=1e-6)
        # The skeleton half looks from the side except when the body half does.
        front = seen["front"][3]
        self.assertAlmostEqual(wrap(SKELETON_YAW["front"](front) - (facing_yaw(xyz) - VIEW_TURN)), math.pi / 2)
        self.assertAlmostEqual(wrap(SKELETON_YAW["side"](seen["side"][3]) - facing_yaw(xyz)), 0.)

    def test_every_view_holds_the_body_and_what_it_carries(self):
        xyz, scene = reaching(standing(30, turn=-2.1, travel=(.2, .1), jump=.3))
        whole = with_carried(xyz, scene)
        for mode in VIEWS:
            with self.subTest(mode=mode):
                view, centers, yaws = choose_view(whole, mode, FPS)
                points = pixels(whole, view, centers, yaws)
                self.assertGreater(points[..., :].min(), 0.)
                self.assertLess(points.max(), SIDE)
                self.assertGreater(np.ptp(points[..., 0]) / SIDE, .25)

    def test_every_view_holds_a_walk_and_a_turn(self):
        xyz = turning(90, 120., travel=6.)
        xyz[:, 5] = xyz[:, 3] + [0., -.5, .45]
        for mode in VIEWS:
            with self.subTest(mode=mode):
                view, centers, yaws = choose_view(xyz, mode, FPS)
                points = pixels(xyz, view, centers, yaws)
                self.assertGreater(points.min(), 0.)
                self.assertLess(points.max(), SIDE)

    def test_follow_goes_round_with_a_turn_and_not_with_a_step(self):
        clean = turning(90, 120.)
        yaws = heading_yaws(clean, FPS)
        self.assertAlmostEqual(math.degrees(yaws[-1] - yaws[0]), 120., delta=7.)
        self.assertLess(abs(wrap(yaws[0] - facing_yaw(clean))), math.radians(4.))
        # The pelvis heading swings 12 degrees twice a second, as at every step: the camera does not.
        swinging = heading_yaws(turning(90, 120., wobble=12.), FPS)
        self.assertLess(float(np.abs(np.diff(swinging) - np.diff(yaws)).max()), math.radians(1.2))
        self.assertLess(float(np.abs(swinging - yaws)[12:-12].max()), math.radians(1.5))
        self.assertLess(float(np.abs(swinging - yaws).max()), math.radians(6.))
        # It follows within a fraction of a second: after the turn it looks from the same side as before it.
        raw = np.linspace(0, math.radians(120.), 90) + facing_yaw(clean) - VIEW_TURN
        lag = np.abs(np.unwrap(yaws - VIEW_TURN) - raw)[10:-10].max()
        self.assertLess(math.degrees(lag), 12.)

    def test_follow_does_not_flip_with_mirrored_labels_or_the_wrap_at_180_degrees(self):
        xyz = turning(60, 150., travel=3.)
        swapped = xyz[:, [0, 1, 2, 6, 7, 8, 3, 4, 5, 12, 13, 14, 9, 10, 11], :]
        np.testing.assert_allclose(heading_yaws(swapped, FPS), heading_yaws(xyz, FPS), atol=1e-9)
        started = turning(60, 150., travel=3.)[:, :, :]
        c, s = math.cos(2.6), math.sin(2.6)
        started = started @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]).T
        yaws = heading_yaws(started, FPS)
        self.assertLess(float(np.abs(np.diff(yaws)).max()), math.radians(8.))

    def test_the_floor_of_a_turning_camera_is_projected_per_frame(self):
        xyz = turning(40, 90., travel=2.)
        view, centers, yaws = choose_view(xyz, "follow", FPS)
        lines = grid(view, centers, 40, yaws)
        self.assertEqual(len(lines), 40)
        self.assertNotEqual(lines[0], lines[-1])
        fixed_view, fixed_centers, _ = choose_view(xyz, "side", FPS)
        fixed = grid(fixed_view, fixed_centers, 40)
        self.assertIs(fixed[0], fixed[-1])
        origin = axes(view, yaws)
        self.assertEqual(origin[0].shape, (40, 3))


if __name__ == "__main__":
    unittest.main()
