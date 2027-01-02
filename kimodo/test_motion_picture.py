"""Still pictures and films of a take: cameras, what is see-through, what is refused, and a few real drawings."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import compose
import engine
import motion_hyperlink as link
import motion_keys_solve as solver
import motion_picture as picture
import motion_views as views
from motion_around import Stage
from motion_quality import pose_tracks
import plugin

SK = compose.skeleton(77)
NAMES = list(SK.bone_order_names)


def tracks(frames=40, to=(0., 1., 0.), name="relaxed"):
    r = np.tile(np.asarray(solver.preset(name)["joints"], float), (frames, 1, 1, 1))
    return pose_tracks(r, np.linspace((0., 1., 0.), to, frames), SK, 30)


ROOF = dict(name="roof", boxMin=[-1, 1.9, -1], boxMax=[1, 1.95, 1])
WALL = dict(name="wall", boxMin=[-1, 0, .6], boxMax=[1, 2, .65])
DOOR = dict(name="leaf", boxMin=[.6, .1, -.5], boxMax=[.64, 1.2, .5], object="door", kind="panel")


def swinging(frames=40):
    """A door on the left side of the body whose hinge is in front, opening outwards."""
    from motion_solids import turned
    spin = np.stack([turned((0., -angle, 0.)) for angle in np.linspace(0, 60, frames)])
    return dict(moving=dict(door=(spin, np.tile([.62, 0., .5], (frames, 1)))), homes=dict(door=np.array([.62, 0., .5])), objects=[dict(name="door", keys=[])])


def stage(obstacles=(), frames=40, **more):
    return Stage(tracks(frames, more.pop("to", (0., 1., 0.))), SK, obstacles=obstacles, **more)


class PictureTest(unittest.TestCase):
    def test_custom_direction_only_fits_the_whole_take_and_keeps_manual_framing(self):
        frames = [0, 12, 29, 39]
        for scale in (.4, 1., 2.5):
            scene = stage(size=scale, to=(.3, 1., 4.))
            specs = [dict(yawDegrees=y, pitchDegrees=p, flat=flat)
                     for y, p, flat in ((-34, 12, False), (90, 4, True), (-45, 78, False), (325, -20, False))]
            for cell in picture.cells_of(scene, specs, frames):
                eye = picture.place(cell["eye"], cell["aspect"])
                dims = [400, round(400*cell["aspect"])]
                xy, front = picture.project(scene.xyz[cell["frame"]], eye, dims)
                self.assertTrue((front > 0).all())
                self.assertTrue(((xy >= 0) & (xy < dims)).all(), (scale, cell["row"], cell["frame"]))
                self.assertEqual(cell["eye"]["flat"], specs[cell["row"]]["flat"])
            camera = picture.Views(scene, frames)
            for spec in specs:
                cells = picture.cells_of(scene, [spec], frames)
                self.assertEqual(len({c["eye"]["wide"] for c in cells}), 1)
            for spec, width in ((dict(target="head"), 1.2), (dict(target=[.1, .2, .3]), 1.2),
                                (dict(widthMetres=.4), .4), (dict(cut=True), 1.2)):
                self.assertEqual(camera.eye(spec, 12)["wide"], width)
            fixed = camera.eye(dict(position=[2., 1., 2.], target="pelvis"), 0)
            np.testing.assert_equal(fixed["at"], [2., 1., 2.])

    def test_every_view_has_the_body_in_it(self):
        scene = stage([ROOF, WALL, DOOR], **swinging())
        frames = [0, 13, 39]
        for name in views.NAMES:
            with self.subTest(name):
                for cell in picture.cells_of(scene, [name], frames):
                    size = [400, round(400*cell["aspect"])]
                    eye = picture.place(cell["eye"], cell["aspect"])
                    axes = np.array([eye["right"], eye["up"], eye["back"]])
                    self.assertLess(np.abs(axes @ axes.T-np.eye(3)).max(), 1e-9)
                    self.assertAlmostEqual(np.linalg.det(axes), 1., places=9)
                    joints = scene.xyz[cell["frame"]] if name not in picture.CLOSE else scene.joint(
                        dict(hand="{}HandMiddle1", foot="{}Foot").get(name.split("-")[-1], "Head").format(name.split("-")[0].capitalize()))[[cell["frame"]]]
                    spot, front = picture.project(joints, eye, size)
                    self.assertTrue((front > 0).all())
                    self.assertTrue(((spot >= 0) & (spot <= size)).all(), (name, spot.min(axis=0), spot.max(axis=0)))

    def test_a_body_that_travels_stays_in_the_picture(self):
        scene = stage(to=(0., 1., 6.), frames=90)
        cells = picture.cells_of(scene, ["side", "front", "follow"], [0, 45, 89])
        for cell in cells:
            spot, _ = picture.project(scene.xyz[cell["frame"]], picture.place(cell["eye"], cell["aspect"]), [300, round(300*cell["aspect"])])
            self.assertTrue(((spot > 0) & (spot < [300, 300*cell["aspect"]])).all())
        self.assertLess(cells[0]["eye"]["wide"], 3.)

    def test_the_opening_is_seen_from_outside_and_the_inside_from_within(self):
        scene = stage([WALL, DOOR], **swinging())
        cameras = picture.Views(scene, [0, 20])
        middle, out = cameras.portal()
        self.assertGreater(out[0], .9)                 # The leaf swings towards +X.
        self.assertLess(np.abs(middle-[.62, .65, 0.]).max(), 1e-6)
        self.assertGreater(cameras.eye("opening", 0)["back"][0], .7)
        self.assertLess(cameras.eye("inside", 0)["back"][0], -.7)

    def test_what_hides_the_body_is_see_through_and_the_rest_is_solid(self):
        behind = dict(name="behind", boxMin=[-1, 0, -.9], boxMax=[1, 2, -.85])
        scene = stage([ROOF, WALL, behind])
        look = lambda name: picture.hiding(scene, 0, picture.place(picture.cells_of(scene, [name], [0])[0]["eye"], 1.), [300, 300])  # noqa: E731
        self.assertEqual(look("top"), [picture.GHOST, 1., 1.])
        roof, wall, back = look("front")
        self.assertLess(wall, .5)
        self.assertEqual(back, 1.)
        # In a film nothing blinks: what is see-through for a moment fades.
        alpha = picture.steady([[1.]]*30+[[.13]]*4+[[1.]]*30)[:, 0]
        self.assertLess(np.abs(np.diff(alpha)).max(), .12)
        self.assertLessEqual(alpha[30:34].max(), .14)

    def test_the_section_cuts_what_is_nearer_than_the_body(self):
        near, far = dict(name="near", boxMin=[.3, 0, -1], boxMax=[.9, 1, 1]), dict(name="across", boxMin=[-.8, .4, -.2], boxMax=[.8, .5, .2])
        scene = stage([near, far])
        eye = picture.Views(scene, [0]).eye("section", 0)
        self.assertGreater(abs(eye["back"][0]), .9)
        if eye["back"][0] < 0:
            scene = stage([dict(near, boxMin=[-.9, 0, -1], boxMax=[-.3, 1, 1]), far])
        arrays = {}
        alpha, cuts = picture._cut(arrays, scene, 0, eye["cut"], [1., 1.])
        self.assertEqual(alpha[0], 0.)
        self.assertEqual([k for k, _ in cuts], [1])
        rest = arrays[f"cut{cuts[0][1]}_points"]
        self.assertAlmostEqual(float(np.ptp(rest[:, 0])), .8, delta=.02)

    def test_a_sheet_stays_readable(self):
        for count, rows in ((1, 1), (6, 2), (12, 3), (16, 2), (6, 6)):
            cells = [dict(row=row, aspect=1.) for row in range(rows) for _ in range(count)]
            columns, wide = picture.layout(cells)
            high = 30+rows*-(-count//columns)*(wide+picture.GAP)
            self.assertLessEqual(columns*(wide+picture.GAP), 1606)
            self.assertLessEqual(high, 1700)
            self.assertGreaterEqual(wide, 200, (count, rows))

    def test_only_what_can_be_drawn_is_admitted(self):
        for args, words in ((dict(views=["front"]), "need a motion.npz"), (dict(film=False), "nothing would be made")):
            with self.assertRaisesRegex(ValueError, words):
                views.validate(args, ".mp4")
        request = dict(views=["front", "top", "side"], frames=list(range(16)))
        views.validate(request, ".npz")
        self.assertEqual(len(request["frames"]), 12)
        with self.assertRaisesRegex(ValueError, "needs a target"):
            views.validate(dict(views=[dict(position=[1, 1, 1])]), ".npz")
        for frame in (40, 41, 80):
            args = dict(views=["front"], frames=[3, frame])
            views.check_frames(args, 40)
            self.assertEqual(args["frames"], [3, 39])
        args = dict(views=["front"], frames=[3, -1])
        with self.assertRaisesRegex(ValueError, "frames 0 to 39"):
            views.check_frames(args, 40)
        self.assertEqual(args["frames"], [3, -1])
        from jsonschema import ValidationError, validate
        schema = plugin.TOOLS["kimodo_review"]["inputSchema"]
        validate(dict(source="jobs/a/motion.npz", views=["front", dict(target="left-hand", yawDegrees=20, widthMetres=.6)], problems=True, film=True), schema)
        for wrong in (["sideways"], [dict(target="nose")], []):
            with self.assertRaises(ValidationError):
                validate(dict(source="jobs/a/motion.npz", views=wrong), schema)
        known = plugin.rlink.capabilities()["capabilities"]
        self.assertEqual(known["reviewViews"], list(views.NAMES))
        self.assertTrue(known["problemSheet"] and known["skinClearance"])
        self.assertNotIn("interaction", plugin.TOOLS["motion_audition"]["inputSchema"]["properties"])

    def test_the_skin_shows_where_it_is_too_deep_and_where_it_only_touches(self):
        scene = stage([dict(name="post", boxMin=[-.05, .9, .02], boxMax=[.05, 1.3, .6])])
        import motion_interaction
        wrong, shown = motion_interaction.look(scene)
        self.assertTrue(any(row.get("obstacle") == "post" for row in wrong))
        self.assertTrue(any("post" in row["text"] for row in shown))
        tones = picture.paint(scene, 5, wrong)
        self.assertGreater((tones == 3).sum(), 20)
        self.assertEqual((picture.paint(stage(), 5, ()) == 3).sum(), 0)

    def test_green_is_only_a_touch(self):
        """Skin that is far inside a solid was painted like good contact when nobody handed over what the checks say."""
        block = dict(name="block", boxMin=[-.4, .8, -.4], boxMax=[.4, 1.2, .4])
        scene = stage([block])
        import motion_skin
        gap = scene.placed.solids[0].distance(scene.skin(5))
        self.assertLess(gap.min(), -.1)
        tones, corners = picture.paint(scene, 5, ()), gap[motion_skin.body()["faces"]]
        green = tones == picture.TOUCH
        self.assertLess(np.abs(corners[green]).min(axis=1).max(initial=0.), .0065)
        # Nobody has to be asked whether this is too deep.
        self.assertTrue((tones[(corners < -.06).all(axis=1)] == picture.DEEP).all())
        # What the checks let pass is neither a touch nor too deep.
        between = (corners < -.008).all(axis=1) & (corners > -.045).all(axis=1)
        self.assertTrue(between.any() and (tones[between] == picture.WITHIN).all())
        self.assertIn("purple", picture.TITLE)

    def test_a_limb_that_goes_through_something_thin_is_red_on_both_sides(self):
        scene = stage()
        hand = scene.joint("LeftHand")[5]
        thin = stage([dict(name="pane", boxMin=[float(hand[0])-.3, float(hand[1])-.066, float(hand[2])-.3], boxMax=[float(hand[0])+.3, float(hand[1])-.06, float(hand[2])+.3])])
        gap = thin.placed.solids[0].distance(thin.skin(5))
        self.assertGreater(gap.min(), -.02)
        rows = [dict(obstacle="pane", part=part, startFrame=0, endFrame=thin.n) for part in ("left-hand", "left-arm")]
        import motion_skin
        red = np.unique(motion_skin.body()["faces"][picture.paint(thin, 5, rows) == picture.DEEP])
        height = thin.skin(5)[red, 1]
        self.assertGreater(len(red), 30)
        self.assertTrue(height.min() < hand[1]-.075 and height.max() > hand[1]-.05)

    def test_film_samples_only_available_source_frames(self):
        options = dict(fps=30, sourceFps=30, start=0, seconds=8)
        with patch.object(picture, "resampled", side_effect=RuntimeError("sampled")) as sample:
            with self.assertRaisesRegex(RuntimeError, "sampled"):
                picture.film(".", None, options, 123)
            np.testing.assert_allclose(sample.call_args.args[1], np.arange(123))
            # Frame 1 uses the earlier of the two equally near samples.
            with self.assertRaisesRegex(RuntimeError, "sampled"):
                picture.film(".", None, dict(options, sourceFps=60, frames=[0, 1, 2]), 60)

    def test_the_film_shows_what_the_checks_say(self):
        block = dict(name="block", boxMin=[-.4, .8, -.4], boxMax=[.4, 1.2, .4])
        scene, given = stage([block]), {}

        def drawn(shown, cells, folder, widths, wrong=(), **more):
            given.update(wrong=wrong, frames=shown.n)
            raise RuntimeError("enough")
        rows = [dict(obstacle="block", part="torso", startFrame=6, endFrame=7), dict(obstacle="block", part="head", startFrame=7, endFrame=8), dict(obstacle="block", part="left-arm", startFrame=0, endFrame=scene.n)]
        with patch.object(picture, "draw", drawn), patch.object(picture, "found_in", return_value=(rows, [])), self.assertRaisesRegex(RuntimeError, "enough"):
            picture.film(".", scene, dict(fps=24, sourceFps=30, start=.1, seconds=8), scene.n)
        # The film begins at frame 3 and shows 4.25, 5.5, 6.75, 8 ... Frame 7 alone lies between two of them and still shows, in the nearer one.
        self.assertEqual([(row["part"], row["startFrame"], row["endFrame"]) for row in given["wrong"]], [("torso", 3, 4), ("head", 3, 4), ("left-arm", 0, given["frames"])])
        # Rows that end before the film starts are not in it.
        self.assertEqual(picture.on_film([dict(part="head", startFrame=0, endFrame=2)], np.arange(3., 20., 1.25)), [])

    def test_a_film_that_cannot_be_judged_says_so(self):
        titles = []
        with patch.object(picture, "found_in", side_effect=ValueError("no")), patch.object(picture, "draw", side_effect=RuntimeError("enough")):
            wrong, title = picture.judged(stage(), np.arange(5.))
        self.assertEqual(wrong, [])
        self.assertIn("NOT CHECKED", title)

    # ------------------------------------------------ with Blender

    def job(self, scene, **args):
        """Run a review job on this take without a scene of its own."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name).resolve()
        for sub in ("jobs/"+"b"*32, "inbox", "motions"):
            (home / sub).mkdir(parents=True)
        source = home / "inbox/a.npz"
        np.savez(source, posed_joints=scene.xyz.astype(np.float32), global_rot_mats=scene.turned.astype(np.float32), local_rot_mats=scene.local.astype(np.float32),
                 root_positions=scene.root.astype(np.float32))
        with patch.object(plugin, "HOME", home), patch.object(engine, "HOME", home), patch("motion_around.of_source", return_value=scene):
            return engine.review(home / "jobs" / ("b"*32), source, dict(args, source="inbox/a.npz")), home / "motions" / ("b"*32), source

    def test_views_and_problems_are_drawn_and_named_in_the_receipt(self):
        scene = stage([ROOF, dict(name="post", boxMin=[-.05, .9, .02], boxMax=[.05, 1.3, .6])])
        summary, folder, source = self.job(scene, views=["front", "top"], frames=[0, 20], problems=True)
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["problems.png", "report.json", "views.png"])
        self.assertEqual(sorted(summary["files"]), ["problems.png", "report.json", "views.png"])
        self.assertTrue(any("post" in row["text"] for row in summary["problems"]))
        sheet = cv2.imread(str(folder / "views.png"))
        self.assertEqual([sheet.shape[1], sheet.shape[0]], [summary["sheets"][0][key] for key in ("width", "height")])
        # Red skin, blue left limbs and orange right limbs are in it.
        b, g, r = (sheet[:, :, k].astype(int) for k in range(3))
        self.assertGreater(((r > 120) & (g < 60) & (b < 60)).sum(), 30)
        self.assertGreater(((b > r+30) & (b > 110)).sum(), 500)
        self.assertGreater(((r > b+50) & (g > 80)).sum(), 500)
        self.assertEqual(link.kind("views.png", {}), ("image", "preview"))
        self.assertEqual((summary["frameCount"], summary["sourceStart"], summary["sourceEnd"], summary["sourceSha256"]), (2, 0, 21, link.sha256(source)))

    def test_problems_never_cost_the_views(self):
        """Both together on a take with several findings. The sheet looked for its captions by comparing cells, which hold arrays."""
        scene = stage([ROOF, dict(name="post", boxMin=[-.05, .9, .02], boxMax=[.05, 1.3, .6]), dict(name="rail", boxMin=[-.6, .7, -.1], boxMax=[-.1, .9, .1])])

        def painted(shown, cells, folder, widths, wrong=(), **more):
            for cell, wide in zip(cells, widths):
                cell.update(size=[wide, round(wide*cell["aspect"])], shot=picture.place(cell["eye"], cell["aspect"]))
            return [np.full((cell["size"][1], cell["size"][0], 3), 90, np.uint8) for cell in cells]
        with patch.object(picture, "draw", painted):
            summary, folder, _ = self.job(scene, views=["front", "side"], frames=[0, 10, 20, 30], problems=True)
            self.assertGreater(len(summary["problems"]), 1)
            self.assertTrue((folder / "views.png").is_file() and (folder / "problems.png").is_file())
        whole = picture.sheet

        def broken(*args, captions=None, **more):
            if captions is not None:
                raise ValueError("no")
            return whole(*args, captions=captions, **more)
        with patch.object(picture, "draw", painted), patch.object(picture, "sheet", broken):
            summary, folder, _ = self.job(scene, views=["front"], frames=[0, 10], problems=True)
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["report.json", "views.png"])
        self.assertIn("problems.png could not be put together", summary["warnings"][0])
        self.assertTrue(summary["problems"])

    def test_without_a_graphics_card_the_processor_draws(self):
        scene, frames = stage([ROOF]), [0]
        cells = picture.cells_of(scene, ["front"], frames)
        with tempfile.TemporaryDirectory() as tmp:
            image, = picture.draw(scene, cells, tmp, [160], engine="cycles")
        self.assertEqual(image.shape[1], 160)
        self.assertGreater(image.std(), 10)

    def test_a_film_has_every_frame_from_two_sides(self):
        scene = stage([ROOF, DOOR], frames=12, **swinging(12))
        with tempfile.TemporaryDirectory() as tmp:
            sheet = picture.film(tmp, scene, dict(fps=24, sourceFps=30, start=0, seconds=2, view="front"), 12)
            reader = cv2.VideoCapture(str(Path(tmp) / "review.mp4"))
            count, size = int(reader.get(cv2.CAP_PROP_FRAME_COUNT)), (reader.get(cv2.CAP_PROP_FRAME_WIDTH), reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
            reader.release()
            self.assertEqual((count, size), (10, (960., 480.)))
            self.assertEqual(sheet["frames"], [0, 1, 2, 4, 5, 6, 8, 9, 10, 11])
            self.assertTrue((Path(tmp) / "sheet.png").is_file())


if __name__ == "__main__":
    unittest.main()
