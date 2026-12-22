"""Loose parts hang, trail, lie on the skin, and are delivered as chains of fixed length."""
import json
import unittest

import numpy as np

import motion_chains as chains
import motion_hyperlink as link
import motion_keys
import plugin
import test_motion_keys
from test_motion_timeline import BOTH, pose

SK, NAMES = test_motion_keys.SK, list(test_motion_keys.NAMES)
PARTS = [dict(name="ponytail", kind="hair"), dict(name="scarf", kind="scarf"), dict(name="cloak", kind="cape"), dict(name="ear_right", kind="ear"), dict(name="tail", kind="tail")]


class ChainTests(test_motion_keys.KeyTests):
    def turning(self, **more):
        poses = [pose(frame=0), dict(pose(frame=20), move="turn"), pose(frame=40, pelvis=dict(position=[0, .98, 0], yawDegrees=120)), pose(frame=100, pelvis=dict(position=[0, .98, 0], yawDegrees=120))]
        return self.author(poses=poses, **more)

    def test_parts_trail_a_turn_and_come_to_rest(self):
        _, _, tracks = self.turning()
        places, cloth, _ = chains.simulate(PARTS, tracks["posed_joints"], tracks["global_rot_mats"], NAMES)
        self.assertEqual([p["name"] for p in cloth.parts], [p["name"] for p in PARTS])
        self.assertLess(cloth.stretch, .06)
        self.assertTrue(np.isfinite(places).all())
        tail = places[:, cloth.parts[0]["ids"][0][-1]]
        # Before anything moves it hangs. In the turn it lags behind the head, at the end it is quiet again.
        self.assertLess(np.abs(np.diff(tail[:18], axis=0)).max(), 2e-3)
        head = tracks["posed_joints"][:, 6]
        behind = lambda f: np.degrees(np.arctan2(*(tail[f]-head[f])[[0, 2]]))  # noqa: E731
        face = lambda f: np.degrees(np.arctan2(*tracks["global_rot_mats"][f, 6][[0, 2], 2]))  # noqa: E731
        lag = [(face(f)+180.-behind(f)+180.) % 360.-180. for f in range(100)]
        self.assertGreater(max(lag[22:42]), 15.)
        self.assertLess(min(lag[36:70]), -4.)
        self.assertLess(np.linalg.norm(np.diff(tail[88:], axis=0), axis=1).max(), .012)

    def test_nothing_ends_inside_the_body_and_pieces_keep_their_length(self):
        _, _, tracks = self.turning()
        places, cloth, _ = chains.simulate(PARTS, tracks["posed_joints"], tracks["global_rot_mats"], NAMES)
        a, b, radius = chains.capsules(tracks["posed_joints"], tracks["global_rot_mats"], NAMES)
        loose = np.flatnonzero(cloth.free > 0)
        for f in range(0, 100, 3):
            out, push = chains._slide(places[f, loose], a[f], b[f], radius, np.zeros(len(loose)))
            self.assertLess(push.max(), .02, f)
        for part in cloth.parts:
            for ids in part["ids"]:
                long = np.linalg.norm(np.diff(places[:, ids], axis=1), axis=2)
                np.testing.assert_allclose(long, part["length"]/(len(ids)-1), atol=1e-6)

    def test_a_strap_is_fixed_at_both_ends_and_wind_blows(self):
        _, _, tracks = self.author(poses=[pose(frame=0), pose(frame=60)])
        strap = dict(name="strap", kind="strap", at=[.14, .15, .1], end=dict(joint="pelvis", at=[-.17, .05, .02]), length=.75, segments=10)
        places, cloth, _ = chains.simulate([strap, dict(name="flag", kind="scarf"), dict(name="blown", kind="scarf", wind=[0, 0, -9])], tracks["posed_joints"], tracks["global_rot_mats"], NAMES)
        hip = tracks["posed_joints"][:, 0]+tracks["global_rot_mats"][:, 0] @ [-.17, .05, .02]
        np.testing.assert_allclose(places[:, cloth.parts[0]["ids"][0][-1]], hip, atol=1e-6)
        still, blown = (places[-1, cloth.parts[k]["ids"][0][-1]] for k in (1, 2))
        self.assertLess(blown[2], still[2]-.15)

    def test_a_loop_closes(self):
        swing = lambda f, x: pose(frame=f, pelvis=dict(position=[x, .97, 0]))  # noqa: E731
        _, _, tracks = self.author(poses=[swing(0, 0), swing(15, .1), swing(30, 0), swing(45, -.1), swing(60, 0)])
        places, _, _ = chains.simulate(PARTS[:1], tracks["posed_joints"], tracks["global_rot_mats"], NAMES)
        self.assertIsNotNone(chains.closed(tracks["posed_joints"]))
        self.assertLess(np.abs(places[0]-places[-1]).max(), 1e-6)
        self.assertLess(np.abs((places[1]-places[0])-(places[-1]-places[-2])).max(), .01)

    def test_a_job_delivers_them(self):
        self.assertIn("chains", plugin.TOOLS["motion_keyframe"]["inputSchema"]["properties"])
        result, _, tracks = self.turning(chains=PARTS[:3])
        job = self.home / "jobs" / f"{self.count:032x}"
        saved = json.loads((job / "chains.json").read_text("utf8"))
        self.assertEqual((saved["schema"], saved["frames"], len(saved["chains"])), (chains.SCHEMA_ID, 101, 7))
        self.assertEqual([p["name"] for p in result["chains"]["parts"]], ["ponytail", "scarf", "cloak"])
        row = saved["chains"][0]
        line, quats = chains.unpack(row["positions"], 101, row["points"], 3), chains.unpack(row["quaternions"], 101, row["points"]-1, 4)
        # Every piece can be drawn from its rotation alone.
        down = test_motion_keys.Rotation.from_quat(quats.reshape(-1, 4)).apply([0, -row["pieceMetres"], 0]).reshape(101, -1, 3)
        np.testing.assert_allclose(line[:, :-1]+down, line[:, 1:], atol=2e-5)
        self.assertEqual([r["column"] for r in saved["chains"] if r.get("cloth") == "cloak"], [0, 1, 2, 3, 4])
        self.assertIn("chains.json", list(link.outputs("motion_keyframe", {}, result)))
        self.assertEqual(link.kind("chains.json", {}), ("motion.chains", "metadata"))

    def test_mistakes_are_told(self):
        base = dict(poses=[dict(frame=0, support=BOTH)], frames=9)
        for rows, message in (([dict(name="a", kind="hair"), dict(name="a", kind="ear")], "used twice"), ([dict(name="a", kind="hair", width=1)], "belong to a cape"),
                              ([dict(name="a", kind="cape", end=dict(joint="pelvis", at=[0, 0, 0]))], "hangs freely"), ([dict(name="a", kind="rope", direction=[0, 0, 0])], "must not be zero"),
                              ([dict(name=f"c{i}", kind="cape", segments=16, columns=9) for i in range(4)], "more than 480 points")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                motion_keys.validate(dict(base, chains=rows))
        # The right one of a pair is mirrored by its name.
        self.assertEqual(chains.filled(dict(name="ear_right", kind="ear"))["at"][0], -chains.KINDS["ear"]["at"][0])


if __name__ == "__main__":
    unittest.main()
