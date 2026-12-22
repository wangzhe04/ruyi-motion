"""The face and the loose parts stay with a take that is cut, joined, retimed, looped, edited or performed again."""
import base64
import json
import unittest

import numpy as np

import compose
import motion_carry as carry
import motion_chains
import motion_face
import motion_hyperlink as link
import motion_perform as perform
import motion_take
import motion_view
from plugin import read
import test_motion_keys
from test_motion_alive import stand
from test_motion_timeline import pose

SK = test_motion_keys.SK
SAY = [dict(text="one", startMs=300, endMs=700), dict(text="more", startMs=1000, endMs=1500), dict(text="word", startMs=1600, endMs=2100)]


class CarryTests(test_motion_keys.KeyTests):
    def take(self, poses, name="motion_keyframe", **more):
        """A finished job with its request, as plugin.submit leaves it."""
        self.author(poses=poses, **more)
        job = self.home/"jobs"/f"{self.count:032x}"
        (job/"request.json").write_text(json.dumps(dict(name=name, args=dict(poses=poses, **more))), "utf8")
        return f"jobs/{job.name}/motion.npz"

    def run_job(self, work, **args):
        self.count += 1
        job = self.home/"jobs"/f"{self.count:032x}"
        job.mkdir()
        return job, work(job, args, lambda stage: None)

    def compose(self, **args):
        return self.run_job(compose.compose, blender=False, unreal=False, **args)

    def speaker(self, **more):
        return self.take([stand(0), stand(40, head=dict(yawDegrees=40)), stand(80)], face=True, speech=dict(words=SAY), chains=[dict(name="braid", kind="hair")], **more)

    def test_a_cut_takes_its_frames_along(self):
        source = self.speaker()
        old = carry.face_of(source)
        job, result = self.compose(clips=[dict(source=source, startFrame=10, endFrame=60)])
        new = motion_face.opened(job/"face.json", 50)
        self.assertEqual(set(new), set(old))
        for name in old:
            np.testing.assert_allclose(new[name], old[name][10:60], atol=1e-6)
        self.assertTrue(result["face"]["speaks"])
        self.assertEqual([row["name"] for row in result["chains"]["parts"]], ["braid"])
        self.assertTrue({"face.json", "chains.json"} <= set(link.outputs("motion_compose", {}, result)))

    def test_a_join_fades_the_faces_and_swings_the_hair_through(self):
        source, plain = self.speaker(), self.take([stand(0), stand(50)], layers={})
        job, result = self.compose(clips=[dict(source=source), dict(source=plain), dict(source=source, startFrame=5, speed=1.5)], blendFrames=8)
        new, old = motion_face.opened(job/"face.json", result["frames"]), carry.face_of(source)
        first, second = (seam["startFrame"] for seam in result["seams"])
        np.testing.assert_allclose(new["jawOpen"][:first], old["jawOpen"][:first], atol=1e-6)
        self.assertEqual(new["jawOpen"][first+8:second].max(), 0.)
        # One and a half times as fast: frame 10 of the third clip shows frame 5+15 of the source.
        self.assertAlmostEqual(new["jawOpen"][second+20], old["jawOpen"][35], places=5)
        saved = read(job/"chains.json")
        row = saved["chains"][0]
        at = motion_chains.unpack(row["positions"], result["frames"], row["points"], 3)
        # No step of any point is longer than those of a body that turns its head.
        self.assertLess(np.linalg.norm(np.diff(at, axis=0), axis=-1).max(), .12)
        self.assertEqual(saved["made"]["chains"][0]["name"], "braid")
        # And once more from the joined take, which has no request that knows of hair.
        again, more = self.compose(clips=[dict(source=f"jobs/{job.name}/motion.npz", startFrame=0, endFrame=40)])
        self.assertTrue((again/"chains.json").is_file() and "face" in more)

    def test_a_loop_closes_face_and_hair(self):
        source = self.take([stand(0), stand(40, head=dict(yawDegrees=30)), stand(80)], face=True, layers=dict(alive=1), chains=[dict(name="tail", kind="tail")])
        job, result = self.compose(clips=[dict(source=source, startFrame=2, endFrame=79)], loopMode="inPlace")
        face, n = motion_face.opened(job/"face.json"), result["frames"]
        for name, track in face.items():
            self.assertAlmostEqual(track[0], track[-1], places=5, msg=name)
        row = read(job/"chains.json")["chains"][0]
        at = motion_chains.unpack(row["positions"], n, row["points"], 3)
        self.assertLess(np.linalg.norm(at[0]-at[-1], axis=-1).max(), .02)

    def test_a_loop_on_the_spot_keeps_the_wind_of_the_walk(self):
        walk = self.take([pose(frame=0, support=["left-foot@ground", "right-foot@ground"], pelvis=dict(position=[0, .98, 0]), move="walk"),
                          pose(frame=120, support=["left-foot@ground", "right-foot@ground"], pelvis=dict(position=[0, .98, 5.4]))], layers={}, chains=[dict(name="scarf", kind="scarf")])
        lean = {}
        for mode in ("travel", "inPlace"):
            job, result = self.compose(clips=[dict(source=walk, startFrame=50, endFrame=82)], loopMode=mode)
            data, row = dict(np.load(job/"motion.npz")), read(job/"chains.json")["chains"][0]
            at = motion_chains.unpack(row["positions"], result["frames"], row["points"], 3)
            lean[mode] = (at[:, -1]-data["posed_joints"][:, 3])[:, 2].mean()
        self.assertAlmostEqual(lean["travel"], lean["inPlace"], delta=.02)
        self.assertLess(lean["inPlace"], -.12)

    def test_another_performance_keeps_the_face_unless_it_makes_one(self):
        source = self.speaker()
        old = carry.face_of(source)
        job, result = self.run_job(perform.perform, source=source, style=dict(tired=.5))
        kept = motion_face.opened(job/"face.json")
        np.testing.assert_allclose(kept["jawOpen"], old["jawOpen"], atol=1e-6)
        self.assertIn("chains", result)
        eyes = lambda name: np.load(self.home/name)["local_rot_mats"][:, [8, 9, 10]]  # noqa: E731
        np.testing.assert_allclose(eyes(f"jobs/{job.name}/motion.npz"), eyes(source), atol=1e-5)
        # New words take the old mouth away and turn the jaw once, not twice.
        job, _ = self.run_job(perform.perform, **perform.prepared(dict(source=source, speech=dict(words=[dict(text="aah", startMs=1500, endMs=2300)]))))
        new = motion_face.opened(job/"face.json")
        self.assertEqual(new["jawOpen"][:30].max(), 0.)
        jaw = eyes(f"jobs/{job.name}/motion.npz")[:, 0]
        self.assertAlmostEqual(np.degrees(np.arccos(np.clip((np.trace(jaw, axis1=1, axis2=2)-1)/2, -1, 1))).max(), motion_face.OPEN*new["jawOpen"].max(), delta=.5)
        job, result = self.run_job(perform.perform, source=source, style=dict(proud=.3), face=False)
        self.assertNotIn("face", result)
        np.testing.assert_allclose(eyes(f"jobs/{job.name}/motion.npz"), np.broadcast_to(np.eye(3), (81, 3, 3, 3)), atol=1e-5)

    def test_an_edit_of_a_base_keeps_them(self):
        source = self.speaker()
        result, _, _ = self.author(base=dict(source=source), poses=[dict(frame=20, spine=dict(leanDegrees=0)), dict(frame=40, spine=dict(leanDegrees=12)), dict(frame=60, spine=dict(leanDegrees=0))])
        job = self.home/"jobs"/f"{self.count:032x}"
        np.testing.assert_allclose(motion_face.opened(job/"face.json")["jawOpen"], carry.face_of(source)["jawOpen"], atol=1e-6)
        self.assertIn("chains", result)

    def test_a_damaged_file_costs_only_itself(self):
        source = self.speaker()
        file = (self.home/source).with_name("face.json")
        saved = read(file)
        file.write_text(json.dumps(dict(saved, frames=saved["frames"]+1)), "utf8")
        job, result = self.compose(clips=[dict(source=source, startFrame=0, endFrame=60)])
        self.assertTrue(any("face of clip 1 was left out" in text for text in result["warnings"]))
        self.assertTrue((job/"chains.json").is_file() and not (job/"face.json").exists())

    def test_the_player_gets_lids_look_and_mouth(self):
        source = self.speaker()
        job = (self.home/source).parent
        take = motion_take.load(job/"motion.npz", folder=job, args={}, result={})
        self.assertEqual(take["notes"], [])
        face, n = motion_view.describe(take)["characters"][0]["face"], take["frames"]
        rows = {name: np.frombuffer(base64.b64decode(text), "i1" if name == "look" else "u1") for name, text in face.items()}
        self.assertEqual({name: len(row) for name, row in rows.items() if name in ("lids", "look", "jaw")}, dict(lids=2*n, look=2*n, jaw=n))
        old = carry.face_of(source)
        np.testing.assert_allclose(rows["lids"][::2]/255., old["eyeBlinkLeft"], atol=.003)
        # A head that turns to its left is led by eyes that look to its left.
        head = int(np.argmax(np.abs(rows["look"][::2])))
        self.assertLess(head, 40)
        self.assertGreater(rows["look"][2*head], 8)


if __name__ == "__main__":
    unittest.main()
