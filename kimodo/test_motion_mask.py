"""What a take does with its face reaches the GLB by name, and loose parts reach the pictures."""
import json
import struct
import unittest

import numpy as np

import motion_alive as alive
import motion_chains
import motion_face
import motion_glb
import motion_keys
import motion_mask
import motion_speech as speech
import motion_take
import motion_timeline as timeline
import test_motion_keys
from test_motion_alive import stand
from test_motion_timeline import pose

WORDS = [dict(text="Please", startMs=300, endMs=600), dict(text="open", startMs=700, endMs=1000), dict(text="the", startMs=1000, endMs=1100), dict(text="door.", startMs=1100, endMs=1500)]


def opened(raw):
    """The document and a reader of its accessors."""
    size = struct.unpack("<I", raw[12:16])[0]
    doc, blob = json.loads(raw[20:20+size]), raw[28+size:]

    def numbers(k):
        row = doc["accessors"][k]
        view = doc["bufferViews"][row["bufferView"]]
        return np.frombuffer(blob, "<f4", count=row["count"]*motion_glb.WIDTH[row["type"]], offset=view["byteOffset"]).reshape(row["count"], -1)
    return doc, numbers


class MaskTests(test_motion_keys.KeyTests):
    def take(self, **more):
        self.author(poses=[stand(0), stand(60)], **more)
        job = self.home/"jobs"/f"{self.count:032x}"
        return motion_take.load(job/"motion.npz", folder=job, args=more, result={})

    def test_the_curves_of_the_face_are_morph_targets_with_their_names(self):
        take = self.take(face=True, speech=dict(words=WORDS))
        doc, numbers = opened(motion_glb.build(take, "Talk", ()))
        mesh = next(row for row in doc["meshes"] if "targetNames" in row.get("extras", {}))
        self.assertEqual(mesh["extras"]["targetNames"], list(motion_mask.TARGETS))
        self.assertTrue(all(len(part["targets"]) == len(motion_mask.TARGETS) for part in mesh["primitives"]))
        node = next(k for k, row in enumerate(doc["nodes"]) if row.get("mesh") == doc["meshes"].index(mesh))
        clip = doc["animations"][0]
        channel = next(row for row in clip["channels"] if row["target"] == dict(node=node, path="weights"))
        curves = numbers(clip["samplers"][channel["sampler"]]["output"]).reshape(take["frames"], -1)
        face = take["bodies"][0]["face"]
        for k, name in enumerate(motion_mask.TARGETS):
            np.testing.assert_allclose(curves[:, k], face.get(name, 0.*curves[:, k]), atol=1e-6, err_msg=name)
        # Whatever the engine can write has a shape that shows it.
        self.assertEqual(set(face)-set(motion_mask.TARGETS), set())
        self.assertTrue({name for shape in motion_face.SHAPES.values() for name in shape} <= set(motion_mask.TARGETS))
        parts = motion_mask.build(take["bodies"][0]["rig"], 1.)
        self.assertTrue(all(max(np.abs(part["offsets"][k]).max() for part in parts.values()) > 5e-4 for k in range(len(motion_mask.TARGETS))))
        jaw = parts["lips"]["offsets"][motion_mask.TARGETS.index("jawOpen")]
        self.assertLess(jaw[:, 1].min(), -.02)

    def test_a_take_without_a_face_has_no_mask(self):
        doc, _ = opened(motion_glb.build(self.take(layers={}), "Plain", ()))
        self.assertFalse(any("targetNames" in row.get("extras", {}) for row in doc["meshes"]))

    def test_loose_parts_have_a_surface_to_draw(self):
        t = np.arange(4)[:, None, None]
        line = lambda x: np.array([[x, 1.-.1*k, 0.] for k in range(5)])[None]+0.*t  # noqa: E731
        rows = [dict(name="braid", kind="hair", radius=.02, at=line(1.)), *(dict(name=f"cape.{c}", kind="cape", cloth="cape", column=c, radius=.01, at=line(.1*c)) for c in (2, 0, 1))]
        points, faces, kinds = motion_chains.surface(rows)
        self.assertEqual((points.shape[0], len(kinds)), (4, len(faces)))
        self.assertLess(faces.max(), points.shape[1])
        sheet = points[0][np.unique(faces[np.array(kinds) == "cape"])]
        self.assertAlmostEqual(np.ptp(sheet[:, 0]), .2, places=6)
        self.assertAlmostEqual(np.ptp(points[0][:, 1]), .4, delta=.03)

    def test_who_reaches_looks_there_first(self):
        at = dict(position=[-.45, 1.25, .45], palm="down")
        poses = [stand(0), stand(30), stand(52, rightHand=at), stand(70, rightHand=at), stand(100, rightHand=dict(relax=True)), stand(140)]
        rows = alive.reaches(dict(poses=poses))
        self.assertEqual([(row[0], row[2], row[3]) for row in rows], [("right", 52, 70)])
        small = alive.reaches(motion_keys.fit(dict(poses=poses, characterScale=.75)))
        np.testing.assert_allclose(small[0][4], np.array(at["position"])/.75)      # once: a child looks at its hand, not above it
        _, _, plain = self.author(poses=poses, layers={})
        _, _, lively = self.author(poses=poses, layers=dict(alive=.6))
        ahead = lambda tracks: np.degrees(np.arctan2(tracks["global_rot_mats"][:, 6, 0, 2], tracks["global_rot_mats"][:, 6, 2, 2]))  # noqa: E731
        turned = ahead(lively)-ahead(plain)
        self.assertLess(turned[44], -8.)                      # to the right, before the hand is there
        look = alive.Life(dict(poses=poses, layers=dict(alive=.6)), 141).attention()[0][1]
        self.assertGreater(look[44], .95)
        self.assertLess(look[130], .01)                       # afterwards he looks around as anybody does
        np.testing.assert_allclose(lively["posed_joints"][52:70, 42], plain["posed_joints"][52:70, 42], atol=.02)
        # A head that is written goes along with the shoulder and does nothing more.
        keyed = [dict(p, head=dict(yawDegrees=0)) for p in poses]
        self.assertLess(np.abs(ahead(self.author(poses=keyed, layers=dict(alive=.6))[2])-ahead(self.author(poses=keyed, layers={})[2]))[30:60].max(), 7.)

    def test_a_held_hit_gives_way_and_is_itself_again_at_the_next_pose(self):
        rows = [pose(frame=0), pose(frame=20, accent=1.), pose(frame=30, ease="hold"), pose(frame=50, spine=dict(leanDegrees=20))]
        give = timeline.yields(60, rows)
        self.assertEqual((give[20], give[50]), (0., 0.))
        self.assertGreater(give[30], .9)
        self.assertEqual(timeline.yields(60, [rows[0], rows[1], rows[3]]).max(), 0.)

    def test_words_get_the_gesture_that_they_mean(self):
        kinds = {text: speech.meaning(dict(text=text), None) for text in ("open", "door", "\u6253\u5f00\u3002", "\u8f66\u95e8", "\u5b89\u5168\u5e26\u3002", "\u5173\u95e8\uff0c", "\u8d70\uff01", "table")}
        self.assertEqual(list(kinds.values()), ["unlock", "point", "unlock", "point", "fasten", "shut", "go", "beat"])
        # Who listens first stands with hanging arms and shifts his weight.
        args = motion_keys.prepared(dict(poses=[stand(0)], speech=dict(words=[dict(w, startMs=w["startMs"]+4000, endMs=w["endMs"]+4000) for w in WORDS], heard=[dict(startMs=0, endMs=3800)], gestures=.8)))
        early = [p for p in args["poses"] if 0 < p["frame"] < 100]
        self.assertFalse(any("leftHand" in p for p in early))
        self.assertTrue(any("pelvis" in p for p in early))


if __name__ == "__main__":
    unittest.main()
