"""Open a motion.glb in Blender and compare its joints, things and skin with the master: python verify_motion_glb.py motion.glb motion.npz

Not part of a job. The engine checks every file with numpy, this one asks another program."""
import json
from pathlib import Path
import struct
import sys

import bpy
import numpy as np


def extras(path):
    raw = Path(path).read_bytes()
    return json.loads(raw[20:20+struct.unpack_from("<I", raw, 12)[0]])["extras"]


def verify(path, master):
    known = extras(path)
    size = known["characters"][0].get("characterScale", 1.)
    with np.load(master, allow_pickle=False) as data:
        # Blender's importer turns Y up into Z up.
        expected = data["posed_joints"].astype(float)*size @ np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]]).T
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = known["fps"]
    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(Path(path).resolve())):
        raise RuntimeError("Blender cannot open the file")
    rig = next(obj for obj in scene.objects if obj.type == "ARMATURE")
    names, count = known["characters"][0]["joints"], known["frames"]
    if len(expected) != count or set(names)-set(rig.pose.bones.keys()):
        raise ValueError("Wrong length or bones")
    figure = next(obj for obj in scene.objects if obj.type == "MESH" and obj.find_armature() == rig)
    frames, worst, away = np.unique(np.linspace(0, count-1, min(count, 25), dtype=int)).tolist(), 0., []
    for frame in frames:
        scene.frame_set(frame)
        found = np.array([tuple(rig.matrix_world @ rig.pose.bones[name].head) for name in names])
        worst = max(worst, float(np.linalg.norm(found-expected[frame], axis=1).max()))
        skin = figure.evaluated_get(bpy.context.evaluated_depsgraph_get())
        points = np.empty(3*len(skin.data.vertices), np.float32)
        skin.data.vertices.foreach_get("co", points)
        world = np.array(skin.matrix_world)
        points = points.reshape(-1, 3) @ world[:3, :3].T+world[:3, 3]
        # The skin stays with the bones: no vertex is left behind.
        away.append(float(np.linalg.norm(points[:, None]-found[None], axis=-1).min(axis=1).max()))
    report = dict(file=str(path), framesChecked=len(frames), joints=len(names), maxPositionErrorMetres=worst, farthestSkinMetres=max(away), vertices=len(figure.data.vertices),
                  objects=sorted(obj.name for obj in scene.objects if obj not in (rig, figure)))
    if worst > .001 or max(away) > .3*size:
        raise ValueError(report)
    return report


if __name__ == "__main__":
    print(json.dumps(verify(*sys.argv[1:3]), ensure_ascii=False))
