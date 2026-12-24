"""What check_native_run.py asks of a file that was written into a Blender project. Apache-2.0, see LICENSE-APACHE.

Runs in a process of its own, because it loads bpy. Reads ask.json and poses.npy in the folder it is given, writes told.json there."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(output, asset, names, expected):
    status = bpy.ops.wm.open_mainfile(filepath=output, load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    require("FINISHED" in status and (scene.frame_start, scene.frame_end) == (1, 61)
            and scene.render.fps / scene.render.fps_base == 30, "Wrong scene range or rate")
    require("Actor" in scene.objects and {"Raise", "Lower"} <= set(bpy.data.actions.keys()), "Original contents missing")
    rig = scene.objects[asset]
    require(len(rig.pose.bones) == 77 and tuple(rig.animation_data.action.frame_range) == (1, 61), "Wrong action")
    peak = 0.
    for i, row in enumerate(expected):
        scene.frame_set(i+1)
        xyz = np.array([tuple(rig.matrix_world @ rig.pose.bones[n].head) for n in names])
        error = float(np.linalg.norm(xyz-row[:, [0, 2, 1]]*[1, -1, 1], axis=1).max())
        require(error <= .0002, "Native Blender pose mismatch")
        peak = max(peak, error)
    return dict(maxPositionErrorMetres=peak, framesChecked=61, originalActions=["Raise", "Lower"],
                newAction=rig.animation_data.action.name)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    asked = json.loads((folder/"ask.json").read_text("utf8"))
    told = check(asked["output"], asked["asset"], asked["names"], np.load(folder/"poses.npy", allow_pickle=False))
    (folder/"told.json").write_text(json.dumps(told), "utf8")
