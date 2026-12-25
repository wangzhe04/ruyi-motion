"""One Blender file and one FBX with everybody of a scene: an armature per performer on a common clock, and the things between them.

Runs in a process of its own, in the folder of the job. It reads only the job's own files and opens what it wrote once more. The surfaces of things
that are no plain boxes come from the engine as points and faces: no module of it is loaded here.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from scipy.spatial.transform import Rotation

from bake import at_rest, AXES, build, digest, tolerance


def cube(low, high):
    low, high = np.array(low, float), np.array(high, float)
    return np.array([[high[axis] if k >> axis & 1 else low[axis] for axis in range(3)] for k in range(8)]), [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]]


def shape(box, home):
    points, faces = (box["mesh"]["points"], box["mesh"]["faces"]) if "mesh" in box else cube(box["boxMin"], box["boxMax"])
    return np.asarray(points, float)-home, [list(map(int, face)) for face in faces]


def solid(scene, name, points, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata((points @ AXES.T).tolist(), [], faces)
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def moving(ob, turned, at):
    """Keys for a thing in every frame, on the short way round."""
    ob.rotation_mode = "QUATERNION"
    quat = Rotation.from_matrix(AXES @ turned @ AXES.T).as_quat()
    quat[1:] *= np.cumprod(np.where((quat[1:]*quat[:-1]).sum(axis=1) < 0, -1., 1.))[:, None]
    action = bpy.data.actions.new(ob.name)
    ob.animation_data_create().action = action
    frames = np.arange(1, len(at)+1)
    for path, values in (("location", at @ AXES.T), ("rotation_quaternion", quat[:, [3, 0, 1, 2]])):
        for index, row in enumerate(values.T):
            curve = action.fcurves.new(path, index=index, action_group="Transform")
            curve.keyframe_points.add(len(row))
            curve.keyframe_points.foreach_set("co", np.column_stack((frames, row)).ravel())
            for key in curve.keyframe_points:
                key.interpolation = "LINEAR"
            curve.update()
    if hasattr(action, "slots") and len(action.slots):
        ob.animation_data.action_slot = action.slots[0]


def readback(people, count, fps):
    """Everybody stands where the masters say, in both files."""
    worst = {}
    for name in ("scene.blend", "scene.fbx"):
        path = str(Path(name).resolve(strict=True))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if name.endswith(".blend"):
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
        else:
            bpy.ops.import_scene.fbx(filepath=path, use_anim=True, anim_offset=0., use_prepost_rot=True, use_image_search=False, use_custom_props=False)
        scene, peak = bpy.context.scene, 0.
        if abs(scene.render.fps/scene.render.fps_base-fps) > .001:
            raise ValueError(f"Wrong frame rate in {name}")
        for frame in np.unique(np.linspace(0, count-1, min(count, 24)).astype(int)).tolist():
            scene.frame_set(frame+1)
            for who, (names, expected) in people.items():
                rig = scene.objects.get(who)
                if rig is None or rig.type != "ARMATURE" or len(rig.pose.bones) != len(names):
                    raise ValueError(f"{name} has no armature {who}")
                xyz = np.array([tuple(rig.matrix_world @ rig.pose.bones[n].head) for n in names])
                peak = max(peak, float(np.linalg.norm(xyz-expected[frame], axis=1).max()))
        if peak > max(tolerance(expected) for _, expected in people.values())*3:
            raise ValueError(f"{name} differs by {peak} m from the motions")
        worst[name] = dict(sha256=digest(name), maxPositionErrorMetres=peak)
    return worst


def main():
    told = json.loads(Path("scene.json").read_text("utf8"))
    sk = json.loads(Path("01/skeleton.json").read_text("utf8"))
    things = json.loads(Path("blend-things.json").read_text("utf8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene, people, rigs = bpy.context.scene, {}, []
    scene.render.fps, scene.frame_start, scene.frame_end = told["fps"], 1, told["frames"]
    for row in told["performers"]:
        with np.load(f"{row['number']:02d}/motion.npz", allow_pickle=False) as clip:
            local, root, posed = AXES @ clip["local_rot_mats"] @ AXES.T, clip["root_positions"] @ AXES.T, clip["posed_joints"] @ AXES.T
        for ob in bpy.context.selected_objects:
            ob.select_set(False)
        rig = build(scene, sk, local, root, name=row["name"], title=row["name"])
        rigs.append((rig, sk))
        rig.scale = (row["characterScale"],)*3
        people[row["name"]] = sk["names"], posed*row["characterScale"]
    boxes, homes = things.get("obstacles", ()), {row["name"]: np.array(row["origin"], float) for row in things["objects"]}
    for row in things["objects"]:
        turned, at = Rotation.from_quat(row["quaternions"]).as_matrix(), np.array(row["positions"], float)
        parts = [shape(box, homes[row["name"]]) for box in boxes if box.get("object") == row["name"]]
        if row.get("points"):
            way = np.array(row["points"], float)
            long = np.linalg.norm(way)
            z = way/long
            x = np.cross(np.eye(3)[np.abs(z).argmin()], z)
            x /= np.linalg.norm(x)
            points, faces = cube([-.012, -.012, 0.], [.012, .012, long])
            parts.append((points @ np.stack((x, np.cross(z, x), z)), faces))
        parts = parts or [cube([-.03]*3, [.03]*3)]
        points, faces = [], []
        for some, more in parts:
            faces += [[k+len(points) for k in face] for face in more]
            points += some.tolist()
        name = row["name"] if row["name"] not in people else row["name"]+" thing"
        moving(solid(scene, name, np.array(points), faces), turned, at)
    for box in boxes:
        if "object" not in box:
            solid(scene, box["name"] if box["name"] not in people else box["name"]+" box", *shape(box, np.zeros(3)))
    scene.frame_set(1)
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(Path("scene.blend").resolve())):
        raise RuntimeError("Blender save failed")
    at_rest(scene, rigs)
    if "FINISHED" not in bpy.ops.export_scene.fbx(filepath=str(Path("scene.fbx").resolve()), object_types={"ARMATURE", "MESH"}, add_leaf_bones=False, bake_anim_use_all_actions=False,
                                                  bake_anim_use_nla_strips=False, bake_anim_simplify_factor=0., axis_forward="-Y", axis_up="Z"):
        raise RuntimeError("FBX export failed")
    Path("blend-readback.json").write_text(json.dumps(readback(people, told["frames"], told["fps"])), "utf8")


if __name__ == "__main__":
    main()
