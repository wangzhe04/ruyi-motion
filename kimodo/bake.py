"""Bake the full source skeleton to an editable Blender action. Only read the job's own files."""
import hashlib
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from scipy.spatial.transform import Rotation


def digest(name):
    with Path(name).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tolerance(expected):
    """0.2 mm. Far from the origin Blender's single precision is coarser than that."""
    return max(.0002, 8*float(np.finfo(np.float32).eps)*float(np.abs(expected).max()))


def readback(names, expected, fps):
    """Reopen the two files we just wrote, discarding all in-memory authoring state."""
    count = len(expected)
    indices = np.linspace(0, count - 1, min(count, 121), dtype=int).tolist()
    files = {}
    for name in ("full.blend", "source.fbx"):
        path = str(Path(name).resolve(strict=True))
        sha = digest(name)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if name.endswith(".blend"):
            status = bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
        else:
            status = bpy.ops.import_scene.fbx(filepath=path, use_anim=True, anim_offset=0.,
                                               use_prepost_rot=True, use_image_search=False, use_custom_props=False)
        scene = bpy.context.scene
        rigs = [obj for obj in scene.objects if obj.type == "ARMATURE"]
        if "FINISHED" not in status or len(rigs) != 1 or len(rigs[0].pose.bones) != len(names):
            raise ValueError(f"Cannot reload skeleton from {name}")
        rig = rigs[0]
        action = rig.animation_data and rig.animation_data.action
        if (not action or tuple(action.frame_range) != (1., count) or
                abs(scene.render.fps / scene.render.fps_base - fps) > .001 or
                (name.endswith(".blend") and (scene.frame_start, scene.frame_end) != (1, count))):
            raise ValueError(f"Wrong animation timing in {name}")
        peak = 0.
        for i in indices:
            scene.frame_set(i + 1)
            world = rig.matrix_world
            xyz = np.asarray([tuple(world @ rig.pose.bones[n].head) for n in names])
            error = float(np.linalg.norm(xyz - expected[i], axis=1).max())
            if not np.isfinite(error) or error > tolerance(expected):
                raise ValueError(f"{name} readback at frame {i} differs by {error} m")
            peak = max(peak, error)
        if digest(name) != sha:
            raise ValueError(f"{name} changed during readback")
        files[name] = dict(sha256=sha, maxPositionErrorMetres=peak)
    return dict(frames=count, fps=fps, joints=len(names), framesChecked=len(indices), files=files)


# Kimodo metres Y up -> Blender metres Z up.
AXES = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])


def build(scene, sk, local, root, name="Armature", title="Ruyi Motion"):
    """One armature with the whole clip as an action."""
    names, parents = sk["names"], sk["parents"]
    rest = np.asarray(sk["rest"])
    rest = (rest - rest[0]) @ AXES.T
    armature = bpy.data.armatures.new("Ruyi Full Skeleton")
    rig = bpy.data.objects.new(name, armature)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bones = []
    for i, name in enumerate(names):
        b = armature.edit_bones.new(name)
        parent = parents[i]
        if parent >= 0:
            b.parent = bones[parent]
        b.head = Vector(rest[i])
        children = [j for j, p in enumerate(parents) if p == i and np.linalg.norm(rest[j]-rest[i]) > .001]
        if children:
            b.tail = Vector(rest[children[0]])
        else:
            d = rest[i] - rest[parent]
            b.tail = b.head + (Vector(d).normalized() if np.linalg.norm(d) > .001 else Vector((0, 0, 1))) * .02
        bones.append(b)
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.animation_data_create()
    action = bpy.data.actions.new(title)
    rig.animation_data.action = action
    frames = np.arange(1, len(root)+1)

    def keys(bone, prop, values):
        for index, values_1d in enumerate(values.T):
            curve = action.fcurves.new(bone.path_from_id(prop), index=index, action_group=bone.name)
            curve.keyframe_points.add(len(root))
            curve.keyframe_points.foreach_set("co", np.column_stack((frames, values_1d)).ravel())
            for key in curve.keyframe_points:
                key.interpolation = "LINEAR"
            curve.update()

    for i, name in enumerate(names):
        bone = rig.pose.bones[name]
        bone.rotation_mode = "QUATERNION"
        bind = np.array(armature.bones[name].matrix_local.to_3x3())
        quat = Rotation.from_matrix(bind.T @ local[:, i] @ bind).as_quat()
        signs = np.sign((quat[1:] * quat[:-1]).sum(axis=1))
        quat[1:] *= np.cumprod(np.where(signs < 0, -1., 1.))[:, None]
        keys(bone, "rotation_quaternion", quat[:, [3, 0, 1, 2]])
        if parents[i] < 0:
            keys(bone, "location", root @ bind)
    if hasattr(action, "slots") and len(action.slots):
        rig.animation_data.action_slot = action.slots[0]
    return rig


def at_rest(scene, people):
    """The FBX exporter takes the pose of this moment for the rest pose of the bones. Other programs look for a T-pose there, on its feet: they take the
    size of the body from the height of the hips. So the frame before the clip is one. The range of the scene stays as it is, so the file has no frame
    more than before. people: (armature, skeleton)."""
    for rig, sk in people:
        rest = np.asarray(sk["rest"]) @ AXES.T
        bone = rig.pose.bones[sk["names"][sk["parents"].index(-1)]]
        stands = np.array([0., 0., rest[0, 2]-rest[:, 2].min()]) @ np.array(bone.bone.matrix_local.to_3x3())
        for curve in rig.animation_data.action.fcurves:
            turns = curve.data_path.endswith("rotation_quaternion")
            curve.keyframe_points.insert(0, float(curve.array_index == 0) if turns else stands[curve.array_index], options={"FAST"}).interpolation = "CONSTANT"
            curve.update()
    scene.frame_set(0)


def bake():
    master = digest("motion.npz")
    sk = json.loads(Path("skeleton.json").read_text("utf8"))
    names = sk["names"]
    with np.load("motion.npz", allow_pickle=False) as clip:
        local = AXES @ clip["local_rot_mats"] @ AXES.T
        root = clip["root_positions"] @ AXES.T
        expected = clip["posed_joints"] @ AXES.T
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = sk["fps"]
    scene.frame_start, scene.frame_end = 1, len(root)
    rig = build(scene, sk, local, root)
    for index in (0, len(root)//2, len(root)-1):
        scene.frame_set(index+1)
        heads = np.array([list(rig.pose.bones[n].head) for n in names])
        error = np.linalg.norm(heads-expected[index], axis=-1).max()
        if error > tolerance(expected):
            raise ValueError(f"Blender skeleton mismatch: {error} m")
    scene.frame_set(1)
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(Path("full.blend").resolve())):
        raise RuntimeError("Blender save failed")
    at_rest(scene, [(rig, sk)])
    result = bpy.ops.export_scene.fbx(filepath=str(Path("source.fbx").resolve()), object_types={"ARMATURE"},
                                      add_leaf_bones=False, bake_anim_use_all_actions=False,
                                      bake_anim_use_nla_strips=False, bake_anim_simplify_factor=0.,
                                      axis_forward="-Y", axis_up="Z")
    if "FINISHED" not in result:
        raise RuntimeError("FBX export failed")
    checked = readback(names, expected, sk["fps"])
    checked["masterSha256"] = master
    Path("export-readback.json").write_text(json.dumps(checked, allow_nan=False), "utf8")


if __name__ == "__main__":
    bake()
