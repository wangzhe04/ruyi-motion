# SPDX-License-Identifier: Apache-2.0
"""Real Blender 4.5, synthetic rig only. Run with the packaged Python, no GPU or model.

python -I -B verify_asset_blender.py
python -I -B verify_asset_blender.py --generate <new directory>
"""
import base64
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def generate(directory):
    import bpy
    from mathutils import Quaternion

    directory.mkdir()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start, scene.frame_end = 1, 31
    scene.render.fps_base = 1.0
    arm = bpy.data.armatures.new("Character")
    rig = bpy.data.objects.new("Actor", arm)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    def bone(name, head, tail, parent=None):
        b = arm.edit_bones.new("mixamorig:" + name)
        b.head = head
        b.tail = tail
        if parent:
            b.parent = arm.edit_bones["mixamorig:" + parent]

    bone("Hips", (0, 0, 1), (0, 0, 1.1))
    bone("Spine", (0, 0, 1.1), (0, 0, 1.3), "Hips")
    bone("Spine1", (0, 0, 1.3), (0, 0, 1.4), "Spine")
    bone("Spine2", (0, 0, 1.4), (0, 0, 1.5), "Spine1")
    bone("Neck", (0, 0, 1.5), (0, 0, 1.6), "Spine2")
    bone("Head", (0, 0, 1.6), (0, 0, 1.8), "Neck")
    for s, k in [("Left", 1), ("Right", -1)]:
        bone(s+"Shoulder", (.05*k, 0, 1.48), (.2*k, 0, 1.48), "Spine2")
        bone(s+"Arm", (.2*k, 0, 1.48), (.5*k, 0, 1.48), s+"Shoulder")
        bone(s+"ForeArm", (.5*k, 0, 1.48), (.75*k, 0, 1.48), s+"Arm")
        bone(s+"Hand", (.75*k, 0, 1.48), (.88*k, 0, 1.48), s+"ForeArm")
        bone(s+"UpLeg", (.1*k, 0, 1.), (.1*k, -.02, .55), "Hips")
        bone(s+"Leg", (.1*k, -.02, .55), (.1*k, 0, .1), s+"UpLeg")
        bone(s+"Foot", (.1*k, 0, .1), (.1*k, -.15, .05), s+"Leg")
        bone(s+"ToeBase", (.1*k, -.15, .05), (.1*k, -.2, .05), s+"Foot")
    bpy.ops.object.mode_set(mode="OBJECT")
    # glTF needs a skin, unlike FBX and BVH.
    mesh = bpy.data.meshes.new("Triangle")
    mesh.from_pydata([(0, 0, 1), (.1, 0, 1), (.1, 0, 1.1)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("Triangle", mesh)
    scene.collection.objects.link(obj)
    obj.parent = rig
    obj.modifiers.new("Skeleton", "ARMATURE").object = rig
    obj.vertex_groups.new(name="mixamorig:Hips").add([0, 1, 2], 1., "REPLACE")
    data = rig.animation_data_create()
    hips = rig.pose.bones["mixamorig:Hips"]
    arm = rig.pose.bones["mixamorig:LeftArm"]
    for title, sign in [("Raise", 1), ("Lower", -1)]:
        action = bpy.data.actions.new(title)
        action.use_fake_user = True
        data.action = action
        data.action_slot = action.slots.new("OBJECT", rig.name)
        for frame, weight in [(1, 0), (16, .5), (31, 1)]:
            rig.location.x = weight * sign
            rig.keyframe_insert("location", frame=frame)
            hips.location = (.25*weight, 0, 0)
            hips.keyframe_insert("location", frame=frame)
            arm.rotation_quaternion = Quaternion((0, 0, 1), 1.2*weight*sign)
            arm.keyframe_insert("rotation_quaternion", frame=frame)
    data.action = bpy.data.actions["Raise"]
    data.action_slot = data.action.slots[0]
    scene.frame_set(1)

    def save(status):
        if "FINISHED" not in status:
            raise RuntimeError("Could not generate test assets")

    name = str(directory / "fixture")
    save(bpy.ops.wm.save_as_mainfile(filepath=name+".blend"))
    save(bpy.ops.export_scene.fbx(filepath=name+".fbx", object_types={"ARMATURE"},
                                  bake_anim_use_all_actions=True, bake_anim_use_nla_strips=False,
                                  bake_anim_simplify_factor=0., add_leaf_bones=False))
    scene.frame_set(16)  # Skinned bind pose should be independent of the playhead.
    save(bpy.ops.export_scene.fbx(filepath=str(directory / "skinned.fbx"), object_types={"ARMATURE", "MESH"},
                                  bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                                  bake_anim_simplify_factor=0., add_leaf_bones=False))
    scene.frame_set(1)
    save(bpy.ops.export_scene.gltf(filepath=name+".glb", export_format="GLB", export_anim_slide_to_zero=True))
    save(bpy.ops.export_scene.gltf(filepath=name+".gltf", export_format="GLTF_SEPARATE", export_anim_slide_to_zero=True))
    embedded = json.loads(Path(name+".gltf").read_text("utf8"))
    for buffer in embedded["buffers"]:
        blob = (directory / buffer["uri"]).read_bytes()
        buffer["uri"] = "data:application/octet-stream;base64," + base64.b64encode(blob).decode("ascii")
    (directory / "embedded.gltf").write_text(json.dumps(embedded), "utf8")
    bpy.context.view_layer.objects.active = rig
    # BVH can only store joint tracks. Fold the animated armature object
    # into the pelvis so all formats describe the same world-space motion.
    travel = []
    for frame in range(1, 32):
        scene.frame_set(frame)
        travel.append(hips.location.x + rig.location.x)
    for frame, x in enumerate(travel, 1):
        hips.location.x = x
        hips.keyframe_insert("location", frame=frame, index=0)
    save(bpy.ops.export_anim.bvh(filepath=name+".bvh", frame_start=1, frame_end=31))

    # A multi-slot Action plus time-shifted NLA. Give the armature object a
    # turning track so that a cropped extraction can test the bind basis.
    data.action = None
    rig.rotation_mode = "XYZ"
    rig.location.x = 0.
    hips.location.x = 0.
    action = bpy.data.actions.new("Composite")
    curves = action.layers.new("Keys").strips.new(type="KEYFRAME")
    for name, sign in [("One", 1), ("Two", -1)]:
        slot = action.slots.new("OBJECT", name)
        bag = curves.channelbag(slot, ensure=True)
        for path, index, amount in [(hips.path_from_id("location"), 0, sign), ("rotation_euler", 2, .5)]:
            fcurve = bag.fcurves.new(path, index=index)
            fcurve.keyframe_points.insert(1, 0.)
            fcurve.keyframe_points.insert(31, amount)
    track = data.nla_tracks.new()
    track.name = "Shift"
    strip = track.strips.new("Shift", 4, action)
    strip.action_slot = action.slots[1]
    strip.action_frame_start, strip.action_frame_end = 1, 31
    strip.frame_end = 34
    scene.frame_end = 34
    scene.frame_set(19)
    save(bpy.ops.wm.save_as_mainfile(filepath=str(directory / "slots.blend")))


def verify(folder):
    worker = Path(__file__).resolve().with_name("motion_asset_blender.py")

    def read(file, *, fails="", **kwargs):
        with tempfile.TemporaryDirectory() as temp:
            source = folder / file
            args = dict(source=str(source), **kwargs)
            (Path(temp) / "request.json").write_text(json.dumps(args), "utf8")
            status = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(worker), "request.json"],
                                    cwd=temp, timeout=120, capture_output=True)
            if status.returncode:
                raise RuntimeError(status.stderr[-1000:])
            data = json.loads((Path(temp) / "result.json").read_text("utf8"))
        if fails:
            assert fails in data.get("error", ""), data.get("error")
            return
        if "error" in data:
            raise RuntimeError(f"{file} {kwargs}: {data['error']}")
        return data

    def world(data, bone, frame):
        return data["frames"][frame][data["names"].index("mixamorig:" + bone)]

    baseline = None
    for file in ("fixture.blend", "fixture.fbx", "fixture.glb", "fixture.gltf", "embedded.gltf", "fixture.bvh"):
        bvh = file.endswith("bvh")
        options = dict(bvhUp="Z") if bvh else dict(action="Raise")
        info = read(file, inspect=True, **(options if bvh else {}))
        assert len(info["armatures"]) == 1 and len(info["armatures"][0]["names"]) == 22
        assert len(info["actions"]) == (1 if bvh else 2)
        assert all(t["frames"] == 31 and t["slot"] for t in info["actions"])
        assert math.isclose(info["fps"], 30)
        data = read(file, **options)
        assert data["schema"] == "ruyi.asset.v1" and len(data["frames"]) == 31
        assert data["rest"] == info["armatures"][0]["rest"]
        assert math.dist(world(data, "Hips", 0)[:3], (0., 0., 1.)) < .0001
        assert math.dist(world(data, "Hips", -1)[:3], (1.25, 0., 1.)) < .0001
        for row in data["frames"]:
            assert all(abs(math.hypot(*joint[3:]) - 1.) < .0001 for joint in row)
        # File formats can choose different bone rolls and bone orders.
        # Compare every world-space joint trajectory by bone name.
        path = {name: [frame[i][:3] for frame in data["frames"]]
                for i, name in enumerate(data["names"])}
        hand = [math.dist(a, b) for a, b in zip(path["mixamorig:LeftHand"], path["mixamorig:Hips"])]
        assert max(hand)-min(hand) > .02
        if baseline is None:
            baseline = path
        assert baseline.keys() == path.keys()
        error = max(max(map(math.dist, baseline[name], points)) for name, points in path.items())
        assert error < .0002, (file, error)
        print(f"{file} passed, maximum world joint error {error:.7f} m")

    read("fixture.blend", fails="Multiple matches")
    read("fixture.blend", action="Raise", endFrame=32, fails="clip-relative")
    read("fixture.fbx", action="Missing", fails="No matching")
    clip = read("fixture.fbx", action="Actor|Lower", startFrame=15, endFrame=31)
    assert len(clip["frames"]) == 16 and clip["meta"]["take"] == "Actor|Lower"
    assert abs(world(clip, "Hips", -1)[0]+.75) < .0001
    assert any("bind matrices" in s for s in clip["warnings"])
    skinned = read("skinned.fbx")
    assert not any("bind matrices" in s for s in skinned["warnings"])
    assert math.dist(skinned["rest"][0][:3], (0., 0., 1.)) < .0001
    assert abs(world(skinned, "Hips", -1)[0]-1.25) < .0001
    read("fixture.bvh", bvhUp="Z", bvhForward="-Z", fails="perpendicular")
    (folder / "ascii.fbx").write_text("; FBX 7.4.0 project file", "utf8")
    read("ascii.fbx", fails="binary FBX")
    (folder / "short.bvh").write_text((folder / "fixture.bvh").read_text("utf8").replace(
        "Frames: 31", "Frames: 32"), "utf8")
    read("short.bvh", fails="frame count mismatch")
    high = read("fixture.glb", action="Raise", sourceFps=60)
    assert high["fps"] == 60 and len(high["frames"]) == 61
    read("slots.blend", action="Composite", fails="Multiple matches")
    clip = read("slots.blend", action="Composite", slot="OBOne", startFrame=15)
    full = read("slots.blend", action="Composite", slot="OBOne")
    assert clip["rest"] == full["rest"] and clip["frames"] == full["frames"][15:]
    assert abs(world(full, "Hips", -1)[0]-math.cos(.5)) < .0001
    scene = read("slots.blend", scene=True)
    assert len(scene["frames"]) == 34 and abs(world(scene, "Hips", -1)[0]+math.cos(.5)) < .0001
    print("Action selection, clip bounds, rates, slots, NLA, crop-stable bind pose passed")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--generate":
        generate(Path(sys.argv[2]).resolve())
    elif len(sys.argv) == 1:
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "fixture"
            generate(folder)
            verify(folder)
    else:
        raise SystemExit("Usage: verify_asset_blender.py [--generate <new directory>]")
