# SPDX-License-Identifier: Apache-2.0
"""Blender 4.5 worker for staged assets. Run in a fresh process and temporary directory.

The caller validates the container and trust policy before starting this worker.
Samples use absolute transforms, Z up, metres (BVH lengths are unitless), xyzw.
"""
import json
import math
from pathlib import Path
import re
import sys
from unittest.mock import patch


def read_fbx(path, warnings):
    """Keep take + layer identities even for long names or names containing '|'.

    This adapts the bundled Blender 4.5 importer. It creates a separate Action
    per animated ID per layer, but only binds the first one. Its display name
    is lossy. Match each channel group to the original FBX stack during import.
    """
    import bpy
    from io_scene_fbx import import_fbx as fbx
    stacks_by_group, identities = {}, {}
    read = fbx.blen_read_animations
    assign = fbx.blen_read_animations_action_item
    make_local = fbx.FbxImportHelperNode.make_bind_pose_local
    unbound = 0

    def record_bind(node, parent=None):
        nonlocal unbound
        if node.is_bone and node.bind_matrix is None:
            unbound += 1
        return make_local(node, parent)

    def collect(template, layers_template, stacks, *args):
        for (stack, _), layers in stacks.values():
            take = fbx.elem_name_ensure_class(stack, b"AnimStack")
            for (layer, _), items in layers.values():
                layer_name = fbx.elem_name_ensure_class(layer, b"AnimLayer")
                for channels in items.values():
                    stacks_by_group[id(channels)] = (take, layer_name)
        return read(template, layers_template, stacks, *args)

    def bind(action, item, channels, *args, **kwargs):
        obj = getattr(item, "bl_obj", None)
        if obj is not None:
            take, layer = stacks_by_group[id(channels)]
            identities[action.name] = dict(take=take, layer=layer, owner=obj.name)
        return assign(action, item, channels, *args, **kwargs)

    # Turning off recursive image search alone still follows absolute paths.
    def placeholder(*_args):
        return bpy.data.images.new("Skipped texture", width=1, height=1)

    with patch.object(fbx, "blen_read_animations", collect), \
            patch.object(fbx, "blen_read_animations_action_item", bind), \
            patch.object(fbx.FbxImportHelperNode, "make_bind_pose_local", record_bind), \
            patch.object(fbx, "blen_read_texture_image", placeholder):
        status = bpy.ops.import_scene.fbx(filepath=str(path), use_anim=True, anim_offset=0.,
                                          use_prepost_rot=True, use_image_search=False, use_custom_props=False)
    if unbound:
        warnings.append(f"{unbound} FBX bones use default transforms without explicit bind matrices. "
                        "Check the reference pose. Export a skinned FBX if the defaults contain animation.")
    return status, identities


def read_bvh(path, request):
    import bpy
    up = request.get("bvhUp", "Y")
    forward = request.get("bvhForward", "-Z" if up == "Y" else "Y")
    if up not in ("Y", "Z") or forward not in ("X", "-X", "Y", "-Y", "Z", "-Z") or forward[-1] == up:
        raise ValueError("Choose perpendicular bvhUp and bvhForward axes.")
    # The importer otherwise silently tolerates missing timing and wrong row counts.
    with path.open(encoding="utf-8-sig") as stream:
        lines = (line.strip() for line in stream if line.strip())
        bones = columns = 0
        for line in lines:
            if line.lower() == "motion":
                break
            words = line.lower().split()
            if words[0] in ("root", "joint"):
                bones += 1
            elif words[0] == "channels":
                columns += int(words[1])
        count = re.fullmatch(r"frames\s*:\s*(\d+)", next(lines, ""), re.I)
        interval = re.fullmatch(r"frame\s+time\s*:\s*([^ ]+)", next(lines, ""), re.I)
        if not 1 <= bones <= 512 or not count or not interval or not 1 <= columns <= 6*bones:
            raise ValueError("Invalid BVH header. Expected 1–512 joints, Frames and Frame Time.")
        count = int(count[1])
        if count * bones > 2_000_000:
            raise ValueError("BVH too large for Blender. Trim the file to 2 million joint samples first.")
        n = 0
        for n, line in enumerate(lines, 1):
            if n > count or len(line.split()) != columns:
                raise ValueError("BVH frame or channel count mismatch.")
        if n != count:
            raise ValueError("BVH frame count mismatch.")
    seconds = float(interval[1])
    fps = request.get("sourceFps") or (1/seconds if seconds > 0 else 0)
    if not request.get("sourceFps") and abs(fps-round(fps)) < .001:
        fps = round(fps)
    if not 1 <= fps <= 240:
        raise ValueError("BVH Frame Time outside 1–240 fps. Set sourceFps.")
    result = bpy.ops.import_anim.bvh(filepath=str(path), axis_up=up, axis_forward=forward,
                                     use_fps_scale=False, rotate_mode="QUATERNION", frame_start=1)
    # BVH carries one clip. Blender otherwise exposes the temporary snapshot
    # filename as the rig, Action and slot, which is meaningless in the UI.
    if "FINISHED" in result:
        obj = bpy.context.view_layer.objects.active
        obj.name = "BVH"
        obj.animation_data.action.name = "BVH"
        obj.animation_data.action_slot.name_display = "BVH"
    return result, fps, dict(bvhUp=up, bvhForward=forward)


def load(request, warnings):
    import bpy
    path = Path(request["source"])
    ext = path.suffix.lower()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    identities, details = {}, dict(format=ext[1:])
    rate = request.get("sourceFps")
    if ext == ".blend":
        status = bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
        if bpy.data.libraries:
            raise ValueError("Linked Blender libraries are unsupported. Make data local in a trusted copy.")
        if bpy.app.autoexec_fail or any(o.animation_data and o.animation_data.drivers for o in bpy.context.scene.objects):
            warnings.append("Scripts disabled. Bake rigs that depend on Python drivers or add-ons before import.")
    elif ext == ".fbx":
        with path.open("rb") as file:
            if not file.read(23).startswith(b"Kaydara FBX Binary"):
                raise ValueError("Expected binary FBX. Re-export ASCII FBX as binary with baked animation.")
        status, identities = read_fbx(path, warnings)
        if len({(x["take"], x["layer"]) for x in identities.values()}) > len({x["take"] for x in identities.values()}):
            warnings.append("FBX animation layers are separate Actions. Bake layers before import to combine them.")
    elif ext in (".glb", ".gltf"):
        # glTF has seconds rather than a fixed frame rate. The 4.5 importer
        # places keys at time * fps * fps_base. Use a unit frame base.
        render = bpy.context.scene.render
        render.fps = round(rate or 30)
        render.fps_base = 1.
        status = bpy.ops.import_scene.gltf(filepath=str(path), bone_heuristic="BLENDER",
                                           disable_bone_shape=True, import_scene_extras=False)
        details["step"] = render.fps / (rate or 30)
    elif ext == ".bvh":
        status, rate, axes = read_bvh(path, request)
        details.update(axes)
        warnings.append("BVH has no unit metadata. Check the estimated body scale and axis settings.")
    else:
        raise ValueError("Unexpected staged file type.")
    if "FINISHED" not in status:
        raise ValueError(f"Blender could not read this {ext} file.")
    scene = bpy.context.scene
    fps = rate or scene.render.fps / scene.render.fps_base
    if not 1 <= fps <= 240:
        raise ValueError("Source must be between 1 and 240 fps.")
    if not 1 <= len(scene.objects) <= 10000 or len(bpy.data.actions) > 2048:
        raise ValueError("Expected a focused animation file with at most 10000 objects and 2048 Actions.")
    return fps, identities, details


def transform(matrix, unit):
    if matrix.to_3x3().determinant() <= 0:
        raise ValueError("Mirrored or singular transform. Bake with positive scales.")
    q = matrix.to_quaternion()
    return [*(matrix.translation * unit), q.x, q.y, q.z, q.w]


def skeleton(rig, unit):
    bones = list(rig.data.bones)
    indices = {b.name: i for i, b in enumerate(bones)}
    return dict(names=list(indices),
                parents=[indices[b.parent.name] if b.parent else -1 for b in bones],
                rest=[transform(rig.matrix_world @ b.matrix_local, unit) for b in bones])


def curves(action, slot):
    for layer in action.layers:
        for strip in layer.strips:
            if bag := strip.channelbag(slot):
                yield from (c for c in bag.fcurves if c.keyframe_points or c.sampled_points)


def action_slots(rigs, identities, step):
    """Collect slot-specific ranges. Blender 4.5 Action.fcurves sees only the first slot."""
    import bpy
    paths = {r.name: {b.path_from_id() for b in r.pose.bones} for r in rigs}
    for action in bpy.data.actions:
        for slot in action.slots:
            if slot.target_id_type != "OBJECT":
                continue
            keyed, ranges = set(), []
            for curve in curves(action, slot):
                ranges.append(curve.range())
                if match := re.match(r'^pose\.bones\["(?:[^"\\]|\\.)*"\]', curve.data_path):
                    keyed.add(match[0])
            if not ranges:
                continue
            labels = identities.get(action.name, {})
            fits = []
            for rig in rigs:
                ad = rig.animation_data
                if labels and labels["owner"] != rig.name:
                    continue
                if keyed and keyed.isdisjoint(paths[rig.name]):
                    continue
                if (keyed or labels or slot.name_display == rig.name
                        or (ad and ad.action == action and ad.action_slot == slot)):
                    fits.append(rig.name)
            if not fits:
                continue
            if action.use_frame_range:
                first, last = action.frame_range
            else:
                first = min(v[0] for v in ranges)
                last = max(v[1] for v in ranges)
            yield dict(name=action.name, slot=slot.identifier, armatures=fits, startFrame=first, endFrame=last,
                       frames=length(first, last, step), **labels)


def length(first, last, step):
    # Blender curves are inclusive at both ends. Preserve fractional key origins.
    return 1 + round((last-first)/step)


def choose(request, rigs, actions):
    import bpy
    if request.get("scene") and ("action" in request or "slot" in request):
        raise ValueError("Use scene for evaluated NLA and constraints, or select an Action and slot.")
    found, rigs = rigs, [r for r in rigs if r.name == request.get("armature", r.name)]
    if not rigs:
        raise ValueError(f"Unknown armature. There are: {', '.join(repr(r.name) for r in found[:8]) or 'none'}.")
    if request.get("scene"):
        if len(rigs) != 1:
            raise ValueError("Multiple armatures. Select armature by name.")
        scene = bpy.context.scene
        if not any(ad and (ad.action or ad.drivers or any(not t.mute and t.strips for t in ad.nla_tracks))
                   for ad in (o.animation_data for o in scene.objects)):
            raise ValueError("No active object animation in the scene. Choose an Action or bake animation first.")
        return rigs[0], dict(scene=True, startFrame=scene.frame_start, endFrame=scene.frame_end)

    wanted = request.get("action")
    choices = [(r, a) for r in rigs for a in actions if r.name in a["armatures"]
               and a["slot"] == request.get("slot", a["slot"])]
    if wanted:
        for key in (lambda a: a["name"], lambda a: a.get("take"), lambda a: a.get("take", "").split("|")[-1]):
            exact = [(r, a) for r, a in choices if wanted == key(a)]
            if exact:
                break
        choices = exact
    def listed(rows, *keys):
        rows = list(dict.fromkeys(", ".join(f"{key} {value!r}" for key, value in zip(("armature", "action", "slot"), (r.name, a["name"], a["slot"]))
                                            if key in keys) for r, a in rows))
        return "; ".join(rows[:8])+(f"; and {len(rows)-8} more" if len(rows) > 8 else "")
    if not choices:
        there = [(r, a) for r in rigs for a in actions if r.name in a["armatures"]]
        raise ValueError(f"No matching Action{f' {wanted!r}' if wanted else ''}. " + (
            f"There are: {listed(there, 'action', *(['slot'] if 'slot' in request else []))}." if there else "This armature has none.")
            + " scene=true reads the NLA of a .blend instead.")
    if len(choices) != 1:
        # Only what tells them apart has to be said.
        differ = [key for key, values in (("armature", {r.name for r, _ in choices}), ("action", {a["name"] for _, a in choices}),
                                          ("slot", {a["slot"] for _, a in choices})) if len(values) > 1]
        raise ValueError(f"Multiple matches. Say which {' and '.join(differ) or 'action'}: {listed(choices, *(differ or ['action']))}.")
    return choices[0]


def activate(obj, action, slot):
    data = obj.animation_data_create()
    if data.use_tweak_mode:
        data.use_tweak_mode = False
    data.use_nla = False
    data.action = action
    data.action_slot = slot
    data.action_blend_type = "REPLACE"
    data.action_influence = 1.


def apply_action(rig, choice, identities, ext, warnings):
    import bpy
    from mathutils import Matrix
    action = bpy.data.actions[choice["name"]]
    slot = next(s for s in action.slots if s.identifier == choice["slot"])
    if rig.animation_data and (rig.animation_data.action != action or rig.animation_data.action_slot != slot):
        previous, used = rig.animation_data.action, rig.animation_data.action_slot
        if previous and used:
            def placed(action, slot):
                return {c.data_path for c in curves(action, slot)
                        if re.fullmatch(r"(delta_)?(location|rotation_\w+|scale)", c.data_path)}
            if left := sorted(placed(previous, used)-placed(action, slot)):
                warnings.append(f"{rig.name} keeps {', '.join(left)} of the previously active Action {previous.name}, "
                                f"because {action.name} does not key them. This can turn or move the whole clip. "
                                "Check facing and travel, or save the file with the wanted Action active.")
        # Do not leak keyed arm rotations from the previous take into a partial Action.
        for bone in rig.pose.bones:
            bone.matrix_basis = Matrix.Identity(4)
    activate(rig, action, slot)
    # Root travel may live on one or more parent empties. Pick the same
    # stack/slot instead of accidentally keeping the importer's first take.
    parent = rig.parent
    while parent and ext in ("fbx", "gltf", "glb"):
        if parent.animation_data:
            parent.animation_data.action = None
            parent.animation_data.use_nla = False
        if ext == "fbx":
            for name, label in identities.items():
                if (label["owner"] == parent.name and label["take"] == choice.get("take")
                        and label["layer"] == choice.get("layer")):
                    other = bpy.data.actions[name]
                    activate(parent, other, other.slots[0])
                    break
        else:
            for other in action.slots:
                if other.name_display == parent.name and other.target_id_type == "OBJECT":
                    activate(parent, action, other)
                    break
        parent = parent.parent


def poses(request, rigs, actions, identities, details, unit, warnings, most=600):
    """Poses from all over the file, the chosen action first, for a rest pose that is no standing body. (rows, where each one is)"""
    import bpy
    scene = bpy.context.scene
    rig = next((r for r in rigs if r.name == request.get("armature", r.name)), rigs[0])
    if request.get("scene"):
        spans = [(None, scene.frame_start, scene.frame_end+1-scene.frame_start)]
    else:
        spans = [(a, a["startFrame"], a["frames"]) for a in sorted((a for a in actions if rig.name in a["armatures"]), key=lambda a: a["name"] != request.get("action"))][:60]
    rig.data.pose_position = "POSE"
    found, at = [], []
    for action, first, count in spans:
        if action:
            apply_action(rig, action, identities, details["format"], warnings)
        share = max(12, most//len(spans))
        # People who record begin or end with a pose to measure from, so both ends are looked at frame by frame.
        ends = min(count, 6)
        chosen = sorted({*range(ends), *range(count-ends, count), *(round(k*(count-1)/max(1, share-1)) for k in range(share))})
        for i in chosen:
            time = min(first+(count-1)*details.get("step", 1.), first+i*details.get("step", 1.))
            scene.frame_set(math.floor(time), subframe=time-math.floor(time))
            obj = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
            found.append([transform(obj.matrix_world @ obj.pose.bones[bone.name].matrix, unit) for bone in rig.data.bones])
            at.append(dict(frame=i, **({"clip": action["name"]} if len(spans) > 1 else {})))
    return found, at


def extract(request):
    import bpy
    warnings = []
    fps, ids, details = load(request, warnings)
    scene = bpy.context.scene
    if request.get("scene") and details["format"] != "blend":
        raise ValueError("Scene playback is for Blender NLA or constraints. Choose an animation for this file.")
    unit = scene.unit_settings.scale_length if details["format"] == "blend" else 1.
    step = details.get("step", 1.)
    rigs = [r for r in bpy.context.view_layer.objects if r.type == "ARMATURE" and r.data.bones]
    if not rigs:
        raise ValueError("No armature in the active view layer. Export a skeletal animation with skin and joints.")
    if len(rigs) > 64 or any(len(r.data.bones) > 512 for r in rigs):
        raise ValueError("Use at most 64 armatures with up to 512 bones each.")
    # The bind axes must not depend on the saved playhead, chosen Action or
    # crop. Otherwise cropping a turning armature would cancel the turn.
    reference = scene.frame_start if details["format"] == "blend" else (1 if details["format"] == "bvh" else 0)
    scene.frame_set(reference)
    details["referenceFrame"] = reference
    actions = list(action_slots(rigs, ids, step))
    if request.get("poses"):
        rows, at = poses(request, rigs, actions, ids, details, unit, [])
        return dict(names=[b.name for b in next((r for r in rigs if r.name == request.get("armature", r.name)), rigs[0]).data.bones], poses=rows, posesAt=at)
    if request.get("inspect"):
        info = []
        for rig in rigs:
            tracks = rig.animation_data.nla_tracks if rig.animation_data else []
            info.append(dict(name=rig.name, nla=[dict(name=t.name, mute=t.mute) for t in tracks],
                             **skeleton(rig, unit)))
        return dict(armatures=info, actions=actions, fps=fps, warnings=warnings,
                    scene=dict(startFrame=scene.frame_start, endFrame=scene.frame_end), **details)

    rig, choice = choose(request, rigs, actions)
    total = length(choice["startFrame"], choice["endFrame"], step)
    start, end = request.get("startFrame", 0), request.get("endFrame", total)
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= total:
        raise ValueError(f"Use clip-relative frames in 0..{total}, endFrame exclusive.")
    if not 3 <= end-start <= 9600 or (end-start)*len(rig.data.bones) > 1_000_000:
        raise ValueError("Select 3–9600 frames with at most 1 million sampled joints.")
    data = skeleton(rig, unit)
    if not request.get("scene"):
        apply_action(rig, choice, ids, details["format"], warnings)
    if rig.data.pose_position == "REST":
        rig.data.pose_position = "POSE"
        warnings.append("Armature in rest display. Enabled pose evaluation on the temporary copy.")
    frames = []
    for i in range(start, end):
        at = min(choice["endFrame"], choice["startFrame"] + i*step)
        if abs(at) > 1048574:
            raise ValueError("Frame outside Blender's timeline.")
        scene.frame_set(math.floor(at), subframe=at-math.floor(at))
        obj = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
        if not frames:
            scale = obj.matrix_world.to_scale()
            if max(scale) - min(scale) > 1e-4 * max(scale):
                warnings.append("Non-uniform object scale. Rotations may be approximate. Bake with applied scale.")
        m = obj.matrix_world
        frames.append([transform(m @ obj.pose.bones[name].matrix, unit) for name in data["names"]])
    meta = dict(armature=rig.name, action=choice.get("name"), slot=choice.get("slot"), scene=bool(request.get("scene")),
                startFrame=start, endFrame=end, firstKey=choice["startFrame"], sourceFrames=total, unitScale=unit, **({"armatures": [r.name for r in rigs][:16]} if len(rigs) > 1 else {}),
                **{k: choice[k] for k in ("take", "layer") if k in choice}, **details)
    return dict(schema="ruyi.asset.v1", fps=fps, frames=frames, meta=meta, warnings=warnings, **data)


if __name__ == "__main__":
    try:
        request = json.loads(Path(sys.argv[1]).read_text("utf-8-sig"))
        result = json.dumps(extract(request), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except Exception as exc:
        result = json.dumps({"error": str(exc)[:500] or type(exc).__name__})
    Path("result.json").write_text(result, "utf8")
