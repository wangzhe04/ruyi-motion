"""Background Blender worker. No user scripts, drivers, startup file or arbitrary .blend input."""
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

clip = json.loads(Path("motion.json").read_text(encoding="utf-8"))
opts = json.loads(Path("request.json").read_text(encoding="utf-8"))
xyz = np.asarray(clip["positions"])
confidence = np.asarray(clip["confidence"])
parents = clip["parents"]
names = clip["joints"]
view = clip["view"]
cx, cz, span = view[:3]
yaw, pitch = (view[3], view[4]) if len(view) > 4 else (0., 0.)
LIFT = .06
fps, count = clip["fps"], len(xyz)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = fps
scene.frame_start, scene.frame_end = 1, count
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 8
scene.cycles.max_bounces = 1
scene.cycles.use_denoising = False
scene.render.threads_mode = "FIXED"
scene.render.threads = 4
scene.render.resolution_percentage = 100
scene.render.resolution_x = scene.render.resolution_y = 384
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.use_persistent_data = True
scene.world = bpy.data.worlds.new("Softbox")
scene.world.color = (.46, .5, .58)


def follow(obj, positions, turns=None):
    for i, point in enumerate(positions, 1):
        obj.location = point
        obj.keyframe_insert("location", frame=i)
        if turns is not None:
            obj.rotation_euler = turns[i - 1]
            obj.keyframe_insert("rotation_euler", frame=i)
    for curve in obj.animation_data.action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"


# Camera basis: right / horizontal toward-camera / up. Pitch looks slightly
# down so the floor and foot contact stay visible. The camera stays at one
# world height and only pans horizontally with the smoothed pelvis path.
# A camera that goes round with the body has a yaw per frame (unwrapped, so it never spins the long way).
yaws = np.unwrap(np.asarray(clip["viewYaws"], dtype=float)) if "viewYaws" in clip else None
c, s = (np.cos(yaws), np.sin(yaws)) if yaws is not None else (math.cos(yaw), math.sin(yaw))
sp, cp = math.sin(pitch), math.cos(pitch)
zero = np.zeros_like(c)
right = np.stack((c, s, zero), -1)
toward = np.stack((s, -c, zero), -1)
up = np.stack((-sp * s, sp * c, zero + cp), -1)
view_dir = -(cp * toward + sp * np.array([0., 0., 1.]))
cam_dir = -view_dir
centers = clip.get("viewCenters")
world = xyz + np.array([0., 0., LIFT])
if centers is None:
    bounds = (world.min(axis=(0, 1)) + world.max(axis=(0, 1))) * .5
    target = cx * right + (cz + LIFT * cp) * up + float(bounds @ view_dir) * view_dir
    targets = None
else:
    centers = np.asarray(centers, dtype=float)
    if centers.shape[-1] == 2:
        centers = np.column_stack((centers[:, 0], np.zeros(len(centers)), centers[:, 1]))
    targets = centers + np.array([0., 0., LIFT])
    target = targets[0]
relative = world - (target if targets is None else targets[:, None, :])
depth = np.einsum("fnk,fk->fn", relative, cam_dir) if yaws is not None else relative @ cam_dir
distance = max(25., float(depth.max()) + 8.)
bpy.ops.object.camera_add(location=tuple(target + distance * (cam_dir[0] if yaws is not None else cam_dir)),
                          rotation=(math.pi/2 - pitch, 0., float(yaws[0]) if yaws is not None else yaw))
camera = scene.camera = bpy.context.object
camera.data.type = "ORTHO"
camera.data.ortho_scale = span
camera.data.clip_end = max(100., distance - float(depth.min()) + 8.)
if targets is not None:
    turns = [(math.pi/2 - pitch, 0., float(a)) for a in yaws] if yaws is not None else None
    follow(camera, (tuple(point + distance * (cam_dir[i] if yaws is not None else cam_dir)) for i, point in enumerate(targets)), turns)
for r, t, height, power in [(-3., 4., 3.1, 520), (2., -2., 2.15, 430)]:
    offset = r * right + t * toward + height * np.array([0., 0., 1.])
    first = offset[0] if yaws is not None else offset
    bpy.ops.object.light_add(type="AREA", location=tuple(target + first))
    light = bpy.context.object
    light.data.energy = power
    light.data.size = 3
    light.rotation_euler = (-Vector(first)).to_track_quat("-Z", "Y").to_euler()
    if targets is not None:
        aim = None
        if yaws is not None:
            aim = [light.rotation_euler.copy()]
            for row in offset:
                aim.append((-Vector(row)).to_track_quat("-Z", "Y").to_euler("XYZ", aim[-1]))
            aim = aim[1:]
        follow(light, (tuple(point + (offset[i] if yaws is not None else offset)) for i, point in enumerate(targets)), aim)


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = .35
    return mat


ivory = material("Ceramic", (.83, .86, .79))
navy = material("Flexible joints", (.021, .05, .08))
accent = material("Signal orange", (.96, .19, .038))
teal = material("Teal", (.025, .46, .48))
armature = bpy.data.armatures.new("Ruyi Humanoid")
rig = bpy.data.objects.new("Reference Rig", armature)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
rig.select_set(True)
rig.show_in_front = True
armature.display_type = "STICK"
# Symmetric rest proportions, measured in the performer's normalized space.
deltas = xyz[:, 1:] - xyz[:, np.array(parents[1:])]
lengths = np.r_[0, np.median(np.linalg.norm(deltas, axis=2), axis=0)]
for a, b in [(3, 6), (4, 7), (5, 8), (9, 12), (10, 13), (11, 14)]:
    lengths[a] = lengths[b] = (lengths[a] + lengths[b]) / 2
limits = [(0, 0), (.4, .62), (.12, .32)] + [(.11, .29), (.18, .42), (.17, .4)]*2 + [(.055, .19), (.25, .63), (.25, .6)]*2
lengths = np.clip(lengths, *zip(*limits))
if opts["rig"] == "hero":
    lengths[[3, 6, 10, 11, 13, 14]] *= 1.14
elif opts["rig"] == "compact":
    lengths[2] *= 1.23
    lengths[[4, 5, 7, 8, 10, 11, 13, 14]] *= .79
directions = [(0, 0, 0), (0, 0, 1), (0, 0, 1)] + [(1, 0, 0)]*3 + [(-1, 0, 0)]*3
directions += [(1, 0, 0), (0, 0, -1), (0, 0, -1), (-1, 0, 0), (0, 0, -1), (0, 0, -1)]
rest = [Vector((0, 0, lengths[10] + lengths[11] + .06))]
bpy.ops.object.mode_set(mode="EDIT")
root = armature.edit_bones.new(names[0])
root.head, root.tail = rest[0] - Vector((0, 0, .08)), rest[0]
for i in range(1, 15):
    parent = parents[i]
    bone = armature.edit_bones.new(names[i])
    head = rest[parent]
    rest.append(head + Vector(directions[i]) * float(lengths[i]))
    bone.head, bone.tail = head, rest[-1]
    bone.parent = armature.edit_bones[names[parent]]
    bone.use_connect = True
# A foot turns by itself. Without a turn of its own it stays with the shin.
FEET = {11: "sole.L", 14: "sole.R"}
for i, name in FEET.items():
    bone = armature.edit_bones.new(name)
    bone.head, bone.tail = rest[i], rest[i] + Vector((0, -.12, 0))
    bone.parent = armature.edit_bones[names[i]]
bpy.ops.object.mode_set(mode="OBJECT")
pieces = []


def part(label, bone_index, location, radii, mat, axes, bone=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=14, location=location)
    ob = bpy.context.object
    ob.name = label
    ob.scale = radii
    ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = True
    # Bind one rigid shell per segment, leaving the joints and keyframes editable.
    group = ob.vertex_groups.new(name=bone or names[bone_index])
    group.add(list(range(len(ob.data.vertices))), 1, "REPLACE")
    modifier = ob.modifiers.new("Rig", "ARMATURE")
    modifier.object = rig
    pieces.append((ob, Vector(radii), axes))


for i in range(1, 15):
    p = parents[i]
    r = [.07, .11, .043, .059, .056, .048, .059, .056, .048, .067, .082, .063, .067, .082, .063][i]
    axis = 0 if abs(directions[i][0]) else 2
    radii = [r, r, r]
    radii[axis] = float(lengths[i]) * .54
    if i == 1:
        radii = [.165, .116, lengths[i] * .56]
    center = rest[p].lerp(rest[i], .5)
    part(names[i] + " shell", i, center, radii, teal if i in [1, 10, 13] else ivory, {0, 1, 2} - {axis})
    part(names[i] + " joint", i, rest[i], (r, r, r), accent if i in [3, 6, 5, 8] else navy, {0, 1, 2})
part("Pelvis", 0, rest[0], (.155, .097, .10), navy, {0, 1})
part("Helmet", 2, rest[2], (.109, .115, .145), ivory, {0, 1, 2})
part("Visor", 2, rest[2] + Vector((0, -.066, 0)), (.101, .067, .063), navy, {0, 1, 2})
for j in [11, 14]:
    part("Sole", j, rest[j] + Vector((0, -.045, 0)), (.067, .128, .057), accent, {0, 1}, FEET[j])

# Transfer world directions onto fixed-length chains. Convert into parent-relative rotations.
poses = xyz.copy()
poses[:, :, 2] += .06
smooth = poses.copy()
smooth[1:-1] = .2 * poses[:-2] + .6 * poses[1:-1] + .2 * poses[2:]
bones = [rig.pose.bones[name] for name in names]
for b in rig.pose.bones:
    b.rotation_mode = "QUATERNION"


# Which way each rigid part looks. Points alone give the line of a bone and not its turn about that line.
ways = json.loads(Path("ways.json").read_text(encoding="utf-8")) if Path("ways.json").is_file() else None


def basis(line, side):
    """Axes with the second one along line and the first one as near to side as it can be. None if side lies on line."""
    up = Vector(line).normalized()
    across = Vector(side) - Vector(side).dot(up) * up
    if up.length < .5 or across.length < .15 * max(Vector(side).length, 1e-9) or across.length < 1e-6:
        return None
    across.normalize()
    return Matrix((across, up, across.cross(up))).transposed()


def turned(j, f, point, line):
    """The whole rotation of a pelvis, trunk, head or foot, or None where nothing tells it."""
    if ways is None or j not in (0, 1, 2, 11, 14):
        return None
    name, left = names[j], (1, 0, 0)
    if j == 0:
        # The pelvis only turns about the vertical, so its joints stay where they are.
        side, line = point[9] - point[12], (0, 0, 1)
        side = (side[0], side[1], 0)
    elif j == 1 or name not in ways:
        side = point[3] - point[6]
    else:
        side = ways[name][f]
    if j in (11, 14):
        if name not in ways:
            return None
        left = (0, -1, 0)
    rest_line = (0, 0, 1) if j == 0 else directions[j]
    then, now = basis(rest_line, left), basis(line, side)
    if then is None or now is None:
        return None
    return (now @ then.transposed()).to_quaternion() @ bones[j].bone.matrix_local.to_quaternion()


def bake(target, keys):
    rig.animation_data_clear()
    prior = [None] * len(names)
    heading = bones[0].bone.matrix_local.to_quaternion()
    for f in sorted(keys):
        frame = f + 1
        point = target[f]
        bones[0].location = bones[0].bone.matrix_local.to_3x3().inverted() @ (Vector(point[0]) - rest[0])
        bones[0].keyframe_insert("location", frame=frame, group=names[0])
        rest_q = bones[0].bone.matrix_local.to_quaternion()
        # Hips one above the other, as on a side, tell no heading: the last one stays.
        heading = turned(0, f, point, None) or heading
        global_q = [heading]
        if ways is not None:
            local = rest_q.inverted() @ global_q[0]
            if prior[0] is not None and local.dot(prior[0]) < 0:
                local.negate()
            prior[0] = local
            bones[0].rotation_quaternion = local
            bones[0].keyframe_insert("rotation_quaternion", frame=frame, group=names[0])
        for j in range(1, 15):
            p = parents[j]
            direction = Vector(point[j] - point[p])
            rel = bones[p].bone.matrix_local.inverted() @ bones[j].bone.matrix_local
            base = global_q[p] @ rel.to_quaternion()
            # Minimal rotation preserves inherited twist when a video supplies no twist information.
            axis = base @ Vector((0, 1, 0))
            q = axis.rotation_difference(direction) @ base if direction.length > 1e-6 else base
            q = (turned(j, f, point, direction) if direction.length > 1e-6 else None) or q
            global_q.append(q)
            local = base.inverted() @ q
            if prior[j] is not None and local.dot(prior[j]) < 0:
                local.negate()
            prior[j] = local
            bones[j].rotation_quaternion = local
            bones[j].keyframe_insert("rotation_quaternion", frame=frame, group=names[j])
    action = rig.animation_data.action
    action.name = "Reference body"
    for curve in action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"


def evaluate():
    evaluated = []
    for f in range(1, count + 1):
        scene.frame_set(f)
        evaluated.append([tuple(b.tail) for b in bones])
    result = np.asarray(evaluated)
    result[:, :, 2] -= .06
    errors = np.linalg.norm((result - xyz)[:, :, [0, 2]], axis=2) * 384 / span
    return result, (errors * confidence).sum(axis=1) / np.maximum(confidence.sum(axis=1), .001)


keys = set(range(0, count, opts["step"])) | {count - 1}
focus = min(count - 1, max(0, round((opts.get("focusSeconds", clip["start"]) - clip["start"]) * fps)))
keys.add(focus)
bake(smooth, keys)
actual, error = evaluate()
before = float(error.mean())
initial = len(keys)
best = smooth
for _ in range(opts["passes"]):
    if max(error) < 1:
        break
    # Add keys at the largest residuals and use measured screen coordinates at confident joints.
    candidates = [int(k) for k in np.argsort(-error) if k not in keys and error[k] > 1]
    proposal = keys.union(candidates[:max(1, count // 5)])
    corrected = best + np.clip(confidence[..., None], 0, 1) * (poses - best)
    bake(corrected, proposal)
    trial, residual = evaluate()
    if residual.mean() + .001 >= error.mean():
        bake(best, keys)
        break
    actual, error, keys, best = trial, residual, proposal, corrected


def turn_feet():
    """Every foot as the foot joint of the source has it, in every frame, because people judge contact here."""
    flat = basis((0, -1, 0), (0, 0, 1)).transposed()
    for j, name in FEET.items():
        if ways is None or name not in ways:
            continue
        foot, last = rig.pose.bones[name], None
        rel = (bones[j].bone.matrix_local.inverted() @ foot.bone.matrix_local).to_quaternion()
        for f, (front, top) in enumerate(ways[name]):
            scene.frame_set(f + 1)
            q = (basis(front, top) @ flat).to_quaternion() @ foot.bone.matrix_local.to_quaternion()
            local = (bones[j].matrix.to_quaternion() @ rel).inverted() @ q
            if last is not None and local.dot(last) < 0:
                local.negate()
            last = foot.rotation_quaternion = local
            foot.keyframe_insert("rotation_quaternion", frame=f + 1, group=name)
    for curve in rig.animation_data.action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"


turn_feet()
# The engine drew the film itself, with the skin of its skeleton. Only the rig is wanted.
given = opts.get("film") == "given" and Path("review.mp4").is_file()
# Compare actual Cycles alpha with the observed silhouette before accepting a volume adjustment.
def set_width(scale):
    for ob, radii, axes in pieces:
        ob.scale = [r * (scale if k in axes else 1) for k, r in enumerate(radii)]


def render(i, name):
    scene.frame_set(i + 1)
    scene.render.filepath = str(Path(name).resolve())
    bpy.ops.render.render(write_still=True)


def alpha(path, channel):
    image = bpy.data.images.load(str(Path(path).resolve()), check_existing=False)
    pixels = np.empty(384 * 384 * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels[channel::4] > .5


def fit_score(scale, samples):
    set_width(scale)
    scores = []
    for f in samples:
        truth = alpha(f"mask-{f}.png", 0)
        if not truth.any():
            continue
        render(f, "probe.png")
        mask = alpha("probe.png", 3)
        scores.append(float((mask & truth).sum() / max(1, (mask | truth).sum())))
    return float(np.mean(scores)) if scores else 0


width, trials = 1., []
if opts["passes"] and clip["source"] == "video":
    samples = sorted(set([count // 4, count // 2, 3 * count // 4]))
    for scale in [1., .86, 1.15]:
        trials.append([scale, round(fit_score(scale, samples), 5)])
    width = max(trials, key=lambda item: item[1])[0]
set_width(width)
for i in range(0 if given else count):
    render(i, f"render-{i}.png")
for i in sorted(keys):
    scene.timeline_markers.new(f"{clip['start'] + i/fps:.3f}s", frame=i + 1)
scene.frame_set(focus + 1)
scene.render.filepath = "//render/"
scene.render.use_persistent_data = False
scene["reference_start_seconds"] = clip["start"]
scene["reference_fps"] = fps
scene["reference_source"] = clip["source"]
scene["reference_width_scale"] = width
scene["reference_error_px"] = float(error.mean())
for ob in bpy.context.selected_objects:
    ob.select_set(False)
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.region_3d.view_perspective = "ORTHO"
            space.region_3d.view_rotation = camera.rotation_euler.to_quaternion()
            space.region_3d.view_location = tuple(target if targets is None else targets[focus])
            space.region_3d.view_distance = span * 1.25
            space.shading.color_type = "MATERIAL"
            space.overlay.show_extras = False
bpy.ops.wm.save_as_mainfile(filepath=str(Path("animation.blend").resolve()), compress=True)
Path("solve.json").write_text(json.dumps(dict(positions=actual.round(6).tolist(), rig=opts["rig"],
    focusFrame=focus + 1, initialKeys=initial, finalKeys=len(keys), beforePx=round(before, 4), afterPx=round(float(error.mean()), 4),
    width=width, silhouetteTrials=trials), allow_nan=False))
