"""Draws the cells of motion_picture in the background Blender of the engine. Reads picture.npz and picture.json in its folder, writes cell-<n>.png.

No user files, scripts or drivers. Workbench draws a cell in a tenth of a second. Without a graphics card Cycles does it on the CPU.
"""
import json
import math
import os
from pathlib import Path
import sys

import bpy
from mathutils import Matrix
import numpy as np

plan = json.loads(Path("picture.json").read_text(encoding="utf-8"))
data = np.load("picture.npz", allow_pickle=False)
engine = sys.argv[1] if len(sys.argv) > 1 else "workbench"
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.compression = 15
scene.view_settings.view_transform = "Standard"
scene.world = bpy.data.worlds.new("Air")


def zup(points):
    """The scene is Y up, Blender is Z up."""
    return np.asarray(points, float)[..., [0, 2, 1]]*[1., -1., 1.]


def material(name, color, alpha=1., rough=.6):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, alpha)
    mat.roughness = rough
    mat.metallic = 0.
    if engine != "workbench":
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*color, 1.)
        shader.inputs["Roughness"].default_value = rough
        shader.inputs["Alpha"].default_value = alpha
    return mat


def fade(ob, alpha):
    for slot in ob.material_slots:
        slot.material.diffuse_color[3] = alpha
        if engine != "workbench":
            slot.material.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = alpha


def mesh(name, points, faces, materials, smooth=False):
    """faces are lists of point numbers, or an (n, 3) array."""
    me = bpy.data.meshes.new(name)
    if isinstance(faces, np.ndarray):
        me.vertices.add(len(points))
        me.vertices.foreach_set("co", np.asarray(points, float).ravel())
        me.loops.add(faces.size)
        me.loops.foreach_set("vertex_index", faces.ravel().astype(np.int32))
        me.polygons.add(len(faces))
        me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
        me.update(calc_edges=True)
    else:
        me.from_pydata([tuple(p) for p in np.asarray(points, float)], [], faces)
    for mat in materials:
        me.materials.append(mat)
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.update()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def solid_mesh(k, kind):
    """Points and faces of solid k: its surface, or its edges as thin bars."""
    start, sizes = data[f"{kind}{k}_faces"], data[f"{kind}{k}_sizes"]
    ends = np.cumsum(sizes)
    return zup(data[f"{kind}{k}_points"]), [start[e-s:e].tolist() for s, e in zip(sizes, ends)]


if engine == "workbench":
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light, shading.color_type = "STUDIO", "MATERIAL"
    try:
        shading.studio_light = "studio.sl"
    except TypeError:
        pass
    shading.show_shadows, shading.shadow_intensity = True, .28
    shading.show_cavity, shading.cavity_type = True, "BOTH"
    shading.cavity_ridge_factor, shading.cavity_valley_factor = .6, 1.2
    shading.curvature_ridge_factor, shading.curvature_valley_factor = .6, .8
    shading.show_specular_highlight = False
    shading.background_type = "VIEWPORT"
    scene.display.light_direction = (.35, .55, .76)
    scene.display.render_aa = "8"
else:
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples, scene.cycles.max_bounces = "CPU", 12, 3
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.use_denoising = False
    scene.render.threads_mode, scene.render.threads = "FIXED", plan.get("threads", 4)
    scene.render.use_persistent_data = True
    lamp = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    lamp.data.energy, lamp.data.angle = 2.2, .3
    lamp.rotation_euler = (.6, .35, .3)
    scene.collection.objects.link(lamp)
scene.world.color = plan["background"]

body, shown = None, None
if "body" in data:
    skins = [material(f"Body {k}", color, 1., .55) for k, color in enumerate(plan["bodyColors"])]
    body = mesh("Body", zup(data["body"][0]), data["faces"], skins, smooth=True)
mates = []
while f"mate{len(mates)}" in data:
    mates.append(mesh("Partner", zup(data[f"mate{len(mates)}"][0]), data["faces"], [material("Partner", plan["mateColor"], 1., .55)], smooth=True))
loose = None
if "loose" in data:
    # Hair, capes and ropes: posed like the skin.
    loose = mesh("Loose", zup(data["loose"][0]), data["looseFaces"], [material(f"Loose {k}", color, 1., .6) for k, color in enumerate(plan["looseColors"])], smooth=True)
    loose.data.polygons.foreach_set("material_index", data["looseTones"].astype(np.int32))
bones = []
if "bones" in data:
    skins = [material(f"Bone {k}", color, 1., .55) for k, color in enumerate(plan["bodyColors"])]
solids, edges = [], []
for k, row in enumerate(plan["solids"]):
    solids.append(mesh(row["name"], *solid_mesh(k, "solid"), [material("Solid", row["color"], 1.)], smooth=row["smooth"]))
    edges.append([mesh("Edge", *solid_mesh(k, kind), [material("Edge", row["edge"], 1.)]) for kind in ("wide", "near")])
floor = [mesh("Floor", *solid_mesh("F", "floor"), [material("Floor", plan["floorColor"], 1.)]), mesh("Grid", *solid_mesh("G", "floor"), [material("Grid", plan["gridColor"], 1.)])]
extras = {}
for name, row in plan["extras"].items():
    extras[name] = mesh("Extra", *solid_mesh(name, "extra"), [material("Extra", row["color"], row["alpha"])])
for ob in (*floor, *(e for pair in edges for e in pair), *extras.values()):
    ob.display.show_shadows = False
cuts = {}
camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(camera)
scene.camera = camera
camera.data.sensor_fit = "HORIZONTAL"


def aim(eye):
    """The camera of a cell: where it stands, its right, up and backward ways, and how much it sees."""
    right, up, back = (zup(eye[key]) for key in ("right", "up", "back"))
    place = Matrix([[right[i], up[i], back[i], zup(eye["at"])[i]] for i in range(3)]+[[0, 0, 0, 1]])
    camera.matrix_world = place
    camera.data.clip_start, camera.data.clip_end = eye["near"], eye["far"]
    if "span" in eye:
        camera.data.type, camera.data.ortho_scale = "ORTHO", eye["span"]
    else:
        camera.data.type, camera.data.angle = "PERSP", math.radians(eye["angle"])


def show(cell):
    """Set the scene up for one cell."""
    global shown, bones
    scene.render.resolution_x, scene.render.resolution_y = cell["size"]
    pose = cell["pose"]
    if body and pose != shown:
        body.data.vertices.foreach_set("co", zup(data["body"][pose]).ravel())
        body.data.polygons.foreach_set("material_index", data["paint"][pose].astype(np.int32))
        body.data.update()
        for k, ob in enumerate(mates):
            ob.data.vertices.foreach_set("co", zup(data[f"mate{k}"][pose]).ravel())
            ob.data.update()
        if loose:
            loose.data.vertices.foreach_set("co", zup(data["loose"][pose]).ravel())
            loose.data.update()
        shown = pose
    for ob, alpha in zip(mates, cell.get("mates", ())):
        ob.hide_render = alpha <= 0
        fade(ob, alpha)
    for ob in bones:
        bpy.data.objects.remove(ob)
    bones = []
    if "bones" in data:
        for k, (points, tone) in enumerate(zip(data["bones"][pose], data["boneTones"])):
            bones.append(mesh("Bone", zup(points), data["boneFaces"], [skins[int(tone)]], smooth=True))
    cut = {row[0]: row[1] for row in cell.get("cuts", ())}
    for name, pair in cuts.items():
        for ob in pair:
            ob.hide_render = name not in cut.values()
    for k, (ob, lines) in enumerate(zip(solids, edges)):
        alpha = cell["alpha"][k]
        place = data["places"][pose, k]
        turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
        world = Matrix.Identity(4)
        spin = turn @ place[:, :3] @ turn.T
        for i in range(3):
            for j in range(3):
                world[i][j] = spin[i, j]
            world[i][3] = zup(place[:, 3])[i]
        here = ob
        if k in cut:
            if cut[k] not in cuts:
                cuts[cut[k]] = (mesh(cut[k], *solid_mesh(cut[k], "cut"), [material("Cut", plan["solids"][k]["color"], 1.)]),
                                mesh("Line", *solid_mesh(cut[k], "line"), [material("Edge", plan["solids"][k]["edge"], .9)]))
            here = cuts[cut[k]][0]
            cuts[cut[k]][1].matrix_world = world
            ob.hide_render = True
        here.matrix_world = world
        here.hide_render = alpha <= 0
        here.display.show_shadows = False
        fade(here, max(0., alpha))
        for j, line in enumerate(lines):
            line.matrix_world = world
            line.hide_render = alpha <= 0 or k in cut or j != cell["near"]
            fade(line, .55 if alpha < 1 else .9)
    for ob in floor:
        ob.hide_render = not cell["floor"]
    for name, ob in extras.items():
        ob.hide_render = name not in cell["extras"]
    aim(cell["eye"])
    if engine == "workbench":
        scene.display.shading.background_color = plan["background"]


if plan.get("movie"):
    # Many pictures of one size: as one file they are written three times as fast.
    scene.frame_start, scene.frame_end = 1, len(plan["cells"])
    scene.render.fps = 30
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format, scene.render.ffmpeg.codec = "MPEG4", "H264"
    scene.render.ffmpeg.constant_rate_factor, scene.render.ffmpeg.ffmpeg_preset = "HIGH", "REALTIME"
    scene.render.ffmpeg.gopsize = 12
    scene.render.resolution_x, scene.render.resolution_y = plan["cells"][0]["size"]
    bpy.app.handlers.frame_change_pre.append(lambda scene_, *_: show(plan["cells"][min(scene_.frame_current, len(plan["cells"]))-1]))
    scene.render.filepath = str(Path("cells.mp4").resolve())
    bpy.ops.render.render(animation=True)
else:
    for n, cell in enumerate(plan["cells"]):
        show(cell)
        scene.render.filepath = str(Path(f"cell-{n}.png").resolve())
        bpy.ops.render.render(write_still=True)
# Taking the scene down may crash after a movie. Everything is written by now.
Path("drawn").touch()
sys.stdout.flush()
os._exit(0)
