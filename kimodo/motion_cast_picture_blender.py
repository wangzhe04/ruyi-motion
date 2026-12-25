"""Draws the cells of motion_cast_picture in the background Blender of the engine. Reads cells.json and the arrays beside it, writes cell-<n>.png.

Everything is computed before: points in every frame in the axes of Blender, colours, cameras. No user files, scripts or drivers.
"""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix
import numpy as np

plan = json.loads(Path("cells.json").read_text(encoding="utf-8"))
engine = sys.argv[1] if len(sys.argv) > 1 else "workbench"
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.compression = 5
scene.view_settings.view_transform = "Standard"
scene.world = bpy.data.worlds.new("Air")
scene.world.color = (.86, .88, .90)
if engine == "workbench":
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light, shading.color_type, shading.show_shadows, shading.shadow_intensity = "STUDIO", "MATERIAL", True, .3
    shading.show_cavity, shading.cavity_type, shading.background_type, shading.show_specular_highlight = True, "BOTH", "WORLD", False
    scene.display.light_direction, scene.display.render_aa = (.35, .5, .79), "8"
else:
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples, scene.cycles.max_bounces, scene.cycles.use_denoising = "CPU", 6, 2, False
    scene.render.use_persistent_data = True
    lamp = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    lamp.data.energy, lamp.rotation_euler = 2.4, (.6, .35, .3)
    scene.collection.objects.link(lamp)


def material(name, colour, alpha):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color, mat.roughness = (*colour, alpha), .6
    if engine != "workbench":
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value, shader.inputs["Alpha"].default_value = (*colour, 1.), alpha
    return mat


def mesh(row):
    """A thing with its points in every frame that is drawn, or in one if it stands still. Triangles are an array, other faces are lists."""
    points = np.load(row["points"], mmap_mode="r", allow_pickle=False)
    me = bpy.data.meshes.new(row["name"])
    if isinstance(row["faces"], str):
        faces = np.load(row["faces"], allow_pickle=False)
        me.vertices.add(points.shape[1])
        me.vertices.foreach_set("co", points[0].ravel())
        me.loops.add(faces.size)
        me.loops.foreach_set("vertex_index", faces.ravel().astype(np.int32))
        me.polygons.add(len(faces))
        me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
        me.update(calc_edges=True)
    else:
        me.from_pydata(points[0].tolist(), [], row["faces"])
    for k, (colour, alpha) in enumerate(row["colours"]):
        me.materials.append(material(f"{row['name']} {k}", colour, alpha))
    if "tone" in row:
        me.polygons.foreach_set("material_index", np.load(row["tone"], allow_pickle=False).astype(np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.update()
    scene.collection.objects.link(bpy.data.objects.new(row["name"], me))
    return me, points


things = [mesh(row) for row in plan["things"]]
camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
camera.data.type, camera.data.clip_end = "ORTHO", 200.
scene.collection.objects.link(camera)
scene.camera = camera
shown = None
for number, cell in enumerate(plan["cells"]):
    if cell["pose"] != shown:
        shown = cell["pose"]
        for me, points in things:
            if len(points) > 1:
                me.vertices.foreach_set("co", np.asarray(points[shown]).ravel())
                me.update()
    camera.matrix_world, camera.data.ortho_scale = Matrix(cell["camera"]), cell["span"]
    scene.render.resolution_x, scene.render.resolution_y = cell["size"]
    scene.render.filepath = str(Path(f"cell-{number}.png").resolve())
    bpy.ops.render.render(write_still=True)
Path("drawn").write_text(engine, encoding="utf-8")
