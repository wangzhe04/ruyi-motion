"""Everybody of a scene in one picture: a film, a sheet of frames from two sides, and close-ups of every touch.

Each performer has a colour, its left limbs are lighter and its right limbs darker. A ring marks a place where one body is in
the other. Run as a script it draws, in a process of its own, because Blender takes its process down when it fails.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

COLOURS = ((.33, .55, .76), (.90, .56, .30), (.42, .68, .40), (.64, .48, .78), (.32, .68, .68), (.84, .44, .56))
LIGHT, DARK = .42, .36                         # how far left limbs go to white and right ones to black
THINGS, WALLS, STILL = (.93, .78, .22), (.62, .66, .72), (.52, .50, .46)
CELL, SMALLEST, SHEET, GAP = 420, 200, 1600, 4 # pixels of a picture, of the smallest one, of a whole sheet, between two
FILM = 720, 540
VIEWS = ("front", "side", "back", "top", "follow")
CLOSE = .62                                    # metres that a close-up shows
MOST = 6                                       # rows of close-ups
LONGEST = 600                                  # frames of a scene that is filmed as a whole


def wanted(args, scene):
    """The frames of the film and of the sheet, in frames of the scene."""
    from plugin import film_fps
    fps, start, count = film_fps(args), args.get("start", 0), scene["frames"]
    # Left alone, all of the scene is shown. A film of one clip stops earlier.
    seconds = args.get("seconds", min(8, 240/fps) if "start" in args or count > LONGEST else count/30)
    film = [round((start+k/fps)*30) for k in range(max(1, round(seconds*fps))) if (start+k/fps)*30 < count]
    if not film:
        raise ValueError(f"start is in seconds and the scene has {count/30:.1f} of them.")
    if "frames" in args:
        sheet = sorted({min(count-1, frame) if frame <= count+5 else frame for frame in args["frames"]})
        if sheet[-1] >= count:
            raise ValueError(f"Frame {sheet[-1]} is not in the scene, which has frames 0 to {count-1}.")
    else:
        even = np.linspace(film[0], film[-1], min(12, len(film))).round().astype(int).tolist()
        # Moments that matter move the nearest of the even ones.
        for frame in [row["startFrame"] for row in scene["touches"]][:5]:
            if film[0] <= frame <= film[-1]:
                k = min(range(len(even)), key=lambda i: abs(even[i]-frame))
                even[k] = frame
        sheet = sorted(set(even))
    return fps, film, sheet


def closeups(scene, room=MOST):
    """What deserves a close look: every touch at its first frame, then the places where bodies are in each other."""
    rows = [dict(title=f"{row['who']} on {row['on']} ({row['as']})", place=row["who"], frame=min(scene["frames"]-1, row["startFrame"] if row["as"] == "strike" else (row["startFrame"]+row["endFrame"])//2),
                 bad=not row["passed"]) for row in scene["touches"]]
    rows += [dict(title=f"{row['parts'][0]} {row['metres']:.2f} m inside {row['parts'][1]}", at=row["at"], frame=row["peakFrame"], bad=True) for row in scene["between"]]
    rows.sort(key=lambda row: not row["bad"])
    return sorted(rows[:room], key=lambda row: row["frame"])


def review(job, args, progress):
    """kimodo_review for scene.json: draw in another process, then publish the files together."""
    import shutil
    import tempfile
    from motion_cast_files import opened
    from motion_hyperlink import sha256
    from plugin import HOME, save, source
    path = source(args["source"], {".json"}, 128)
    folder, scene = opened(args["source"])
    fps, film, sheet = wanted(args, scene)
    target = HOME/"motions"/job.name
    with tempfile.TemporaryDirectory(prefix="ruyi-scene-", dir=job) as tmp:
        tmp = Path(tmp)
        plan = dict(folder=str(folder), fps=fps, film=film if args.get("film", True) else [], sheet=sheet, view=args.get("view", "side"), closeups=closeups(scene), description=args.get("description", ""))
        (tmp/"plan.json").write_text(json.dumps(plan), "utf8")
        progress("drawing the scene")
        for engine in ("workbench", "cycles"):
            done = subprocess.run([sys.executable, "-I", "-X", "utf8", __file__, engine], cwd=tmp, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900,
                                  env=dict(os.environ, RUYI_SCENE_DRAW="1"), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if done.returncode == 0:
                break
            print(done.stdout.decode(errors="replace")[-3000:])
        else:
            raise RuntimeError("The scene could not be drawn. See the local job log.")
        progress.check_cancel() if hasattr(progress, "check_cancel") else None
        summary = json.loads((tmp/"drawn.json").read_text("utf8"))
        summary.update(schema="ruyi.motion.scene.review.v1", engine=engine, source=args["source"], sourceSha256=sha256(path), frameCount=len(plan["film"]) or len(sheet), fps=fps, sourceStart=film[0], sourceEnd=film[-1]+1,
                       sourceFps=30, frameAligned=fps == 30, performers=[row["name"] for row in scene["performers"]], sheetFrames=sheet, view=plan["view"], closeups=[dict(row, frame=row["frame"]) for row in plan["closeups"]])
        save(tmp/"report.json", dict(summary=summary))
        staging = tmp/"publish"
        staging.mkdir()
        for name in published(summary):
            shutil.move(str(tmp/name), str(staging/name))
        target.parent.mkdir(exist_ok=True)
        staging.rename(target)
    return summary


def published(summary):
    return [*(["review.mp4"] if summary["film"] else []), "sheet.png", *(["closeups.png"] if summary["closeups"] else []), "report.json"]


# ---------------------------------------------------------------- the process that draws

class Shown:
    """The delivered scene, ready to be drawn: skins, things and cameras."""

    def __init__(self, folder):
        from engine import arrays
        import motion_cast_body as body
        from motion_cast_solve import Actor
        from scipy.spatial.transform import Rotation
        self.scene = json.loads((folder/"scene.json").read_text("utf8"))
        self.n, self.actors = self.scene["frames"], {}
        for row in self.scene["performers"]:
            data = arrays(folder/f"{row['number']:02d}"/"motion.npz")
            actor = self.actors[row["name"]] = Actor(row["name"], dict(characterScale=row["characterScale"]), self.scene["groundMetres"])
            actor.pose(data["local_rot_mats"].astype(float), data["root_positions"].astype(float))
        self.whole, self.faces = body.mesh()["patch"](np.arange(body.mesh()["count"])), body.mesh()["faces"]
        names, owner = np.array(body.names()), body.mesh()["owner"]
        side = np.where(np.char.startswith(names, "Left") & ~np.isin(names, ["LeftEye", "LeftShoulder"]), 1, np.where(np.char.startswith(names, "Right") & ~np.isin(names, ["RightEye", "RightShoulder"]), 2, 0))
        self.tone = side[owner][self.faces[:, 0]]
        saved = json.loads((folder/"objects.json").read_text("utf8"))
        self.moving = {row["name"]: (Rotation.from_quat(row["quaternions"]).as_matrix(), np.array(row["positions"], float), row) for row in saved["objects"]}
        self.solids = self.shapes(saved)
        self.loose = {}
        for row in self.scene["performers"]:
            file = folder/f"{row['number']:02d}"/"chains.json"
            if file.is_file():
                import motion_chains
                points, faces, kinds = motion_chains.surface(motion_chains.opened(file, self.n))
                self.loose[row["name"]] = points, faces, np.array([list(motion_chains.COLORS).index(kind) for kind in kinds])
        self.points = np.concatenate([actor.tracks["posed_joints"][:, ::3]*actor.size for actor in self.actors.values()], axis=1)
        self.hips = np.stack([actor.frame("pelvis")[1] for actor in self.actors.values()], axis=1)

    def shapes(self, saved):
        """Points and faces of everything around the performers, in the axes of what carries them, and a colour."""
        rows = []
        for box in saved.get("obstacles", ()):
            points, faces = solid(box)
            home = np.array(self.moving[box["object"]][2]["origin"], float) if "object" in box else np.zeros(3)
            large = float(np.sort(np.ptp(points, axis=0))[1]) > .55
            rows.append(dict(points=points-home, faces=faces, carrier=box.get("object"), colour=(*(WALLS if "object" not in box else THINGS if self.moving[box["object"]][2].get("held") else STILL), .45 if large else 1.)))
        for name, (_, _, row) in self.moving.items():
            boxed = any(box.get("object") == name for box in saved.get("obstacles", ()))
            if row.get("points"):
                points, faces = bar(np.array(row["points"], float), .014)
                rows.append(dict(points=points, faces=faces, carrier=name, colour=(*THINGS, 1.)))
            elif not boxed:
                rows.append(dict(points=cube([-.04]*3, [.04]*3)[0], faces=cube([0]*3, [1]*3)[1], carrier=name, colour=(*THINGS, 1.)))
        return rows

    def skin(self, name, frame):
        tracks = self.actors[name].tracks
        return self.whole.points_at(tracks["global_rot_mats"][[frame]], tracks["posed_joints"][[frame]])[0]*self.actors[name].size

    def solid_at(self, row, frame):
        if row["carrier"] is None:
            return row["points"]
        turned, at, _ = self.moving[row["carrier"]]
        return row["points"] @ turned[frame].T+at[frame]

    # ---- cameras

    def across(self):
        """The horizontal way at right angles to the line between the performers, on the side that sees more of them."""
        first, last = self.hips[:, 0], self.hips[:, -1]
        line = np.median((last-first)[:, [0, 2]], axis=0)
        if np.linalg.norm(line) < .15:
            ahead = next(iter(self.actors.values())).tracks["global_rot_mats"][0, 0, :, 2]
            line = ahead[[0, 2]]
        line = line/max(np.linalg.norm(line), 1e-6)
        way = np.array([line[1], 0., -line[0]])
        # Hands that do something should not be behind the bodies.
        busy = [self.actors[text.split(".")[0]].frame(text.split(".")[1])[1][touch["startFrame"]] for touch in self.scene["touches"] for text in (touch["who"], touch["on"]) if "." in text and text.endswith("hand")]
        if busy and np.mean([(spot-self.hips[:, :].mean(axis=(0, 1))) @ way for spot in busy]) < -.02:
            way = -way
        return way

    def eye(self, view, frames, wide_to_high=1., loose=1.4):
        """One camera for a view that keeps everybody of these frames in the picture, or that goes along if they travel farther than loose metres."""
        side, up = self.across(), np.array([0., 1., 0.])
        ahead = np.cross(up, side)
        back = dict(side=side+.10*up, back=-side*.85-ahead*.5+.22*up, front=side*.72+ahead*.72+.30*up, follow=side*.8+ahead*.6+.25*up, top=up+1e-3*side)[view]
        back = back/np.linalg.norm(back)
        right = np.cross(up if view != "top" else -side, back)
        right /= np.linalg.norm(right)
        above = np.cross(back, right)
        middle = self.hips.mean(axis=1)
        path = np.stack([np.convolve(np.pad(v, 12, mode="edge"), np.hanning(27)[1:-1]/np.hanning(27).sum(), "valid") for v in middle.T], axis=1)*[1., 0., 1.]
        still = np.ptp(path[frames][:, [0, 2]], axis=0).max() < loose and view != "follow"
        base = path*0. if still else path
        points = [self.points[f]-base[f] for f in frames]
        for row in self.solids:
            for f in frames[::3] if row["carrier"] else ():
                # What flies away does not take the camera along.
                there = self.solid_at(row, f)
                if np.linalg.norm(there.mean(axis=0)-self.hips[f], axis=1).min() < 1.8:
                    points.append(there-base[f])
        points = np.concatenate(points)
        u, v = points @ right, points @ above
        span = max(np.ptp(u)+.45, (np.ptp(v)+.42)*wide_to_high)
        target = right*(u.min()+u.max())/2+above*(v.min()+v.max())/2+back*np.median(points @ back)
        return dict(right=right, up=above, back=back, span=float(span), at=lambda f: target+base[f])

    def near(self, row, turn, tilt):
        """A camera around one place, `turn` degrees round from the side view."""
        name, _, part = row.get("place", "").partition(".")
        spot = np.array(row["at"], float) if "at" in row else self.actors[name].frame(part)[1][row["frame"]]
        side, up = self.across(), np.array([0., 1., 0.])
        a, b = math.radians(turn), math.radians(tilt)
        back = (side*math.cos(a)+np.cross(up, side)*math.sin(a))*math.cos(b)+up*math.sin(b)
        right = np.cross(up, back)
        right /= np.linalg.norm(right)
        return dict(right=right, up=np.cross(back, right), back=back, span=CLOSE, at=lambda f: spot)


def cube(low, high):
    low, high = np.array(low, float), np.array(high, float)
    return np.array([[high[axis] if k >> axis & 1 else low[axis] for axis in range(3)] for k in range(8)]), [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]]


def bar(way, thick):
    """A thin bar from the origin along a way."""
    long = np.linalg.norm(way)
    points, faces = cube([-thick, -thick, 0.], [thick, thick, long])
    z = way/long
    x = np.cross(np.eye(3)[np.abs(z).argmin()], z)
    x /= np.linalg.norm(x)
    return points @ np.stack((x, np.cross(z, x), z)), faces


def solid(row):
    """Points and faces of one obstacle in the metres it is written in, whatever shapes this engine knows."""
    if row.get("shape", "box") == "box" and "turn" not in row:
        return cube(row["boxMin"], row["boxMax"])
    from motion_solids import Solid
    return Solid(row).mesh()


def zup(points):
    return np.asarray(points, float)[..., [0, 2, 1]]*[1., -1., 1.]


class Canvas:
    """Blender with everybody in it."""

    def __init__(self, shown, engine):
        import bpy
        self.bpy, self.shown, self.engine = bpy, shown, engine
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = self.scene = bpy.context.scene
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format, scene.render.image_settings.color_mode, scene.render.image_settings.compression = "PNG", "RGB", 5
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
        self.camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        self.camera.data.type, self.camera.data.clip_end = "ORTHO", 200.
        scene.collection.objects.link(self.camera)
        scene.camera = self.camera
        self.bodies, self.solids = {}, []
        for k, name in enumerate(shown.actors):
            base = np.array(COLOURS[k % len(COLOURS)])
            skins = [self.material(f"{name} {i}", colour) for i, colour in enumerate((base, base+(1.-base)*LIGHT, base*(1.-DARK)))]
            self.bodies[name] = self.mesh(name, shown.skin(name, 0), shown.faces, skins, tone=shown.tone)
        import motion_chains
        looks = [self.material(f"Loose {kind}", colour) for kind, colour in motion_chains.COLORS.items()] if shown.loose else []
        self.loose = {name: self.mesh(f"Loose {name}", points[0], faces, looks, tone=tone) for name, (points, faces, tone) in shown.loose.items()}
        for k, row in enumerate(shown.solids):
            self.solids.append((self.mesh(f"Thing {k}", shown.solid_at(row, 0), row["faces"], [self.material(f"Thing {k}", row["colour"][:3], row["colour"][3])]), row))
        self.floor()

    def material(self, name, colour, alpha=1.):
        mat = self.bpy.data.materials.new(name)
        mat.diffuse_color, mat.roughness = (*np.asarray(colour, float).tolist(), alpha), .6
        if self.engine != "workbench":
            mat.use_nodes = True
            shader = mat.node_tree.nodes.get("Principled BSDF")
            shader.inputs["Base Color"].default_value, shader.inputs["Alpha"].default_value = (*np.asarray(colour, float).tolist(), 1.), alpha
        return mat

    def mesh(self, name, points, faces, materials, tone=None):
        me = self.bpy.data.meshes.new(name)
        if isinstance(faces, np.ndarray):
            me.vertices.add(len(points))
            me.vertices.foreach_set("co", zup(points).astype(np.float32).ravel())
            me.loops.add(faces.size)
            me.loops.foreach_set("vertex_index", faces.ravel().astype(np.int32))
            me.polygons.add(len(faces))
            me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
            me.update(calc_edges=True)
        else:
            me.from_pydata(zup(points).tolist(), [], [list(map(int, face)) for face in faces])
        for mat in materials:
            me.materials.append(mat)
        if tone is not None:
            me.polygons.foreach_set("material_index", tone.astype(np.int32))
            me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        me.update()
        ob = self.bpy.data.objects.new(name, me)
        self.scene.collection.objects.link(ob)
        return ob

    def floor(self):
        """A floor with a line every half metre, so that distances can be read."""
        ground, spots = self.shown.scene["groundMetres"], self.shown.hips.reshape(-1, 3)
        low, high = np.floor(spots.min(axis=0)-2.), np.ceil(spots.max(axis=0)+2.)
        y = ground-.004
        self.mesh("Floor", np.array([[low[0], y, low[2]], [low[0], y, high[2]], [high[0], y, high[2]], [high[0], y, low[2]]]), [[0, 1, 2, 3]], [self.material("Floor", (.78, .80, .82))])
        points, faces = [], []
        for axis in (0, 2):
            for k in np.arange(low[axis], high[axis]+.01, .5):
                a, b = np.array([low[0], ground, low[2]]), np.array([high[0], ground, high[2]])
                a[axis], b[axis] = k-.004, k+.004
                i = len(points)
                points += [[a[0], ground, a[2]], [a[0], ground, b[2]], [b[0], ground, b[2]], [b[0], ground, a[2]]]
                faces.append([i, i+1, i+2, i+3])
        self.mesh("Lines", np.array(points), faces, [self.material("Lines", (.60, .63, .67))])

    def pose(self, frame):
        for name, ob in self.bodies.items():
            ob.data.vertices.foreach_set("co", zup(self.shown.skin(name, frame)).astype(np.float32).ravel())
            ob.data.update()
        for name, ob in self.loose.items():
            ob.data.vertices.foreach_set("co", zup(self.shown.loose[name][0][frame]).astype(np.float32).ravel())
            ob.data.update()
        for ob, row in self.solids:
            if row["carrier"]:
                ob.data.vertices.foreach_set("co", zup(self.shown.solid_at(row, frame)).astype(np.float32).ravel())
                ob.data.update()

    def shoot(self, eye, frame, size, names=True):
        """One picture as BGR, with the names of the performers and rings where bodies are in each other."""
        import cv2
        from mathutils import Matrix
        axes = [zup(eye[key]) for key in ("right", "up", "back")]
        at = zup(eye["at"](frame)+eye["back"]*30.)
        matrix = Matrix.Identity(4)
        for k, axis in enumerate(axes):
            for i in range(3):
                matrix[i][k] = float(axis[i])
        for i in range(3):
            matrix[i][3] = float(at[i])
        self.camera.matrix_world, self.camera.data.ortho_scale = matrix, eye["span"]
        self.scene.render.resolution_x, self.scene.render.resolution_y = size
        path = str(Path("cell.png").resolve())
        self.scene.render.filepath = path
        self.bpy.ops.render.render(write_still=True)
        image = cv2.imread(path)
        scale = size[0]/eye["span"]

        def pixel(point):
            way = np.asarray(point, float)-eye["at"](frame)
            return int(round(size[0]/2+float(way @ eye["right"])*scale)), int(round(size[1]/2-float(way @ eye["up"])*scale))
        for row in self.shown.scene["between"]:
            if row["startFrame"] <= frame < row["endFrame"]:
                cv2.circle(image, pixel(row["at"]), max(9, size[0]//30), (40, 30, 225), 2, cv2.LINE_AA)
        if names:
            for k, (name, actor) in enumerate(self.shown.actors.items()):
                x, y = pixel(actor.frame("head")[1][frame]+np.array([0., .26, 0.])*actor.size)
                colour = tuple(int(255*v*.75) for v in COLOURS[k % len(COLOURS)][::-1])
                font, large = (cv2.FONT_HERSHEY_SIMPLEX, max(.42, size[0]/900)), 1 if size[0] < 400 else 2
                wide = cv2.getTextSize(name, *font, large)[0][0]
                cv2.putText(image, name, (int(np.clip(x-wide//2, 3, max(3, size[0]-wide-3))), int(np.clip(y, 32, size[1]-4))), *font, colour, large, cv2.LINE_AA)
        return image


def label(image, text, bad=False):
    import cv2
    cv2.rectangle(image, (0, 0), (min(image.shape[1], 9+8*len(text)), 19), (250, 250, 250), -1)
    cv2.putText(image, text, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, .42, (30, 30, 200) if bad else (40, 40, 40), 1, cv2.LINE_AA)
    return image


def tiled(rows, columns):
    """Pictures of one size next to each other."""
    high, wide = rows[0].shape[:2]
    lines = -(-len(rows)//columns)
    sheet = np.full((lines*(high+GAP)-GAP, columns*(wide+GAP)-GAP, 3), 255, np.uint8)
    for k, image in enumerate(rows):
        y, x = divmod(k, columns)
        sheet[y*(high+GAP):y*(high+GAP)+high, x*(wide+GAP):x*(wide+GAP)+wide] = image
    return sheet


def draw(engine):
    import cv2
    plan = json.loads(Path("plan.json").read_text("utf8"))
    shown = Shown(Path(plan["folder"]))
    canvas = Canvas(shown, engine)
    # Two sides of every frame next to each other.
    frames, second = plan["sheet"], dict(side="front", front="side", back="side", top="side", follow="top")[plan["view"]]
    count = len(frames)
    columns = 1 if count == 1 else 2 if count <= 4 else 3 if count <= 12 else 4
    size = max(SMALLEST, min(CELL, (SHEET-GAP*2*columns)//(2*columns)))
    cells = []
    # Every line of the sheet has cameras of its own, so that nobody is small because the scene goes far.
    eyes = {}
    for k in range(0, count, columns):
        line = frames[k:k+columns]
        eyes.update(dict.fromkeys(line, [shown.eye(view, line, loose=.5) for view in (plan["view"], second)]))
    for frame in frames:
        canvas.pose(frame)
        pair = [canvas.shoot(eye, frame, (size, size)) for eye in eyes[frame]]
        cells.append(np.concatenate((label(pair[0], str(frame)), pair[1]), axis=1))
    cv2.imwrite("sheet.png", tiled(cells, columns))
    if plan["closeups"]:
        rows, size = [], min(CELL, SHEET//4)
        for row in plan["closeups"]:
            canvas.pose(row["frame"])
            images = [canvas.shoot(shown.near(row, turn, tilt), row["frame"], (size, size), names=False) for turn, tilt in ((0, 8), (90, 12), (180, 8), (30, 65))]
            label(images[0], f"{row['frame']}  {row['title']}", row["bad"])
            rows.append(np.concatenate([part for image in images for part in (image, np.full((size, GAP, 3), 255, np.uint8))][:-1], axis=1))
        cv2.imwrite("closeups.png", tiled(rows, 1))
    if plan["film"]:
        import imageio_ffmpeg
        eye = shown.eye(plan["view"], plan["film"], FILM[0]/FILM[1])
        writer = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{FILM[0]}x{FILM[1]}", "-r", str(plan["fps"]), "-i", "-", "-an",
                                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", "review.mp4"], stdin=subprocess.PIPE)
        for frame in plan["film"]:
            canvas.pose(frame)
            writer.stdin.write(label(canvas.shoot(eye, frame, FILM), str(frame)).tobytes())
        writer.stdin.close()
        if writer.wait(120):
            raise RuntimeError("The film could not be encoded")
    Path("drawn.json").write_text(json.dumps(dict(film=bool(plan["film"]))), "utf8")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    draw(sys.argv[1])
