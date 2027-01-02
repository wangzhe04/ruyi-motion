"""Everybody of a scene in one picture: a film, a sheet of frames from two sides, and close-ups of every touch.

Each performer has a colour, its left limbs are lighter and its right limbs darker. A ring marks a place where one body is in
the other. Blender draws in a process of its own, from motion_cast_picture_blender.py: it takes its process down when it fails, and its
license does not go with that of the engine.
"""
import json
import math
from pathlib import Path
import subprocess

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


def wanted(args, scene, notes=None):
    """The frames of the film and of the sheet, in frames of the scene."""
    from plugin import film_fps, review_times, check_sheet_frames
    fps, count = film_fps(args), scene["frames"]
    # Left alone, all of the scene is shown. A film of one clip stops earlier.
    seconds = args.get("seconds", min(8, 240/fps) if "start" in args or count > LONGEST else count/30)
    film = [round(t) for t in review_times(dict(args, fps=fps, seconds=seconds), count)]
    if not film:
        raise ValueError(f"start is in seconds and the scene has {count/30:.1f} of them.")
    if "frames" in args:
        # Stills alone, with no time asked for, come from the whole scene.
        whole = args.get("film") is False and not {"start", "seconds"} & set(args)
        selection = dict(args)
        check_sheet_frames(selection, count, times=range(count) if whole else film, notes=notes)
        sheet = selection["frames"]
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
    notes = []
    fps, film, sheet = wanted(args, scene, notes)
    target = HOME/"motions"/job.name
    with tempfile.TemporaryDirectory(prefix="ruyi-scene-", dir=job) as tmp:
        tmp = Path(tmp)
        plan = dict(folder=str(folder), fps=fps, film=film if args.get("film", True) else [], sheet=sheet, view=args.get("view", "side"), closeups=closeups(scene), description=args.get("description", ""))
        if args.get("views"):
            plan["views"] = args["views"]
        progress("drawing the scene")
        engine = draw(plan, tmp)
        progress.check_cancel() if hasattr(progress, "check_cancel") else None
        summary = dict(film=bool(plan["film"]))
        if "views" in plan:
            summary["views"] = plan["views"]
        if notes:
            summary["readAs"] = notes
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


# ---------------------------------------------------------------- what is drawn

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

    def floor(self):
        """A floor with a line every half metre, so that distances can be read: name, points, faces and colour of both."""
        ground, spots = self.scene["groundMetres"], self.hips.reshape(-1, 3)
        low, high = np.floor(spots.min(axis=0)-2.), np.ceil(spots.max(axis=0)+2.)
        y = ground-.004
        points, faces = [], []
        for axis in (0, 2):
            for k in np.arange(low[axis], high[axis]+.01, .5):
                a, b = np.array([low[0], ground, low[2]]), np.array([high[0], ground, high[2]])
                a[axis], b[axis] = k-.004, k+.004
                i = len(points)
                points += [[a[0], ground, a[2]], [a[0], ground, b[2]], [b[0], ground, b[2]], [b[0], ground, a[2]]]
                faces.append([i, i+1, i+2, i+3])
        return (("floor", [[low[0], y, low[2]], [low[0], y, high[2]], [high[0], y, high[2]], [high[0], y, low[2]]], [[0, 1, 2, 3]], (.78, .80, .82)),
                ("lines", points, faces, (.60, .63, .67)))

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


class Cells:
    """The pictures that somebody wants: from where, of which frame and how large. Blender draws them all in one go, from files and in a process of its own,
    and no module of the engine is loaded there. The rest is written on them here."""

    def __init__(self, shown, folder):
        self.shown, self.folder, self.rows, self.frames = shown, folder, [], []

    def ask(self, eye, frame, size, names=True):
        """The number of a picture."""
        if frame not in self.frames:
            self.frames.append(frame)
        self.rows.append(dict(eye=eye, frame=frame, size=size, names=names))
        return len(self.rows)-1

    def draw(self):
        from motion_picture import run
        things = [self.thing(f"body-{k}", np.stack([self.shown.skin(name, frame) for frame in self.frames]), self.shown.faces, [(colour, 1.) for colour in shades(k)], self.shown.tone)
                  for k, name in enumerate(self.shown.actors)]
        if self.shown.loose:
            import motion_chains
            things += [self.thing(f"loose-{k}", points[self.frames], faces, [(colour, 1.) for colour in motion_chains.COLORS.values()], tone)
                       for k, (points, faces, tone) in enumerate(self.shown.loose.values())]
        for k, row in enumerate(self.shown.solids):
            points = [self.shown.solid_at(row, frame) for frame in (self.frames if row["carrier"] else self.frames[:1])]
            things.append(self.thing(f"thing-{k}", np.stack(points), row["faces"], [(row["colour"][:3], row["colour"][3])]))
        things += [self.thing(name, np.asarray(points)[None], faces, [(colour, 1.)]) for name, points, faces, colour in self.shown.floor()]
        cells = [dict(pose=self.frames.index(row["frame"]), camera=placed(row["eye"], row["frame"]), span=row["eye"]["span"], size=row["size"]) for row in self.rows]
        (self.folder/"cells.json").write_text(json.dumps(dict(things=things, cells=cells)), "utf8")
        return run(self.folder, len(cells), script="motion_cast_picture_blender.py", timeout=900)

    def thing(self, name, points, faces, colours, tone=None):
        np.save(self.folder/f"{name}.npy", zup(points).astype(np.float32))
        row = dict(name=name, points=f"{name}.npy", colours=[(np.asarray(colour, float).tolist(), alpha) for colour, alpha in colours])
        if isinstance(faces, np.ndarray):
            np.save(self.folder/f"{name}-faces.npy", faces.astype(np.int32))
            row["faces"] = f"{name}-faces.npy"
        else:
            row["faces"] = [list(map(int, face)) for face in faces]
        if tone is not None:
            np.save(self.folder/f"{name}-tone.npy", tone.astype(np.int32))
            row["tone"] = f"{name}-tone.npy"
        return row

    def picture(self, number):
        """One picture as BGR, with the names of the performers and rings where bodies are in each other."""
        import cv2
        row = self.rows[number]
        eye, frame, size = row["eye"], row["frame"], row["size"]
        image = cv2.imdecode(np.fromfile(self.folder/f"cell-{number}.png", np.uint8), cv2.IMREAD_COLOR)
        scale = size[0]/eye["span"]

        def pixel(point):
            way = np.asarray(point, float)-eye["at"](frame)
            return int(round(size[0]/2+float(way @ eye["right"])*scale)), int(round(size[1]/2-float(way @ eye["up"])*scale))
        for spot in self.shown.scene["between"]:
            if spot["startFrame"] <= frame < spot["endFrame"]:
                cv2.circle(image, pixel(spot["at"]), max(9, size[0]//30), (40, 30, 225), 2, cv2.LINE_AA)
        for k, (name, actor) in enumerate(self.shown.actors.items()) if row["names"] else ():
            x, y = pixel(actor.frame("head")[1][frame]+np.array([0., .26, 0.])*actor.size)
            colour = tuple(int(255*v*.75) for v in COLOURS[k % len(COLOURS)][::-1])
            font, large = (cv2.FONT_HERSHEY_SIMPLEX, max(.42, size[0]/900)), 1 if size[0] < 400 else 2
            wide = cv2.getTextSize(name, *font, large)[0][0]
            cv2.putText(image, name, (int(np.clip(x-wide//2, 3, max(3, size[0]-wide-3))), int(np.clip(y, 32, size[1]-4))), *font, colour, large, cv2.LINE_AA)
        return image


def shades(k):
    """The colour of a performer for the trunk, for the left limbs and for the right ones."""
    base = np.array(COLOURS[k % len(COLOURS)])
    return base, base+(1.-base)*LIGHT, base*(1.-DARK)


def placed(eye, frame):
    """The camera as a matrix of Blender: its axes and its place are the columns."""
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack([zup(eye[key]) for key in ("right", "up", "back")], axis=1)
    matrix[:3, 3] = zup(eye["at"](frame)+eye["back"]*30.)
    return matrix.tolist()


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


def draw(plan, folder):
    """The pictures and the film of a plan, as files in this folder. Says which engine of Blender drew them."""
    import cv2
    shown = Shown(Path(plan["folder"]))
    cells = Cells(shown, folder)
    # The requested sides of each frame next to each other.
    frames, second = plan["sheet"], dict(side="front", front="side", back="side", top="side", follow="top")[plan["view"]]
    count = len(frames)
    columns = 1 if count == 1 else 2 if count <= 4 else 3 if count <= 12 else 4
    views = plan.get("views", (plan["view"], second))
    if "views" in plan:
        columns = min(columns, max(1, SHEET//((SMALLEST+GAP)*len(views))))
    width = len(views)*columns
    size = max(SMALLEST, min(CELL, (SHEET-GAP*width)//width))
    # Every line of the sheet has cameras of its own, so that nobody is small because the scene goes far.
    eyes = {}
    for k in range(0, count, columns):
        line = frames[k:k+columns]
        eyes.update(dict.fromkeys(line, [shown.eye(view, line, loose=.5) for view in views]))
    pairs = [[cells.ask(eye, frame, (size, size)) for eye in eyes[frame]] for frame in frames]
    close = min(CELL, SHEET//4)
    near = [[cells.ask(shown.near(row, turn, tilt), row["frame"], (close, close), names=False) for turn, tilt in ((0, 8), (90, 12), (180, 8), (30, 65))] for row in plan["closeups"]]
    eye = shown.eye(plan["view"], plan["film"], FILM[0]/FILM[1]) if plan["film"] else None
    film = [cells.ask(eye, frame, FILM) for frame in plan["film"]]
    engine = cells.draw()
    sheet = [np.concatenate([label(cells.picture(one), str(frame)), *map(cells.picture, rest)], axis=1) for frame, (one, *rest) in zip(frames, pairs)]
    cv2.imencode(".png", tiled(sheet, columns))[1].tofile(folder/"sheet.png")
    if near:
        rows = []
        for row, numbers in zip(plan["closeups"], near):
            images = [cells.picture(number) for number in numbers]
            label(images[0], f"{row['frame']}  {row['title']}", row["bad"])
            rows.append(np.concatenate([part for image in images for part in (image, np.full((close, GAP, 3), 255, np.uint8))][:-1], axis=1))
        cv2.imencode(".png", tiled(rows, 1))[1].tofile(folder/"closeups.png")
    if film:
        import imageio_ffmpeg
        writer = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{FILM[0]}x{FILM[1]}", "-r", str(plan["fps"]), "-i", "-", "-an",
                                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(folder/"review.mp4")], stdin=subprocess.PIPE,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for number, frame in zip(film, plan["film"]):
            writer.stdin.write(label(cells.picture(number), str(frame)).tobytes())
        writer.stdin.close()
        if writer.wait(120):
            raise RuntimeError("The film could not be encoded")
    return engine
