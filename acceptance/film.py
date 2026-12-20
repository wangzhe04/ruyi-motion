"""film.py <request.json> <name> [--in hero,unreal] [--cams '{"a":[x,y,z],"b":[x,y,z]}'] [--size 960x720] [--lens '{...}'] : solve key poses, import, film, tile.

Run it inside a bench with the Motion runtime. The request is the argument set of motion_keyframe, or one guide example,
or {"source": "jobs/<id>/motion.npz", "frames": n, "obstacles": [...], "objects": [...]} for a finished take.
What a hand carries and has no box of its own at its handle is drawn as a bar along its points.
Boxes that are only there to look at go in <request>.visual.json, same shape as obstacles.
--lens puts camera a where a video was taken: {"eye":[x,y,z], "look":[x,y,z], "fov": vertical degrees, "roll": degrees}.
A list of such views with a "frame" each cuts from one to the next, or moves when every frame has one. It may be a file.
Writes out/shots/<name>.mp4 (first row Godot, second row Unreal) and one sheet per engine.
"""
import argparse, hashlib, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

L = Path(__file__).resolve().parent
B, SHOTS = L / "kimodo", L / "out/shots"
CFG = json.loads((L / "bench.json").read_text("utf8"))
COLORS = ["#c0442f", "#8a8f98", "#3b6ea5", "#d9a441", "#5c9e6b"]
KIND = dict(hero="gd", unreal="ue")


class Engine:
    """The same MCP process an agent talks to."""

    def __init__(self):
        env = dict(os.environ, PYTHONUTF8="1", RUYI_COMPUTE_HOME=str(L / "compute"))
        self.p = subprocess.Popen([sys.executable, "-I", "-B", "-X", "utf8", str(B / "plugin.py"), "serve"], cwd=B, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8")
        self.n = 0
        self.send("initialize", dict(protocolVersion="2025-11-25"))

    def send(self, method, params):
        self.n += 1
        self.p.stdin.write(json.dumps(dict(jsonrpc="2.0", id=self.n, method=method, params=params)) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                sys.exit("the engine process ended")
            r = json.loads(line)
            if r.get("id") == self.n:
                return r

    def call(self, tool, args):
        r = self.send("tools/call", dict(name=tool, arguments=args))
        data = json.loads(r["result"]["content"][0]["text"]) if "result" in r else r
        if data.get("error") and "id" not in data or "result" not in r:
            sys.exit(f"{tool}: " + json.dumps(data, ensure_ascii=False)[:1200])
        return data

    def wait(self, r):
        t = time.time()
        while r.get("state") in ("queued", "running"):
            time.sleep(1)
            r = self.call("kimodo_status", dict(id=r["id"]))
        print(r["id"], r["state"], round(time.time() - t), "s", r.get("error") or "", flush=True)
        if r["state"] != "done":
            sys.exit(json.dumps(r, ensure_ascii=False)[:1500])
        return r


def ffmpeg(*args):
    import imageio_ffmpeg  # comes with the Motion runtime
    done = subprocess.run([CFG.get("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *map(str, args)], capture_output=True, text=True)
    if done.returncode:
        sys.exit("ffmpeg: " + done.stderr[-600:])


def scenes(args, visual, took, root, cams, job):
    """The scene in the size of the imported character, the actor where the import says it stands."""
    import numpy as np
    import engine
    import motion_keys_solve as K
    from scipy.spatial.transform import Rotation
    things = args.get("objects", [])
    tracks = K.object_tracks(things, args["frames"])
    if (job / "objects.json").is_file():  # how the body carried them
        for row in json.loads((job / "objects.json").read_text("utf8"))["objects"]:
            tracks[row["name"]] = Rotation.from_quat(row["quaternions"]).as_matrix(), np.array(row["positions"], float)
    origin = {o["name"]: K.home_of(o) for o in things}
    rows = [dict(r, color=r.get("color", COLORS[i % 5])) for i, r in enumerate([*args.get("obstacles", []), *visual])]
    k = 1 if "characterScale" in args else took.get("characterScale") or 1
    spot, mid = took.get("placement") or {}, (root.min(0) + root.max(0)) / 2
    size = lambda a: [round(float(x) * k, 5) for x in a]
    box = lambda r, o=0: dict(min=size(np.array(r["boxMin"]) - o), max=size(np.array(r["boxMax"]) - o), color=r["color"])
    path = lambda R, P: [[*size(p), *q] for q, p in zip(Rotation.from_matrix(R).as_quat().round(5).tolist(), P)]
    movers = [dict(boxes=[box(r, origin[n]) for r in rows if r.get("object") == n], path=path(R, P))
              for n, (R, P) in tracks.items() if any(r.get("object") == n for r in rows)]
    grasped = lambda r, at: all(a - .05 <= x <= b + .05 for a, x, b in zip(r["boxMin"], at, r["boxMax"]))
    for i, o in enumerate(things):
        # What has no box of its own is still seen: an apple that only keys move as well as a sword in the hand.
        if ("held" in o or "keys" in o) and not any(r.get("object") == o["name"] and ("held" not in o or grasped(r, origin[o["name"]])) for r in rows):
            way = engine.long_side(o)
            thick = .012 if np.linalg.norm(way) > .15 else .035
            stand = Rotation.align_vectors([way / np.linalg.norm(way)], [[0, 1, 0]])[0].as_matrix()
            bar = dict(boxMin=[-thick, -.1 if "points" in o else 0, -thick], boxMax=[thick, float(np.linalg.norm(way)), thick], color=o.get("color", COLORS[(i + 3) % 5]))
            movers.append(dict(boxes=[box(bar)], path=path(tracks[o["name"]][0] @ stand, tracks[o["name"]][1])))
    shared = dict(boxes=[box(r) for r in rows if "object" not in r], movers=movers, doors=[], target=size([mid[0], .85, mid[2]]),
                  actor=[spot.get("xMetres", 0), spot.get("zMetres", 0)], actorYaw=spot.get("yawDegrees", 0))
    return {c: dict(shared, cam=cam, camera=cam) for c, cam in cams.items()}, k


def framed(spec, size, lens, k):
    """Both engines get the same picture. Godot counts the angle of view vertically, Unreal across."""
    w, h = size
    across = lambda fov: round(math.degrees(2 * math.atan(math.tan(math.radians(fov / 2)) * w / h)), 4)
    views = lens if isinstance(lens, list) else [lens] if lens else []
    views = [dict(frame=v.get("frame", 0), roll=v.get("roll", 0), fov=v.get("fov", 42), hfov=across(v.get("fov", 42)),
                  **{n: [x * k for x in v[n]] for n in ("eye", "look")}) for v in views]
    if views:
        views.sort(key=lambda v: v["frame"])
        spec = dict(spec, views=views, **{n: views[0][n] for n in ("roll", "fov", "eye", "look")})
    fov = spec.setdefault("fov", 42)
    return dict(spec, size=size, hfov=across(fov))


def godot(spec, name, asset):
    (L / f"view/godot/{name}.json").write_text(json.dumps(spec))
    w, h = spec["size"]
    # The movie has the size of the project's window. --resolution does not change it.
    (L / "view/godot/project.godot").write_text('config_version=5\n[application]\nconfig/name="Ruyi Hero"\n[display]\n'
                                                f'window/size/viewport_width={w}\nwindow/size/viewport_height={h}\n')
    shot = SHOTS / name
    shutil.rmtree(shot, ignore_errors=True)
    shot.mkdir(parents=True)
    with open(L / f"out/{name}.log", "w") as log:
        subprocess.run([CFG["godot"], "--path", str(L / "view/godot"), "--resolution", f"{w}x{h}", "--fixed-fps", "30", "--disable-vsync",
                        "--write-movie", (shot / "f.png").as_posix(), "res://view.tscn", "--", asset, "0", "quarter", f"res://{name}.json"],
                       stdout=log, stderr=log, timeout=600)
    ffmpeg("-framerate", 30, "-i", shot / "f%08d.png", "-pix_fmt", "yuv420p", SHOTS / f"{name}.mp4")


def unreal(spec, name, asset):
    shot, view = SHOTS / name, L / f"view/{name}.json"
    shutil.rmtree(shot, ignore_errors=True)
    shot.mkdir(parents=True)
    view.write_text(json.dumps(dict(spec, name=name, out=shot.as_posix(), anim="/Game/RuyiMotion/" + asset,
                                    mesh="/Game/Characters/Mannequins/Meshes/SKM_Manny_Simple", basis=[[1, 0, 0], [0, 0, 1], [0, 1, 0]])))
    with open(L / f"out/{name}.log", "w") as log:
        subprocess.run([str(Path(CFG["unreal"]) / "Engine/Binaries/Win64/UnrealEditor.exe"), str(L / "view/ue/RuyiUE.uproject"),
                        "-ExecCmds=py " + (L / "view/ue_view.py").as_posix(), "-RenderOffscreen", "-unattended", "-nosplash", "-nosound",
                        "-stdout", "-FullStdOutLogOutput"], env=dict(os.environ, RUYI_VIEW=str(view)), stdout=log, stderr=log, timeout=1500)
    ffmpeg("-framerate", 30, "-i", shot / "f%05d.png", "-pix_fmt", "yuv420p", SHOTS / f"{name}.mp4")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("request")
    p.add_argument("name")
    p.add_argument("--in", dest="projects", default="hero,unreal")
    p.add_argument("--cams", type=json.loads, default=dict(a=[2.9, .75, -2.9], b=[-2.9, .75, 2.9]))
    p.add_argument("--size", type=lambda text: [int(v) for v in text.split("x")], default=[960, 720])
    p.add_argument("--lens", type=lambda text: json.loads(text if text.lstrip()[:1] in "[{" else Path(text).read_text("utf8")))
    o = p.parse_args()
    if not o.name.replace("-", "_").isidentifier() or len(o.cams) != 2:
        sys.exit("the name must be a plain word, and there must be two cameras")
    args = json.loads(Path(o.request).read_text("utf8"))
    args = args.get("request", args)
    visual = Path(o.request).with_suffix(".visual.json")
    visual = json.loads(visual.read_text("utf8")) if visual.is_file() else []
    e, projects = Engine(), o.projects.split(",")
    if "source" in args:
        source = args["source"]
    else:
        r = e.wait(e.call("motion_keyframe", dict(args, blender=True, unreal=True)))
        source, keys = f"jobs/{r['id']}/motion.npz", r["result"]["keys"]
        print("passed", keys["passed"], "look", keys.get("look"), "\nwarnings", json.dumps(keys.get("warnings"), ensure_ascii=False)[:1500])
    path, took = B / "studio" / source, {}
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    for project in projects:
        revision = e.call("motion_editor_inspect", dict(project=project))["revision"]
        took[project] = e.wait(e.call("motion_editor_import", dict(project=project, expectedRevision=revision, source=source, expectedSources={source: sha})))["result"]
        print(project, {k: took[project].get(k) for k in ("asset", "verified", "characterScale", "placement")})
    e.p.stdin.close()
    sys.path.insert(0, str(B))
    import numpy as np
    root, made = np.load(path)["root_positions"], []
    for project in projects:
        kind, asset = KIND[project], str(took[project]["asset"]).split("/")[-1].split(".")[0]
        here, there, end = dict(gd=("game/RuyiMotion", "view/godot/RuyiMotion", ".tscn"), ue=("RuyiUE/Content/RuyiMotion", "view/ue/Content/RuyiMotion", ".uasset"))[kind]
        shutil.copy(L / here / (asset + end), L / there)
        names = []
        specs, k = scenes(args, visual, took[project], root, o.cams, path.parent)
        for c, spec in specs.items():
            spec = framed(spec, o.size, o.lens if c == "a" else None, k)
            names.append(f"{o.name}_{c}_{kind}")
            dict(gd=godot, ue=unreal)[kind](spec, names[-1], asset)
        every = max(1, len(root) // 21)
        tile = ";".join(f"[{i}]select='not(mod(n,{every}))',scale=400:-1,tile=7x3[{t}]" for i, t in enumerate("ab"))
        ffmpeg("-i", SHOTS / f"{names[0]}.mp4", "-i", SHOTS / f"{names[1]}.mp4", "-filter_complex", tile + ";[a][b]vstack", "-frames:v", 1, SHOTS / f"{o.name}_{kind}.png")
        made.append(names)
    inputs = [x for names in made for n in names for x in ("-i", SHOTS / f"{n}.mp4")]
    rows = ";".join(f"[{2*i}]scale=-2:480[l{i}];[{2*i+1}]scale=-2:480[r{i}];[l{i}][r{i}]hstack[x{i}]" for i in range(len(made)))
    join = "[x0][x1]vstack=shortest=1,format=yuv420p" if len(made) == 2 else "[x0]format=yuv420p"
    ffmpeg(*inputs, "-filter_complex", rows + ";" + join, "-r", 30, "-c:v", "libx264", "-crf", 18, SHOTS / f"{o.name}.mp4")
    print("see", SHOTS / f"{o.name}.mp4")


main()
