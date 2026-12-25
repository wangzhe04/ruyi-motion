"""Films whose answer is known: two engines copy the same seven, and each is held against the truth. For developers, not part of the package.

  python motion_bench_film.py draw FOLDER                          the readings and the truth, once
  python motion_bench_film.py run FOLDER OUT.json [--engine FOLDER] [--only NAME ...] [--keep FOLDER [--again]]
  python motion_bench_film.py judge OLD.json NEW.json [--same [--but hand-held:lens ...]]
judge ends with 1 if the new engine is worse. --same asks for the same numbers in motion.npz, lens.json and follow.json; --but names what may differ.

Nobody would notice if copying a film got worse: the examples of the benchmark are key poses and scenes. The films are motions of the engine itself, seen by
a known camera and read badly on purpose, as test_motion_follow does it. So a fault of the program that reads real videos does not show here.
A run takes some minutes per film on one core. Compare only runs of one computer.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from motion_bench import environment

HERE = Path(__file__).resolve().parent
SCHEMA = "ruyi.motion.benchmark.film.v1"
NAMES = "lift", "hop", "turn", "walk", "seated", "cut", "hand-held"
# How much worse a copy may get, written down before the first run: centimetres of a joint as the pelvis sees it, of the height of the pelvis, of its way over
# the floor since the shot began, that standing feet slide, and frames of spin.
LIMITS = dict(jointMedianCm=.3, joint95Cm=1., pelvisHeightCm=.5, pelvisWayCm=3., feetSlideCm=1., spinningFrames=0)
JOINTS = ("LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand", "LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot", "Head", "Chest")
SPIN = 25.                                     # degrees that an upper arm turns in a frame beyond what it really does


# ---------------------------------------------------------------- the films

def draw(folder):
    import numpy as np
    import test_motion_follow as made
    folder.mkdir(parents=True, exist_ok=True)

    def written(name, *films, **more):
        first = films[0]
        ends = np.cumsum([film.count for film in films])
        first.save(folder/f"{name}.npz", **(dict(count=int(ends[-1]), frames=np.concatenate([film.frames+start for film, start in zip(films, [0, *ends])]).astype(float), cuts=ends[:-1],
                                                 points=np.concatenate([film.points for film in films], 1).astype(np.float32),
                                                 outline=np.concatenate([film.more["outline"] for film in films])) if len(films) > 1 else {}), **more)
        np.savez_compressed(folder/f"{name}.truth.npz", ends=ends, **{key: np.concatenate([film.tracks[key] for film in films]).astype(np.float32) for key in ("posed_joints", "global_rot_mats")})
    both = ["left-foot@ground", "right-foot@ground"]
    lift = made.step()
    written("lift", made.Film(*lift))
    written("hop", made.Film(*made.hop(), seed=5))
    written("turn", made.Film(*made.authored(44, [dict(frame=0, move="turn", support=both), dict(frame=40, support=both, pelvis=dict(yawDegrees=150)), dict(frame=43, support=both, pelvis=dict(yawDegrees=150))]), seed=7))
    written("walk", made.Film(*made.authored(60, [dict(frame=0, support=both, move="walk", pelvis=dict(position=[-1., .95, 0], yawDegrees=90)), dict(frame=56, support=both, pelvis=dict(position=[1., .95, 0], yawDegrees=90)),
                                                  dict(frame=59, support=both, pelvis=dict(position=[1., .95, 0], yawDegrees=90))]), dict(made.CAMERA, distance=4.6), seed=9))
    # Somebody on a chair, filmed from the hips up. The reader guesses the legs all the same, too short, and says that it is not sure.
    near = dict(focalPixels=760., pitch=0., roll=0., height=1.05, distance=1.75)
    seated = made.Film(*made.authored(40, [dict(frame=0, pose=dict(preset="seated")), dict(frame=20, rightHand=dict(position=[-.12, 1.05, .42])), dict(frame=39, rightHand=dict(position=[-.12, 1.05, .42]))]), near, seed=11)
    legs, hips = np.r_[25:33], [23, 24]
    out = seated.points[..., legs, 1] > made.SIZE[1]
    middle = seated.points[..., hips, :2].mean(-2, keepdims=True)
    squeezed = middle+.67*(seated.points[..., legs, :2]-middle)
    seated.points[..., legs, :2] = np.where(out[..., None], squeezed, seated.points[..., legs, :2])
    seated.points[..., legs, 3] = np.where(out, .05, seated.points[..., legs, 3])
    written("seated", seated)
    written("cut", made.Film(*lift, seed=13), made.Film(*made.hop(), dict(made.CAMERA, height=1.3, pitch=-3., distance=3.2), seed=15))
    # The same as the first, out of a hand: one degree to each side and a little up and down, and what the reader knows about it.
    held = made.Film(*lift, seed=3)
    f, (w, h) = made.CAMERA["focalPixels"], made.SIZE
    lens, steady, shaken = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1.]]), np.zeros((len(held.frames), 3, 3)), held.points.copy()
    for k, t in enumerate(held.frames/30.):
        a, b = math.radians(math.sin(2*math.pi*1.7*t)), math.radians(.5*math.sin(2*math.pi*2.3*t+1.))
        turn = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])@np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
        way = lens@turn@np.linalg.inv(lens)
        flat = np.concatenate([held.points[:, k, :, :2], np.ones((*held.points.shape[:1], 33, 1))], -1)@way.T
        shaken[:, k, :, :2], steady[k] = flat[..., :2]/flat[..., 2:], np.linalg.inv(way)
    written("hand-held", held, points=shaken.astype(np.float32), steady=steady)


# ---------------------------------------------------------------- one engine

def measured(take, truth, names, ends):
    """Centimetres and frames between a copy and the truth. Every shot is turned and moved to the truth as a whole, because no film tells where it stands."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    ids, spots = [names.index(name) for name in JOINTS], [[names.index(side+part) for part in ("Foot", "ToeBase")] for side in ("Left", "Right")]
    arms, off, high, way, slide, spin, start = [names.index(side+"Arm") for side in ("Left", "Right")], [], [], 0., 0., 0, 0
    for end in ends:
        x, r, x0, r0 = (np.asarray(data[key][start:end], float) for data in (take, truth) for key in ("posed_joints", "global_rot_mats"))
        between = r0[:, 0] @ np.swapaxes(r[:, 0], -1, -2)
        yaw = math.atan2(between[:, 0, 2].sum()-between[:, 2, 0].sum(), between[:, 0, 0].sum()+between[:, 2, 2].sum())
        spun = Rotation.from_euler("y", yaw).as_matrix()
        x, r = x @ spun.T, spun @ r
        off.append(100*np.linalg.norm((x-x[:, :1])[:, ids]-(x0-x0[:, :1])[:, ids], axis=-1))
        high.append(100*np.abs(x[:, 0, 1]-x0[:, 0, 1]))
        way = max(way, 100*float(np.linalg.norm(((x[:, 0]-x[0, 0])-(x0[:, 0]-x0[0, 0]))[:, [0, 2]], axis=-1).max()))
        for spot in spots:
            # Where the real foot stands, this one has to stand as well.
            still = np.linalg.norm(np.diff(x0[:, spot], axis=0), axis=-1).max(axis=1) < .002
            slide += 100*float(np.linalg.norm(np.diff(x[:, spot].mean(axis=1)[:, [0, 2]], axis=0), axis=-1)[still].sum())
        for arm in arms:
            pace = [np.degrees(Rotation.from_matrix(np.swapaxes(way[:-1, arm], -1, -2) @ way[1:, arm]).magnitude()) for way in (r, r0)]
            spin += int((pace[0] > pace[1]+SPIN).sum())
        start = end
    off = np.concatenate(off)
    return dict(jointMedianCm=round(float(np.median(off)), 2), joint95Cm=round(float(np.percentile(off, 95)), 2), pelvisHeightCm=round(float(np.median(np.concatenate(high))), 2), pelvisWayCm=round(way, 2),
                feetSlideCm=round(slide, 2), spinningFrames=spin)


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def one(engine_folder, films, name, out, keep, again=""):
    """The child process: one film with this engine. again: what is kept of an earlier run is measured, nothing is fitted."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(engine_folder))
    import shutil
    import numpy as np
    import engine
    import motion_follow
    import plugin
    from compose import skeleton
    from motion_quality import pose_tracks
    with tempfile.TemporaryDirectory(prefix="film-", ignore_cleanup_errors=True) as tmp:
        home = (Path(keep)/name if keep else Path(tmp)).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (home/sub).mkdir(parents=True, exist_ok=True)
        plugin.HOME = engine.HOME = home
        shutil.copyfile(films/f"{name}.npz", home/"inbox/film.npz")
        job, spent = home/"jobs"/("0"*31+"1"), 0.
        drawn = digest((films/f"{name}.npz").read_bytes())
        if again:
            if (home/"result.json").is_file() and json.loads((home/"result.json").read_text("utf8")).get("drawn", drawn) != drawn:
                raise SystemExit("What was kept is the copy of another film")
            result = json.loads((home/"result.json").read_text("utf8")) if (home/"result.json").is_file() else dict(look=json.loads((job/"follow.json").read_text("utf8"))["look"][:24])
        else:
            shutil.rmtree(job, ignore_errors=True)
            job.mkdir()
            begun = time.process_time()
            result = motion_follow.follow(job, dict(source="inbox/film.npz"), lambda text: None)
            spent = time.process_time()-begun
            (home/"result.json").write_text(json.dumps(dict(look=result["look"], drawn=drawn)), "utf8")
        sk, data = skeleton(77), engine.arrays(job/"motion.npz")
        report = json.loads((job/"follow.json").read_text("utf8"))
        # Seconds are never the same twice, and film is the part that says by which limits the report was made.
        plain = dict({key: value for key, value in report.items() if key != "film"}, shots=[{key: value for key, value in row.items() if key != "seconds"} for row in report["shots"]])
        with np.load(films/f"{name}.truth.npz") as truth:
            take = pose_tracks(data["local_rot_mats"].astype(float), data["root_positions"].astype(float), sk, 30)
            row = dict(film=name, **measured(take, truth, list(sk.bone_order_names), truth["ends"].tolist()), look=[f"{r['kind']} {r['startFrame'] if 'startFrame' in r else r.get('frame')}" for r in result["look"]],
                       sha=dict(motion=digest(b"".join(np.ascontiguousarray(data[key]).tobytes() for key in ("local_rot_mats", "root_positions"))),
                                lens=digest(json.loads((job/"lens.json").read_text("utf8"))), report=digest(plain)), cpuSeconds=round(spent, 1))
    Path(out).write_text(json.dumps(row, ensure_ascii=False), "utf8")


def run(args):
    engine, rows = args.engine.resolve(), {}
    for name in NAMES:
        if args.only and name not in args.only:
            continue
        with tempfile.TemporaryDirectory(prefix="film-out-") as tmp:
            out = Path(tmp)/"row.json"
            command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "one", str(engine), str(args.folder.resolve()), name, str(out), str(args.keep.resolve() if args.keep else ""), "again" if args.again else ""]
            done = subprocess.run(command, env=environment(), capture_output=True, text=True, encoding="utf8", errors="replace")
            if done.returncode:
                raise SystemExit(f"{name}: {(done.stderr or done.stdout)[-1500:]}")
            rows[name] = json.loads(out.read_text("utf8"))
        print(f"{name:10}", {key: rows[name][key] for key in (*LIMITS, "cpuSeconds")}, flush=True)
    drawn = {name: digest((args.folder/f"{name}.npz").read_bytes()) for name in rows}
    args.out.write_text(json.dumps(dict(schema=SCHEMA, drawn=drawn, films=rows), ensure_ascii=False, indent=1)+"\n", "utf8", newline="\n")


# ---------------------------------------------------------------- two engines

def judged(old, new):
    """({film: [what is worse]}, {film: [what is not the same]})."""
    worse, other = {}, {}
    for name, row in new["films"].items():
        was = old["films"].get(name)
        if was is None or old["drawn"][name] != new["drawn"][name]:
            raise SystemExit(f"{name}: these two did not get the same film")
        if found := [f"{key} {was[key]} -> {row[key]}" for key, limit in LIMITS.items() if row[key] > was[key]+limit]:
            worse[name] = found
        if found := [key for key in row["sha"] if row["sha"][key] != was["sha"][key]]:
            other[name] = found
    return worse, other


def judge(args):
    worse, other = judged(*(json.loads(path.read_text("utf8")) for path in (args.old, args.new)))
    for name in NAMES:
        print(f"{name:10} {'WORSE: '+', '.join(worse[name]) if name in worse else 'not worse':40} {'other '+', '.join(other[name]) if name in other else 'the same'}")
    other = {name: [part for part in parts if f"{name}:{part}" not in args.but] for name, parts in other.items()}
    raise SystemExit(bool(any(other.values()) if args.same else worse))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["one"]:
        return one(Path(argv[1]), Path(argv[2]), *argv[3:7])
    os.environ.update(environment())
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("draw").add_argument("folder", type=Path)
    job = sub.add_parser("run")
    job.add_argument("folder", type=Path)
    job.add_argument("out", type=Path)
    job.add_argument("--engine", type=Path, default=HERE)
    job.add_argument("--only", nargs="+", choices=NAMES)
    job.add_argument("--keep", type=Path)
    job.add_argument("--again", action="store_true", help="measure what --keep has from an earlier run, and fit nothing")
    both = sub.add_parser("judge")
    both.add_argument("old", type=Path)
    both.add_argument("new", type=Path)
    both.add_argument("--same", action="store_true")
    both.add_argument("--but", nargs="+", default=(), metavar="FILM:PART")
    args = cli.parse_args(argv)
    if args.command == "draw":
        return draw(args.folder)
    dict(run=run, judge=judge)[args.command](args)


if __name__ == "__main__":
    main()
