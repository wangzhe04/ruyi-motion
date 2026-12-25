"""Random edits of existing clips: two engines get the same list, and every edit is compared. For developers, not part of the package.

  python motion_bench_edits.py run OUT.npz [--engine FOLDER] [--count 3000]
  python motion_bench_edits.py judge OLD.npz NEW.npz [--same]        ends with 1 if the new engine is worse; --same asks for the same numbers, bit by bit

The examples of the benchmark are poses from nothing. A repair that spoils edits of a clip cannot show in them, and in 2.2 one nearly went out: toes that
nobody had mentioned bent into the floor. So this takes the sample clips that Kimodo brings, moves a foot, a hand or the hips, borrows a pose, and looks
at what nobody asked for. One solve per edit, no rounds and no life, so 3,000 take some minutes.

The list is made with numpy and the joints that are stored in the clips. The engine that is measured has no part in it, or a change there would quietly
give two different lists. LIST is the digest of it.
What it does not see: knees, elbows, the spine, life on top of a clip, and a clip that is edited twice.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from motion_bench import environment

HERE = Path(__file__).resolve().parent
COUNT, LONG, SEED = 3000, 110, 23
LIST = "43067860a43ae7bc"
# Joints of the stored clips (30 of them), and what is watched: hands, feet, toes.
WATCHED = "LeftHand", "RightHand", "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"
THERE = dict(zip(WATCHED, (13, 19, 24, 28, 25, 29)))
PARENTS = [-1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13, 3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28]
HEEL, BALL = (0., -0.071, -.055), (0., -0.071, .132)    # below the ankle of a level foot
PALM = .085, -.02, 0.                          # from the left wrist to the middle of the palm, which a request puts at its place
KINDS = dict(hips=.14, foot=.15, near=.15, step=.15, pose=.16, hand=.17, head=.08)
# What a new engine may not do, see docs of 2.3. Written down before the first run.
TURNED, MOVED = .01, .1                        # degrees and centimetres that a part may leave the clip if nobody mentions it
SNAP, NEAR = 10., 10                           # degrees in a frame beyond the largest step of the clip and of the old engine within so many frames
DOWN, DEEP = 2., .5                            # degrees that toes point down, and centimetres that their tip is in the floor
MISSED = 1.                                    # centimetres farther from what was asked, height included


def clips():
    """[(name, world turns, places)] of the samples that come with Kimodo, 30 joints, 30 per second."""
    import importlib.util
    import numpy as np
    found = importlib.util.find_spec("kimodo")
    folder = Path(found.origin).parent/"assets/demo/examples/kimodo-soma-rp" if found and found.origin else None
    rows = []
    for path in sorted(folder.glob("*/motion.npz")) if folder else ():
        with np.load(path) as clip:
            rows.append((path.parent.name, clip["global_rot_mats"][:LONG].astype(float), clip["posed_joints"][:LONG].astype(float)))
    return rows


def asked(found, count=COUNT):
    """[dict(kind, clip, side, poses)]: the list, the same for every engine."""
    import numpy as np
    rng, rows, names = np.random.default_rng(SEED), [], list(KINDS)
    round3 = lambda v: [round(float(x), 3) for x in v]  # noqa: E731
    for _ in range(count):
        c = int(rng.integers(len(found)))
        _, turned, places = found[c]
        kind, side, poses = str(rng.choice(names, p=list(KINDS.values()))), str(rng.choice(["left", "right"])), []
        foot, hand = THERE[side.capitalize()+"Foot"], THERE[side.capitalize()+"Hand"]
        # A hand with a palm, one without and one with it again: the change between them has to be calm.
        palms = kind == "hand" and rng.random() < .5
        at = np.sort(rng.choice(np.arange(12, len(places)-12, 6), 3 if palms else int(rng.integers(1, 4)), replace=False))
        for n, f in enumerate(at.tolist()):
            row = dict(frame=f)
            if kind == "hips":
                row["pelvis"] = dict(position=round3(places[f, 0]-[0, rng.uniform(0, .06), 0]))
            elif kind in ("foot", "near", "step"):
                ahead, low = turned[f, foot][:, 2], (turned[f, foot] @ np.array([HEEL, BALL]).T)[1].min()
                high = 0. if kind == "step" else places[f, foot, 1]+low-(rng.uniform(.005, .03) if kind == "near" else rng.uniform(-.05, .1))
                pitch = 0. if kind == "step" and rng.random() < .5 else np.degrees(np.arcsin(np.clip(-ahead[1], -1, 1)))
                row[side+"Foot"] = dict(position=round3([places[f, foot, 0], max(0., high), places[f, foot, 2]]), pitchDegrees=round(float(np.clip(pitch, -60, 75)), 1),
                                        yawDegrees=round(float(np.degrees(np.arctan2(ahead[0], ahead[2]))), 1))
            elif kind == "hand":
                row[side+"Hand"] = dict(position=round3(places[f, hand]+rng.uniform(-.1, .1, 3)))
                if palms and n != 1:
                    way = rng.normal(size=3)
                    row[side+"Hand"]["palm"] = round3(way/np.linalg.norm(way))
            elif kind == "pose":
                other = int(rng.integers(len(found)))
                row["pose"] = dict(source=f"inbox/{other}.npz", frame=int(rng.integers(len(found[other][2]))), bodyPart=str(rng.choice(["fullbody", "lower-body"])))
                if rng.random() < .3:
                    row[side+"Foot"] = dict(position=round3([places[f, foot, 0], 0, places[f, foot, 2]]))
            else:
                row["head"] = dict(yawDegrees=round(float(rng.uniform(-30, 30)), 1))
            poses.append(row)
        rows.append(dict(kind=kind, clip=c, side=side, poses=poses))
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]


def said(row):
    """Which of WATCHED the request has something to do with."""
    side = row["side"].capitalize()
    if row["kind"] == "pose":
        whole = any(pose["pose"]["bodyPart"] == "fullbody" for pose in row["poses"])
        return set(WATCHED) if whole else set(WATCHED)-{"LeftHand", "RightHand"}
    return {"hand": {side+"Hand"}}.get(row["kind"], {side+"Foot", side+"ToeBase"} if row["kind"] in ("foot", "near", "step") else set())


# ---------------------------------------------------------------- one engine

def angles(a, b):
    import numpy as np
    from scipy.spatial.transform import Rotation
    return np.degrees(Rotation.from_matrix((np.swapaxes(a, -1, -2) @ b).reshape(-1, 3, 3)).magnitude()).reshape(a.shape[:-2])


class Seen:
    """What the watched parts of a take do: world turns and places, hands also as the chest sees them."""

    def __init__(self, tracks, names):
        import numpy as np
        ids = [names.index(name) for name in WATCHED]
        turned, places, chest = tracks["global_rot_mats"].astype(float), tracks["posed_joints"].astype(float), names.index("Chest")
        self.turned, self.places = turned[:, ids], places[:, ids]
        back = np.swapaxes(turned[:, chest], -1, -2)
        self.own, self.near = self.turned.copy(), self.places.copy()
        self.own[:, :2] = back[:, None] @ self.turned[:, :2]
        self.near[:, :2] = ((back[:, None]) @ (self.places[:, :2]-places[:, chest, None])[..., None])[..., 0]
        self.tips = 100*places[:, [i+1 for i in ids[4:]], 1]

    def frames(self):
        """(frames, 10): degrees that each part turns from the frame before, centimetres of the tips of the toes over the floor, degrees that toes point down."""
        import numpy as np
        steps = np.concatenate([np.zeros((1, 6)), angles(self.turned[:-1], self.turned[1:])])
        return np.concatenate([steps, self.tips, np.degrees(np.arcsin(np.clip(-self.turned[:, 4:, 1, 2], -1., 1.)))], axis=1)


def run(args):
    """Every edit of the list with this engine, into one file."""
    import numpy as np
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.engine.resolve()))
    import compose
    import engine
    import motion_keys
    import motion_keys_solve as solver
    from motion_quality import pose_tracks
    import plugin
    found = clips()
    if not found:
        raise SystemExit("The sample clips of Kimodo are not installed")
    rows, sk, begun = asked(found, args.count), compose.skeleton(77), time.monotonic()
    if args.count == COUNT and digest(rows) != LIST:
        raise SystemExit(f"This is not the list that was agreed: {digest(rows)} instead of {LIST}. Other clips, or another numpy?")
    names, results, refused, marks = sk.bone_order_names, [], {}, []
    with tempfile.TemporaryDirectory(prefix="edits-", ignore_cleanup_errors=True) as tmp:
        home = Path(tmp).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (home/sub).mkdir()
        plugin.HOME = engine.HOME = home
        own = []
        for k, (_, turned, places) in enumerate(found):
            local = np.stack([turned[:, j] if p < 0 else np.swapaxes(turned[:, p], -1, -2) @ turned[:, j] for j, p in enumerate(PARENTS)], 1).astype(np.float32)
            np.savez(home/f"inbox/{k}.npz", local_rot_mats=local, root_positions=places[:, 0].astype(np.float32))
            own.append(Seen(pose_tracks(solver.promote(local).astype(float), places[:, 0].astype(np.float32).astype(float), sk, 30), names))
        for n, row in enumerate(rows):
            request = plugin.typed_arguments(dict(base=dict(source=f"inbox/{row['clip']}.npz"), layers=dict(alive=0), poses=row["poses"]), plugin.TOOLS["motion_keyframe"]["inputSchema"])
            try:
                motion_keys.validate(request)
                request = motion_keys.prepared(request)
                base = solver.read_base(request)[0]
                local, root = solver.solve(request, base, len(base[1]), solver.read_poses(request))[:2]
            except ValueError as error:
                refused[n] = str(error)[:200]
                results.append(np.full((LONG, 10), np.nan))
                marks.append(np.full(13, np.nan))
                continue
            clip, take = own[row["clip"]], Seen(pose_tracks(local, root, sk, 30), names)
            turns, away = angles(clip.own, take.own).max(axis=0), 100*np.linalg.norm(clip.near-take.near, axis=-1).max(axis=0)
            miss = 0.
            for pose in row["poses"]:
                for part in ("Hand", "Foot"):
                    if row["side"]+part in pose:
                        k, f = WATCHED.index(row["side"].capitalize()+part), pose["frame"]
                        there = take.places[f, k].copy()
                        if part == "Foot":
                            # The place of a foot is the sole under its ankle.
                            there[1] += (take.turned[f, k] @ np.array([HEEL, BALL]).T)[1].min()
                        else:
                            there += take.turned[f, k] @ (np.array(PALM)*[1 if row["side"] == "left" else -1, 1, 1])
                        miss = max(miss, 100*float(np.linalg.norm(there-pose[row["side"]+part]["position"])))
            results.append(np.pad(take.frames(), ((0, LONG-len(root)), (0, 0)), mode="edge"))
            marks.append(np.concatenate([turns, away, [miss]]))
            rows[n]["sha"] = hashlib.sha256(np.ascontiguousarray(local).tobytes()+np.ascontiguousarray(root).tobytes()).hexdigest()[:16]
    ground = np.stack([np.pad(one.frames(), ((0, LONG-len(one.tips)), (0, 0)), mode="edge") for one in own])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, frames=np.array(results, np.float32), marks=np.array(marks, np.float64), clips=ground.astype(np.float32), rows=np.array(json.dumps(rows)),
                        refused=np.array(json.dumps(refused)), names=np.array([name for name, *_ in found]))
    print(f"{len(rows)} edits, {len(refused)} refused, {time.monotonic()-begun:.0f} s, list {digest(asked(found, args.count))}", flush=True)


# ---------------------------------------------------------------- two engines

def judged(old, new):
    """{rule: [(how much worse, number of the edit, kind, part, frame)]}, the worst first. Empty lists: nothing is worse."""
    import numpy as np
    from scipy.ndimage import maximum_filter1d
    rows, clip = new["rows"], new["clips"][[row["clip"] for row in new["rows"]]]
    result = {name: [] for name in ("refused", "unmentioned part turned", "unmentioned part moved", "snap", "toes in the floor", "farther from what was asked")}
    for n in set(old["refused"]) ^ set(new["refused"]):
        result["refused"].append((1., int(n), rows[int(n)]["kind"], "old" if n in old["refused"] else "new", 0))
    a, b = old["frames"], new["frames"]
    spread = lambda values: maximum_filter1d(values, 2*NEAR+1, axis=1, mode="nearest")  # noqa: E731
    snap = b[..., :6]-np.maximum(spread(clip[..., :6]), spread(a[..., :6]))
    deep = lambda values: np.maximum(0., -values[..., 6:8])  # noqa: E731
    into = np.where((b[..., 8:] > DOWN) & (deep(b) > DEEP), deep(b)-np.maximum(deep(clip), deep(a)), 0.)
    for n, row in enumerate(rows):
        if np.isnan(a[n, 0, 0]) or np.isnan(b[n, 0, 0]):
            continue
        mentioned, add = said(row), lambda rule, much, part, frame=0: result[rule].append((round(float(much), 3), n, row["kind"], part, int(frame)))  # noqa: B023,E731
        for k, part in enumerate(WATCHED):
            if part not in mentioned:
                for rule, index, limit in (("unmentioned part turned", k, TURNED), ("unmentioned part moved", 6+k, MOVED)):
                    # Hips that move take the hands along. A hand is held against its chest, and a foot against the floor.
                    if new["marks"][n, index] > max(limit, old["marks"][n, index]+limit):
                        add(rule, new["marks"][n, index], part)
            if (f := int(snap[n, :, k].argmax())) is not None and snap[n, f, k] > SNAP:
                add("snap", snap[n, f, k], part, f)
        for k, part in enumerate(WATCHED[4:]):
            if into[n, (f := int(into[n, :, k].argmax())), k] > DEEP:
                add("toes in the floor", into[n, f, k], part, f)
        if new["marks"][n, 12] > old["marks"][n, 12]+MISSED:
            add("farther from what was asked", new["marks"][n, 12]-old["marks"][n, 12], row["side"])
    return {rule: sorted(found, reverse=True) for rule, found in result.items()}


def load(path):
    import numpy as np
    with np.load(path) as data:
        found = {key: data[key] for key in data.files}
    return dict(found, rows=json.loads(str(found["rows"])), refused=json.loads(str(found["refused"])))


def judge(args):
    old, new = load(args.old), load(args.new)
    plain = lambda rows: [{k: v for k, v in row.items() if k != "sha"} for row in rows]  # noqa: E731
    if digest(plain(old["rows"])) != digest(plain(new["rows"])):
        raise SystemExit("These two did not get the same list")
    changed = [n for n, (a, b) in enumerate(zip(old["rows"], new["rows"])) if a.get("sha") != b.get("sha")]
    result = judged(old, new)
    print(f"{len(new['rows'])} edits, {len(changed)} with other numbers than before")
    for rule, found in result.items():
        print(f"  {rule:32}{len({row[1] for row in found}):5} edits"+"".join(f"\n      {much:8.2f}  edit {n} ({kind}), {part}, frame {f}" for much, n, kind, part, f in found[:3]))
    if args.same and changed:
        print("Not the same:", ", ".join(map(str, changed[:12])))
    raise SystemExit(bool(changed if args.same else any(result.values())))


def main(argv=None):
    os.environ.update(environment())
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run")
    one.add_argument("out", type=Path)
    one.add_argument("--engine", type=Path, default=HERE)
    one.add_argument("--count", type=int, default=COUNT)
    two = sub.add_parser("judge")
    two.add_argument("old", type=Path)
    two.add_argument("new", type=Path)
    two.add_argument("--same", action="store_true")
    args = cli.parse_args(argv)
    dict(run=run, judge=judge)[args.command](args)


if __name__ == "__main__":
    main()
