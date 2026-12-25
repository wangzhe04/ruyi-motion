"""What the film solver and its report make of made-up readings, written down to the last bit; run with the old and the new modules, then same.py.
Call: python dump.py <folder whose motion_follow*.py come first> <kimodo folder> <out.pt> [fit]
Needs: a Python with the engine's dependencies; it solves on the CPU. Keep the .pt files outside the repository."""
import copy, json, math, pickle, sys, tempfile
from pathlib import Path
if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
first, kimodo, out = sys.argv[1:4]
sys.dont_write_bytecode = True
sys.path[:0] = [first, kimodo]
import numpy as np
import torch
torch.set_num_threads(1)
import motion_follow as follow
import motion_follow_solve as solver
import test_motion_follow as T
assert Path(solver.__file__).parent.resolve() == Path(first).resolve() and Path(follow.__file__).parent.resolve() == Path(first).resolve(), solver.__file__
ONLY_FIT = len(sys.argv) > 4
result = {}


def plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value if isinstance(value, (int, float, str, bool, type(None), np.generic)) else None


KEYS = ("camera camera0 spread loose size size0 low high part changed other surer reads seen apart sure median hint known xy weight scale way hidden outline unsteady "
        "back belt rest front air noted deep told held unseen palm hands_seen p root q contact free moves").split()
state = lambda fit: {k: plain(getattr(fit, k)) for k in KEYS if hasattr(fit, k)}


def slopes(fit, name, **weights):
    v = [getattr(fit, k).detach().clone().requires_grad_() for k in ("p", "root", "q", "camera", "size")]
    e, world, xyz = fit.terms(*v, **weights)
    row = {}
    for key, value in e.items():
        row[key] = value.detach().clone()
        if value.requires_grad:
            row["d "+key] = [torch.zeros(1) if g is None else g for g in torch.autograd.grad(value, v, retain_graph=True, allow_unused=True)]
    total = sum(e.values())
    row["total"], row["d total"] = total.detach().clone(), list(torch.autograd.grad(total, v, allow_unused=True))
    result[name] = row


def cut(film, notes=(), number=0, **more):
    follow.validate(dict(notes=list(notes)), 200)
    with tempfile.TemporaryDirectory() as tmp:
        return follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz", **more)), number, list(notes))


def hands_of(film, camera):
    """The 21 points of open hands on the wrists of the film."""
    hands = np.full((len(film.frames), 2, 21, 4), np.nan)
    for side, name in enumerate(("LeftHand", "RightHand")):
        at, turn = (torch.tensor(film.tracks[key][film.frames, T.NAMES.index(name)], dtype=torch.float32) for key in ("posed_joints", "global_rot_mats"))
        uv, z = T.seen_by(solver.finger_points(turn, at, solver.OPEN.repeat(len(at), 1), side).numpy(), camera)
        hands[:, side] = np.concatenate([uv, (z-z[:, :1])[..., None]*300, np.full((*z.shape, 1), .9)], -1)
    return hands


def shaken(film, seed=1):
    rng, n = np.random.default_rng(seed), len(film.frames)
    steady = np.tile(np.eye(3), (n, 1, 1))
    steady[:, :2, 2] = rng.normal(0, 4, (n, 2))
    steady[:, 0, 1], steady[:, 1, 0] = .01, -.01
    points = film.points.copy()
    raw = np.einsum("kij,akpj->akpi", np.linalg.inv(steady), np.concatenate([points[..., :2], np.ones((*points.shape[:3], 1))], -1))
    points[..., :2] = raw[..., :2]/raw[..., 2:]
    return dict(steady=steady, points=points.astype(np.float32))


w = lambda a, b: dict(startFrame=a, endFrame=b)
NOTES = [dict(kind="facing", frame=3, pelvis=20, chest=25), dict(kind="points", frame=8, points=dict(leftWrist=[250, 300], rightKnee=[230, 560])), dict(kind="sides", reading="changed", part="legs", **w(6, 9)),
         dict(kind="hand", side="left", place="behind-back", **w(0, 6)), dict(kind="hand", side="right", place="belt", **w(2, 7)), dict(kind="hand", side="right", place="front-of-body", **w(14, 18)),
         dict(kind="depth", limb="right-arm", middle=.1, end=.3, **w(9, 13)), dict(kind="depth", limb="left-leg", middle=.1, end=-.1, **w(9, 13)), dict(kind="air", side="left", height=.05, **w(14, 20)),
         dict(kind="stand", side="right", on="toes", **w(3, 20)), dict(kind="sure", joints=["leftElbow", "rightAnkle"], **w(12, 22)), dict(kind="ignore", limbs=["head", "left-arm"], **w(20, 24))]
pictures = [k for k in range(30) if k % 4 != 3]
walk = T.Film(*T.step(), frames=pictures)
walk.changed([0, 1], slice(6, 13))
walk.points[:, 14:17, 15::2, 3][..., :4] = .1
walk.points[:, 4] = np.nan
back = T.Film(*T.authored(20, [dict(frame=k, pelvis=dict(yawDegrees=way)) for k, way in ((0, 0), (4, 0), (16, -200), (19, -200))]), outline=False)
for k in range(9, 14):
    old = back.points[:, k].copy()
    back.points[:, k] = old[:, solver.MIRROR]
    back.points[:, k, :, 6] *= -1
def lifted(n):
    return T.authored(n, [dict(frame=0, pelvis=dict(yawDegrees=25), leftFoot=dict(position=[.12, 0, 0]), rightFoot=dict(position=[-.1, 0, .02])), dict(frame=n-3, rightHand=dict(position=[-.1, 1.3, .42]))])


between = T.Film(*lifted(16), frames=np.array([0, 1, 4, 5, 9, 12, 14]), seed=9)
between.frames = between.frames+np.array([0, .4, .3, .75, .5, 0, .6])
hop = T.Film(*T.hop(), seed=5)
handed = T.Film(*T.step(), seed=11)
handed.more["hands"] = hands_of(handed, T.CAMERA)
CASES = dict(walk=(walk, (), {}), noted=(walk, NOTES, shaken(walk)), back=(back, (), {}), between=(between, NOTES[:1], {}), hop=(hop, (), shaken(hop, 2)), handed=(handed, NOTES[3:5], {}))
SKIN = lambda n: {(side, part): np.linspace(0, .03, n) for side in ("left", "right") for part in ("hand", "forearm")}

if not ONLY_FIT:
    for name, (film, notes, more) in CASES.items():
        shot = cut(film, notes, **more)
        for kind, known in (("free", {}), ("given", {k: T.CAMERA[k] for k in ("focalPixels", "pitch")}), ("all", dict(T.CAMERA))):
            for higher in (0., 10.):
                result[f"{name} {kind} {higher} camera"] = plain(solver.camera_start(shot, known, higher))
        camera, spread = solver.camera_start(shot, {})
        fit = solver.Fit(shot, camera, spread)
        result[name+" start"] = state(fit)
        slopes(fit, name+" terms at the start")
        slopes(fit, name+" early terms", smooth=.3, limit=20., outline=0, balance=0)
        fit.run(12, smooth=.6, limit=8., balance=.3)
        fit.search(rounds=12)
        fit.run(12, size=True)
        fit.stand()
        slopes(fit, name+" terms after some rounds")
        result[name+" miss"], result[name+" flips"] = fit.miss(), plain(fit.flips())
        other = copy.copy(fit)
        other.q = fit.q.clone()
        other.q[2:7, solver.column("armForward", 0)] += 60
        result[name+" doubts"], result[name+" other flips"] = plain(solver.doubts(fit, other)), plain(other.flips())
        for limb in range(4):
            result[f"{name} shows {limb}"] = other.shows(limb, 1, 7)
        other.moves = []
        other.bridge()
        result[name+" bridged"] = state(other)
        fit.run(10)
        fit.stand()
        result[name+" end"] = state(fit)
        result[name+" rank"] = float(solver.rank(fit))
        grip = np.zeros((0, 2, 16))
        if shot.hands is not None:
            hands = solver.Hands(fit)
            hands.search(16)
            result[name+" grip found"] = plain(hands.grip)
            hands.run(12)
            result[name+" grip"], result[name+" hands"] = plain(hands.grip), state(fit)
            grip = hands.grip.numpy()
        answer = solver.Answer(shot.start, shot.end, dict(effort="draft", moves=fit.moves, doubts=solver.doubts(fit, other)), p=fit.p, root=fit.root, q=fit.q, camera=fit.camera,
                               proportions=fit.size, contact=fit.contact, grip=grip)
        result[name+" report"] = plain(follow.examine(shot, answer, SKIN(shot.count)))
        spoiled = copy.copy(answer)
        spoiled.q = answer.q.copy()
        spoiled.q[::3, solver.column("armForward", 0)] += 70
        spoiled.q[::4, solver.column("knee", 1)] += 60
        spoiled.q[5:9, [solver.column(n, 1) for n in ("armForward", "armUp", "elbow")]] = [60, 60, 140]
        result[name+" report on a spoiled answer"] = plain(follow.examine(shot, spoiled, SKIN(shot.count)))
        result[name+" film"], result[name+" joined"] = plain(follow.film_rows(shot, answer.camera)), plain(follow.joined({0: answer}, {0: shot}))
        bent = solver.Fit(shot, camera, spread)
        bent.go_on(answer)
        result[name+" goes on"] = state(bent)
        print(name, len(result), sorted({row["kind"] for key in ("report", "report on a spoiled answer") for row in result[f"{name} {key}"][1]}), flush=True)
else:
    small = T.Film(*lifted(10), seed=4)
    small.more["hands"] = hands_of(small, T.CAMERA)
    shot = cut(small, [dict(kind="stand", side="right", **w(0, 10))])
    said = []
    fit, answer = solver.solve(shot, {k: T.CAMERA[k] for k in ("focalPixels", "roll")}, starts=int(sys.argv[4]), effort=follow.DRAFT, say=said.append)
    result = dict(said=said, fit=state(fit), facts=plain(answer.facts), answer={k: getattr(answer, k) for k in answer.KEYS}, report=plain(follow.examine(shot, answer, SKIN(10))),
                  joined=plain(follow.joined({0: answer}, {0: shot})))
with open(out, "wb") as stream:
    pickle.dump(result, stream)
