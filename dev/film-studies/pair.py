"""Two people of one film, fitted one by one with the same camera. No solver round: the known answer is given to joined(), and Fit is only set up.
Call: python -I -B pair.py <folder with kimodo/>
Needs: a Python with the engine's dependencies; a study behind the plan of 2.3, written against commit e64d511."""
import math, sys, tempfile, types
from pathlib import Path
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
root = sys.argv[1]
sys.path[:0] = [root+"/kimodo"]
import numpy as np
import torch
torch.set_num_threads(1)
import test_motion_follow as T
import motion_follow as follow
import motion_follow_solve as solver

n, cam = 20, [900., 2., 0., 1.2, 4.]
def shot(k): return types.SimpleNamespace(size=(1280, 720), count=n, at=np.arange(n, dtype=float), steady=np.tile(np.eye(3), (n, 1, 1)), number=k)
def answer(k, x, z, yaw):
    q = np.tile(solver.USUAL.numpy(), (n, 1))
    return solver.Answer(k*n, k*n+n, {}, p=np.tile([x, .93, z], (n, 1)), root=np.tile([yaw, 0, 0], (n, 1)), q=q, camera=cam, proportions=np.ones(5), contact=np.zeros((n, 2, 3)), grip=np.zeros((0, 2, 16)))
shots = {0: shot(0), 1: shot(1)}
# Shot 0: B stands 1 m beside A. The film cuts, meanwhile they went apart: 2 m now. B was read 12 degrees wrong at the cut.
a = follow.joined({0: answer(0, 0, 0, 0), 1: answer(1, -1, 0, 0)}, shots)
b = follow.joined({0: answer(0, 1, 0, 0), 1: answer(1, 1, 0, 12)}, shots)
gap = np.linalg.norm(a[1]-b[1], axis=1)
print(f"1. A and B are 1.00 m apart in shot 0 and 2.00 m in shot 1. After joining each alone: {gap[0]:.2f} m and {gap[-1]:.2f} m")

# What lens.json already knows: both rows are the same real camera, so one move per shot puts B back beside A.
def frame(row):
    look = np.subtract(row["look"], row["eye"]); yaw = math.atan2(-look[0], -look[2])
    return yaw, np.array(row["eye"])
fixed = b[1].copy()
for k in range(2*n):
    (ya, ea), (yb, eb) = frame(a[2][k]), frame(b[2][k])
    t = ya-yb; spin = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    fixed[k] = spin@(b[1][k]-eb)+ea
gap = np.linalg.norm(a[1]-fixed, axis=1)
print(f"   with the camera of both files laid on each other: {gap[0]:.2f} m and {gap[-1]:.2f} m, exact to {max(abs(gap[0]-1), abs(gap[-1]-2))*1000:.1f} mm")

# 2. Each read from a part of the picture of their own (--crop), camera values of the whole picture given to both.
film = T.Film(*T.authored(8, [dict(frame=0)]), outline=False, noise=0.)
known = {k: T.CAMERA[k] for k in ("focalPixels", "pitch", "roll", "height", "distance")}
def start(points, size):
    with tempfile.TemporaryDirectory() as tmp:
        s = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz", points=points, size=size)), 0)
    c, spread = solver.camera_start(s, known)
    return float(solver.Fit(s, c, spread).p[:, 0].mean())
wide = film.points.copy(); wide[..., 0] += 400                         # The picture is 1280 wide and this person stands left of its middle.
part = film.points.copy(); part[..., 0] += 0                           # The same person, read with --crop 400,0,480,854.
x, y = start(wide, (1280, 854)), start(part, (480, 854))
other = film.points.copy(); other[..., 0] += 800                       # A second person 400 pixels farther right, whole picture; with an own crop it looks like `part`.
print(f"2. two people 400 pixels apart: placed {start(other, (1280, 854))-x:.2f} m apart from the whole picture, {start(part, (480, 854))-y:.2f} m apart when each has a crop of their own")
