"""Prototype: does a reading jump onto somebody else? Only the marks of the readings file, the trunk alone. No solver round.
A trunk that changes its speed by more than .35 of its own length in one frame squared (about 160 m/s2, 16 g) is not one person.
Call: python -I -B whose.py <folder with kimodo/> [motion.npz ...]
Needs: a Python with the engine's dependencies; a study behind the plan of 2.3, written against commit e64d511."""
import copy, sys
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
root = sys.argv[1]
sys.path[:0] = [root+"/kimodo"]
import numpy as np
import torch
torch.set_num_threads(1)
import test_motion_follow as T
from motion_quality import pose_tracks

LIMIT, APART = .35, .6


def trunks(points):
    """Middle of shoulders and hips per pass, and the length of the trunk."""
    a, b = points[:, :, [11, 12], :2].mean(2), points[:, :, [23, 24], :2].mean(2)
    long = float(np.nanmedian(np.linalg.norm(a-b, axis=-1)))
    return (a+b)/2/long, np.linalg.norm(a-b, axis=-1)/long


def whose(points, at):
    """Pictures at which the median reading jumps, and pictures in which the passes are on two people."""
    middle, _ = trunks(points)
    one = np.nanmedian(middle, 0)
    gap = np.maximum(np.diff(at), 1.)[:, None]
    speed = np.diff(one, axis=0)/gap
    change = np.linalg.norm(np.diff(speed, axis=0), axis=1)
    split = np.nanmax(np.linalg.norm(middle-one[None], axis=-1), 0)
    return change, split


def tell(name, film):
    change, split = whose(film.points, film.frames.astype(float))
    jumps = np.flatnonzero(change > LIMIT)+1
    print(f"{name:52s} trunk changes speed by at most {change.max():.2f}, passes apart {split.max():.2f} -> jumps at {jumps.tolist()}, two people in {np.flatnonzero(split > APART).tolist()}")


plain = [("a step", T.step()), ("a hop", T.hop())]
r, p = T.hop()
plain.append(("the hop three times as fast", (r[::3], p[::3])))
# A run of 9 m/s that begins and stops within four frames.
r, p = T.authored(30, [dict(frame=0)])
way = np.clip(np.arange(30)-8, 0, 12)*.3
ease = np.convolve(np.pad(way, 2, mode="edge"), np.ones(4)/4, "same")[2:-2]
p2 = p.copy(); p2[:, 0] += ease-ease.mean()
plain.append(("9 m/s out of a stand in four frames", (r, p2)))
for path in sys.argv[2:]:
    d = np.load(path)
    r_, p_ = d["local_rot_mats"].astype(float), d["root_positions"].astype(float)
    if r_.ndim == 4 and r_.shape[1] == 77:
        plain.append((path.replace("\\", "/")[-44:], (r_, p_-p_.mean(0)*[1, 0, 1])))
for name, clip in plain:
    for noise in (1.5, 5.):
        tell(f"{name}, noise {noise} px", T.Film(*clip, outline=False, noise=noise))

r, p = T.step()
def other(shift, rows, passes):
    film = T.Film(r, p, outline=False)
    q = p.copy(); q[:, 0] += shift
    two = T.Film(r, q, outline=False, seed=9)
    for m in passes:
        film.points[m, rows] = two.points[m, rows]
    return film
for shift in (.8, .4, .25, .1):
    tell(f"on somebody {shift} m beside for frames 10..14", other(shift, slice(10, 15), (0, 1, 2)))
tell("one pass of three on somebody .8 m beside", other(.8, slice(10, 15), (1,)))
