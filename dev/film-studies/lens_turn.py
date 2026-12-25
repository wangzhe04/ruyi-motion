"""How much of a camera's turn, zoom or travel reaches lens.json. No solver, no video: known background points, the reader's own
similarity fit (cv2.estimateAffinePartial2D as in Shake.look), steadied() and views() of the engine at e64d511.
Call: python -I -B lens_turn.py <folder with kimodo/ and motion-reference/>
Needs: a Python with the engine's dependencies; a study behind the plan of 2.3, written against commit e64d511."""
import math, sys
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
root = sys.argv[1]
sys.path[:0] = [root+"/kimodo", root+"/motion-reference"]
import cv2
import numpy as np
from ruyi_motion_reference.readings import steadied
import motion_follow as follow

W, H, F = 1280, 720, 1088.                         # .85 of the long side: what camera_start takes when nobody gives a focal length
K = np.array([[F, 0, W/2], [0, F, H/2], [0, 0, 1.]])
rng = np.random.default_rng(1)
N = 61


def turn(yaw, pitch=0., roll=0.):
    y, x, z = (math.radians(v) for v in (yaw, pitch, roll))
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1.]])
    return rz@rx@ry


def see(points, r, eye, f=F):
    q = (points-eye)@r.T
    ok = q[:, 2] > .2
    uv = np.c_[f*q[:, 0]/np.maximum(q[:, 2], .2)+W/2, f*q[:, 1]/np.maximum(q[:, 2], .2)+H/2]
    return uv, ok & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)


# A room: wall at 7 m, two side walls, a floor 1.4 m under the camera (y down, z away from it). The person stands at 3.6 m.
wall = np.c_[rng.uniform(-14, 14, 5000), rng.uniform(-3, 1.4, 5000), np.full(5000, 7.)]
floor = np.c_[rng.uniform(-8, 8, 3000), np.full(3000, 1.4), rng.uniform(1.5, 7, 3000)]
room = np.r_[wall, floor]


def way(cams):
    """What Shake.look returns, with perfect tracks: similarity from every picture to the first, a new base when too little is left."""
    base, w, ref, out = np.eye(3), np.eye(3), None, []
    for r, eye, f in cams:
        uv, ok = see(room, r, eye, f)
        if ref is not None:
            both = ok & ref[1]
            good = both.sum()/max(ref[1].sum(), 1)
            if both.sum() >= 15:
                m, inner = cv2.estimateAffinePartial2D(uv[both].astype(np.float32), ref[0][both].astype(np.float32), ransacReprojThreshold=1.)
                if m is not None and inner.mean() > .4:
                    w = np.vstack([m, [0, 0, 1.]])
                    if good > .5:
                        out.append(base@w)
                        continue
        base, w, ref = base@w, np.eye(3), (uv, ok)
        out.append(base.copy())
    return out


def report(name, cams, truth):
    ways = way(cams)
    steady = steadied(ways, (W, H))
    still = np.allclose(steady, np.eye(3))
    shot = type("Shot", (), dict(size=(W, H), count=N, at=np.arange(N, dtype=float), steady=steady))
    rows = follow.views(shot, [F, 0, 0, 1.4, 3.6])
    look = np.array([row["look"]-row["eye"] for row in rows])
    yaw = np.degrees(np.arctan2(look[:, 0], -look[:, 2]))
    move = np.array([row["eye"] for row in rows])
    # A person who stands still in the middle of the room, 3.6 m away: where the still picture has him, as metres at that distance.
    person = np.array([[0, 0, 3.6]])
    uv = np.array([see(person, r, eye, f)[0][0] for r, eye, f in cams])
    u = np.einsum("kij,kj->ki", steady, np.c_[uv, np.ones(N)])
    walked = (u[:, 0]/u[:, 2])/F*3.6
    size = np.sqrt(np.abs(np.linalg.det(steady[:, :2, :2])))
    print(f"{name:34s} taken as still: {str(still):5s} | camera turns {truth:>9s} | lens.json turns {np.ptp(yaw):5.1f} deg, moves {np.ptp(move, axis=0).max():.2f} m, "
          f"fov {rows[0]['fov']:.1f}..{rows[-1]['fov']:.1f} | who stands still 'walks' {np.ptp(walked):.2f} m, size x{size.min():.2f}..{size.max():.2f}")


t = np.linspace(0, 1, N)
zero = np.zeros(3)
for deg in (1, 3, 10, 20, 40, 70, 100):
    report(f"pan {deg} deg on a stand", [(turn(-deg*(s-.5)), zero, F) for s in t], f"{deg} deg")
for m in (.1, .3, 1., 2., 4.):
    report(f"camera goes {m} m sideways", [(np.eye(3), np.array([m*(s-.5), 0, 0]), F) for s in t], "0 deg")
report("camera goes 1 m sideways, pans 20", [(turn(-20*(s-.5)), np.array([1.*(s-.5), 0, 0]), F) for s in t], "20 deg")
report("camera goes 1.5 m nearer", [(np.eye(3), np.array([0, 0, 1.5*(s-.5)]), F) for s in t], "0 deg")
for z in (1.1, 1.5, 2.):
    report(f"zoom x{z}", [(np.eye(3), zero, F*z**(s-.5)) for s in t], "0 deg")
