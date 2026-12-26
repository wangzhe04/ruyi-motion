"""The reader's own Shake, steadied and Changes on drawn pictures of a room, filmed by a camera that turns, travels or zooms.
Then what a model of a turning camera (three angles and a zoom, same background tracks) would make of the same pictures.
No pose model, no solver.
Call: python -I -B pictures.py <folder with kimodo/ and motion-reference/>
Needs: a Python with the engine's dependencies; a study behind the plan of 2.3, written against commit e64d511."""
import math, sys, time
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
root = sys.argv[1]
sys.path[:0] = [root+"/kimodo", root+"/motion-reference"]
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ruyi_motion_reference.readings import Changes, Shake, steadied
import motion_follow as follow

W, H, F, N = 640, 360, 544., 31
cv2.setNumThreads(2)
K = np.array([[F, 0, W/2], [0, F, H/2], [0, 0, 1.]])
rng = np.random.default_rng(4)


def cloth(w, h, seed):
    r = np.random.default_rng(seed)
    out = np.zeros((h, w, 3), np.float32)
    for cell, much in ((160, 60), (40, 45), (10, 35), (4, 20)):
        out += cv2.resize(r.uniform(-1, 1, (h//cell+2, w//cell+2, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)*much
    return np.clip(out+128, 0, 255).astype(np.uint8)


# Two planes with a picture on them: a wall at 7 m and a floor 1.4 m under the camera. y down, z away.
PX = 100.                                        # pixels of the cloth per metre
WALL, FLOOR = cloth(2800, 700, 1), cloth(2800, 800, 2)
def plane(origin, a, b):
    """Cloth pixels to metres: origin + u*a + v*b."""
    return np.c_[np.array(a)/PX, np.array(b)/PX, np.array(origin)]
PLANES = ((FLOOR, plane((-14, 1.4, 1.), (1, 0, 0), (0, 0, 1))), (WALL, plane((-14, -5.6, 7.), (1, 0, 0), (0, 1, 0))))


def picture(r, eye, f, person=None):
    k = np.array([[f, 0, W/2], [0, f, H/2], [0, 0, 1.]])
    out = np.full((H, W, 3), 90, np.uint8)
    grid = np.stack(np.meshgrid(np.arange(W), np.arange(H), indexing="xy"), -1).reshape(-1, 2)
    rays = np.c_[grid, np.ones(len(grid))]@np.linalg.inv(k).T@r        # directions in the room
    depth = np.full(len(grid), 1e9)
    for cloth_, m in PLANES:
        # Solve eye + t*ray = m@(u, v, 1)
        normal = np.cross(m[:, 0], m[:, 1])
        t = ((m[:, 2]-eye)@normal)/(rays@normal+1e-12)
        spot = eye+t[:, None]*rays-m[:, 2]
        u, v = spot@m[:, 0]*PX**2, spot@m[:, 1]*PX**2
        ok = (t > .1) & (t < depth) & (u >= 0) & (v >= 0) & (u < cloth_.shape[1]-1) & (v < cloth_.shape[0]-1)
        colours = cv2.remap(cloth_, u.astype(np.float32).reshape(H, W), v.astype(np.float32).reshape(H, W), cv2.INTER_LINEAR).reshape(-1, 3)
        out.reshape(-1, 3)[ok] = colours[ok]
        depth[ok] = t[ok]
    body = np.zeros((H, W), np.uint8)
    if person is not None:
        q = r@(np.asarray(person, float)-eye)
        x, y, s = f*q[0]/q[2]+W/2, f*q[1]/q[2]+H/2, f/q[2]
        for img, colour in ((out, (40, 60, 160)), (body, 1)):
            cv2.ellipse(img, (int(x), int(y)), (int(.25*s), int(.85*s)), 0, 0, 360, colour, -1)
    return out, body


def turn(yaw):
    y = math.radians(yaw)
    return np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])


class Turning:
    """The same tracks as Shake, but the way between two pictures is a camera that turns and zooms on its spot."""
    def __init__(self):
        self.gray = None
        self.off, self.good = [], []

    def look(self, image, body):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        free = (cv2.dilate(body, np.ones((25, 25), np.uint8)) == 0).astype(np.uint8)*255
        if self.gray is None:
            self.base, self.last = np.r_[0., 0, 0, 0], np.zeros(4)
            self.begin(gray, free)
            return self.base.copy()
        h = lambda v: K@np.diag([1, 1, math.exp(v[3])])@Rotation.from_rotvec(v[:3]).as_matrix()@np.linalg.inv(K)    # old picture -> this one  # noqa: E731
        put = lambda v, p: (lambda q: q[:, :2]/q[:, 2:])(np.c_[p, np.ones(len(p))]@h(v).T)  # noqa: E731
        start = put(self.last, self.points[:, 0]).astype(np.float32)[:, None]
        found, good, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, start.copy(), winSize=(25, 25), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        spot = np.clip(np.nan_to_num(found[:, 0]).astype(int), 0, [W-1, H-1])
        good = (good[:, 0] == 1) & (free[spot[:, 1], spot[:, 0]] > 0)
        a, b = self.points[good, 0], found[good, 0]
        fit = least_squares(lambda v: (put(v, a)-b).ravel(), self.last, loss="soft_l1", f_scale=.5)
        self.last = fit.x
        far = np.linalg.norm(put(fit.x, a)-b, axis=1)
        self.off.append(float(np.median(far))); self.good.append(float((far < 1.5).mean()))
        total = np.r_[(Rotation.from_rotvec(fit.x[:3])*Rotation.from_rotvec(self.base[:3])).as_rotvec(), self.base[3]+fit.x[3]]
        if good.mean() <= .5:
            self.base, self.last = total, np.zeros(4)
            self.begin(gray, free)
        return total

    def begin(self, gray, free):
        self.gray, self.points = gray, cv2.goodFeaturesToTrack(gray, 500, .005, 7, mask=free)


def run(name, cams, person):
    shake, turning, changes = Shake(), Turning(), Changes()
    ways, new, cuts, spots = [], [], 0, []
    for k, (r, eye, f) in enumerate(cams):
        at = person(k/(N-1))
        image, body = picture(r, eye, f, at)
        cuts += bool(changes.look(float(k), image))
        ways.append(shake.look(image, body))
        new.append(turning.look(image, body))
        q = r@(np.asarray(at, float)-eye)
        spots.append([f*q[0]/q[2]+W/2, f*q[1]/q[2]+H/2, 1.])
    spots = np.array(spots)
    steady = steadied(ways, (W, H))
    shot = type("Shot", (), dict(size=(W, H), count=N, at=np.arange(N, dtype=float), steady=steady))
    look = np.array([row["look"]-row["eye"] for row in follow.views(shot, [F, 0, 0, 1.4, 3.6])])
    lens = np.ptp(np.degrees(np.arctan2(look[:, 0], -look[:, 2])))
    u = np.einsum("kij,kj->ki", steady, spots)
    now = np.ptp(u[:, 0]/u[:, 2])/F*3.6
    # The turning model: directions of the person in the room, at the known distance.
    ways2 = np.array(new)
    true = np.ptp([math.degrees(math.atan2(r[0, 2], r[2, 2])) for r, _, _ in cams])
    yaw = np.ptp(np.degrees(ways2[:, 1]))
    rays = np.array([Rotation.from_rotvec(v[:3]).as_matrix().T@np.linalg.inv(K@np.diag([1, 1, math.exp(v[3])]))@s for v, s in zip(ways2, spots)])
    then = np.ptp(np.array([ray[0]/np.linalg.norm(ray[[0, 2]]) for ray in rays]))*3.6
    corners = np.array([[0, 0, 1.], [W, 0, 1], [0, H, 1], [W, H, 1]])
    moved = np.linalg.norm((np.einsum("kij,cj->kci", steady, corners)-corners)[..., :2], axis=-1).max()/W
    walk = np.ptp([person(s)[0] for s in np.linspace(0, 1, N)])
    print(f"{name:32s} cuts found {cuts} | walks {walk:.1f} m, today {now:.2f} m, turning model {then:.2f} m | camera turns {true:5.1f}: lens.json {lens:5.1f}, model {yaw:5.1f} | "
          f"picture moves {moved*100:4.0f} % of its width | model misses tracks by {np.median(turning.off):.2f} px, {min(turning.good)*100:3.0f} % of them fit")


t = np.linspace(0, 1, N)
stand = lambda s: (0., .55, 3.6)  # noqa: E731
walk = lambda s: (1.*(s-.5), .55, 3.6)  # noqa: E731
began = time.time()
hand = rng.normal(0, 1, (N, 2)).cumsum(0)
hand = (hand-hand.mean(0))/np.abs(hand-hand.mean(0)).max()
run("still camera", [(np.eye(3), np.zeros(3), F) for s in t], stand)
run("hand shake, 0.6 deg", [(turn(.6*h[0]), np.zeros(3), F) for h in hand], stand)
run("hand shake, 0.6 deg and 2 cm", [(turn(.6*h[0]), np.array([.02*h[1], 0, 0]), F) for h in hand], stand)
run("pan 20 deg", [(turn(-20*(s-.5)), np.zeros(3), F) for s in t], stand)
run("pan 20 deg after a walk of 1 m", [(turn(-20*(s-.5)), np.zeros(3), F) for s in t], walk)
run("pan 60 deg", [(turn(-60*(s-.5)), np.zeros(3), F) for s in t], stand)
run("zoom x1.6", [(np.eye(3), np.zeros(3), F*1.6**(s-.5)) for s in t], stand)
run("goes 1 m along with a walk", [(np.eye(3), np.array([1.*(s-.5), 0, 0]), F) for s in t], walk)
run("goes 1 m, person stands", [(np.eye(3), np.array([1.*(s-.5), 0, 0]), F) for s in t], stand)
run("goes 1 m nearer", [(np.eye(3), np.array([0, 0, 1.*(s-.5)]), F) for s in t], stand)
run("goes 1 m and pans 20 deg", [(turn(-20*(s-.5)), np.array([1.*(s-.5), 0, 0]), F) for s in t], stand)
for speed in (4, 8, 12, 16):
    run(f"whip pan, {speed} deg a frame", [(turn(speed*(max(0, min(k-12, 5))-2.5)), np.zeros(3), F) for k in range(N)], stand)
print(f"{time.time()-began:.0f} s")
