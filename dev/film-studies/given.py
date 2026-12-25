"""Can the solver's own five-number camera carry a camera that is given for every frame? Each frame's room is turned and shifted so that its camera
stands at x = z = 0 and looks along -Z. Compared with a plain look-at camera. No solver round.
Call: python -I -B given.py <folder with kimodo/>
Needs: a Python with the engine's dependencies; a study behind the plan of 2.3, written against commit e64d511."""
import math, sys
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
root = sys.argv[1]
sys.path[:0] = [root+"/kimodo"]
import numpy as np
import torch
import motion_follow_solve as solver
rng, n = np.random.default_rng(0), 40
xyz = np.stack([rng.uniform(-.6, .6, (n, 23)), rng.uniform(0, 1.8, (n, 23)), rng.uniform(-.4, .4, (n, 23))], -1)
s = np.linspace(0, 1, n)
eye = np.stack([-2+3*s, 1.2+.4*s, 3.6-1.5*s], 1)
look = np.stack([.3*s, 1.+0*s, 0*s], 1)
roll, f = np.radians(4*np.sin(6*s)), 800*1.5**s
ahead = look-eye; ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
right = np.cross(ahead, [0, 1., 0]); right /= np.linalg.norm(right, axis=1, keepdims=True)
up = np.cross(right, ahead)
off = xyz-eye[:, None]
z = np.einsum("nki,ni->nk", off, ahead)
u, v = (f[:, None]*np.einsum("nki,ni->nk", off, a)/z*k for a, k in ((right, 1), (up, -1)))
want = np.stack([320+u*np.cos(roll)[:, None]-v*np.sin(roll)[:, None], 180+u*np.sin(roll)[:, None]+v*np.cos(roll)[:, None]], -1)
# The same through the engine: yaw and x, z leave the camera and go into the room of each frame.
yaw = np.arctan2(-ahead[:, 0], -ahead[:, 2])                          # how far the camera is turned about the vertical from -Z
c, k = np.cos(yaw), np.sin(yaw)
back = np.stack([np.stack([c, 0*c, -k], -1), np.stack([0*c, 0*c+1, 0*c], -1), np.stack([k, 0*c, c], -1)], 1)      # room -> frame's own room
own = np.einsum("nij,nkj->nki", back, xyz-eye[:, None]*[1, 0, 1])
camera = torch.tensor(np.stack([f, np.degrees(np.arcsin(ahead[:, 1])), np.degrees(roll), eye[:, 1], 0*f]))[..., None]        # 5 x frames x 1
got = solver.project(torch.tensor(own), camera, (320, 180)).numpy()
far = solver.away(torch.tensor(own), camera).numpy()
print(f"largest difference {np.abs(got-want).max():.1e} pixels, {np.abs(far-z).max():.1e} metres along the axis. project() and away() take one camera per frame as they are.")
print("the way a body faces, seen from the camera = its heading in the room minus the camera's; here the camera turns by", round(float(np.ptp(np.degrees(np.unwrap(yaw)))), 1), "degrees")
