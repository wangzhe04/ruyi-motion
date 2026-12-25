"""The half turn of lens.json, and two ways out. A still person filmed by a hand that shakes by one degree; the reader's similarity for every picture.
Call: python -I -B lens_fix.py <folder with kimodo/>
Needs: a Python with the engine's dependencies; a study behind the plan of 2.3, written against commit e64d511."""
import math, sys
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
root = sys.argv[1]
sys.path[:0] = [root+"/kimodo"]
import numpy as np
from scipy.spatial.transform import Rotation
import motion_follow as follow
W, H, F, n = 1280, 720, 1088., 61
K = np.array([[F, 0, W/2], [0, F, H/2], [0, 0, 1.]])
angle = np.radians(1.)*np.sin(np.linspace(0, 9, n)); angle -= angle[n//2]
turns = Rotation.from_rotvec(np.c_[0*angle, angle, 0*angle]).as_matrix()          # room -> camera, y down
person = np.array([[x, y, 3.6] for x in (-.3, .3) for y in (-.6, .1, .9)])
def shown(r, p): q = p@r.T; return np.c_[F*q[:, 0]/q[:, 2]+W/2, F*q[:, 1]/q[:, 2]+H/2]
true = np.stack([shown(r, person) for r in turns])
exact = K@turns.transpose(0, 2, 1)@np.linalg.inv(K)                               # picture -> still picture
shift = np.tile(np.eye(3), (n, 1, 1)); shift[:, 0, 2] = -F*np.tan(angle)          # what a similarity finds: the picture is pushed aside
def through(steady, change=None):
    shot = type("S", (), dict(size=(W, H), count=n, at=np.arange(n, dtype=float), steady=steady))
    rows = (change or follow.views)(shot, [F, 0, 0, 1.4, 3.6])
    out = []
    for row in rows:
        a = np.subtract(row["look"], row["eye"]); right = np.cross(a, [0, 1., 0]); right /= np.linalg.norm(right); up = np.cross(right, a)
        off = person*[1, -1, -1]                                                  # y up, towards the camera; the camera itself is the origin here
        out.append(np.c_[F*(off@right)/(off@a)+W/2, -F*(off@up)/(off@a)+H/2])
    return np.stack(out)
def centre(shot, camera):
    """Turn so that the middle of the picture looks where the reading says, instead of the nearest rotation of the whole matrix."""
    rows = []
    back = np.linalg.inv(shot.steady)
    for b in back:
        ray = np.linalg.inv(K)@np.linalg.inv(b)@np.array([W/2, H/2, 1.]); ray /= np.linalg.norm(ray)
        rows.append(dict(eye=np.zeros(3), look=ray*[1, -1, -1], roll=0.))
    return rows
for name, got in (("exact homography (the test)", through(exact)), ("the reader's similarity, today", through(shift)), ("the same, by the middle of the picture", through(shift, centre))):
    print(f"{name:42s}: the take lies up to {np.linalg.norm(got-true, axis=-1).max():.1f} pixels beside the film")
