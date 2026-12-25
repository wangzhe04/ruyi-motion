"""What the installed pose reader says about legs that are outside of the picture. The engine's own skin, drawn with OpenCV, cut off at the ankles, the knees,
the thighs and the hips. The real Reader with its four passes. A few pictures on the CPU, no solver round, no download (the models lie in the program).
Call: python -I -B legs.py <folder with kimodo/ and motion-reference/> <folder for pictures>
Needs: a Python with the engine's dependencies; a study behind the plan of 2.3, written against commit e64d511."""
import sys
if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
root, out = sys.argv[1:3]
sys.path[:0] = [root+"/kimodo", root+"/motion-reference"]
import cv2
import numpy as np
import torch
torch.set_num_threads(2); cv2.setNumThreads(2)
import motion_skin
import test_motion_follow as T
from motion_quality import pose_tracks
from ruyi_motion_reference.readings import Reader

H, W, F = 960, 720, 900.
CAM = dict(height=1.05, distance=2.9)
SKIN = motion_skin.body()
TONE = np.array([(150, 90, 60), (120, 150, 205), *[(150, 90, 60), (120, 150, 205), (70, 60, 55), (30, 30, 30)]*0], float)


def colours():
    names = np.array(SKIN["names"])[SKIN["owner"]]
    c = np.tile([150., 90., 60.], (len(names), 1))                      # a blue shirt, BGR
    for k, name in enumerate(names):
        if any(w in name for w in ("Hand", "Head", "Neck", "Jaw", "Eye")): c[k] = 135, 165, 215
        elif any(w in name for w in ("Leg", "Shin")) or name == "Hips": c[k] = 70, 70, 80
        elif any(w in name for w in ("Foot", "Toe")): c[k] = 40, 40, 160
    return c


def draw(turned, xyz):
    v = motion_skin.vertices(turned[None], xyz[None])[0]
    z = CAM["distance"]-v[:, 2]
    uv = np.c_[F*v[:, 0]/z+W/2, H/2-F*(v[:, 1]-CAM["height"])/z]
    faces = SKIN["faces"]
    a, b, c = (v[faces[:, k]] for k in range(3))
    n = np.cross(b-a, c-a); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    eye = np.array([0, CAM["height"], CAM["distance"]])
    seen = ((eye-a)*n).sum(1) > 0
    light = np.clip(n@np.array([.35, .6, .72])*.55+.55, .25, 1.15)
    tone = colours()[faces[:, 0]]*light[:, None]
    image = np.zeros((H, W, 3), np.uint8)
    image[:] = (205, 212, 214)
    ground = int(H/2+F*CAM["height"]/(CAM["distance"]+3))
    image[ground:] = (150, 165, 175)
    for k in sorted(np.flatnonzero(seen), key=lambda k: -z[faces[k]].mean()):
        cv2.fillConvexPoly(image, np.round(uv[faces[k]]*16).astype(np.int32), tone[k].clip(0, 255).tolist(), cv2.LINE_AA, 4)
    return cv2.GaussianBlur(image, (3, 3), 0)


r, p = T.step()
tracks = pose_tracks(r, p, T.SK, 30)
film = T.Film(r, p, dict(focalPixels=F, pitch=0., roll=0., **CAM), outline=False, noise=0.)
names = {25: "left knee", 26: "right knee", 27: "left ankle", 28: "right ankle"}
reader = Reader(("track", "static", "mirror", "near"), False)
for frame in (0, 24):
    image = draw(tracks["global_rot_mats"][frame], tracks["posed_joints"][frame])
    marks = film.marks[frame]
    z = CAM["distance"]-marks[:, 2]
    true = np.c_[F*marks[:, 0]/z+W/2, H/2-F*(marks[:, 1]-CAM["height"])/z]
    hip, knee, ankle = (true[[a, a+1], 1].mean() for a in (23, 25, 27))
    for name, low in (("whole", H), ("ankles cut", ankle-25), ("knees cut", knee-15), ("mid thigh", (hip+knee)/2), ("under the hips", hip+25)):
        low = int(min(H, low))
        part = image[:low]
        reader.begin()
        points, body, _ = reader.read(part)
        cv2.imwrite(f"{out}/legs_{frame}_{name.replace(' ', '_')}.jpg", part)
        found = np.isfinite(points[:, 0, 0])
        if not found.any():
            print(f"frame {frame} {name:15s}: nobody found"); continue
        q = points[found]
        ids = [25, 26, 27, 28]
        xy, sure, metres = np.median(q[:, ids, :2], 0), np.median(q[:, ids, 3], 0), np.median(q[:, :, 4:7], 0)
        off = np.linalg.norm(xy-true[ids], axis=1)/np.linalg.norm(true[[11, 12]].mean(0)-true[[23, 24]].mean(0))
        spread = np.linalg.norm(q[:, ids, :2]-xy, axis=-1).max(0)/np.linalg.norm(true[[11, 12]].mean(0)-true[[23, 24]].mean(0))
        down = metres[[27, 28], 1].mean()-metres[[23, 24], 1].mean()
        real = marks[[23, 24], 1].mean()-marks[[27, 28], 1].mean()
        outside = xy[:, 1] > low
        print(f"frame {frame} {name:15s}: passes {int(found.sum())}/4 | sure: knees {sure[0]:.2f} {sure[1]:.2f}, ankles {sure[2]:.2f} {sure[3]:.2f} | read outside of the picture: "
              f"{['no ', 'yes'][int(outside[0])]} {['no ', 'yes'][int(outside[1])]} {['no ', 'yes'][int(outside[2])]} {['no ', 'yes'][int(outside[3])]} | off by "
              f"{off[0]*100:3.0f} {off[1]*100:3.0f} {off[2]*100:3.0f} {off[3]*100:3.0f} % of the trunk, passes apart {spread.max()*100:3.0f} % | ankles {down:.2f} m under the hips, really {real:.2f}")
reader.close()
