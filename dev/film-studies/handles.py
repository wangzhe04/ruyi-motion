"""Small facts about the code at e64d511, each by calling it. No solver round is run (Fit is only set up).
Call: python -I -B handles.py <folder with kimodo/>
Needs: a Python with the engine's dependencies; a study behind the plan of 2.3, written against commit e64d511."""
import json, sys, tempfile, unittest.mock as mock
from pathlib import Path
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
root = sys.argv[1]
sys.path[:0] = [root+"/kimodo"]
import numpy as np
import torch
torch.set_num_threads(1)
import motion_take, motion_view
import test_motion_follow as T
import motion_follow as follow
import motion_follow_solve as solver

# 1. Does an ignored leg still pull?
film = T.Film(*T.authored(8, [dict(frame=0)]), outline=False)
def fit(film, *notes, camera=None):
    with tempfile.TemporaryDirectory() as tmp:
        shot = follow.cut_out(follow.load(film.save(Path(tmp)/"a.npz")), 0, list(notes))
    camera_, spread = solver.camera_start(shot, camera or {})
    return shot, solver.Fit(shot, camera_, spread), camera_
_, plain, _ = fit(film)
_, none, _ = fit(film, dict(kind="ignore", startFrame=0, endFrame=8, limbs=["left-leg", "right-leg"]))
print("1. weight of the leg marks 25..32 in the picture:", float(plain.weight[:, :, 25:].mean()), "->", float(none.weight[:, :, 25:].mean()))
print("   their depth is still asked for (known):", none.known[:, 25:29].mean(0).tolist(), "and hint is the reader's:", bool(np.isfinite(none.hint[:, 25:29]).all()))

# 2. Legs outside of the picture: the reader's guess for them, not sure (visibility .02) and folded up.
import copy
cut = copy.deepcopy(film)
low = cut.points[:, :, 25:, 1].copy()
edge = 560.
cut.points[:, :, 25:, 3] = .02
out = copy.deepcopy(cut)
hips = out.points[:, :, 23:25].mean(2, keepdims=True)
out.points[:, :, 25:, 0] = hips[..., 0]+.67*(out.points[:, :, 25:, 0]-hips[..., 0])
out.points[:, :, 25:, 1] = hips[..., 1]+.67*(out.points[:, :, 25:, 1]-hips[..., 1])       # drawn up, as a reader may squeeze them into the picture
out.points[:, :, 25:, 5] = hips[..., 5]+.67*(out.points[:, :, 25:, 5]-hips[..., 5])
gone = copy.deepcopy(out)
gone.points[:, :, 25:] = np.nan                                 # What load() could do with a mark that lies outside of the picture and is not sure.
for name, f in (("legs seen", film), ("legs not sure, right place", cut), ("legs not sure, 0.56 of 0.84 m long as read", out), ("the same, taken out in load()", gone)):
    shot, one, camera = fit(f)
    ratio = float(one.weight[:, :, 27].mean()/plain.weight[:, :, 27].mean())
    knees = float(np.degrees(0)+one.q[:, [solver.column('knee', k) for k in (0, 1)]].mean())
    print(f"2. {name:28s} camera to start from: pitch {camera[1]:5.1f}, height {camera[3]:.2f}, distance {camera[4]:.2f} | pelvis starts at {float(one.p[:, 1].mean()):.2f} m | "
          f"an ankle weighs {ratio:.2f} of a seen one, its depth {float(one.known[:, 27].mean()):.0f} | look about it: {[r['kind'] for r in follow.unseen_rows(shot)]}")
print("   true camera:", {k: T.CAMERA[k] for k in ("pitch", "height", "distance")})

# 3. A lens that changes from frame to frame, in the player's file and in a GLB.
with tempfile.TemporaryDirectory() as tmp:
    for name, fov, eye in (("fixed", np.full(900, 40.), np.zeros(900)), ("zooms", np.linspace(40, 30, 900), np.zeros(900)), ("goes 6 m", np.full(900, 40.), np.linspace(0, 6, 900))):
        rows = [dict(frame=k, eye=[float(eye[k]), 1.4, 3.6], look=[float(eye[k]), 1.4, 2.6], roll=0., fov=round(float(fov[k]), 4)) for k in range(900)]
        file = Path(tmp)/"lens.json"
        file.write_text(json.dumps(rows))
        import types
        with mock.patch.dict(sys.modules, plugin=types.SimpleNamespace(read=lambda p: json.loads(Path(p).read_text()))):
            films = motion_take.cameras(file, 900)
        view = motion_view._film(films, 1)
        print(f"3. lens that {name:9s}: {len(films)} cameras in a GLB, the player gets {len(view['keys'])} keys, the last one at frame {view['keys'][-1]['frame']} of 899")

# 4. The same camera for a second person, read from another part of the picture.
print("4. principal point is the middle of what was read:", plain.middle, "= size/2; a crop has its own middle, the readings keep crop but not the size of the whole picture")
