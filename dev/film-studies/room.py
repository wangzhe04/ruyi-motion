"""Two people of one film, 1.89 m apart, copied one after the other through the real worker: the first from the whole picture, the second from a part of it and with the camera of the first.
Two shots with a camera each. Prints how far apart they stand in every shot. Call in kimodo/: python -B -X utf8 ../dev/film-studies/room.py <empty folder> [draft|final] [tall|small] [behind] [lens] [whole]
tall, small: the second person is a tenth larger or smaller than the first, which the reader does not know. behind: that person stands 1.5 m farther back and 1.89 m from the first one all the same. lens: the focal length is
given for the first one. whole: the second one is read from the whole picture too, for comparison. Needs: a Python with the libraries of the engine. About five minutes on one core (draft), twenty (final)."""
import sys, os, json, time
from pathlib import Path
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
home, effort, large = Path(sys.argv[1]).resolve(), "final" if "final" in sys.argv[2:] else "draft", 1.1 if "tall" in sys.argv else .9 if "small" in sys.argv else 1.
sys.dont_write_bytecode = True
sys.path.insert(0, os.getcwd())
import numpy as np, torch
torch.set_num_threads(1)
import engine, plugin, test_motion_follow as T
for sub in ("jobs", "inbox", "motions"):
    (home/sub).mkdir(parents=True, exist_ok=True)
plugin.HOME = engine.HOME = home
N, CUT, WHOLE, APART = 28, 14, (1280, 854), 1.89
BACK = 1.5 if "behind" in sys.argv else 0.
ASIDE = (APART**2-BACK**2)**.5
r, p = T.step(N)
def row(eye, look, n):
    return T.lens(np.tile(eye, (n, 1)), np.tile(look, (n, 1)), 0., 900.)
path = np.concatenate([row([.945, 1.1, 4.4], [.945, .95, 0], CUT), row([2.2, 1.5, 4.0], [.945, .9, 0], N-CUT)])
def film(at, back, seed, size=1.):
    made = T.Film(r, p+[at, 0, -back], path, outline=False, seed=seed)
    if size != 1.:                                                              # The same person, larger about the place under the pelvis.
        base = made.marks.copy()
        foot = np.array([at, 0, -back])
        big = foot+(base-foot)*size
        made.points[..., :2] += (T.seen_by(big, path)[0]-T.seen_by(base, path)[0])[None]
    made.points[..., 0] += (WHOLE[0]-T.SIZE[0])/2
    return made
a, b = film(0., 0., 3), film(ASIDE, BACK, 5, large)
a.save(home/"inbox/a.npz", cuts=np.array([CUT]), size=np.array(WHOLE), picture=np.array(WHOLE), crop=np.array([0, 0, *WHOLE]))
x = np.nanmin(b.points[..., 0]), np.nanmax(b.points[..., 0])
left, right = (0, WHOLE[0]) if "whole" in sys.argv else (max(0, int(x[0])-40), min(WHOLE[0], int(x[1])+40))
b.points[..., 0] -= left
b.save(home/"inbox/b.npz", cuts=np.array([CUT]), size=np.array([right-left, WHOLE[1]]), picture=np.array(WHOLE), crop=np.array([left, 0, right-left, WHOLE[1]]))
print("the second person was read from x", left, "to", right, flush=True)
def job(number, **args):
    name = f"{number:032x}"
    folder, began = home/"jobs"/name, time.time()
    folder.mkdir()
    plugin.save(folder/"request.json", dict(name="motion_follow", args=dict(args, effort=effort), expectedSources={}))
    plugin.save(folder/"status.json", dict(id=name, state="running", stage="queued"))
    engine.work(folder)
    status = plugin.read(folder/"status.json")
    assert status["state"] == "done", status
    print(name[-1], "took", round(time.time()-began), "s", status["result"]["note"][:260], flush=True)
    return engine.arrays(folder/"motion.npz")["root_positions"], name
one, name = job(1, source="inbox/a.npz", **(dict(cameras=[dict(focalPixels=900)]) if "lens" in sys.argv else {}))
two, other = job(2, source="inbox/b.npz", cameraPath=f"jobs/{name}/lens.json")
apart = np.linalg.norm((two-one)[:, [0, 2]], axis=1)
for k, (s, e) in enumerate(((0, CUT), (CUT, N))):
    print(f"shot {k}: apart {apart[s:e].mean():.3f} m, {apart[s:e].min():.3f} to {apart[s:e].max():.3f}, should be {APART}; the way between them x z {(two-one)[s:e].mean(0)[[0, 2]].round(3).tolist()}")
for row in plugin.read(home/"jobs"/other/"follow.json")["film"]["shots"]:
    print("the report says", row["room"])
