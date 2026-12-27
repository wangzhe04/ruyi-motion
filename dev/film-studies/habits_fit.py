"""How far apart two people of one film come out if the reader has habits of its own, the same for both: marks beside the joints, metres too small, narrow hips, noise up to 5 pixels. Both people are
really copied, one after the other, as drafts. One line for every pair: how far the distance and the metres towards the camera are off, and what the report says about it (unsureMetres, trusted, rows).
The first person has the size of the engine's body. Every second pair has the focal length and the pitch given. This is where the limits room.marks and room.lean come from.
Call in kimodo/: python -B -X utf8 ../dev/film-studies/habits_fit.py <empty folder> [first pair] [one after the last]. Two to six minutes a pair on one core. Needs: a Python with the libraries of the engine."""
import math, os, sys, warnings
from pathlib import Path
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import numpy as np, torch
torch.set_num_threads(1)
import engine, plugin
from test_motion_follow import step
from test_motion_follow_room import Studio, filmed, stands, turned, walk
home = Path(sys.argv[1]).resolve()
home.mkdir(parents=True, exist_ok=True)
studio, inside, trusted = Studio(home), [], []
plugin.HOME = engine.HOME = home
def job(number, **args):
    name = f"{number:032x}"
    folder = home/"jobs"/name
    folder.mkdir()
    plugin.save(folder/"request.json", dict(name="motion_follow", args=dict(args, effort="draft"), expectedSources={}))
    plugin.save(folder/"status.json", dict(id=name, state="running", stage="queued"))
    engine.work(folder)
    status = plugin.read(folder/"status.json")
    return name, status, None if status["state"] != "done" else (engine.arrays(folder/"motion.npz")["root_positions"], plugin.read(folder/"follow.json"))
first, last = (int(v) for v in (sys.argv[2:4]+["0", "6"][len(sys.argv[2:4]):]))
motions = [tuple(v[6:20] for v in step(30)), tuple(v[8:22] for v in walk(40)), turned(tuple(v[6:20] for v in step(30)), 180)]
for pair in range(first, last):
    rng = np.random.default_rng(500+pair)
    habit, metres, narrow, noise = rng.normal(0, .035, (33, 2)), rng.uniform(.88, 1.1), rng.uniform(.7, 1.1), rng.uniform(1, 5)
    def read(film):
        trunk = np.nanmedian(np.linalg.norm(film.points[:, :, [11, 12], :2].mean(2)-film.points[:, :, [23, 24], :2].mean(2), axis=-1))
        film.points[..., :2] += habit*trunk
        film.points[..., 4:7] *= metres
        for part in (slice(0, 2), slice(4, 7)):
            hips = film.points[:, :, [23, 24], part]
            film.points[:, :, [23, 24], part] = hips.mean(2, keepdims=True)+(hips-hips.mean(2, keepdims=True))*narrow
        return studio.read(film)
    eye = .7, rng.uniform(.9, 2.2), rng.uniform(4., 6.5)
    path, pitch = stands(14, eye, (.8, .95, 0)), math.degrees(math.asin((.95-eye[1])/np.linalg.norm(np.subtract((.8, .95, 0), eye))))
    size = rng.uniform(.92, 1.08)
    a, b = motions[0], turned(motions[pair % 3], 0, (rng.uniform(.8, 1.7), 0, rng.uniform(-1.6, .9)))
    one, _, (mine, _) = job(100*pair+1, source=read(filmed(a, path, seed=pair, noise=noise)), **(dict(cameras=[dict(focalPixels=900, pitch=pitch)]) if pair % 2 == 0 else {}))
    _, status, done = job(100*pair+2, source=read(filmed(b, path, size, seed=pair+50, noise=noise)), cameraPath=f"jobs/{one}/lens.json")
    if done is None:
        print(pair, "refused:", status.get("error"), flush=True)
        continue
    feet = b[1].mean(0)*[1, 0, 1]
    way, true = (done[0]-mine)[:, [0, 2]], (feet+(b[1]-feet)*size-a[1])[:, [0, 2]]
    off = float(np.linalg.norm(way, axis=1).mean()-np.linalg.norm(true, axis=1).mean())
    room, slid = done[1]["film"]["shots"][0]["room"], done[1]["shots"][0]["slidesCm"]
    row = room["people"][0]
    inside.append(abs(off) <= row.get("unsureMetres", 0))
    trusted += [abs(off)] if room["trusted"] else []
    print(f"{pair}: {np.linalg.norm(true, axis=1).mean():.2f} m apart, off {off:+.3f}, towards the camera {(way-true)[:, 1].mean():+.3f}, unsure {row.get('unsureMetres')}, trusted {room['trusted']}, size {room['size']} instead of {size:.3f}, slides {slid} cm",
          [text["text"][:50] for text in done[1]["look"] if text["kind"] == "camera"], flush=True)
print(f"{sum(inside)} of {len(inside)} nearer to the truth than unsureMetres; the trusted ones are off by {100*np.mean(trusted or [0]):.0f} cm in the mean and {100*max(trusted, default=0):.0f} cm at most")
