"""How well the size of a second person is found from the feet if the reader has habits of its own: marks beside the joints, metres too small, narrow hips, noise up to 6 pixels, the same for both people.
60 pairs of people who stand, walk or hop, 0.85 to 1.15 times as large as each other, seen by one camera each. Prints every pair that is more than 5 % off or for which something is told that is not there.
Call in kimodo/: python -B -X utf8 ../dev/film-studies/habits.py [seed]. No fit, about a minute. Needs: a Python with the libraries of the engine."""
import os, sys, warnings
if sys.argv[1:2] in (["-h"], ["--help"]):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import numpy as np
from test_motion_follow import hop, step
from test_motion_follow_room import RoomCase, filmed, stands, turned, walk
RoomCase.setUpClass()
studio, rng, off = RoomCase.studio, np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0), []
motions = dict(stands=step(30), walks=walk(), hops=hop(), aside=turned(walk(), 90), away=turned(step(30), 180), slanting=turned(walk(), 40))
for trial in range(60):
    habit, metres, narrow, noise = rng.normal(0, .035, (33, 2)), rng.uniform(.88, 1.1), rng.uniform(.7, 1.1), rng.uniform(1, 6)
    def read(film):
        trunk = np.nanmedian(np.linalg.norm(film.points[:, :, [11, 12], :2].mean(2)-film.points[:, :, [23, 24], :2].mean(2), axis=-1))
        film.points[..., :2] += habit*trunk
        film.points[..., 4:7] *= metres
        for part in (slice(0, 2), slice(4, 7)):
            hips = film.points[:, :, [23, 24], part]
            film.points[:, :, [23, 24], part] = hips.mean(2, keepdims=True)+(hips-hips.mean(2, keepdims=True))*narrow
        return film
    (one, a), (two, b) = ((name, motions[name]) for name in rng.choice(list(motions), 2))
    n, size, eye = min(len(a[1]), len(b[1])), rng.uniform(.85, 1.15), (rng.uniform(-1.5, 3), rng.uniform(.8, 2.2), rng.uniform(3.8, 6))
    path, a, b = stands(n, eye, (.9, .9, 0)), (a[0][:n], a[1][:n]), turned((b[0][:n], b[1][:n]), 0, (rng.uniform(1.2, 2.), 0, rng.uniform(-1.5, .8)))
    film = read(filmed(a, path, seed=trial, noise=noise, outline=True))
    readings = studio.read(film)
    room = studio.room(studio.read(read(filmed(b, path, size, seed=trial+100, noise=noise))), studio.known(film, path, readings, a[1]))
    found = room.seen[0]
    wrong = [text for text, there in dict(lifted=found.off, same=found.same, astray=found.astray, covered=found.half.any(), changed=any(row[2] for rows in found.passes.values() for row in rows),
                                          size=room.by[0] != "floor").items() if there]
    off.append(room.size[0]/size-1)
    if wrong or abs(off[-1]) > .05:
        print(f"{one} and {two}: {room.size[0]:.3f} instead of {size:.3f}, noise {noise:.1f}, eye {np.round(eye, 1).tolist()}", wrong)
print(f"{len(off)} pairs, size off by {100*np.std(off):.1f} % (standard deviation), {100*np.max(np.abs(off)):.1f} % at most, {100*np.mean(off):+.1f} % in the mean")
RoomCase.doClassCleanups()
