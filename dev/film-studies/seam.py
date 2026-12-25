"""Three parts of one long take, joined by the arithmetic of motion_cast_join.run: with twelve frames in common, with one, with none.
No solver round, no job.
Call: python -I -B seam.py <folder with kimodo/>
Needs: a Python with the engine's dependencies; a study behind the plan of 2.3, written against commit e64d511."""
import sys, types
if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
sys.dont_write_bytecode = True
root = sys.argv[1]
sys.path[:0] = [root+"/kimodo"]
import numpy as np
import test_motion_follow as T
from compose import mix
import motion_cast_join as join

r1, p1 = T.step(30)
# Somebody who walks 2.4 m in a gentle curve while the arms move: 300 frames from a few real poses of the engine.
idx = np.abs((np.arange(300) % 58)-29).clip(0, 29)
r, p = r1[idx].copy(), p1[idx].copy()
s = np.linspace(0, 1, 300)
yaw = .8*np.sin(3*s)
spin = np.stack([np.stack([np.cos(yaw), 0*s, np.sin(yaw)], -1), np.stack([0*s, 0*s+1, 0*s], -1), np.stack([-np.sin(yaw), 0*s, np.cos(yaw)], -1)], 1)
r[:, 0] = spin@r[:, 0]
p[:, 0] += .8*np.sin(2*s); p[:, 2] += 2.4*s


def joined(edges, overlap):
    parts = [types.SimpleNamespace(clips={"a": (r[a:b].copy(), p[a:b].copy())}) for a, b in edges]
    out, moved = parts[0].clips["a"], 0.
    for part in parts[1:]:
        turn, shift, _, _ = join.fit({"a": out}, part, overlap, True)
        moved = max(moved, float(np.linalg.norm(shift)))
        v, q = part.clips["a"]
        v = v.copy(); v[:, 0] = turn@v[:, 0]; q = q@turn.T+shift
        t = np.linspace(0., 1., overlap); w = (t*t*(3.-2.*t))[:, None]
        a, b = out
        out = (np.concatenate((a[:-overlap], mix(a[-overlap:], v[:overlap], w[:, None], continuous=True), v[overlap:])),
               np.concatenate((b[:-overlap], b[-overlap:]*(1.-w)+q[:overlap]*w, q[overlap:])))
    return out, moved


for name, edges, overlap in (("12 frames in common, blendFrames 12", ((0, 112), (100, 212), (200, 300)), 12), ("3 in common, blendFrames 3", ((0, 103), (100, 203), (200, 300)), 3),
                             ("1 frame in common, default blend", ((0, 101), (100, 201), (200, 300)), 12), ("nothing in common, default blend", ((0, 100), (100, 200), (200, 300)), 12)):
    (v, q), moved = joined(edges, overlap)
    n = min(len(q), 300)
    print(f"{name:38s}: {len(q)} of 300 frames, a part is moved by up to {moved*100:.1f} cm, the end is {np.linalg.norm(q[-1]-p[-1])*100:.1f} cm from where it was, "
          f"largest difference frame by frame {np.abs(q[:n]-p[:n]).max()*100:.2f} cm")
