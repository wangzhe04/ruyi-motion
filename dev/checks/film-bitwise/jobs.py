"""Whole film jobs with a solver that hands back what it is told: every file and the answer, written down for same.py.
Call: python jobs.py <folder whose motion_follow*.py come first> <kimodo folder> <out.pt>
Needs: a Python with the engine's dependencies. Keep the .pt files outside the repository."""
import json, pickle, sys, tempfile
from pathlib import Path
from unittest.mock import patch
if len(sys.argv) != 4:
    raise SystemExit(__doc__)
first, kimodo, out = sys.argv[1:4]
sys.dont_write_bytecode = True
sys.path[:0] = [first, kimodo]
import numpy as np
import torch
torch.set_num_threads(1)
import engine, plugin
import motion_follow as follow
import motion_follow_solve as solver
import test_motion_follow as T
assert Path(solver.__file__).parent.resolve() == Path(first).resolve() and Path(follow.__file__).parent.resolve() == Path(first).resolve(), solver.__file__
plain = lambda v: {str(k): plain(x) for k, x in v.items()} if isinstance(v, dict) else [plain(x) for x in v] if isinstance(v, (list, tuple)) else v  # noqa: E731
bare = lambda v: {k: bare(x) for k, x in v.items() if k != "seconds"} if isinstance(v, dict) else [bare(x) for x in v] if isinstance(v, list) else v  # noqa: E731
result, seen = {}, []


def solve(shot, known, **kw):
    seen.append([shot.number, known, kw["starts"], kw["effort"], kw["before"] is not None, kw["proportions"], len(shot.notes)])
    camera, spread = solver.camera_start(shot, known)
    fit = solver.Fit(shot, camera, spread)
    fit.run(6)
    fit.stand()
    facts = dict(starts=[dict(start="usual pose", cost=1., slidesCm=0., deepestCrossingCm=0., chosen=True)], doubts=[], moves=[])
    return fit, solver.Answer(shot.start, shot.end, facts, p=fit.p, root=fit.root, q=fit.q, camera=fit.camera, proportions=fit.size, contact=fit.contact, grip=np.zeros((0, 2, 16)))


with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp).resolve()
    for sub in ("jobs", "inbox", "motions"):
        (home/sub).mkdir()
    a, b = T.Film(*T.step(), frames=[k for k in range(30) if k % 4 != 3]), T.Film(*T.hop(), seed=5)
    n = len(a.frames)+len(b.frames)
    steady = np.tile(np.eye(3), (n, 1, 1))
    steady[:, 0, 2] = np.linspace(0, 90, n)                      # A camera that moves, to have a row about it.
    a.save(home/"inbox/readings.npz", count=56, frames=np.r_[a.frames, 30+b.frames].astype(float), cuts=np.array([30]), steady=steady,
           points=np.concatenate([a.points, b.points], 1).astype(np.float32), outline=np.concatenate([a.more["outline"], b.more["outline"]]))
    with patch.object(plugin, "HOME", home), patch.object(engine, "HOME", home), patch.object(solver, "solve", solve):
        note = dict(kind="hand", startFrame=40, endFrame=50, side="left", place="body")
        for name, args in (("one", dict(effort="draft", cameras=[dict(focalPixels=760.)])), ("two", dict(previous="jobs/one/solution.npz", cameras=[dict(focalPixels=760.), dict(shot=1, pitch=9.)], notes=[note], shots=[1])),
                           ("three", dict(previous="jobs/two/solution.npz", cameras=[dict(focalPixels=760.), dict(shot=1, pitch=9.)], notes=[note], effort="draft"))):
            (home/"jobs"/name).mkdir()
            answer = follow.follow(home/"jobs"/name, dict(source="inbox/readings.npz", **args), lambda text: None)
            files = {file.name: plain(bare(json.loads(file.read_text("utf8")))) if file.suffix == ".json" else {k: v if v.dtype.kind != "U" else [json.dumps(bare(json.loads(str(x)))) if str(x)[:1] == "{" else str(x) for x in np.atleast_1d(v)] for k, v in np.load(file).items()}
                     for file in sorted((home/"jobs"/name).iterdir())}
            result[name] = dict(answer=plain(bare(answer)), files=files)
result["asked of the solver"] = plain(seen)
pickle.dump(result, open(out, "wb"))
print({k: sorted(v["files"]) for k, v in result.items() if "files" in v}, seen)
