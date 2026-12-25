"""Solves a few edits of the benchmark's edit list, picked by number, with one engine, and saves rotations, places and the largest joint turns.
Call: python some.py ENGINE OUT.npz NUMBERS...  (ENGINE: a kimodo folder; the list itself comes from ../../kimodo).
Needs: a Python with the engine's dependencies; it solves on the CPU, so it takes a while."""
import sys,tempfile,hashlib; from pathlib import Path
if len(sys.argv)<4 or sys.argv[1] in('-h','--help'): raise SystemExit(__doc__)
sys.dont_write_bytecode=True; sys.path.insert(0,str(Path(sys.argv[1]).resolve())); sys.path.append(str(Path(__file__).resolve().parents[2]/'kimodo'))
import numpy as np, motion_bench_edits as E, compose, engine, motion_keys, motion_keys_solve as solver, plugin
from motion_quality import pose_tracks
found=E.clips(); rows,sk=E.asked(found,E.COUNT),compose.skeleton(77); assert E.digest(rows)==E.LIST; print(solver.__file__,[c[0] for c in found][:8])
H=Path(tempfile.mkdtemp(prefix='some-')).resolve(); [(H/s).mkdir() for s in ('jobs','inbox','motions')]; plugin.HOME=engine.HOME=H
for k,(_,turned,places) in enumerate(found):
    local=np.stack([turned[:,j] if p<0 else np.swapaxes(turned[:,p],-1,-2)@turned[:,j] for j,p in enumerate(E.PARENTS)],1).astype(np.float32); np.savez(H/f'inbox/{k}.npz',local_rot_mats=local,root_positions=places[:,0].astype(np.float32))
out={}
for n in map(int,sys.argv[3:]):
    row=rows[n]; q=plugin.typed_arguments(dict(base=dict(source=f"inbox/{row['clip']}.npz"),layers=dict(alive=0),poses=row['poses']),plugin.TOOLS['motion_keyframe']['inputSchema'])
    motion_keys.validate(q); q=motion_keys.prepared(q); base=solver.read_base(q)[0]; r,p=solver.solve(q,base,len(base[1]),solver.read_poses(q))[:2]
    out[f'r{n}'],out[f'p{n}']=r,p; t=pose_tracks(r,p,sk,30); g=t['global_rot_mats']; g=np.asarray(g); rel=np.einsum('fjki,fjkl->fjil',g[:-1],g[1:]); a=np.degrees(np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1)/2,-1,1)))
    out[f'a{n}']=a[:,[69,70,74,75]].max(0)
np.savez(sys.argv[2],**out)
