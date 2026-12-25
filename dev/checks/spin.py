"""Puts a foot on a clip that spins fast, both ways, and prints how fast that foot turns from frame to frame.
Call: python spin.py ENGINE  (a kimodo folder).
Needs: a Python with the engine's dependencies; it solves on the CPU."""
import sys,tempfile; from pathlib import Path
if len(sys.argv)<2 or sys.argv[1] in('-h','--help'): raise SystemExit(__doc__)
sys.dont_write_bytecode=True; sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import numpy as np, compose, engine, plugin, motion_keys, motion_keys_solve as s
from motion_quality import pose_tracks
H=Path(tempfile.mkdtemp(prefix='spin-')).resolve(); [(H/x).mkdir() for x in ('jobs','inbox','motions')]; plugin.HOME=engine.HOME=H; sk=compose.skeleton(77); foot=sk.bone_order_names.index('RightFoot')
print(s.__file__)
for speed in (10,16,24,28):
  for way in (1,-1):
    r,p=np.tile(s.preset('stand')['joints'],(60,1,1,1)),np.tile([0.,.95,0.],(60,1)); r[:,0]=s.body(way*speed*np.arange(60.)); np.savez(H/'inbox/spin.npz',local_rot_mats=r.astype(np.float32),root_positions=p.astype(np.float32))
    q=plugin.typed_arguments(dict(base=dict(source='inbox/spin.npz'),layers=dict(alive=0),poses=[dict(frame=20,rightFoot=dict(position=[-.1,.1,.1],yawDegrees=way*speed*20))]),plugin.TOOLS['motion_keyframe']['inputSchema']); motion_keys.validate(q); q=motion_keys.prepared(q); b=s.read_base(q)[0]; a=s.solve(q,b,60,s.read_poses(q))[:2]
    g=np.asarray(pose_tracks(a[0],a[1],sk,30)['global_rot_mats'])[:,foot]; e=np.degrees(np.arccos(np.clip((np.trace(np.einsum('fji,fjk->fik',g[:-1],g[1:]),axis1=-2,axis2=-1)-1)/2,-1,1)))
    print(speed,way,'fastest',round(float(e.max())),'at',int(e.argmax()),'| frames 6 to 34:',e[6:34].round(0).astype(int).tolist())
