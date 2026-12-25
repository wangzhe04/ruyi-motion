"""The first version of keys2: the fastest turn of the right foot for bodies that turn between two keys.
From the review of 2.3.2. Call: python -B -X utf8 turns.py <engine>/kimodo   Needs: a Python with the libraries of the engine."""
import sys,tempfile; from pathlib import Path
sys.dont_write_bytecode=True; sys.path.insert(0,sys.argv[1])
import numpy as np, compose, engine, plugin, motion_keys, motion_keys_solve as s
from motion_quality import pose_tracks
H=Path(tempfile.mkdtemp(prefix='rv-')).resolve(); [(H/x).mkdir() for x in ('jobs','inbox','motions')]; plugin.HOME=engine.HOME=H; sk=compose.skeleton(77); foot=sk.bone_order_names.index('RightFoot'); hip=0
print(s.__file__)
def steps(a,j):
    g=np.asarray(pose_tracks(a[0],a[1],sk,30)['global_rot_mats'])[:,j]; return np.degrees(np.arccos(np.clip((np.trace(np.einsum('fji,fjk->fik',g[:-1],g[1:]),axis1=-2,axis2=-1)-1)/2,-1,1)))
def ask(**q):
    q=plugin.typed_arguments(dict(layers=dict(alive=0),**q),plugin.TOOLS['motion_keyframe']['inputSchema']); motion_keys.validate(q); q=motion_keys.prepared(q); b=s.read_base(q)[0] if 'base' in q else None; n=len(b[1]) if b else q['frames']; return s.solve(q,b,n,s.read_poses(q))[:2]
print('A: base spins, long fades')
for fade in (10,14,20,30):
  for speed in (8,12,16,20,24):
    r,p=np.tile(s.preset('stand')['joints'],(90,1,1,1)),np.tile([0.,.95,0.],(90,1)); r[:,0]=s.body(speed*np.arange(90.)); np.savez(H/'inbox/spin.npz',local_rot_mats=r.astype(np.float32),root_positions=p.astype(np.float32))
    e=steps(ask(base=dict(source='inbox/spin.npz',blendFrames=fade),poses=[dict(frame=40,rightFoot=dict(position=[-.1,.1,.1],yawDegrees=speed*40))]),foot)
    print(' fade',fade,'speed',speed,'fastest foot',round(float(e.max())),'at',int(e.argmax()))
print('B: no base, right foot from the body to the floor (and back) while the body turns')
for turn in (120,170,190,200,220,250,300,360):
  for name,first,last in (('body->floor',dict(space='pelvis',position=[-.12,-.6,.25],pitchDegrees=20),dict(position=[-.1*np.cos(np.radians(turn)),0,.1*np.sin(np.radians(turn))],yawDegrees=turn)),('floor->body',dict(position=[-.1,0,0],yawDegrees=0),dict(space='pelvis',position=[-.12,-.6,.25],pitchDegrees=20))):
    try:
        a=ask(frames=60,poses=[dict(frame=10,pelvis=dict(position=[0,.92,0],yawDegrees=0),rightFoot=first),dict(frame=40,pelvis=dict(position=[0,.92,0],yawDegrees=turn),rightFoot=last)]); e=steps(a,foot); h=steps(a,0)
        print(' ',name,turn,'fastest foot',round(float(e.max())),'at',int(e.argmax()),'pelvis',round(float(h.max())))
    except Exception as x: print(name,turn,type(x).__name__,str(x)[:300])
