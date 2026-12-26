"""Feet written from a body that turns, fades of a spinning clip, and a foot in the space of the pelvis that goes over to steps, a contact or a flight.
From the review of 2.3.2. Call: python -B -X utf8 keys2.py <engine>/kimodo   Needs: a Python with the libraries of the engine."""
import sys,tempfile; from pathlib import Path
sys.dont_write_bytecode=True; sys.path.insert(0,sys.argv[1])
import numpy as np, compose, engine, plugin, motion_keys, motion_keys_solve as s
from motion_quality import pose_tracks
H=Path(tempfile.mkdtemp(prefix='rv-')).resolve(); [(H/x).mkdir() for x in ('jobs','inbox','motions')]; plugin.HOME=engine.HOME=H; sk=compose.skeleton(77); N=list(sk.bone_order_names); foot=N.index('RightFoot')
print(s.__file__, sys.argv[2:])
if 'fix' in sys.argv:                          # whole turns counted, beginning at the key that stands still in the world
    src=Path(s.__file__).read_text('utf8')
    a="steps, back = vector(inv(turns[k, t]) @ turns[k+1, t]), -1 if states[k].free and not states[k+1].free else 1\n                return one_way(steps[::back], np.zeros(len(t), int))[::back]"
    assert a in src
    src=src.replace(a,"moves = lambda s: s.free or s.body\n                steps, back = vector(inv(turns[k, t]) @ turns[k+1, t]), -1 if moves(states[k]) and not moves(states[k+1]) else 1\n                return counted(steps[::back])[::back]")
    src+='''

def counted(v):
    v=v.copy()
    for k in range(1,len(v)):
        size=np.linalg.norm(v[k])
        if size<1e-9: continue
        u=v[k]/size; near=float(v[k-1]@u)
        v[k]=u*(size+2*np.pi*np.round((near-size)/(2*np.pi)))
    return v
'''
    exec(compile(src,s.__file__,'exec'),s.__dict__)
def steps(a,j):
    g=np.asarray(pose_tracks(a[0],a[1],sk,30)['global_rot_mats'])[:,j]; return np.degrees(np.arccos(np.clip((np.trace(np.einsum('fji,fjk->fik',g[:-1],g[1:]),axis1=-2,axis2=-1)-1)/2,-1,1)))
def ask(**q):
    q=plugin.typed_arguments(dict(layers=dict(alive=0),**q),plugin.TOOLS['motion_keyframe']['inputSchema']); motion_keys.validate(q); q=motion_keys.prepared(q); b=s.read_base(q)[0] if 'base' in q else None; n=len(b[1]) if b else q['frames']; return s.solve(q,b,n,s.read_poses(q))
out=[]
for fade in (10,14,20,30):
  for speed in (8,16,24):
    r,p=np.tile(s.preset('stand')['joints'],(90,1,1,1)),np.tile([0.,.95,0.],(90,1)); r[:,0]=s.body(speed*np.arange(90.)); np.savez(H/'inbox/spin.npz',local_rot_mats=r.astype(np.float32),root_positions=p.astype(np.float32))
    e=steps(ask(base=dict(source='inbox/spin.npz',blendFrames=fade),poses=[dict(frame=40,rightFoot=dict(position=[-.1,.1,.1],yawDegrees=speed*40))]),foot); out.append((fade,speed,round(float(e.max()))))
print('A fade, degrees a frame, fastest foot',out)
for space in ('pelvis','chest'):
  out=[]
  for turn in (170,190,200,220,250,360):
    first,last=dict(space=space,position=[-.12,-.6 if space=='pelvis' else -1.0,.25],pitchDegrees=20),dict(position=[-.1*np.cos(np.radians(turn)),0,.1*np.sin(np.radians(turn))],yawDegrees=turn)
    q=lambda a,b:ask(frames=60,poses=[dict(frame=10,pelvis=dict(position=[0,.92,0],yawDegrees=0),rightFoot=a),dict(frame=40,pelvis=dict(position=[0,.92,0],yawDegrees=turn),rightFoot=b)])
    out.append((turn,round(float(steps(q(first,last),foot).max())),round(float(steps(q(dict(position=[-.1,0,0],yawDegrees=0),first),foot).max()))))
  print('B',space,'turn, body to floor, floor to body',out)
# a spinning kick on the ball of the other foot, written the way an agent would: chamber from the body, foot down on the floor after 200 degrees
kick=[dict(frame=0),dict(frame=8,pelvis=dict(position=[0,.92,0],yawDegrees=0),rightFoot=dict(space='pelvis',position=[-.12,-.45,.3],pitchDegrees=30)),dict(frame=26,pelvis=dict(position=[0,.92,0],yawDegrees=200),rightFoot=dict(position=[.09,0,-.03],yawDegrees=200)),dict(frame=39)]
e=steps(ask(frames=40,poses=kick),foot); print('C turning kick, fastest foot',round(float(e.max())),'at frame',int(e.argmax()))
# Q3: jumps where a foot goes from the body to steps, to a contact, or into a flight, while the other one lowers the body
stand=[dict(joint='left-foot',startFrame=0,endFrame=21)]
hang=dict(space='pelvis',position=[-.12,-.75,.05])
def report(name,**q):
    try: a=ask(frames=60,**q)
    except Exception as x: print('Q3',name,type(x).__name__,str(x)[:200]); return
    t=pose_tracks(a[0],a[1],sk,30)['posed_joints']; t=np.asarray(t); v=np.linalg.norm(np.diff(t[:,foot],axis=0),axis=1)*100; y=t[:,0,1]
    print('Q3',name,'fastest right foot cm',v.max().round(1),'at',int(v.argmax()),'| pelvis height',(y[::4]).round(3).tolist(),'| cm per frame 14..32',v[14:32].round(1).tolist())
left=dict(position=[.1,0,.4])
report('then walks',contacts=stand,poses=[dict(frame=0,leftFoot=left,rightFoot=hang),dict(frame=20,leftFoot=left,rightFoot=hang,move='walk'),dict(frame=59,pelvis=dict(position=[0,.95,1.5]))])
report('then a contact',contacts=stand+[dict(joint='right-foot',startFrame=30,endFrame=60)],poses=[dict(frame=0,leftFoot=left,rightFoot=hang),dict(frame=20,leftFoot=left,rightFoot=hang),dict(frame=30,rightFoot=dict(position=[-.1,0,0])),dict(frame=59)])
report('step ease',contacts=stand,poses=[dict(frame=0,leftFoot=left,rightFoot=hang),dict(frame=20,leftFoot=left,rightFoot=hang,ease='hold'),dict(frame=30,rightFoot=dict(position=[-.1,0,0])),dict(frame=59)])
report('flight',contacts=stand,ballistic=[dict(startFrame=22,endFrame=34)],poses=[dict(frame=0,leftFoot=left,rightFoot=hang),dict(frame=20,leftFoot=left,rightFoot=hang),dict(frame=28,pelvis=dict(position=[0,1.2,.3])),dict(frame=40,pelvis=dict(position=[0,.95,.5]),rightFoot=dict(position=[-.1,0,.5]),leftFoot=dict(position=[.1,0,.5]))])
