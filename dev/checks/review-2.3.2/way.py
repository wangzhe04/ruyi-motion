"""How a foot turns while it changes over between a turning body, a clip, a board and the floor: whole solves, one line each.
From the second review of 2.3.2. Call: python -B -X utf8 way.py <engine>/kimodo CASE [CASE ...]   To see another solver in the same engine, put <folder with motion_keys_solve.py>:: before
the engine, e.g. old::<engine>/kimodo. Cases: down:540:20:pelvis, upto:200:20:chest, after:250, first:8:25:30:0, last:8:25:30, mid:24:30:20, board:200:1, later:200:30, world:200,
sample:540:30:20, jump:540:20, afterkick:200, chest:250, spinflip:360, rock:200:20:3, see case(). Needs: a Python with the libraries of the engine."""
import sys,tempfile; from pathlib import Path
if len(sys.argv)<3: raise SystemExit(__doc__)
sys.dont_write_bytecode=True; *other,engine_=sys.argv[1].split('::'); version=other[0] if other else 'new'
sys.path.insert(0,engine_)
if other: sys.path.insert(0,other[0])
import numpy as np, compose, engine, plugin, motion_keys, motion_keys_solve as s
from motion_quality import pose_tracks
print(s.__file__)
H=Path(tempfile.mkdtemp(prefix='way-')).resolve(); [(H/x).mkdir() for x in ('jobs','inbox','motions')]; plugin.HOME=engine.HOME=H
sk=compose.skeleton(77); N=list(sk.bone_order_names); foot=N.index('RightFoot')
def clip(yaws,name='spin'):
    n=len(yaws); r,p=np.tile(s.preset('stand')['joints'],(n,1,1,1)),np.tile([0.,.95,0.],(n,1)); r[:,0]=s.body(np.asarray(yaws,float))
    np.savez(H/f'inbox/{name}.npz',local_rot_mats=r.astype(np.float32),root_positions=p.astype(np.float32)); return f'inbox/{name}.npz'
def ask(**q):
    q=plugin.typed_arguments(dict(layers=dict(alive=0),**q),plugin.TOOLS['motion_keyframe']['inputSchema']); motion_keys.validate(q); q=motion_keys.prepared(q)
    b=s.read_base(q)[0] if 'base' in q else None; n=len(b[1]) if b else q['frames']; a=s.solve(q,b,n,s.read_poses(q)); return pose_tracks(a[0],a[1],sk,30)
ang=lambda g:np.degrees(np.linalg.norm(s.vector(s.inv(g[:-1])@g[1:]),axis=-1))
yaw=lambda g:np.degrees(np.unwrap(np.arctan2(g[:,0,2],g[:,2,2])))
def tell(name,a,b,keys,**q):
    t=ask(**q); g=np.asarray(t['global_rot_mats'],float); f,h=g[:,foot],g[:,0]; e,p=ang(f),ang(h); up=np.degrees(np.arccos(np.clip(f[:,1,1],-1,1)))
    y,z=yaw(f),yaw(h); twist=y-z; twist-=360*np.round(twist[a]/360)
    import hashlib; print(name,'hash',hashlib.sha1(np.ascontiguousarray(g).tobytes()).hexdigest()[:12])
    print(f"{name}: fastest foot {e.max():.0f} at {e.argmax()} (pelvis {p.max():.0f}); frames {a}..{b}: foot turns {y[b]-y[a]:.0f}, pelvis {z[b]-z[a]:.0f}; "
          f"sole tilted most {up[a:b+1].max():.0f} at {a+up[a:b+1].argmax()} (at the keys {' '.join(f'{up[k]:.0f}' for k in keys)}); foot against pelvis {twist[a:b+1].min():.0f}..{twist[a:b+1].max():.0f}")
floor=lambda turn,**k:dict(position=[-.1*np.cos(np.radians(turn)),0,.1*np.sin(np.radians(turn))],yawDegrees=turn,**k)
P=lambda turn:dict(position=[0,.92,0],yawDegrees=turn)
AWAY=lambda pitch=20,space='pelvis':dict(space=space,position=[-.12,-.6 if space=='pelvis' else -1.,.25],pitchDegrees=pitch)
def case(c):
    k,*v=c.split(':'); v=[float(x) if x.lstrip('-').replace('.','').isdigit() else x for x in v]
    if k=='first':      # speed, key, fade, pitch: the first key has no room for a fade in
        sp,key,fade,pitch=v; key,fade=int(key),int(fade); a=np.radians(sp*key)
        tell(c,key,min(89,key+fade),[key,min(89,key+fade)],base=dict(source=clip(sp*np.arange(90.)),blendFrames=fade),poses=[dict(frame=key,rightFoot=dict(position=[-.1*np.cos(a),.1,.1*np.sin(a)],yawDegrees=sp*key,pitchDegrees=pitch))])
    if k=='last':       # speed, frames before the end, fade
        sp,back,fade=v; key,fade=int(89-back),int(fade); a=np.radians(sp*key)
        tell(c,key-fade,key,[key-fade,key],base=dict(source=clip(sp*np.arange(90.)),blendFrames=fade),poses=[dict(frame=key,rightFoot=dict(position=[-.1*np.cos(a),.1,.1*np.sin(a)],yawDegrees=sp*key))])
    if k=='mid':        # speed, fade, pitch: key 45
        sp,fade,pitch=v; fade=int(fade); a=np.radians(sp*45)
        tell(c,45-fade,min(89,45+fade),[45-fade,45,min(89,45+fade)],base=dict(source=clip(sp*np.arange(90.)),blendFrames=fade),poses=[dict(frame=45,rightFoot=dict(position=[-.1*np.cos(a),.1,.1*np.sin(a)],yawDegrees=sp*45,pitchDegrees=pitch))])
    if k=='down':       # turn, pitch, space: from the body to the floor
        turn,pitch,space=v
        tell(c,10,40,[10,40],frames=60,poses=[dict(frame=10,pelvis=P(0),rightFoot=AWAY(pitch,space)),dict(frame=40,pelvis=P(turn),rightFoot=floor(turn))])
    if k=='upto':       # turn, pitch, space: from the floor to the body
        turn,pitch,space=v
        tell(c,10,40,[10,40],frames=60,poses=[dict(frame=10,pelvis=P(0),rightFoot=floor(0)),dict(frame=40,pelvis=P(turn),rightFoot=AWAY(pitch,space))])
    if k=='world':      # turn: both on the floor of the world, the foot in the air between
        turn,=v; a=np.radians(turn)
        tell(c,10,40,[10,40],frames=60,poses=[dict(frame=10,pelvis=P(0),rightFoot=floor(0)),dict(frame=40,pelvis=P(turn),rightFoot=floor(turn))])
    if k=='board':      # turn, sway: from the body to a board that sways by so many degrees
        turn,sway=v
        tell(c,10,40,[10,40],frames=60,objects=[dict(name='board',keys=[dict(frame=0,position=[0,0,0],degrees=0),dict(frame=59,position=[0,0,0],degrees=sway)])],
             poses=[dict(frame=10,pelvis=P(0),rightFoot=AWAY()),dict(frame=40,pelvis=P(turn),rightFoot=dict(floor(turn),space='board'))])
    if k=='still':      # turn: a standing clip, the body turns and the foot is written from it; fades of `fade`
        turn,fade=v; fade=int(fade)
        tell(c+' fade out',45,45+fade,[45,45+fade],base=dict(source=clip(np.zeros(90)),blendFrames=fade),poses=[dict(frame=45,pelvis=dict(yawDegrees=turn),rightFoot=AWAY())])
    if k=='stillin':
        turn,fade=v; fade=int(fade)
        tell(c+' fade in',45-fade,45,[45-fade,45],base=dict(source=clip(np.zeros(90)),blendFrames=fade),poses=[dict(frame=45,pelvis=dict(yawDegrees=turn),rightFoot=AWAY())])
    if k=='after':      # turn after the last key of the foot
        turn,=v
        tell(c,0,20,[0,20],frames=60,poses=[dict(frame=0,pelvis=P(0),rightFoot=AWAY()),dict(frame=20,pelvis=P(0),rightFoot=floor(0)),dict(frame=59,pelvis=P(turn))])
    if k=='wound':      # a standing clip; the body turns on over two keys, the foot is written from it, then all fades out
        turn,fade=v; fade=int(fade)
        tell(c+' fade out',50,50+fade,[50,50+fade],base=dict(source=clip(np.zeros(90)),blendFrames=fade),poses=[dict(frame=30,pelvis=dict(yawDegrees=turn/2),rightFoot=AWAY()),dict(frame=50,pelvis=dict(yawDegrees=turn),rightFoot=AWAY())])
    if k=='sample':     # a clip that turns by `turn` between its frames 45 and 45+fade and stands else; the key is on the floor with a tilt
        turn,fade,pitch=v; fade=int(fade); u=np.clip((np.arange(90)-45)/fade,0,1)
        tell(c,45,45+fade,[45,45+fade],base=dict(source=clip(turn*u*u*(3-2*u)),blendFrames=fade),poses=[dict(frame=45,rightFoot=dict(position=[-.1,.05,0],yawDegrees=0,pitchDegrees=pitch))])
    if k=='jump':       # turn, pitch in the air
        turn,pitch=v
        tell(c,10,30,[10,20,30],frames=50,ballistic=[dict(startFrame=10,endFrame=30)],poses=[dict(frame=0),dict(frame=10,pelvis=P(0),leftFoot=dict(position=[.1,0,0]),rightFoot=floor(0)),dict(frame=20,pelvis=dict(position=[0,1.4,0],yawDegrees=turn/2),rightFoot=AWAY(pitch)),dict(frame=30,pelvis=P(turn),rightFoot=floor(turn),leftFoot=dict(position=[.1*np.cos(np.radians(turn)),0,-.1*np.sin(np.radians(turn))],yawDegrees=turn)),dict(frame=49)])
    if k=='afterkick':  # chamber, foot down, and then the body turns on while nobody mentions the foot
        turn,=v
        tell(c,8,20,[8,20],frames=60,poses=[dict(frame=0),dict(frame=8,pelvis=P(0),rightFoot=AWAY(30)),dict(frame=20,pelvis=P(60),rightFoot=floor(60)),dict(frame=50,pelvis=P(60+turn)),dict(frame=59)])
    if k=='chest':      # foot from chest to pelvis while both turn
        turn,=v
        tell(c,10,40,[10,40],frames=60,poses=[dict(frame=10,pelvis=P(0),rightFoot=AWAY(20,'chest')),dict(frame=40,pelvis=P(turn),rightFoot=AWAY(20))])
    if k=='later':      # like board, but the board stands still until the foot is on it and turns by `sway` after that
        turn,sway=v
        tell(c,10,40,[10,40],frames=60,objects=[dict(name='board',keys=[dict(frame=0,position=[0,0,0],degrees=0),dict(frame=42,position=[0,0,0],degrees=0),dict(frame=59,position=[0,0,0],degrees=sway)])],
             poses=[dict(frame=10,pelvis=P(0),rightFoot=AWAY()),dict(frame=40,pelvis=P(turn),rightFoot=dict(floor(turn),space='board'))])
    if k=='spinflip':   # yaw to 250 with the foot from the floor to the body, then over the head by `pitch` with the foot back to the world
        pitch,=v
        tell(c,10,50,[10,30,50],frames=60,poses=[dict(frame=10,support=[],pelvis=dict(position=[0,1.6,0],yawDegrees=0,pitchDegrees=0),rightFoot=dict(position=[-.1,.7,0],yawDegrees=0)),dict(frame=30,support=[],pelvis=dict(position=[0,1.6,0],yawDegrees=250,pitchDegrees=0),rightFoot=dict(space='pelvis',position=[-.12,-.7,.1])),dict(frame=50,support=[],pelvis=dict(position=[0,1.6,0],yawDegrees=250,pitchDegrees=pitch),rightFoot=dict(position=[-.1*np.cos(np.radians(250)),.7,.1*np.sin(np.radians(250))],yawDegrees=250))])
    if k=='turnback':   # over the head by 250 and back, at this heading
        h,=v; r=np.radians(h)
        tell(c,10,50,[10,30,50],frames=60,poses=[dict(frame=10,support=[],pelvis=dict(position=[0,1.6,0],yawDegrees=h),rightFoot=dict(position=[-.1*np.cos(r),.7,.1*np.sin(r)],yawDegrees=h)),dict(frame=30,support=[],pelvis=dict(position=[0,1.6,0],yawDegrees=h,pitchDegrees=250),rightFoot=dict(space='pelvis',position=[-.12,-.7,.1])),dict(frame=50,support=[],pelvis=dict(position=[0,1.6,0],yawDegrees=h),rightFoot=dict(position=[-.1*np.cos(r),.7,.1*np.sin(r)],yawDegrees=h))])
    if k=='rock':       # the board rocks by `size` degrees `times` times while the body turns by `turn`
        turn,size,times=v; f=np.arange(0,60,2)
        tell(c,10,40,[10,40],frames=60,objects=[dict(name='board',keys=[dict(frame=int(x),position=[0,0,0],degrees=float(size*np.sin(2*np.pi*times*(x-10)/30))) for x in f])],
             poses=[dict(frame=10,pelvis=P(0),rightFoot=AWAY()),dict(frame=40,pelvis=P(turn),rightFoot=dict(floor(turn),space='board'))])
    if k=='opposite':   # speed of the clip, how far the key is from it, fade
        sp,off,fade=v; fade=int(fade)
        tell(c,45-fade,45+fade,[45-fade,45,45+fade],base=dict(source=clip(sp*(np.arange(90.)-45)),blendFrames=fade),poses=[dict(frame=45,rightFoot=dict(position=[-.1,.1,0],yawDegrees=off))])
    if k=='twist':      # a jump with a somersault and a turn, the feet tucked in the air
        turn,pitch=v; r=np.radians(turn)
        tell(c,10,34,[10,22,34],frames=50,ballistic=[dict(startFrame=10,endFrame=34)],poses=[dict(frame=0),dict(frame=10,pelvis=P(0),leftFoot=dict(position=[.1,0,0]),rightFoot=floor(0)),dict(frame=22,support=[],pelvis=dict(yawDegrees=turn/2,pitchDegrees=pitch/2),leftFoot=dict(space='pelvis',position=[.12,-.5,.25]),rightFoot=dict(space='pelvis',position=[-.12,-.5,.25])),dict(frame=34,pelvis=dict(position=[0,.92,0],yawDegrees=turn,pitchDegrees=pitch),rightFoot=floor(turn),leftFoot=dict(position=[.1*np.cos(r),0,-.1*np.sin(r)],yawDegrees=turn)),dict(frame=49)])
for c in sys.argv[2:]:
    try: case(c)
    except Exception as x: print(version,c,type(x).__name__,str(x)[:400])
