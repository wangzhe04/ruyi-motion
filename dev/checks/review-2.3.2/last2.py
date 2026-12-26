"""A take-off with a foot written from the pelvis.
From the review of 2.3.2. Call: python -B -X utf8 last2.py <engine>/kimodo   Needs: a Python with the libraries of the engine."""
import sys; src=open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'keys2.py'),encoding='utf8').read().split("out=[]\nfor fade")[0]; exec(src)
for speed in (5,6,8):
    r,p=np.tile(s.preset('stand')['joints'],(90,1,1,1)),np.tile([0.,.95,0.],(90,1)); r[:,0]=s.body(speed*np.arange(90.)); np.savez(H/'inbox/spin.npz',local_rot_mats=r.astype(np.float32),root_positions=p.astype(np.float32))
    a=ask(base=dict(source='inbox/spin.npz'),poses=[dict(frame=20,rightFoot=dict(space='pelvis',position=[-.12,-.6,.2])),dict(frame=55,rightFoot=dict(position=[-.1,.05,.1],yawDegrees=speed*55))]); e=steps(a,foot); print(' base turns',speed,'a frame, foot from the body (20) to the floor (55): fastest',round(float(e.max())),'at',int(e.argmax()))
for turn in (185,200,270):
    kick=[dict(frame=0),dict(frame=8,pelvis=dict(position=[0,.92,0],yawDegrees=0),rightFoot=dict(space='pelvis',position=[-.12,-.45,.3],pitchDegrees=30)),dict(frame=17,pelvis=dict(position=[0,.92,0],yawDegrees=turn/2)),dict(frame=26,pelvis=dict(position=[0,.92,0],yawDegrees=turn),rightFoot=dict(position=[-.1*np.cos(np.radians(turn)),0,.1*np.sin(np.radians(turn))],yawDegrees=turn)),dict(frame=39)]
    a=ask(frames=40,poses=kick); e=steps(a,foot); print(' kick',turn,'fastest foot',round(float(e.max())),'at',int(e.argmax()),'fastest pelvis',round(float(steps(a,0).max())))
st=[dict(joint='left-foot',startFrame=0,endFrame=21)]; hang=dict(space='pelvis',position=[-.12,-.75,.05]); left=dict(position=[.1,0,.4])
a=ask(frames=60,contacts=st,ballistic=[dict(startFrame=22,endFrame=34)],poses=[dict(frame=0,leftFoot=left,rightFoot=hang),dict(frame=20,leftFoot=left,rightFoot=hang),dict(frame=28,pelvis=dict(position=[0,1.2,.3])),dict(frame=40,pelvis=dict(position=[0,.95,.5]),rightFoot=dict(position=[-.1,0,.5]),leftFoot=dict(position=[.1,0,.5]))])
t=np.asarray(pose_tracks(a[0],a[1],sk,30)['posed_joints']); print(' take-off at 22: pelvis height 18..26',t[18:27,0,1].round(3).tolist(),'right foot height',t[18:27,foot,1].round(3).tolist())
