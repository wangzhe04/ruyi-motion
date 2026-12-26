"""A second round of such checks: another crop, a wavering reader, contacts.
From the review of 2.3.2. Call: python -B -X utf8 film2.py <engine>/kimodo   Needs: a Python with the libraries of the engine."""
import sys,tempfile,copy,json,math; from pathlib import Path
sys.dont_write_bytecode=True; sys.path.insert(0,sys.argv[1])
import numpy as np, torch; torch.set_num_threads(1)
import motion_follow as follow, motion_follow_solve as solver, test_motion_follow as T
SIZE=T.SIZE; NAMES=T.NAMES
n=12; hand=dict(position=[-.1,1.3,.42])
motion=T.authored(n,[dict(frame=0,pelvis=dict(yawDegrees=25),leftFoot=dict(position=[.12,0,0]),rightFoot=dict(position=[-.1,0,.02])),dict(frame=8,rightHand=hand)])
def hands_of(film,camera):
    hands=np.full((len(film.frames),2,21,4),np.nan)
    for side,name in enumerate(('LeftHand','RightHand')):
        at,turn=(torch.tensor(film.tracks[key][film.frames,NAMES.index(name)],dtype=torch.float32) for key in ('posed_joints','global_rot_mats'))
        uv,z=T.seen_by(solver.finger_points(turn,at,solver.OPEN.repeat(len(at),1),side).numpy().astype(float),camera); hands[:,side]=np.concatenate([uv,(z-z[:,:1])[...,None]*300,np.full((*z.shape,1),.9)],-1)
    return hands
def shot_of(film,path=None,notes=()):
    with tempfile.TemporaryDirectory() as tmp: return follow.cut_out(follow.load(film.save(Path(tmp)/'a.npz')),0,list(notes),path)
def fit_of(shot,cam=T.CAMERA): return solver.Fit(shot,tuple(cam.values()),(0.,)*5)
print('HANDS and roll: one camera against a path that stands')
for cam in (T.CAMERA,dict(focalPixels=760.,pitch=-25.,roll=20.,height=2.6,distance=3.4)):
    film=T.Film(*motion,cam,frames=[0,1,2,4,5,7,8,9,11]); film.more['hands']=hands_of(film,cam)
    one,other=fit_of(shot_of(film),cam),fit_of(shot_of(film,T.standing(n,cam)),cam)
    print(' start apart',float((one.p-other.p).abs().max()).__round__(3),'way',float((one.way-other.way).abs().max()).__round__(4),'one.p',one.p[0].numpy().round(3),'other.p',other.p[0].numpy().round(3),'true',motion[1][0].round(3))
    for k in ('p','root','q'): setattr(other,k,getattr(one,k).clone())
    a,b=(f.terms(f.p,f.root,f.q,f.camera,f.size)[0] for f in (one,other)); print(' largest relative gap of a term',max((abs(float(a[k])-float(b[k]))/max(float(a[k]),1),k) for k in a))
    print(' hands seen',one.hands_seen.sum(0),other.hands_seen.sum(0),'palm',float((one.palm-other.palm).abs().max()))
    got=[]
    for f in (one,other):
        h=solver.Hands(f); h.search(24); q1=f.q.clone(); g1=h.grip.clone(); h.run(12); got.append((q1,g1,f.q.clone(),h.grip.clone()))
    print(' hands search q, grip, run q, grip apart:',[round(float((x-y).abs().max()),3) for x,y in zip(*got)])
print('HANDS in a world turned by 130 degrees, moving camera')
path=T.going(n); film=T.Film(*motion,path); film.more['hands']=hands_of(film,path[film.frames]); spin,shift=T.rotation(130.),np.array([5.,0,-3]); away=path.copy(); away[:,:3],away[:,3:6]=path[:,:3]@spin.T+shift,path[:,3:6]@spin.T+shift
here,there=(fit_of(shot_of(film,p)) for p in (path,away)); there.q=here.q.clone(); got=[]
for f in (here,there):
    h=solver.Hands(f); h.search(24); q1,g1=f.q.clone(),h.grip.clone(); h.run(12); got.append((q1,g1,f.q.clone(),h.grip.clone()))
print(' apart',[round(float((x-y).abs().max()),3) for x,y in zip(*got)],'fingers off',float(np.median(np.abs((got[0][3]-solver.OPEN).numpy()))).__round__(2))
print('reports:',[[r['kind'] for f in (follow.depth_rows,follow.turn_rows,follow.flip_rows) for r in f(x)] for x in (here,there)])
print('A second round without cameraPath')
C=T.GivenPathTests; C.setUpClass(); t=C(); 
try:
    first=t.run_it(cameraPath='inbox/path.json',effort='draft'); note=dict(kind='hand',startFrame=10,endFrame=12,side='left',place='belt')
    again=t.run_it(effort='draft',previous=f'jobs/{first.id}/solution.npz',notes=[note]); print(' one note for shot 2 added, fitted (shot, camera, goes on, starts):',again.asked); print(' note:',again.result['note'][:420]); print(' keys',{k:again.result.get(k) for k in ('notesNoLongerGiven','notFitted','notesNotUsed')})
    print(' look kinds',[r['kind'] for r in again.result['look']])
finally: C.doClassCleanups()
