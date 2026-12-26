"""Copied films, at the start of a fit only: camera paths, tilted cameras, legs outside the picture.
From the review of 2.3.2. Call: python -B -X utf8 film.py <engine>/kimodo   Needs: a Python with the libraries of the engine."""
import sys,tempfile,copy,json,math; from pathlib import Path
sys.dont_write_bytecode=True; sys.path.insert(0,sys.argv[1])
import numpy as np, torch; torch.set_num_threads(1)
import motion_follow as follow, motion_follow_solve as solver, test_motion_follow as T
SIZE=T.SIZE; print('CAMERA',T.CAMERA,SIZE)
def below(film,*marks,true_pixels=False):
    film=copy.deepcopy(film)
    for j in marks: film.points[...,j,1],film.points[...,j,3]=SIZE[1]+40.,.05
    # legs too short, about the hips, in the reader's metres
    film.points[...,25:33,4:7]*=.56/.84
    return film
def shot_of(film,notes=(),path=None,**more):
    follow.validate(dict(notes=list(notes)),500)
    with tempfile.TemporaryDirectory() as tmp: return follow.cut_out(follow.load(film.save(Path(tmp)/'a.npz',**more)),0,list(notes),path)
def begun(film,*notes,known={}):
    s=shot_of(film,notes); c,spread=solver.camera_start(s,known); return c,solver.Fit(s,c,spread)
note=lambda a,b,limbs=('left-leg','right-leg'),**m: {'kind':'ignore','startFrame':a,'endFrame':b,'limbs':list(limbs),'as':'standing',**m}
E=T.authored(20,[dict(frame=0)])
print('F4 camera from above or below: start of the fit. true pelvis', E[1][0,1].round(3))
for pitch in (-35,-25,-15,-8,0,10,20):
    a=math.radians(pitch); d=3.6; cam=dict(focalPixels=T.CAMERA['focalPixels'],pitch=pitch,roll=0.,height=1.0-d*math.tan(a),distance=d)
    whole=T.Film(*E,cam,outline=False); cut=below(whole,*range(27,33))
    row=[]
    for name,film,notes,known in (('legs seen',whole,(),{}),('no note',cut,(),{}),('standing',cut,(note(0,20),),{}),('one leg noted',cut,(note(0,20,('left-leg',)),),{}),('standing, pitch given',cut,(note(0,20),),dict(pitch=pitch)),('no note, pitch given',cut,(),dict(pitch=pitch))):
        c,f=begun(film,*notes,known=known); row.append(f"{name}: pitch {c[1]:.1f} camH {c[3]:.2f} dist {c[4]:.2f} pelvis {float(f.p[:,1].median()):.3f} lean {float(f.root[:,1].median()+f.q[:,0].median()):.0f}")
    print(pitch,f"(true camH {cam['height']:.2f} dist {d})"); [print('    ',r) for r in row]
print('F4: contact of a foot that the picture never showed')
whole=T.Film(*T.authored(20,[dict(frame=0)]),outline=False); cut=below(whole,*range(27,33))
for nm,notes in (('as standing',(note(0,20),)),('with stand',(note(0,20),dict(kind='stand',side='both',startFrame=0,endFrame=20)))):
    c,f=begun(cut,*notes); f.contact=None; f.stand(); a=f.contact.numpy().any(2).sum(0); m=f.miss()[:,[27,28,29,30,31,32]]; f.stand(); b=f.contact.numpy().any(2).sum(0); print(nm,'frames with contact first',a,'then',b,'miss of the feet, share of the trunk',np.nanmedian(m).round(2))
print('F4 partly covered: pelvis height at the start per frame')
long=below(T.Film(*T.authored(40,[dict(frame=0)]),outline=False),*range(27,33)); c,f=begun(long,note(0,20)); print(f.p[::3,1].numpy().round(2).tolist())
print('F4 idle when legs were never read / with as')
nan=copy.deepcopy(whole); nan.points[:,5:15,25:33]=np.nan
c,f=begun(nan); c2,f2=begun(nan,note(5,15)); print('idle:',[r['kind'] for r in solver.idle(f2.shot,c2)],'hint changes by',float(np.abs(f.hint-f2.hint).max()).__round__(3))
print('F4 legs row with two windows'); t=copy.deepcopy(T.Film(*T.authored(90,[dict(frame=0)]),outline=False)); u=below(t,*range(27,33)); k=np.r_[30:50]; u.points[:,k]=t.points[:,k]; s=shot_of(u); print(json.dumps(follow.legs_rows(s)[0],ensure_ascii=False))
print('F5b float frames'); H=Path(tempfile.mkdtemp(prefix='rv-')).resolve(); [(H/x).mkdir() for x in ('jobs','inbox','motions')]
import plugin,engine; plugin.HOME=engine.HOME=H
rows=T.rows_of(T.standing(20))
for nm,v in (('float frame',[dict(r,frame=float(r['frame'])) for r in rows]),('one float frame',[dict(r,frame=float(r['frame'])) if r['frame']==3 else r for r in rows]),('first frame 1',[dict(r,frame=r['frame']+1) for r in rows]),('24 fps',rows[:16]),('extra key',[dict(r,time=0) for r in rows]),('dict with frames',dict(frames=rows)),('fov radians',[dict(r,fov=1.02) for r in rows])):
    (H/'inbox/p.json').write_text(json.dumps(v))
    try: p,w=follow.given_path('inbox/p.json',[(0,20)]); print(' ',nm,'->',list(p),w)
    except Exception as x: print(' ',nm,'->',type(x).__name__,str(x)[:330])
print('F5b another crop: the same film, a path of the whole picture, readings of the left part')
film=T.Film(*E,T.standing(20),outline=False); crop=copy.deepcopy(film); off=160.; crop.points[...,0]-=off
w=int(SIZE[0]-off)
a=shot_of(film,(),T.standing(20)); 
import inspect
with tempfile.TemporaryDirectory() as tmp:
    r=follow.load(crop.save(Path(tmp)/'a.npz',size=np.array([w,SIZE[1]]),picture=np.array(SIZE),crop=np.array([off,0,w,SIZE[1]]))); b=follow.cut_out(r,0,(),T.standing(20))
print('  picture',b.picture,'corner',b.corner,'size',b.size)
fa,fb=(solver.Fit(s,tuple(T.CAMERA.values()),(0.,)*5) for s in (a,b)); print('  start whole',fa.p[0].numpy().round(3),'cropped',fb.p[0].numpy().round(3)); print('  rows about it:',[x['text'][:80] for x in follow.film_rows(b,[800.])[0]])
