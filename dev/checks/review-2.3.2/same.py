"""A shot without a path, two engines compared bit by bit.
From the review of 2.3.2. Call: python -B -X utf8 same.py <engine>/kimodo   Needs: a Python with the libraries of the engine."""
import sys,tempfile,pickle; from pathlib import Path
sys.dont_write_bytecode=True; sys.path.insert(0,sys.argv[1])
import numpy as np, torch; torch.set_num_threads(1)
import motion_follow as follow, motion_follow_solve as solver, test_motion_follow as T
out={}
w=lambda a,b:dict(startFrame=a,endFrame=b)
NOTES=[dict(kind='facing',frame=3,pelvis=20,chest=25),dict(kind='points',frame=8,points=dict(leftWrist=[250,300])),dict(kind='hand',side='left',place='behind-back',**w(0,6)),dict(kind='depth',limb='right-arm',middle=.1,end=.3,**w(9,13)),dict(kind='sure',joints=['leftElbow'],**w(12,22)),dict(kind='ignore',limbs=['head','left-leg'],**w(5,18))]
film=T.Film(*T.step(),frames=[k for k in range(24) if k%4!=3])
steady=np.tile(np.eye(3),(len(film.frames),1,1)); steady[:,0,2]=np.sin(np.arange(len(steady)))*4; steady[:,0,1],steady[:,1,0]=.01,-.01
for name,notes,more in (('plain',[],{}),('noted',NOTES,dict(steady=steady))):
    with tempfile.TemporaryDirectory() as tmp: shot=follow.cut_out(follow.load(film.save(Path(tmp)/'a.npz',**more)),0,notes)
    for higher in (0.,10.): out[name,'camera',higher]=np.array([*map(float,sum(map(list,solver.camera_start(shot,{},higher)),[]))])
    c,s=solver.camera_start(shot,{}); f=solver.Fit(shot,c,s)
    def keep(tag):
        for k in 'p root q camera size way hidden known hint weight xy'.split(): v=getattr(f,k); out[name,tag,k]=np.array(v.detach() if isinstance(v,torch.Tensor) else v)
        for k,v in f.terms(f.p,f.root,f.q,f.camera,f.size)[0].items(): out[name,tag,'term '+k]=np.array(float(v))
    keep('start'); f.run(8,smooth=.6,limit=8.,balance=.3); f.search(rounds=8); f.run(8,size=True); f.stand(); f.bridge(); f.run(8); keep('end')
    out[name,'miss']=f.miss()
    a=solver.Answer(shot.start,shot.end,dict(effort='draft'),p=f.p,root=f.root,q=f.q,camera=f.camera,proportions=f.size,contact=f.contact,grip=np.zeros((0,2,16)))
    r=follow.examine(shot,a,{(s_,p_):np.linspace(0,.03,shot.count) for s_ in ('left','right') for p_ in ('hand','forearm')}); out[name,'report']=repr(r[:2]); out[name,'film']=repr(follow.film_rows(shot,a.camera)); out[name,'lens']=repr(follow.joined({0:a},{0:shot})[2]); out[name,'asked']=repr(follow.asked_for(dict(notes=notes,cameras=[dict(pitch=3)]),0,(0,24)))
pickle.dump(out,open(sys.argv[2],'wb')); print(solver.__file__,len(out))
