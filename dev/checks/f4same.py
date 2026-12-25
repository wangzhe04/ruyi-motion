"""People whose legs are outside the picture and about whom nothing was noted: is the start of the film solver the same to the last bit, old against new?
Call: python f4same.py ENGINE OLD_SOLVE.py  (OLD_SOLVE.py: e.g. `git show COMMIT:kimodo/motion_follow_solve.py > OLD_SOLVE.py`, outside the repository).
Needs: a Python with the engine's dependencies. The old file of the first run was a copy taken during the work on 2.3.0 and was not kept."""
import sys,tempfile,importlib.util,types
from pathlib import Path
if len(sys.argv)<3 or sys.argv[1] in('-h','--help'): raise SystemExit(__doc__)
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import numpy as np, torch, motion_follow as follow, motion_follow_solve as new, test_motion_follow as T
spec=importlib.util.spec_from_file_location('old_solve',Path(sys.argv[2]).resolve()); old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
C=T.ContractTests
seat=lambda y,z,**m: [dict(frame=0,pelvis=dict(position=[0,y,0]),leftFoot=dict(position=[.12,0,z]),rightFoot=dict(position=[-.12,0,z]),**m)]
for name,poses in dict(standing=[dict(frame=0)],chair=seat(.5,.42),car=seat(.45,.6),squat=seat(.45,.12)).items():
    whole=T.Film(*T.authored(20,poses),outline=False)
    for kind,film in (('cut',C.below(whole,*range(27,33))),('whole',whole)):
        with tempfile.TemporaryDirectory() as tmp: data=follow.load(film.save(Path(tmp)/'a.npz'))
        out=[]
        for s in (old,new):
            shot=follow.cut_out(data,0,()); cam,spread=s.camera_start(shot,{}); fit=s.Fit(shot,cam,spread); e,_,_=fit.terms(fit.p,fit.root,fit.q,torch.tensor(cam,dtype=torch.float32),torch.ones(len(s.PROPORTIONS))) if True else ({},0,0)
            out.append((cam,spread,{k:v for k,v in vars(fit).items() if isinstance(v,(np.ndarray,torch.Tensor))},e))
        (c1,s1,a,e1),(c2,s2,b,e2)=out
        same=c1==c2 and s1==s2 and all((torch.equal(a[k],b[k]) if isinstance(a[k],torch.Tensor) else np.array_equal(a[k],b[k],equal_nan=a[k].dtype.kind=='f')) for k in a) and all(torch.equal(e1[k],e2[k]) for k in e1)
        print(name,kind,'pelvis starts at',round(float(a['p'][:,1].median()),3),'true',round(float(film.tracks['root_positions'][0,1]),3),'same to the last bit:',same,'only new:',sorted(set(b)-set(a)))
