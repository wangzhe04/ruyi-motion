"""A foot given in pelvis space while the other stands: prints whether the targets are met, how far each foot misses and how far the pelvis was lowered.
Call: python q3.py ENGINE  (a kimodo folder).
Needs: a Python with the engine's dependencies; it solves on the CPU."""
import sys,os,tempfile; from pathlib import Path
if len(sys.argv)<2 or sys.argv[1] in('-h','--help'): raise SystemExit(__doc__)
R=str(Path(sys.argv[1]).resolve()); sys.path.insert(0,R); sys.dont_write_bytecode=True; os.chdir(R)
import numpy as np, plugin, engine, motion_keys
H=Path(tempfile.mkdtemp(prefix='q3-')).resolve(); [(H/s).mkdir() for s in('jobs','inbox','motions')]; plugin.HOME=engine.HOME=H
n=0
def go(poses,frames=40,**m):
    global n; n+=1
    a=plugin.typed_arguments(dict(frames=frames,layers=dict(alive=0),poses=poses,**m),plugin.TOOLS['motion_keyframe']['inputSchema']); motion_keys.validate(a); a=motion_keys.prepared(a); j=H/'jobs'/f'{n:032x}'; j.mkdir(); return motion_keys.keyframe(j,a,lambda t:None)['keys']
for ahead in (.3,.4,.5):
    k=go([dict(frame=f,leftFoot=dict(position=[.1,0,ahead]),rightFoot=dict(space='pelvis',position=[-.12,-.55,.2])) for f in (0,20,39)],contacts=[dict(joint='left-foot',startFrame=0,endFrame=40)])
    print(ahead,'passed',k['passed'],{(t['joint'],t['frame']):round(100*t['errorMetres'],1) for t in k['targets'] if 'foot' in t['joint']},'lowered',k.get('pelvisLoweredMetres') or [w for w in k['warnings'] if 'lower' in w][:1])
