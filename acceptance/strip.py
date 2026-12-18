# strip.py <out.png> <first:last:step> <motion.npz>... : stick figures of solved takes, camera follows from the side, one row per take
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"kimodo"))
import numpy as np,compose,motion_keys_solve as K
from PIL import Image,ImageDraw
sk=compose.skeleton(77); N=list(sk.bone_order_names); par=list(sk.joint_parents.tolist()); f0,f1,st=map(int,sys.argv[2].split(":")); names=sys.argv[3:]; fr=list(range(f0,f1,st)); W,H=118,230
im=Image.new("RGB",(W*len(fr),H*len(names)),"#12161c"); g=ImageDraw.Draw(im)
for k,n in enumerate(names):
    x=K.replay(np.load(n),sk)["posed_joints"]; nF=len(x)
    for i,f in enumerate(fr):
        if f>=nF: continue
        q=x[f]; c=x[f,0]; side=x[f,N.index("LeftLeg")]-x[f,N.index("RightLeg")]; side[1]=0; side/=np.linalg.norm(side); fwd=np.cross(side,[0,1,0]); eye=.94*side+.34*fwd; eye/=np.linalg.norm(eye); r=np.cross([0,1,0],eye)
        P=lambda p:(W*i+W/2+112*float((p-c)@r),H*k+H-22-112*float(p[1]))
        g.line([(W*i,H*k+H-22),(W*i+W,H*k+H-22)],fill="#39424e")
        for j in sorted((j for j in range(1,77) if not("Hand" in N[j] and not N[j].endswith("Hand"))),key=lambda j:float(q[j]@eye)):
            g.line([P(q[par[j]]),P(q[j])],fill="#ff9d5c" if "Right" in N[j] else "#4fd8c4" if "Left" in N[j] else "#eef2f6",width=4)
        h=P(q[N.index("HeadEnd")]); g.ellipse([h[0]-7,h[1]-2,h[0]+7,h[1]+14],outline="#eef2f6",width=3); g.text((W*i+4,H*k+3),f"{f}",fill="white")
im.save(sys.argv[1])
