"""Compare a proposed take against delivered FK. Observation only. Does not decide the engine verdict."""
import numpy as np
from scipy.spatial.transform import Rotation
import motion_seat_geometry as geom
import motion_around
import motion_keys_solve as solver
import motion_body_touch as body
import motion_grasp
import motion_surface_support as ss
import motion_readback as rhythm

SIDES=('left','right')
def hand_state(s,side,first,opposite=False):
 target=('left'if side=='right'else'right')if opposite else side
 out=np.zeros((s.n,4),bool)
 for _,f,p in body._measure(s,side,target,np.arange(first,s.n),{'leg'}):
  out[f]=[p[0]and not(p[4]or p[5]),p[1]and not(p[4]or p[5]),p[4],p[5]]
 return out
def mass(s):
 import motion_craft
 tracks=dict(s.tracks,posed_joints=s.xyz/s.size,root_positions=s.root/s.size)
 return motion_craft.prepare(tracks,s.sk,30,ground=s.ground/s.size).com*s.size
def soles(s,idx):
 return np.stack([motion_grasp._points(s,p,idx)for p in ss.FEET],axis=1)
def stats(d):
 v=d[np.isfinite(d)]
 return [int(len(v)),int((v<0).sum()),round(float(v.min()),4)if len(v)else None]
def midframes(s):
 r=s.local
 step=r[:-1].swapaxes(2,3)@r[1:]
 rotvec=Rotation.from_matrix(step.reshape(-1,3,3)).as_rotvec()
 l=r[:-1]@Rotation.from_rotvec(rotvec*.5).as_matrix().reshape(step.shape)
 tracks=solver.replay(dict(local_rot_mats=l,root_positions=(s.root[1:]+s.root[:-1])*.5/s.size),s.sk)
 return motion_around.Stage(tracks,s.sk,size=s.size,ground=s.ground,obstacles=s.obstacles,poses=s.poses,contacts=s.contacts,args=s.args)

def allhands(s,first):
 idx=np.arange(first,s.n)
 near=np.full((s.n,2),np.inf)
 flags=[]
 for column,side in enumerate(SIDES):
  v=motion_grasp._points(s,side+'-hand',idx)
  a=motion_grasp._points(s,side+'-arm',idx)[:,body._arm(side)[0]]
  points=np.concatenate((v,a),axis=1)
  for part in s.placed:
   if not part.ghost:near[idx,column]=np.minimum(near[idx,column],part.distance(points).min(axis=1))
  flags.append(np.stack([hand_state(s,side,first,opp)for opp in (False,True)],axis=1))
 return np.stack(flags,axis=1),near

def support_full(s,seat,first):
 frames=np.arange(first,s.n)
 cm=mass(s)
 proj=ss._projection(cm,s.ground)
 foot=[ss._samples(s,part,frames)for part in ss.FEET]
 low=soles(s,frames)[:,:,:,1].min(axis=2)-s.ground
 contact=np.array([f[1]for f in foot]).T
 centre=np.stack([f[2]for f in foot],axis=1)
 margins=np.full((len(frames),3),np.nan)
 seat_patch=geom.support.patch().points_at(s.turned[frames],s.xyz[frames]/s.size)*s.size
 y=geom.support._gap(seat.solid,seat_patch,np.broadcast_to([0.,1.,0.],(len(frames),3)),s.size)
 for j,f in enumerate(frames):
  samples=[v[3][j]for v in foot]
  if f>=seat.touch:
   band=(y[j]<=.005)&(y[j]>=-seat.soft-.005)&(seat_patch[j,:,1]<s.root[f,1]-.06*s.size)
   if band.sum()>=3:samples.append(seat_patch[j,band,::2])
  margins[j,:2]=ss._margin(samples,proj[f])
  # Project every reaction line to the ground plane *along the same net
  # force direction*. This allows different contact heights. It remains
  # an estimate (no torque, friction or force distribution is measured).
  if len(samples)==3 and np.isfinite(proj[f,1]).all():
   samples[-1]=samples[-1]+(proj[f,1]-proj[f,0])*(seat.top-s.ground)/(cm[f,1]-s.ground)
   margin=ss._margin(samples,proj[f])
   margins[j,2]=np.asarray(margin).reshape(-1)[-1]
  else:margins[j,2]=margins[j,1]
 return margins*1000,contact,centre*1000,low*1000,cm[frames]*1000

def compare_hands(so,sn,seat,first,half=False):
 flags,near=allhands(so,first)
 other,after=allhands(sn,first)
 clip=other[:,:,:,2:].any(axis=3)
 old=flags[:,:,:,2:].any(axis=3)
 missed=flags[:,:,:,:2]&~other[:,:,:,:2]
 def frames(mask):
  return [[int(f),int(i),int(j)]for f,i,j in np.argwhere(mask)]
 return dict(beforeNearMM=near.min(axis=0)*1000,afterNearMM=after.min(axis=0)*1000,
    beforeClips=int(old.sum()),afterClips=int(clip.sum()),beforeClean=int(flags[:,:,:,0].sum()),afterClean=int(other[:,:,:,0].sum()),
    newClips=frames(clip&~old),missed=frames(missed.any(axis=3)),
    newSurface=(np.argwhere((after<-.00001)&(after<near-.0001))).tolist())

def travel(s,first):
 left=s.palms['left'][0][first:]
 right=s.palms['right'][0][first:]
 def stats(x):
  return [round(float(np.linalg.norm(np.diff(x,n=j,axis=0),axis=1).max()*1000),4)for j in (1,2,3)]
 return dict(hip=stats(s.root[first:]),left=stats(left),right=stats(right),stops=rhythm.stops(s.tracks,s.sk))

def feet(old,new,seat,first):
 h0,c0,f0,m0,com0=support_full(old,seat,first)
 h1,c1,f1,m1,com1=support_full(new,seat,first)
 k=seat.touch-first
 end=(np.arange(len(h0))>=k)
 drift=lambda f:float(np.linalg.norm(f-f[0],axis=2).max())
 return dict(footLost=np.argwhere(c0&~c1).tolist(),beforeAir=int((~c0).sum()),afterAir=int((~c1).sum()),
     footDeltaMM=float(np.linalg.norm(f1-f0,axis=2).max()),footDriftMM=[drift(f)for f in (f0,f1)],
     footLowMM=[float(v.min())for v in (m0,m1)],footHighMM=[float(v.max())for v in (m0,m1)],
     before=[stats(h0[mask,i])for mask in (~end,end)for i in (0,1)],
     after=[stats(h1[mask,i])for mask in (~end,end)for i in (0,1)],
     projectedAtEachHeight=[[stats(h[mask,2])for mask in (~end,end)]for h in (h0,h1)],
     comDeltaMM=float(np.linalg.norm((com1-com0)[:,::2],axis=1).max()))

def verify(old,new,seat):
 first=max(0,min(seat.first,seat.touch-15)-1)
 h=compare_hands(old,new,seat,first)
 a=midframes(old)
 b=midframes(new)
 hm=compare_hands(a,b,seat,first,True)
 gaps=geom.sample(b,seat.solid)[1]
 low=gaps[seat.touch:,0].min()
 high=gaps[seat.fixed:,2].max()
 hb=feet(old,new,seat,first)
 return dict(first=first,hands=h,half=hm,seatHalf=[float(v*1000)for v in (low,high)],feet=hb,
             before=travel(old,first),after=travel(new,first))
