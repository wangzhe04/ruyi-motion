"""Directional hand / leg separation predictor. Full triangle checks still decide."""
import numpy as np
import motion_body_touch as bt
import motion_grasp as gr



def ray_max(pts, tri):
    """Signed height of the most exposed face along local +Z, relative to matching probe points."""
    probe=pts.copy();probe[:,2]=0.
    lo=tri.min(1);hi=tri.max(1);lo[:,2]=hi[:,2]=0.
    result=-np.inf
    for i,j in bt._pairs(probe,probe,lo,hi):
        a,b,c=tri[j].transpose(1,0,2)
        e=b-a;f=c-a
        u=pts[i,0]-a[:,0];v=pts[i,1]-a[:,1]
        d=e[:,0]*f[:,1]-e[:,1]*f[:,0]
        valid=abs(d)>1.e-12
        d=np.where(valid,d,1.)
        r=(u*f[:,1]-v*f[:,0])/d
        t=(v*e[:,0]-u*e[:,1])/d
        good=valid&(r>=0.)&(t>=0.)&(r+t<=1.)
        if good.any():result=max(result,(a[:,2]+r*e[:,2]+t*f[:,2]-pts[i,2])[good].max())
    return result


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-8)


def radial(stage,side):
    hip=stage.joint(side.title()+'Leg')
    along=stage.joint(side.title()+'Shin')-hip
    delta=stage.palms[side][0]-hip
    part=np.clip((delta*along).sum(1)/(along*along).sum(1),0.,1.)
    return unit(delta-along*part[:,None])


def displacement(pts,tri,d):
    normal=unit(d)
    u=unit(np.cross(normal,[0.,0.,1.]if abs(normal[2])<.85 else[0.,1.,0.]))
    v=np.cross(normal,u)
    rot=np.stack([u,v,normal],axis=1)
    return ray_max(pts@rot,tri@rot)


def pairs(stage,side,indices,directions):
    h=gr._points(stage,side+'-hand',indices)
    l=np.concatenate([gr._points(stage,side+"-"+name,indices)for name in ("leg","foot")],axis=1)
    triangles=bt._leg(side)
    return np.array([displacement(pts,leg[triangles],d)for pts,leg,d in zip(h,l,directions)])
