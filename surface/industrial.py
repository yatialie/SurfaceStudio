"""Object-space finishes for opaque manufactured surfaces. Dimensions are millimetres."""
import re

import numpy as np
from PIL import ImageColor

from .model import require
from .sections import direction


FAMILIES=("metal","coating","polymer","rubber")
TEXTURES=("smooth","brushed","pebbled")


def recipe(name,family,color,roughness,texture,scale_mm,relief_mm,axis):
    require(isinstance(name,str) and name.strip(),"A finish needs a name")
    require(family in FAMILIES and texture in TEXTURES,"Unknown finish family or texture")
    require(re.fullmatch(r"#[0-9A-Fa-f]{6}",color) is not None,"Use a six-digit sRGB colour")
    require(np.isfinite([roughness,scale_mm,relief_mm]).all() and .025<=roughness<=1
            and scale_mm>0 and 0<=relief_mm<=scale_mm/3,"Invalid roughness or physical texture scale/relief")
    axis=direction(axis).tolist()
    return {"name":name,"family":family,"color":color,"roughness":float(roughness),"texture":texture,
            "scale_mm":float(scale_mm),"relief_mm":float(relief_mm),"axis":axis}


class Finishes:
    def __init__(self,recipes,default,layers,face_count,axes):
        self.items=[recipe(**v) for v in recipes]
        names={r["name"]:i for i,r in enumerate(self.items)}
        require(len(names)==len(self.items) and default in names,"Repeated or missing default finish")
        self.assignment=np.full(face_count,names[default],np.int32)
        for faces,name,*rest in layers:
            require(name in names,"Unknown finish "+name)
            self.assignment[faces]=names[name]
        self.bases=[];self.colors=[]
        for r in self.items:
            a=np.asarray(r["axis"])
            candidate=axes[:,np.argmin(np.round(abs(axes.T@a),10))]
            b=direction(np.cross(a,candidate))
            self.bases.append(np.column_stack((a,b,np.cross(a,b))))
            self.colors.append(np.array(ImageColor.getrgb(r["color"]),float))

    def shade(self,faces,relative_xyz):
        from .prop_material import noise
        ids=self.assignment[faces];n=len(ids)
        color=np.empty((n,3));metal=np.empty(n);rough=np.empty(n);height=np.zeros(n)
        for i in np.unique(ids):
            use=ids==i;r=self.items[i];amp=r["relief_mm"]
            metal[use]=1. if r["family"]=="metal" else 0.
            tint=self.colors[i];rough[use]=r["roughness"];color[use]=tint
            if r["texture"]=="smooth":continue
            u,v,w=(relative_xyz[use]@self.bases[i]/r["scale_mm"]).T
            if r["texture"]=="brushed":
                fine=noise(u/32,v,w);broad=noise(u/85,v/4,w/4)
                signal=.76*fine+.24*broad-.5
            else:
                signal=noise(u,v,w)-.5
            color[use]=np.clip(tint*(1+signal[:,None]*.09),0,255)
            rough[use]=np.clip(r["roughness"]+signal*.12,.025,1)
            height[use]=signal*amp
        return color,metal,rough,height


def bake_finishes(mesh,table,atlas_name,mark_name,part_name,finishes,default,bindings,art,up,front,ink_roughness):
    from .asset import prop_binding_digest
    from .prop_material import bake_prop
    import hashlib
    require(0<=ink_roughness<=1,"Invalid ink roughness")
    atlas=table[atlas_name]["value"]
    mark=table[mark_name]["value"] if mark_name is not None else None
    target=table[part_name]["value"] if part_name is not None else None
    if mark is not None:
        require(mark.get("kind")=="panel-print/1" and art is not None and target is not None and
                mark["supportDigest"]==hashlib.sha256(np.asarray(target["faces"],dtype="<u4").tobytes()).hexdigest(),
                "Print artwork and measured support must match")
    else:require(art is None and target is None,"A base material does not take a print target or artwork")
    layers=[(table[v["part"]]["value"]["faces"],v["material"]) for v in bindings]
    style={"finishes":finishes,"default":default,"up":up,"front":front,"inkRoughness":ink_roughness}
    p=bake_prop(mesh,atlas,mark,target,layers,art,style)
    p.update(chart=atlas_name,course=mark_name,part=part_name,layers=bindings,
             bindings=prop_binding_digest(mesh,mark_name,bindings,part_name,table))
    return p
