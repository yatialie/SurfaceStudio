"""Independent wood pigment, vessel relief, substrate roughness and dielectric finish."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageColor
from scipy.ndimage import map_coordinates

from .material_sample import decode
from .model import require
from .prop_material import noise


# Label, minimum, maximum, default. Distances in millimetres; roughness is perceptual.
CONTROLS = {
    "color": {"contrast":("木纹对比度",0.,2.,1.),"ringMm":("生长轮平均间距 mm",.5,18.,4.6),
              "seed":("木色种子",0,9999,17)},
    "pores": {"depthMm":("木孔深度 mm",0.,.6,.095),"widthMm":("孔纹横向尺度 mm",.18,8.,.85),
              "lengthMm":("孔纹纵向尺度 mm",.6,32.,4.6),"seed":("木孔种子",0,9999,39)},
    "surface": {"roughness":("裸木粗糙度",0.,1.,.53),"variation":("粗糙度变化幅度",0.,.5,.15),
                "scaleMm":("打磨纹尺度 mm",.4,80.,5.4),"seed":("打磨种子",0,9999,67)},
    "coat": {"amount":("清漆强度",0.,1.,.78),"roughness":("漆面粗糙度",0.,1.,.26),
             "variation":("漆面粗糙度变化",0.,.5,.095),"scaleMm":("漆面变化尺度 mm",.6,120.,11.),
             "seed":("漆面种子",0,9999,83)},
}
MAP_ROLES = {("pores","map"):"height", ("surface","map"):"roughness",
             ("coat","map"):"roughness", ("coat","coverage"):"coverage"}


def settings(raw):
    require(isinstance(raw,dict) and not set(raw)-CONTROLS.keys(),"未知的木材 PBR 层")
    result={}
    for section,controls in CONTROLS.items():
        spec=raw.get(section,{})
        maps={key for layer,key in MAP_ROLES if layer==section}
        allowed=set(controls)|maps|({"tint"} if section=="color" else set())
        require(isinstance(spec,dict) and not set(spec)-allowed,f"未知的 {section} 参数")
        values={}
        for key,(label,lo,hi,default) in controls.items():
            value=spec.get(key,default)
            require(type(value) in (float,int) and np.isfinite(value) and lo<=value<=hi
                    and (key!="seed" or type(value) is int),f"{label} 应在 {lo} 到 {hi} 之间")
            values[key]=value
        for key in maps & spec.keys():
            require(isinstance(spec[key],str) and spec[key].strip(),"请选择已登记的通道图源")
            values[key]=spec[key]
        if section=="color":
            tint=spec.get("tint","#ffffff")
            require(isinstance(tint,str) and len(tint)==7 and tint.startswith("#")
                    and all(c in "0123456789abcdefABCDEF" for c in tint[1:]),"请输入六位 RGB 色值")
            values["tint"]=tint.lower()
        result[section]=values
    return result


class WoodFrame:
    def __init__(self, specs, width):
        self.origin=[];self.axis=[];self.width=[];self.length=[];self.phase=[];self.age=[]
        for spec in specs:
            axis=np.asarray(spec["axis"],float);origin=np.asarray(spec["originMm"],float)
            w=float(spec.get("widthMm",width));length=float(spec.get("lengthMm",w))
            phase=np.asarray(spec.get("phase",[0,0]),float);age=float(spec.get("weather",.2))
            require(origin.shape==(3,) and axis.shape==(3,) and phase.shape==(2,) and
                    np.isfinite([*origin,*axis,*phase,w,length,age]).all() and
                    np.linalg.norm(axis)>1e-9 and min(w,length)>0 and 0<=age<=1,"Invalid timber frame or scale")
            self.axis.append(axis/np.linalg.norm(axis));self.origin.append(origin);self.width.append(w)
            self.length.append(length);self.phase.append(phase);self.age.append(age)
        for name in ("origin","axis","width","length","phase","age"):
            setattr(self,name,np.asarray(getattr(self,name)))

    def coordinates(self,p,ids):
        loc=p-self.origin[ids];axis=self.axis[ids]
        along=(loc*axis).sum(1);radial=loc-along[:,None]*axis
        warp=2.1*np.sin(along/94+radial[:,0]/112)+1.3*np.sin(loc[:,2]/79+along/171)
        radius=np.sqrt((radial*radial).sum(1)+.01)+warp
        u=radius/self.width[ids]+self.phase[ids,0]
        v=along/self.length[ids]+self.phase[ids,1]
        return along,radius,u,v


def _scalar(source,role):
    with Image.open(BytesIO(source["maps"][role])) as im:
        if role=="coverage" and source.get("coverageFrom")=="alpha":
            return np.asarray(im.getchannel("A"),np.float32)/255.
        if im.mode.startswith("I"):
            a=np.asarray(im,np.float32)/65535.
        else:
            a=np.asarray(im.convert("L"),np.float32)/255.
        return 1-a if role=="coverage" and source.get("coverageFrom")=="inverted" else a


def _image(image,u,v):
    h,w=image.shape[:2]
    xy=np.array([v*(h-1),u*(w-1)])
    if image.ndim==2:return map_coordinates(image,xy,order=1,mode="mirror",prefilter=False)
    return np.stack([map_coordinates(image[:,:,i],xy,order=1,mode="mirror",prefilter=False) for i in range(3)],axis=1)


class LayeredWood(WoodFrame):
    def __init__(self,mesh,recipe,specs):
        self.params=settings(recipe["pbrLayers"])
        self.maps={}
        def source(name,role):
            src=mesh.records.get(name,{}).get("value")
            require(isinstance(src,dict) and role in src.get("maps",{}),f"图源 {name} 缺少 {role} 通道")
            return src
        width=250.
        if recipe.get("source"):
            src=source(recipe["source"],"albedo")
            width=src["widthMm"]
            with Image.open(BytesIO(src["maps"]["albedo"])) as im:
                self.maps["color"]=decode(np.asarray(im.convert("RGB"),np.float32)/255.)
        super().__init__(specs,width)
        for (layer,key),role in MAP_ROLES.items():
            name=self.params[layer].get(key)
            if name:self.maps[layer,key]=_scalar(source(name,role),role)
        self.tint=decode(np.array(ImageColor.getrgb(self.params["color"]["tint"]))/255.)
        self.across=np.cross(self.axis,np.eye(3)[np.argmin(np.abs(self.axis),axis=1)])
        self.across/=np.linalg.norm(self.across,axis=1)[:,None]
        self.cross=np.cross(self.axis,self.across)

    def local(self,p,ids):
        loc=p-self.origin[ids]
        return tuple((loc*axis[ids]).sum(1) for axis in (self.axis,self.across,self.cross))

    def pigment(self,u,v,ids):
        cfg=self.params["color"]
        if "color" in self.maps:
            linear=_image(self.maps["color"],u,v)
            linear=.18*(np.maximum(linear,.00001)/.18)**cfg["contrast"]
            return np.clip(linear*self.tint,0,1)
        seed=cfg["seed"]
        x=v*self.length[ids];y=u*self.width[ids]
        broad=noise(x/147,y/48,seed*.73)-.5
        band=y+12*broad+4.6*np.sin(x/124+y/89+seed)+2.4*(noise(x/53,y/14,seed+.37)-.5)
        heart=np.zeros(len(x))
        for a,b,slant,half,cross in ((.188,.75,.16,12.2,3.8),(.304,.935,-.21,7.4,2.5),(.735,.585,-.12,15.6,4.1)):
            dx=x-(a+.015*np.sin(seed+a))*self.length[ids]
            dy=y-(b+.008*np.cos(seed+b))*self.width[ids]-slant*dx
            bent=dy-.17*cross*np.sin(dx/(.7*half))-.28*cross*np.exp(-((dx+.43*half)/(.62*half))**2)
            q=np.hypot(dx/half,bent/cross)*(1+.22*(noise(dx/6,bent/2.7,seed)-.5))
            band-=3.6*cross*np.tanh(bent/(1.4*cross))*np.exp(-((dx/(3.8*half))**2+(bent/(5.8*cross))**2))
            core=np.clip((1.06-q)/.42,0,1)
            dark_fibers=noise(dx/3.7,bent/.83,seed+4)
            split=np.exp(-((bent-.11*dx-.45)/.66)**2-(dx/(.72*half))**2)
            heart+=core*(.20+.26*dark_fibers+.18*split)+.065*np.exp(-((q-1.15)/.19)**2)
        phase=band/cfg["ringMm"]+.64*np.sin(band/13)+.85*np.sin(band/40)
        late=np.exp(-(np.sin(np.pi*phase)/.31)**2)
        fibers=noise(x/5.2,band/.69,seed+1)-.5
        streak=noise(x/28,band/2.9,seed+2)-.5
        flecks=np.clip((.41-noise(x/2.9,band/.54,seed+7))/.32,0,1)**2
        delta=(.135*broad+.11*fibers+.118*streak-.092*flecks-late*(.028+.10*noise(x/83,band/22,seed))-heart)
        srgb=np.array([.81,.655,.487])+cfg["contrast"]*delta[:,None]*[.86,.77,.59]
        return decode(srgb.clip(0,1))*self.tint

    def height(self,p,ids):
        cfg=self.params["pores"]
        if cfg["depthMm"]==0:return np.zeros(len(p))
        if ("pores","map") in self.maps:
            _,_,u,v=self.coordinates(p,ids)
            return (_image(self.maps["pores","map"],u,v)-.5)*cfg["depthMm"]
        s,a,b=self.local(p,ids)
        seed=cfg["seed"]
        w=cfg["widthMm"];length=cfg["lengthMm"]
        # Elongated vessels in a 3D billet. Circumferential position survives on end grain.
        t=s/length
        bend=.34*np.sin(s/39.+a/57.+seed)
        pore=noise(t+seed,a/w+bend,b/w+.21*np.sin(s/51.+seed))
        lumen=np.clip((.58-pore)/.40,0,1)
        ridge=noise(t*.62+seed+7,a/w*.52,b/w*.52)-.5
        return cfg["depthMm"]*(.25*ridge-lumen*lumen*(3-2*lumen))

    def _roughness(self,layer,s,a,b,u,v):
        cfg=self.params[layer]
        if (layer,"map") in self.maps:
            return _image(self.maps[layer,"map"],u,v)
        k=cfg["scaleMm"];seed=cfg["seed"]
        broad=noise(s/(5.1*k)+seed,a/(1.7*k),b/(1.7*k))
        marks=noise(s/(1.45*k)+seed+9,a/(.24*k),b/(.24*k))
        return np.clip(cfg["roughness"]+cfg["variation"]*(1.32*broad+.68*marks-1),0,1)

    def evaluate(self,p,ids):
        s,_,u,v=self.coordinates(p,ids)
        _,a,b=self.local(p,ids)
        color=self.pigment(u,v,ids)
        # Weather is a pigment treatment, isolated from the pore and finish controls.
        age=self.age[ids,None]
        color=color*(1-.22*age)+.22*age*(color@[.2126,.7152,.0722])[:,None]
        rough=self._roughness("surface",s,a,b,u,v)
        coat_r=self._roughness("coat",s,a,b,u,v)
        coverage=np.full(len(p),self.params["coat"]["amount"])
        if ("coat","coverage") in self.maps:coverage*=_image(self.maps["coat","coverage"],u,v)
        return color,rough,self.height(p,ids),np.stack((coverage,coat_r),axis=1)


class WoodEdgeFilter:
    """Use one physical line filter on both sides of a continuous but separately packed edge."""
    def __init__(self,points,uv,size,islands,neighbors,materials):
        self.start=points
        edges=np.roll(points,-1,axis=1)-points
        self.length=np.linalg.norm(edges,axis=2)
        self.direction=edges/self.length[:,:,None]
        tex=uv*size
        sides=np.roll(tex,-1,axis=1)-tex
        tex_length=np.linalg.norm(sides,axis=2)
        area=np.linalg.norm(np.cross(edges[:,0],-edges[:,2]),axis=1)
        area_uv=abs(sides[:,0,0]*sides[:,2,1]-sides[:,0,1]*sides[:,2,0])
        self.across_mm=(area[:,None]/self.length)/(area_uv[:,None]/tex_length)
        self.along_mm=self.length/tex_length
        self.neighbors=neighbors
        self.materials=materials
        self.centers=points.mean(1)
        self.cut=(neighbors>=0)&(materials[neighbors]>=0)&(islands[:,None]!=islands[neighbors])
        # Both islands use the coarser tangential sampling distance.
        row,side=np.nonzero(self.cut)
        adj=neighbors[row,side]
        for rev in range(3):
            same=neighbors[adj,rev]==row
            r,s=row[same],side[same]
            self.along_mm[r,s]=np.maximum(self.along_mm[r,s],self.along_mm[adj[same],rev])

    def apply(self,p,rows,layout,field,color,rough,film):
        best=np.full(len(rows),1.5)
        chosen=np.full(len(rows),-1,dtype=np.int8)
        for side in range(3):
            keep=np.flatnonzero(self.cut[rows,side])
            if not len(keep):continue
            r=rows[keep]
            line=self.direction[r,side];delta=p[keep]-self.start[r,side]
            t=np.clip((delta*line).sum(1),0,self.length[r,side])
            distance=np.linalg.norm(delta-t[:,None]*line,axis=1)/self.across_mm[r,side]
            closer=distance<best[keep]
            chosen[keep[closer]]=side;best[keep[closer]]=distance[closer]
        i=np.flatnonzero(chosen>=0)
        if not len(i):return
        row,side=rows[i],chosen[i]
        line=self.direction[row,side];start=self.start[row,side]
        t=np.clip(((p[i]-start)*line).sum(1),0,self.length[row,side])
        foot=start+line*t[:,None]
        adj=self.neighbors[row,side]
        def stock(r):
            inside=foot+(self.centers[r]-foot)*1e-6
            return layout.resolve(inside,self.materials[r])
        ids=stock(row);same=ids==stock(adj)
        if not same.any():return
        i=i[same];foot=foot[same];ids=ids[same]
        offset=line[same]*(.25*self.along_mm[row[same],side[same]])[:,None]
        c1,r1,_,f1=field.evaluate(foot-offset,ids)
        c2,r2,_,f2=field.evaluate(foot+offset,ids)
        w=np.clip((1.5-best[i])/.78,0,1)
        color[i]+=w[:,None]*((c1+c2)*.5-color[i])
        rough[i]+=w*((r1+r2)*.5-rough[i])
        film[i]+=w[:,None]*((f1+f2)*.5-film[i])
