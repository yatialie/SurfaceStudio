"""Image-scale sediment components and finite object-space cloth strokes."""
from copy import copy

import numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter

from .model import require
from .sections import direction


def ease(x):
    t=np.clip(x,0,1)
    return t*t*(3-2*t)


def clustered_grains(concentration,signed,pixel,rim,grain,seed):
    """Scatter loose specks and small clusters with more capture near the drying front."""
    rng=np.random.Generator(np.random.PCG64(seed))
    shape=np.array(signed.shape);pitch=max(1.7,2.05*grain/pixel)
    count=max(1,round(signed.size/pitch**2))
    output=np.zeros(signed.shape,np.float32)
    # Separate physical sizes allow a distance field per group instead of one kernel per grain.
    for fraction,radius,strength in ((.58,.20,.68),(.32,.35,.84),(.10,.57,1.)):
        sites=np.zeros(signed.shape,bool)
        clusters=max(1,round(count*fraction/5))
        for start in range(0,clusters,16384):
            n=min(16384,clusters-start)
            centers=rng.random((n,1,2))*shape
            points=centers+rng.normal(size=(n,5,2))*max(1.,grain/pixel*1.7)
            points[:,0]=rng.random((n,2))*shape
            indices=np.floor(points.reshape(-1,2)).astype(int)
            y,x=indices[((indices>=0)&(indices<shape)).all(axis=1)].T
            distance=signed[y,x]
            chance=.10+.44*concentration[y,x]+.40*np.exp(-((distance-.6*rim)/(1.8*rim))**2)
            take=(distance>-.4*rim)&(rng.random(len(y))<chance)
            sites[y[take],x[take]]=True
        if sites.any():
            dist=distance_transform_edt(~sites)*pixel
            signal=strength*ease(.5+(radius*grain-dist)/max(pixel,grain*.32))
            np.maximum(output,signal,out=output)
    return output*ease(.65+signed/(rim*1.4))


def sediment_tile(tile,spec,levels):
    require(tile is not None and "coverage" in tile.maps,"Sediment components need a registered coverage image")
    raw=tile.maps["coverage"];pixel=spec["periodMm"]/raw.shape[1]
    rim=spec["rimMm"];grain=spec["grainMm"];phase=spec["sediment"]
    concentration=np.clip((raw-levels[0])/(levels[1]-levels[0]),0,1)
    # Close fine interruptions optically at the declared physical meniscus scale.
    blurred=gaussian_filter(concentration,max(.5,rim*.48/pixel),mode="nearest")
    wet=blurred>.115
    require(wet.any() and not wet.all(),"A drying source needs both wet and clear areas")
    signed=(distance_transform_edt(wet)-distance_transform_edt(~wet))*pixel
    if phase=="film":
        value=ease(.5+signed/(rim*3))*(.20+.38*blurred+.19*concentration)
    elif phase=="rim":
        value=np.exp(-((signed-.22*rim)/(rim*.72))**2)*(.40+.60*np.sqrt(concentration))
    elif spec.get("grainLayout")=="clustered":
        value=clustered_grains(blurred,signed,pixel,rim,grain,spec["seed"])
    else:
        # Keep the full source resolution while bounding the temporary grain fields.
        pitch=grain*2.35;x=np.arange(raw.shape[1],dtype=float)[None,:]*pixel
        i=np.floor(x/pitch);value=np.empty(raw.shape,np.float32)
        def draw(j,k):
            n=np.sin(i*127.1+j*311.7+(spec["seed"]+k)*23.17)*43758.5453
            return n-np.floor(n)
        for start in range(0,len(raw),128):
            end=min(len(raw),start+128);rows=slice(start,end)
            y=np.arange(start,end,dtype=float)[:,None]*pixel;j=np.floor(y/pitch)
            dx=x/pitch-i-(.25+.50*draw(j,1));dy=y/pitch-j-(.25+.50*draw(j,2))
            radius=grain*(.24+.32*draw(j,3))
            flecks=ease(.5+(radius-np.hypot(dx,dy)*pitch)/max(pixel,.16*grain))
            value[rows]=flecks*(draw(j,4)<(.13+.76*blurred[rows]))*ease(.65+signed[rows]/(rim*1.4))
    result=copy(tile);result.maps={**tile.maps,"coverage":value.astype(np.float32)}
    return result


class WipePath:
    def __init__(self,spec,geo,faces):
        self.v=spec;n=direction(spec["wipeNormal"])@geo.axes;u=direction(spec["wipeUp"])@geo.axes
        self.n=n;self.up=direction(u-n*(u@n));right=direction(np.cross(self.up,n))
        self.basis=np.stack((right,self.up),axis=1)
        footprint=geo.tri[faces]@self.basis;lo=footprint.min(axis=(0,1));size=np.ptp(footprint,axis=(0,1))
        require(size.min()>1e-8,"Wipe projection has no usable footprint")
        self.path=lo+np.asarray(spec["wipePath"])*size
        self.lengths=np.linalg.norm(np.diff(self.path,axis=0),axis=1)
        require(self.lengths.min()>1e-7,"Wipe anchors must be distinct on the selected surface")

    def mask(self,points,normals,ink):
        from .prop_material import noise
        v=self.v;xy=points@self.basis;dmin=np.full(len(xy),np.inf)
        lateral=np.zeros(len(xy));along=lateral.copy();offset=0.
        for a,b,length in zip(self.path,self.path[1:],self.lengths):
            t=(b-a)/length;q=xy-a;s=np.clip(q@t,0,length);delta=q-s[:,None]*t
            dist=np.linalg.norm(delta,axis=1);take=dist<dmin
            lateral[take]=(q@[-t[1],t[0]])[take];along[take]=offset+s[take];dmin[take]=dist[take]
            offset+=length
        radius=v["lineWidthMm"]*.5;seed=v["seed"]
        p=along/radius;cross=lateral/radius
        pressure=noise(p*.75,cross*2,seed*.21)
        edge=radius*(.84+.25*pressure)
        cover=ease((edge-dmin)/max(.05,radius*.33))
        fibers=noise(p*.38,cross*radius/v["fiberMm"],seed*.33)
        alpha=v["opacity"]*cover*(.45+.55*ease((fibers-.15)/.7))*ease(((normals@self.n)-.70)/.25)
        if v["protectPrint"]:alpha*=1-ink
        return np.clip(alpha,0,1)
