"""Portable, metrically calibrated input rasters for the material compositor."""
from io import BytesIO
import hashlib

import numpy as np
from PIL import Image

from .model import require


CHANNELS={"albedo","coverage","roughness","height","metallic","normal","occlusion","clearcoat","coatRoughness"}


def build_source(maps,scale_mm,provenance,coverage_from="luminance"):
    require(0<scale_mm<=10000 and bool(maps) and set(maps)<=CHANNELS,"Invalid texture source roles or physical size")
    require(coverage_from in ("luminance","inverted","alpha"),"Unknown coverage interpretation")
    size=None;classes={};hashes={};ranges={}
    for channel,raw in maps.items():
        with Image.open(BytesIO(raw)) as image:
            require(image.format=="PNG" and 8<=min(image.size)<=max(image.size)<=8192,"Expected an 8–8192 pixel PNG")
            require(size is None or size==image.size,"Aligned PBR source maps must have the same dimensions")
            size=image.size
            if channel=="coverage" and coverage_from=="alpha":
                require("A" in image.getbands() and image.getchannel("A").getextrema()[0]<255,"This source has no varying alpha")
            classes[channel]="sRGB" if channel=="albedo" else "linear"
            if channel=="coverage":
                img=image.getchannel("A") if coverage_from=="alpha" else image.convert("L")
                v=np.asarray(img.resize((min(image.width,256),min(image.height,256)),Image.Resampling.BOX),float)/255
                if coverage_from=="inverted":v=1-v
                ranges[channel]={"p50":float(np.quantile(v,.5)),"p95":float(np.quantile(v,.95)),"p99":float(np.quantile(v,.99))}
        hashes[channel]=hashlib.sha256(raw).hexdigest()
    return {"kind":"texture-source/1","widthMm":float(scale_mm),"size":list(size),"coverageFrom":coverage_from,
            "maps":dict(maps),"mapHashes":hashes,"colorSpaces":classes,"channelStats":ranges,"provenance":provenance}


def source_summary(value):
    return {k:v for k,v in value.items() if k!="maps"}


def import_image(path):
    from pathlib import Path
    raw=Path(path).read_bytes()
    with Image.open(BytesIO(raw)) as im:
        if im.format=="PNG":return raw
        b=BytesIO();im.save(b,"PNG");return b.getvalue()


def generation_brief(brief,role):
    require(role in ("albedo","coverage") and isinstance(brief,str) and 3<=len(brief.strip())<=6000,"Invalid image-generation brief")
    if role=="coverage":
        constraint=("Output a square flat grayscale material mask, white where the surface condition is present, black where clean, "
                    "with intermediate thin deposits and broken edges. Keep significant clean black space. No transparent background.")
    else:
        constraint=("Output one square edge-to-edge photorealistic unlit material swatch. Cross-polarized, even illumination, "
                    "no cast shadows, no baked highlights. Preserve natural multiscale color variation. Aim for a visually tileable surface.")
    return constraint+" No lettering, objects, frames, labels, logos or grid of maps. Material direction: "+brief.strip()


class TextureTile:
    def __init__(self,record):
        self.maps={}
        self.scale=record["widthMm"]
        for key,raw in record["maps"].items():
            with Image.open(BytesIO(raw)) as im:
                if key in ("albedo","normal"):
                    image=np.asarray(im.convert("RGB"),dtype=np.float32)/255
                else:
                    mode=record["coverageFrom"] if key=="coverage" else "luminance"
                    if mode=="alpha":image=np.asarray(im.getchannel("A"),dtype=np.float32)/255
                    elif im.mode=="I;16" or im.mode=="I":image=np.asarray(im,dtype=np.float32)/65535
                    else:image=np.asarray(im.convert("L"),dtype=np.float32)/255
                    if mode=="inverted":image=1-image
                self.maps[key]=image
        self.mean={k:np.mean(v,axis=(0,1)) for k,v in self.maps.items()}

    def lookup(self,key,uv):
        """Mirrored repeat gives a continuous value through a tile boundary."""
        img=self.maps[key];h,w=img.shape[:2]
        t=(1-np.abs(np.remainder(uv,2)-1))*[w-1,h-1]
        lo=np.floor(t).astype(int);x,y=lo.T;u,v=(t-lo).T;xn=np.minimum(x+1,w-1);yn=np.minimum(y+1,h-1)
        if img.ndim==3:u=u[:,None];v=v[:,None]
        return (1-v)*((1-u)*img[y,x]+u*img[y,xn])+v*((1-u)*img[yn,x]+u*img[yn,xn])

    def sample(self,points,normals,period,seed,which):
        weights=np.abs(normals)**4;weights/=np.maximum(weights.sum(1,keepdims=True),1e-12)
        out={key:np.zeros((len(points),3) if key in ("albedo","normal") else len(points)) for key in which}
        # UV and phase live in the object's material frame, independently of the packed UV.
        for axis,(s,t) in enumerate(((2,1),(0,2),(0,1))):
            use=weights[:,axis]>.00001
            if not use.any():continue
            uv=points[use][:,[s,t]]/period+np.array([.173,.317])*seed
            uv[:,1]*=self.maps[next(iter(self.maps))].shape[1]/self.maps[next(iter(self.maps))].shape[0]
            for key in which:
                val=self.lookup(key,uv);w=weights[use,axis]
                if key=="normal":
                    vec=val*2-1;delta=np.zeros_like(vec)
                    mirror=np.where(np.remainder(uv,2)<1,1.,-1.)
                    delta[:,s]=mirror[:,0]*vec[:,0]/np.maximum(vec[:,2],.10)
                    delta[:,t]=-mirror[:,1]*vec[:,1]/np.maximum(vec[:,2],.10)
                    val=delta
                out[key][use]+=val*(w[:,None] if val.ndim==2 else w)
        if "normal" in out:out["normal"]-=normals*(normals*out["normal"]).sum(1)[:,None]
        return out
