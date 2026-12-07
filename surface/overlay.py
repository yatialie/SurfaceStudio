"""Portable, physically sized sets of painted PBR decal images and planar projection."""
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile,ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

from . import asset
from .material_sample import decode
from .model import require,SurfaceError
from .texture_source import build_source,import_image


FILES={"albedo":"BaseColor.png","coverage":"Opacity.png","roughness":"Roughness.png",
       "height":"Height16.png","normal":"NormalGL.png","metallic":"Metallic.png","occlusion":"AmbientOcclusion.png",
       "clearcoat":"Clearcoat.png","coatRoughness":"ClearcoatRoughness.png"}


def limits(source):
    info=source.get("provenance",{})
    span=info.get("heightRangeMm") if isinstance(info,dict) else None
    if "height" in source["maps"]:
        v=np.asarray(span,dtype=float)
        require(v.shape==(2,) and np.isfinite(v).all() and v[0]<=0<=v[1] and v[0]<v[1],
                "高度图需要声明黑、白对应的毫米值，范围须包含零")
        return v
    return np.zeros(2)


def dimensions(source):
    w=source["widthMm"]
    return [w,w*source["size"][1]/source["size"][0]]


def folder_source(path,width_mm=None,height_range=None):
    root=Path(path)
    files={k:import_image(root/n) for k,n in FILES.items() if (root/n).is_file()}
    require(files,"文件夹中没有标准名称的 PBR 贴图")
    meta=json.loads((root/"overlay.json").read_text("utf-8-sig")) if (root/"overlay.json").is_file() else {}
    if width_mm is None:width_mm=meta.get("widthMm")
    require(type(width_mm) in (int,float) and width_mm>0,"请提供 PNG 素材的物理宽度")
    original=meta.get("provenance")
    info=dict(original) if isinstance(original,dict) else {"origin":"imported-overlay"}
    if height_range is not None:info["heightRangeMm"]=height_range
    src=build_source(files,width_mm,info,meta.get("coverageFrom","luminance"))
    limits(src)
    return src


def save_package(source,path):
    limits(source)
    meta={"format":"surface-overlay/1","widthMm":source["widthMm"],"size":source["size"],
          "coverageFrom":source["coverageFrom"],"provenance":source["provenance"],"hashes":source["mapHashes"]}
    path=Path(path)
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix=".overlay.tmp");os.close(fd)
    try:
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=1) as z:
            z.writestr("overlay.json",asset.canonical(meta))
            for k,v in source["maps"].items():z.writestr(FILES[k],v)
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)


def _read_package(path):
    with ZipFile(path) as z:
        names=z.namelist()
        require(len(names)==len(set(names)) and set(names)<={*FILES.values(),"overlay.json"} and "overlay.json" in names,
                "无效的贴图层素材包")
        require(all(i.file_size<=270*1024**2 for i in z.infolist()) and z.getinfo("overlay.json").file_size<1024**2,
                "贴图层文件超过单图上限")
        meta=json.loads(z.read("overlay.json"))
        require(meta.get("format")=="surface-overlay/1","未知的贴图层版本")
        maps={k:z.read(n) for k,n in FILES.items() if n in names}
    src=build_source(maps,meta["widthMm"],meta["provenance"],meta["coverageFrom"])
    require(src["size"]==meta["size"] and src["mapHashes"]==meta["hashes"],"贴图层内容与包内校验值不同")
    limits(src)
    return src


def load_package(path):
    try:return _read_package(path)
    except (BadZipFile,KeyError,TypeError,UnicodeError,json.JSONDecodeError) as exc:
        raise SurfaceError("不是有效的 PBR 贴图层素材包") from exc


def placement(spec):
    require(isinstance(spec,dict) and not set(spec)-{"originMm","uAxis","vAxis","sizeMm","depthMm"},"投射参数无效")
    def vec(k,n):
        a=np.asarray(spec.get(k),float)
        require(a.shape==(n,) and np.isfinite(a).all(),f"{k} 的维度或数值无效")
        return a
    u=vec("uAxis",3);v=vec("vAxis",3)
    require(np.linalg.norm(u)>1e-8 and np.linalg.norm(v)>1e-8,"投射的横轴、纵轴需要方向")
    if abs(np.linalg.norm(u)-1)>1e-13:u=u/np.linalg.norm(u)
    if abs(np.linalg.norm(v)-1)>1e-13:v=v/np.linalg.norm(v)
    require(abs(u@v)<.01,"投射的横轴与纵轴应当垂直")
    if abs(v@u)>1e-13:
        v=v-(v@u)*u;v/=np.linalg.norm(v)
    out=dict(originMm=vec("originMm",3).tolist(),uAxis=u.tolist(),vAxis=v.tolist())
    if "sizeMm" in spec:
        ext=vec("sizeMm",2);require((ext>0).all(),"实物覆盖宽高必须大于零");out["sizeMm"]=ext.tolist()
    depth=spec.get("depthMm",4.)
    require(type(depth) in (int,float) and np.isfinite(depth) and depth>0,"投射厚度必须大于零")
    out["depthMm"]=float(depth)
    return out


def bitmap_layer(targets,source,placements,*,opacity=1.,blend="normal",height_gain=1.,enabled=True):
    from .weathering import layer
    return layer("bitmap",targets,"surface",[],source,"#ffffff",opacity,1.,1.,0.,.5,-1,0.,0,
                 mapping="decal",projectors=placements,blend=blend,height_gain=height_gain,enabled=enabled,protect_print=False)


def _data(im):
    if im.mode.startswith("I"):return np.asarray(im,np.float32)/65535.
    return np.asarray(im.convert("L"),np.float32)/255.


def _bilinear(image,coords):
    h,w=image.shape[:2]
    xy=np.clip(coords*np.array([w,h],np.float32)-.5,[0,0],[w-1,h-1])
    lo=np.floor(xy).astype(np.intp);frac=(xy-lo).astype("f4")
    x,y=lo.T;u,v=frac.T[:, :,None]
    j=np.minimum(x+1,w-1);k=np.minimum(y+1,h-1)
    return (1-v)*((1-u)*image[y,x]+u*image[y,j])+v*((1-u)*image[k,x]+u*image[k,j])


class BitmapSource:
    """Premultiplied linear data are filtered before separating coverage from material values."""
    def __init__(self,source):
        self.size=dimensions(source)
        self.pixels=np.array(source["size"])
        lo,hi=limits(source)
        maps=source["maps"]
        require(set(maps)-{"coverage"},"该素材只有遮罩，需要至少一个颜色、粗糙度、高度或其他材质通道")
        coverage=np.ones(tuple(reversed(source["size"])),np.float32)
        if "coverage" in maps:
            with Image.open(BytesIO(maps["coverage"])) as im:
                mode=source["coverageFrom"]
                coverage=_data(im.getchannel("A") if mode=="alpha" else im)
                if mode=="inverted":coverage=1-coverage
        elif "albedo" in maps:
            with Image.open(BytesIO(maps["albedo"])) as im:
                if "A" in im.getbands():coverage=_data(im.getchannel("A"))
        fields=[coverage[:,:,None]];offset=1;self.slices={}
        for key,data in maps.items():
            if key=="coverage" or (key=="normal" and "height" in maps):continue
            with Image.open(BytesIO(data)) as im:
                if key in ("normal","albedo"):
                    a=np.asarray(im.convert("RGB"),np.float32)/255.
                    if key=="albedo":a=decode(a)
                    else:
                        a=a*2.-1.;a=a[:,:,:2]/np.maximum(.1,a[:,:,2:])
                else:a=_data(im)[:,:,None]
                if key=="height":a=lo+(hi-lo)*a
                self.slices[key]=slice(offset,offset+a.shape[2]);offset+=a.shape[2]
                fields.append(a*coverage[:,:,None])
        im=np.concatenate(fields,axis=2);self.chain=[im]
        while max(im.shape[:2])>1:
            h,w=im.shape[:2]
            padded=np.pad(im,((0,h%2),(0,w%2),(0,0)),mode="edge")
            im=(padded[::2,::2]+padded[1::2,::2]+padded[::2,1::2]+padded[1::2,1::2])*.25
            self.chain.append(im)

    def sample(self,uv,lod):
        lod=np.clip(lod,0,len(self.chain)-1)
        low=lod.astype(np.intp);values=np.empty((len(uv),self.chain[0].shape[2]),"f4")
        for i in np.unique(low):
            keep=low==i;a=_bilinear(self.chain[i],uv[keep])
            if i+1<len(self.chain):
                a+=(lod[keep]-i)[:,None]*(_bilinear(self.chain[i+1],uv[keep])-a)
            values[keep]=a
        return values


class Decal:
    def __init__(self,source,spec,geo,jac):
        self.source=source;self.planes=[]
        for p in spec["projectors"]:
            u,v=np.array([p["uAxis"],p["vAxis"]])@geo.axes
            extent=np.array(p.get("sizeMm",source.size))
            projection=np.stack((u,v),axis=1)/extent
            origin=(np.array(p["originMm"])-geo.reference_mm)@geo.axes-geo.center
            derivative=jac@projection*source.pixels
            largest=np.linalg.svd(derivative,compute_uv=False)[:,0]
            self.planes.append((origin,projection,np.cross(v,u),p["depthMm"],np.log2(np.maximum(1.,largest)),u,v))

    def evaluate(self,points,normals,rows):
        fields=self.source.slices
        values=np.zeros((len(points),self.source.chain[0].shape[2]),"f4")
        normal=np.zeros((len(points),3),"f4") if "normal" in fields else None
        for origin,matrix,out,depth,lod,u,v in self.planes:
            d=points-origin
            coords=d@matrix+.5
            visible=(abs(d@out)<=depth)&((normals@out)>.12)&(coords>=0).all(1)&(coords<=1).all(1)
            idx=np.flatnonzero(visible)
            if not len(idx):continue
            data=self.source.sample(coords[idx],lod[rows[idx]])
            # Multiple faces of one folded stamp share one physical effect.
            top=data[:,0]>values[idx,0]
            take=idx[top];values[take]=data[top]
            if normal is not None:
                slope=data[top,fields["normal"]]/np.maximum(data[top,0:1],1e-8)
                vec=slope[:,0,None]*u-slope[:,1,None]*v
                normal[take]=vec-normals[take]*(vec*normals[take]).sum(1)[:,None]
        alpha=values[:,0]
        data={}
        for k,s in fields.items():
            if k=="normal":data[k]=normal;continue
            a=values[:,s]/np.maximum(alpha[:,None],1e-8)
            data[k]=a if a.shape[1]>1 else a[:,0]
        return alpha,data
