"""Non-destructive PBR layer stack, evaluated at original 3D surface addresses."""
from io import BytesIO
import hashlib

import numpy as np
from PIL import Image,ImageColor
from scipy.ndimage import distance_transform_edt

from . import asset
from .material import png
from .material_fields import AmbientField,GeometryFields
from .model import require
from .prop_material import atlas_samples,noise
from .texture_source import TextureTile
from .cleaning import sediment_tile,WipePath


EFFECTS=("finish","stain","mineral","oil","chip","scratch","polish","wipe","bitmap")
DISTRIBUTIONS=("surface","convex","recess","cavity","beneath","near")


def layer_args(v):
    return {"effect":v["effect"],"targets":v["targets"],"distribution":v["distribution"],"refs":v["references"],
            "source":v["source"],"color":v["color"],"opacity":v["opacity"],"coverage":v["coverage"],
            "period":v["periodMm"],"radius":v["radiusMm"],"roughness":v["roughness"],"metallic":v["metallic"],
            "relief":v["reliefMm"],"seed":v["seed"],"finishes":v["finishes"],"exclude":v["exclude"],
            "protect_print":v["protectPrint"],"enabled":v["enabled"],"levels":v["levels"],"width_mm":v["lineWidthMm"],
            "mapping":v.get("mapping","triplanar"),"mask_from":v.get("maskFrom"),"edge_hardness":v.get("edgeHardness",0.),
            "sediment":v.get("sediment"),"rim_mm":v.get("rimMm",.65),"grain_mm":v.get("grainMm",.38),
            "grain_layout":v.get("grainLayout"),
            "wipe_path":v.get("wipePath"),"removes":v.get("removes"),"wipe_normal":v.get("wipeNormal"),
            "wipe_up":v.get("wipeUp"),"sheen":v.get("sheen",.18),"fiber_mm":v.get("fiberMm",1.2),
            **({"projectors":v["projectors"],"blend":v["blend"],"height_gain":v["heightGain"]} if v["effect"]=="bitmap" else {})}


def layer(effect,targets,distribution,refs,source,color,opacity,coverage,period,radius,roughness,metallic,relief,seed,
          *,finishes=(),exclude=(),protect_print=True,enabled=True,levels=None,width_mm=None,mapping="triplanar",mask_from=None,edge_hardness=0.,
          sediment=None,rim_mm=.65,grain_mm=.38,grain_layout=None,wipe_path=None,removes=None,wipe_normal=None,wipe_up=None,sheen=.18,fiber_mm=1.2,
          projectors=None,blend="normal",height_gain=1.):
    require(effect in EFFECTS and distribution in DISTRIBUTIONS,"Unknown material effect or distribution")
    for labels in (targets,refs,finishes,exclude):
        require(isinstance(labels,(list,tuple)) and all(isinstance(k,str) and k for k in labels),"Invalid region or finish names")
    require(targets and isinstance(color,str) and len(ImageColor.getrgb(color))==3,"Select a surface and a color")
    numbers=[opacity,coverage,period,radius,roughness,metallic,relief]
    require(np.isfinite(numbers).all() and 0<=opacity<=1 and 0<=coverage<=1 and period>0 and radius>=0 and
            0<=roughness<=1 and (metallic==-1 or 0<=metallic<=1) and abs(relief)<=min(8,period/2),"Invalid physical layer parameters")
    require(distribution in ("surface","cavity") or radius>0,"This placement needs a positive geometric influence radius in mm")
    require(type(seed) is int and 0<=seed<2**31,"Choose a non-negative 31-bit procedural seed")
    require(distribution not in ("beneath","near") or refs,"Reference parts are required for this placement")
    require(effect!="finish" or source,"A finish-texture layer needs an image source")
    require(levels is None or (len(levels)==2 and 0<=levels[0]<levels[1]<=1),"Mask levels must be [black,white] in [0,1]")
    width=min(period,max(.015,period*.012)) if width_mm is None else float(width_mm)
    require(np.isfinite(width) and 0<width<=period and (effect!="scratch" or width>=.015),"Invalid scratch or line width in mm")
    require(mapping in ("triplanar","stamp","decal") and (mapping!="stamp" or (source and distribution=="beneath"))
            and (mapping=="decal")== (effect=="bitmap"),"Invalid texture projection")
    require(mask_from is None or isinstance(mask_from,str),"Expected the name of an earlier layer mask")
    require(0<=edge_hardness<=1,"Fracture edge hardness must be between 0 and 1")
    extra={}
    if effect=="bitmap":
        from .overlay import placement
        require(source and distribution=="surface" and isinstance(projectors,list) and 1<=len(projectors)<=64,
                "贴图层需要实际图源和投射位置")
        require(blend in ("normal","multiply") and np.isfinite(height_gain) and 0<=height_gain<=8,"无效的叠加模式或高度强度")
        extra.update(projectors=[placement(p) for p in projectors],blend=blend,heightGain=float(height_gain))
    require(grain_layout is None or (sediment=="grains" and grain_layout in ("clustered","stratified")),"Choose a supported layout on a grains layer")
    if grain_layout:extra["grainLayout"]=grain_layout
    if sediment is not None:
        require(effect in ("stain","mineral") and source and sediment in ("film","rim","grains"),"Invalid drying component")
        require(.03<=rim_mm<=period and .03<=grain_mm<=period,"Invalid physical rim or grain size")
        extra.update(sediment=sediment,rimMm=rim_mm,grainMm=grain_mm)
    if effect=="wipe":
        pts=np.asarray(wipe_path,float)
        require(pts.ndim==2 and pts.shape[1]==2 and 2<=len(pts)<=128 and np.all((pts>=0)&(pts<=1)),"Wipe path needs normalized 2D anchors")
        require(isinstance(removes,dict) and removes and all(isinstance(k,str) and k and 0<=x<=1 for k,x in removes.items()) and
                any(removes.values()),"Specify at least one positive per-layer removal fraction")
        require(np.all(np.linalg.norm(np.diff(pts,axis=0),axis=1)>0),"Consecutive wipe anchors must be distinct")
        require(all(np.asarray(v).shape==(3,) and np.isfinite(v).all() for v in (wipe_normal,wipe_up)) and
                np.linalg.norm(np.cross(wipe_normal,wipe_up))>1e-7,"Give nonparallel wipe normal and up")
        require(distribution=="surface" and not mask_from and not source and 0<=sheen<=1 and np.isfinite(fiber_mm) and fiber_mm>0,"Invalid wipe controls")
        extra.update(wipePath=pts.tolist(),removes=dict(removes),wipeNormal=list(wipe_normal),wipeUp=list(wipe_up),sheen=sheen,fiberMm=fiber_mm)
    return {"kind":"material-layer/1","effect":effect,"targets":list(targets),"distribution":distribution,
            "references":list(refs),"source":source or None,"color":color,"opacity":opacity,"coverage":coverage,
            "periodMm":period,"radiusMm":radius,"roughness":roughness,"metallic":metallic,"reliefMm":relief,
            "seed":seed,"finishes":list(finishes),"exclude":list(exclude),"protectPrint":bool(protect_print),
            "enabled":bool(enabled),"levels":levels,"lineWidthMm":width,
            **({"mapping":mapping} if mapping!="triplanar" else {}),**({"maskFrom":mask_from} if mask_from else {}),
            **({"edgeHardness":edge_hardness} if edge_hardness else {}),**extra}


def dried_deposit(template,rim_mm=.65,grain_mm=.38):
    require(template.get("effect") in ("stain","mineral") and template.get("source"),"Select a sourced deposit layer")
    opts=layer_args(template);out={}
    for phase,alpha,rough,thickness,brightness in (("film",.47,.48,.18,1.32),("rim",.91,.69,.73,.88),("grains",.95,.84,1.5,.60)):
        rgb=np.rint(np.array(ImageColor.getrgb(template["color"]))*brightness).clip(0,255).astype(int)
        change=dict(sediment=phase,rim_mm=rim_mm,grain_mm=grain_mm,opacity=opts["opacity"]*alpha,roughness=rough,
                    relief=max(.006,abs(opts["relief"]))*thickness,color="#%02x%02x%02x"%tuple(rgb))
        out[phase]=layer(**{**opts,**change,"grain_layout":"clustered" if phase=="grains" else None})
    return out


def wipe_pass(targets,removes,path,normal,up,width_mm,pressure=.92,sheen=.18,seed=0,fiber_mm=1.2,protect_print=True):
    return layer("wipe",targets,"surface",[],None,"#ffffff",pressure,1,width_mm,0,.20,-1,0,seed,
                 width_mm=width_mm,wipe_path=path,removes=removes,wipe_normal=normal,wipe_up=up,sheen=sheen,
                 fiber_mm=fiber_mm,protect_print=protect_print)


def stack_digest(mesh,base_name,names,ao,table=None):
    table=mesh.records if table is None else table
    base=table[base_name]["value"]
    require(base.get("kind") in ("prop-paint/1","prop-paint/2") and base.get("application")!="weathered","Start from an independent clean full-object PBR material")
    at=table[base["chart"]]["value"]
    require(at.get("kind") in ("surface-atlas/1","surface-atlas/2") and asset.chart_digest(at)==base["chartDigest"],"Clean atlas changed")
    require(base["bindings"]==asset.prop_binding_digest(mesh,base.get("course"),base["layers"],base.get("part"),table),
            "Clean material bindings changed; rebake the base first")
    digest=hashlib.sha256(asset.canonical([base_name,base["chartDigest"],base["bindings"],base.get("style"),names,ao]))
    bitmap=any(table[name]["value"].get("effect")=="bitmap" for name in names)
    base_keys=["albedo","metalRough","normal","mask","clearcoat"]
    if bitmap:base_keys.append("relief")
    for key in base_keys:
        if key in base:digest.update(hashlib.sha256(base[key]).digest())
    if bitmap:digest.update(asset.canonical(base.get("reliefRangeMm")))
    earlier=set()
    for name in names:
        v=table[name]["value"];require(v.get("kind")=="material-layer/1","Expected a material layer: "+name)
        require(not v.get("maskFrom") or v["maskFrom"] in earlier,"A parent mask must precede its child: "+name)
        for target in v.get("removes",{}):
            require(target in earlier and table[target]["value"].get("effect") in ("stain","mineral","oil","bitmap"),
                    "A wipe needs an earlier deposit or bitmap layer: "+target)
        earlier.add(name)
        digest.update(asset.canonical(v))
        for k in [*v["targets"],*v["exclude"],*v["references"]]:
            if k=="*" and v["effect"]=="bitmap":continue
            region=table[k]["value"];require(region.get("kind")=="surface-region/1","Expected a part face set: "+k)
            digest.update(np.ascontiguousarray(region["faces"],dtype="<u4").tobytes())
        if v["source"]:
            src=table[v["source"]]["value"];require(src.get("kind")=="texture-source/1","Expected a registered texture source")
            digest.update(asset.canonical([src["mapHashes"],src["widthMm"],src["coverageFrom"]]))
            if v["effect"]=="bitmap":digest.update(asset.canonical(src.get("provenance",{})))
    return digest.hexdigest()


def smooth(value):
    t=np.clip(value,0,1);return t*t*(3-2*t)


def hash2(i,j,seed):
    a=np.sin(i*127.1+j*311.7+seed*23.17)*43758.5453
    return a-np.floor(a)


def scuffs(points,normals,spec):
    # Independent staggered scratches on the two physical tangent axes of the dominant plane.
    period=spec["periodMm"];out=np.zeros(len(points));dominant=abs(normals).argmax(1);seed=spec["seed"]
    for axis,(a,b) in enumerate(((2,1),(0,2),(0,1))):
        use=dominant==axis
        if not use.any():continue
        x,y=(points[use][:,[a,b]]/period).T
        # Width and orientation are in object space; each segment has two smoothly terminating ends.
        theta=(seed*.71)%np.pi;c,s=np.cos(theta),np.sin(theta);x,y=x*c+y*s,-x*s+y*c
        y*=3;ix=np.floor(x);iy=np.floor(y);best=np.zeros(len(x))
        for j in (-1,0,1):
            for i in (-1,0,1):
                cx=ix+i;cy=iy+j;h=hash2(cx,cy,seed)
                dx=x-(cx+.18+.64*hash2(cx,cy,seed+3));dy=(y-(cy+.2+.6*hash2(cx,cy,seed+5)))/3
                dy-=dx*(h-.5)*.38
                length=.13+.34*hash2(cx,cy,seed+8);end=np.maximum(abs(dx)-length,0)
                d=np.sqrt(end*end+dy*dy)*period
                strength=smooth(1-d/(spec["lineWidthMm"]*.5))*(h<spec["coverage"])
                best=np.maximum(best,strength)
        out[use]=best
    return out


class Coat:
    def __init__(self,name,v,geo,table,finish,tile):
        self.name=name;self.v=v;self.tile=tile;self.color=np.array(ImageColor.getrgb(v["color"]),float)
        self.faces=np.zeros(len(geo.tri),bool)
        for k in v["targets"]:
            if k=="*" and v["effect"]=="bitmap":self.faces[:]=True
            else:self.faces[table[k]["value"]["faces"]]=True
        for k in v["exclude"]:self.faces[table[k]["value"]["faces"]]=False
        if v["finishes"]:
            require(set(v["finishes"])<=set(finish),"Unknown clean substrate finish")
            self.faces&=np.isin(finish,v["finishes"])
        require(self.faces.any(),"Material layer has no selected faces: "+name)
        refs=[np.unique(geo.mesh.triangles[table[k]["value"]["faces"]]) for k in v["references"]]
        self.centers=[(geo.xyz[ids].min(0)+geo.xyz[ids].max(0))/2 for ids in refs]
        if tile and "coverage" in tile.maps:
            cover=tile.maps["coverage"];white=max(.12,float(np.quantile(cover,.99)))
            self.levels=v["levels"] or [min(.012,white*.1),white]
        else:self.levels=v["levels"] or [0.,1.]
        if v.get("sediment"):self.tile=sediment_tile(self.tile,v,self.levels)
        self.stroke=WipePath(v,geo,self.faces) if v["effect"]=="wipe" else None
        self.removed=0.
        self.area=0.;self.strong=0.;self.support=0.;self.max_alpha=0.

    def evaluate(self,geo,faces,points,normal,ao,print_alpha):
        v=self.v;mode=v["distribution"];effect=v["effect"];period=v["periodMm"];seed=v["seed"];radius=v["radiusMm"]
        q=points/period+np.array([.17,.13,.29])*seed
        coarse=noise(*(q*1.7).T);fine=noise(*(q*11.7).T);detail=noise(*(q*37.1).T)
        fb=.55*coarse+.31*fine+.14*detail
        if mode in ("convex","recess"):
            distance=geo.edge_distance(mode,faces,points,radius)
            band=radius*(.20+1.0*fb)
            place=smooth(1-distance/band)
        elif mode=="cavity":place=smooth((1-ao)*3.0)
        elif mode in ("beneath","near"):
            place=np.zeros(len(points))
            for center in self.centers:
                delta=points-center
                if mode=="beneath":
                    d=np.linalg.norm(delta[:,[0,2]],axis=1);eligible=(delta[:,1]<0)&(normal[:,1]>.25)
                else:d=np.linalg.norm(delta,axis=1);eligible=True
                place=np.maximum(place,smooth(1-d/radius)*eligible)
        else:place=np.ones(len(points))
        if v["protectPrint"]:place*=1-print_alpha
        if v.get("mapping")=="stamp":
            centers=np.asarray(self.centers)[:,[0,2]]
            near=np.argmin(np.sum((points[:,None,[0,2]]-centers[None])**2,axis=-1),axis=1)
            delta=points[:,[0,2]]-centers[near];theta=(seed*.71+near*2.397)%(2*np.pi)
            u=(delta[:,0]*np.cos(theta)-delta[:,1]*np.sin(theta))/period+.5
            im=self.tile.maps[next(iter(self.tile.maps))]
            y=(delta[:,0]*np.sin(theta)+delta[:,1]*np.cos(theta))/period*im.shape[1]/im.shape[0]+.5
            position=np.column_stack((u,y));place*=np.all((position>=0)&(position<=1),axis=1)
            src={k:self.tile.lookup(k,np.clip(position,0,1)) for k in self.tile.maps}
            if "normal" in src:
                v3=src["normal"]*2-1;du=v3[:,0]/np.maximum(v3[:,2],.1);dv=-v3[:,1]/np.maximum(v3[:,2],.1)
                bump=np.column_stack((du*np.cos(theta)+dv*np.sin(theta),np.zeros(len(theta)),-du*np.sin(theta)+dv*np.cos(theta)))
                src["normal"]=bump-normal*(bump*normal).sum(1)[:,None]
        else:src=self.tile.sample(points,normal,period,seed,tuple(self.tile.maps)) if self.tile else {}
        if effect=="scratch":
            mask=scuffs(points,normal,v)
            if "coverage" in src:mask*=.35+.65*smooth((src["coverage"]-self.levels[0])/(self.levels[1]-self.levels[0]))
        elif v.get("sediment"):mask=src["coverage"]*v["coverage"]
        elif "coverage" in src:
            x=smooth((src["coverage"]-self.levels[0])/(self.levels[1]-self.levels[0]))
            mask=x**(1.9-1.6*v["coverage"])
        elif effect=="finish":mask=np.ones(len(points))*v["coverage"]
        else:
            # Coverage controls the percentile band in a repeatable, multi-frequency physical field.
            cutoff=.84-.61*v["coverage"]
            mask=smooth((fb-cutoff)/(.13 if effect=="chip" else .21))
            if effect=="chip":mask=smooth((mask-.15)/.6)
        envelope=np.clip(place*mask,0,1);hard=v.get("edgeHardness",0.)
        if effect=="chip" and hard:
            # Flaked paint has a comparatively abrupt fracture front, unlike a rubbed fade.
            # Retain a small soft shoulder, with independent sub-millimetre edge breakup.
            boundary=.27+.15*(detail-.5)+.06*(fine-.5)
            crisp=smooth((envelope-boundary)/(.36-.275*hard)+.5)
            envelope=(1-hard)*envelope+hard*crisp
        alpha=np.clip(envelope*v["opacity"],0,1)
        if v["coverage"]==0:alpha[:]=0
        return alpha,src,fb


def _pad(atlas,owner,images):
    size=atlas["resolution"];uv=atlas["cornerUV"].copy();uv[:,:,1]=1-uv[:,:,1];uv*=size
    order=np.argsort(atlas["island"],kind="stable");g=atlas["gutterPx"]
    for ids in np.split(order,np.cumsum(np.bincount(atlas["island"]))[:-1]):
        island=atlas["island"][ids[0]]
        x0,y0=np.maximum(0,np.floor(uv[ids].min((0,1))).astype(int)-g)
        x1,y1=np.minimum(size,np.ceil(uv[ids].max((0,1))).astype(int)+g)
        sl=np.s_[y0:y1,x0:x1];inside=owner[sl]>=0
        inside&=atlas["island"][owner[sl].clip(min=0)]==island
        if not inside.any():continue
        missing=~inside
        if missing.any():
            sy,sx=distance_transform_edt(missing,return_distances=False,return_indices=True)
            for image in images:
                tile=image[sl];tile[missing]=tile[sy[missing],sx[missing]]


def _image(data,mode):
    with Image.open(BytesIO(data)) as im:return np.array(im.convert(mode))


def bake_stack(mesh,table,base_name,names,ao_radius=35.,ao_spacing=14.,ao_directions=24):
    require(isinstance(names,list) and names and len(names)==len(set(names)),"Supply an ordered list of distinct named layers")
    settings={"radiusMm":ao_radius,"spacingMm":ao_spacing,"directions":ao_directions}
    digest=stack_digest(mesh,base_name,names,settings,table)
    base=table[base_name]["value"];atlas=table[base["chart"]]["value"];size=atlas["resolution"]
    if any(table[k]["value"]["effect"]=="bitmap" for k in names):
        from dataclasses import replace
        from .export import validate_prop_paint
        validate_prop_paint(replace(mesh,records=table),base)
    require(size==base["size"] and 64<=size<=4096,"Unsupported or mismatched bake resolution")
    style=base.get("style",{});route=table[base["course"]]["value"] if base.get("course") else {}
    up=style.get("up",route.get("up",[0,1,0]));front=style.get("front",route.get("front",[0,0,1]))
    geo=GeometryFields(mesh,up,front)
    require(np.isfinite([ao_radius,ao_spacing]).all() and ao_radius>=0 and ao_spacing>0 and type(ao_directions) is int,
            "Invalid ambient occlusion settings")
    ao=None
    if ao_radius>0:
        key=(ao_radius,ao_spacing,ao_directions,tuple(geo.axes.ravel()))
        cached=getattr(mesh,"_surface_ambient_cache",None)
        if cached is not None and cached[0]==key:ao=cached[1]
        else:
            ao=AmbientField(geo,ao_radius,ao_spacing,ao_directions)
            mesh._surface_ambient_cache=(key,ao)
    finish=np.full(len(geo.tri),style.get("default","wood"),dtype=object)
    for assignment in base["layers"]:finish[table[assignment["part"]]["value"]["faces"]]=assignment["material"]
    tiles={};layers=[];skipped=[]
    has_bitmaps=any(table[name]["value"]["effect"]=="bitmap" for name in names)
    bitmap_sources={}
    for name in names:
        value=table[name]["value"]
        if not value["enabled"] or not value["opacity"] or value.get("maskFrom") in skipped:
            skipped.append(name);continue
        src=value["source"]
        if value["effect"]=="bitmap":
            from .overlay import BitmapSource
            if src not in bitmap_sources:bitmap_sources[src]=BitmapSource(table[src]["value"])
            layers.append(Coat(name,value,geo,table,finish,None))
        else:
            if src and src not in tiles:tiles[src]=TextureTile(table[src]["value"])
            layers.append(Coat(name,value,geo,table,finish,tiles.get(src)))
    rgb=_image(base["albedo"],"RGB");mr=_image(base["metalRough"],"RGB")
    normal=_image(base["normal"],"RGB") if "normal" in base else np.full_like(mr,(128,128,255))
    print_mask=_image(base["mask"],"L") if "mask" in base and not (has_bitmaps and "timberRecipe" in base) else None
    film=None
    if has_bitmaps and ("clearcoat" in base or any("clearcoat" in t.slices or "coatRoughness" in t.slices for t in bitmap_sources.values())):
        film=_image(base["clearcoat"],"RGB") if "clearcoat" in base else np.zeros_like(mr)
    height=np.zeros((size,size),np.float32);union=np.zeros((size,size),np.uint8);owner=np.full((size,size),-1,np.int32)
    has_source_normal=any("normal" in t.maps for t in tiles.values()) or any("normal" in t.slices for t in bitmap_sources.values())
    normal_height=np.zeros_like(height) if has_source_normal else height
    masks={l.name:np.zeros((size,size),np.uint8) for l in layers}
    faces=atlas["faces"];cells=geo.tri[faces].copy();ref=atlas.get("refinedRows",[]);basis=None
    if len(ref):
        basis=np.broadcast_to(np.eye(3),(len(faces),3,3)).copy();basis[ref]=atlas["cornerBarycentric"]
        cells[ref]=basis[ref]@cells[ref]
    uv=atlas["cornerUV"];dv=uv[:,1:]-uv[:,:1]
    det=dv[:,0,0]*dv[:,1,1]-dv[:,1,0]*dv[:,0,1]
    surface_area=np.linalg.norm(np.cross(cells[:,1]-cells[:,0],cells[:,2]-cells[:,0]),axis=1)
    area_per_pixel=surface_area/(abs(det)*size*size)
    # Differential of physical position w.r.t. atlas pixels, including per-chart skew.
    jac=np.linalg.solve(dv*size,cells[:,1:]-cells[:,:1])
    if bitmap_sources:
        from .overlay import Decal
        for l in layers:
            if l.v["effect"]=="bitmap":l.decal=Decal(bitmap_sources[l.v["source"]],l.v,geo,jac)
    if has_bitmaps:
        from .export import bake_chart
        from .tangents import corner_frames,interpolated
        from dataclasses import replace
        cn,ct=corner_frames(bake_chart(replace(mesh,records=table),base["chart"],True))
        inv_uv=np.linalg.inv(dv)
    du=np.linalg.norm(jac[:,0],axis=1);tangent=jac[:,0]/du[:,None]
    skew=(tangent*jac[:,1]).sum(1);ortho=np.linalg.norm(jac[:,1]-skew[:,None]*tangent,axis=1)
    def shade(y,x,rows,u,v):
        _,unique=np.unique(y*size+x,return_index=True)
        keep=unique[owner[y[unique],x[unique]]<0]
        if not len(keep):return
        y,x,rows,u,v=y[keep],x[keep],rows[keep],u[keep],v[keep]
        f=faces[rows];w=np.column_stack((1-u-v,u,v))
        native=w if basis is None else np.einsum("ni,nij->nj",w,basis[rows])
        pos=np.einsum("ni,nij->nj",w,cells[rows]);n=geo.normals[f]
        acc=ao.sample(f,native) if ao else np.ones(len(f))
        if has_bitmaps:acc*=mr[y,x,0]/255.
        color=rgb[y,x].astype(float);rough=mr[y,x,1]/255;metal=mr[y,x,2]/255
        coat_values=film[y,x,:2].astype(float)/255 if film is not None else None
        h=np.zeros(len(f));total=np.zeros(len(f));ink=print_mask[y,x]/255 if print_mask is not None else np.zeros(len(f))
        wipes={};influences={}
        for l in layers:
            if l.stroke is None:continue
            contact=np.zeros(len(f));on=l.faces[f]
            if on.any():contact[on]=l.stroke.mask(pos[on],n[on],ink[on])
            wipes[l.name]=contact
            for name,fraction in l.v["removes"].items():
                influences[name]=influences.get(name,1.)*(1-contact*fraction)
        if has_source_normal:
            tangent_delta=np.zeros((len(f),2));normal_h=np.zeros(len(f))
        for l in layers:
            use=np.flatnonzero(l.faces[f]);v=l.v
            if not len(use):continue
            if v["effect"]=="bitmap":
                alpha,src=l.decal.evaluate(pos[use],n[use],rows[use])
                alpha=alpha*v["opacity"]
                if v["protectPrint"]:alpha*=1-ink[use]
            elif l.stroke is not None:alpha=wipes[l.name][use];src={};fb=.5
            else:alpha,src,fb=l.evaluate(geo,f[use],pos[use],n[use],acc[use],ink[use])
            if v.get("maskFrom"):alpha*=masks[v["maskFrom"]][y[use],x[use]]/255
            physical=area_per_pixel[rows[use]]
            if l.name in influences:
                keep=influences[l.name][use]
                l.removed+=physical@(alpha*(1-keep));alpha=alpha*keep
            l.support+=physical.sum();l.area+=physical@alpha;l.strong+=physical[alpha>=.20].sum()
            l.max_alpha=max(l.max_alpha,float(alpha.max(initial=0)))
            masks[l.name][y[use],x[use]]=np.rint(alpha*255).astype("u1")
            effect=v["effect"]
            if effect=="bitmap":
                from .material_sample import decode,encode
                if "albedo" in src:
                    bottom=decode(color[use]/255.)
                    top=src["albedo"] if v["blend"]=="normal" else bottom*src["albedo"]
                    color[use]=encode(np.clip(bottom+alpha[:,None]*(top-bottom),0,1))*255.
                for key,a in (("roughness",rough),("metallic",metal)):
                    if key in src:a[use]+=alpha*(src[key]-a[use])
                if "occlusion" in src:acc[use]*=1+alpha*(src["occlusion"]-1)
                if film is not None:
                    for k,ch in (("clearcoat",0),("coatRoughness",1)):
                        if k in src:
                            coat_values[use,ch]+=alpha*(src[k]-coat_values[use,ch])
                relief=alpha*src.get("height",0.)*v["heightGain"]
                h[use]+=relief
                if has_source_normal:
                    normal_h[use]+=relief
                    if "normal" in src:
                        tt,bt,_=interpolated(cn,ct,rows[use],w[use])
                        obj=src["normal"]@geo.axes.T
                        tangent_delta[use]+=alpha[:,None]*np.stack(((obj*tt).sum(1),(obj*bt).sum(1)),axis=1)
                total[use]+=alpha*(1-total[use])
                continue
            if effect=="wipe":
                gloss=alpha*v["sheen"]
                rough[use]+=gloss*(np.minimum(rough[use],v["roughness"])-rough[use])
                total[use]+=gloss*(1-total[use])
                continue
            if effect=="finish" and "albedo" in src:
                modulation=np.clip(src["albedo"]/np.maximum(l.tile.mean["albedo"],.035),.30,2.2)
                target_color=np.clip(color[use]*modulation,0,255)
            elif effect=="polish":target_color=color[use]*.94
            elif effect=="oil":target_color=color[use]*(.76+.14*fb[:,None])
            else:
                target_color=l.color*(.69+.57*fb[:,None])
                if "albedo" in src:target_color*=np.clip(src["albedo"]/np.maximum(l.tile.mean["albedo"],.04),.45,1.65)
            target_rough=src.get("roughness",np.clip(v["roughness"]+(fb-.5)*.17,.025,1.))
            target_metal=src.get("metallic",metal[use] if v["metallic"]<0 else v["metallic"])
            color[use]+=alpha[:,None]*(np.clip(target_color,0,255)-color[use])
            rough[use]+=alpha*(target_rough-rough[use]);metal[use]+=alpha*(target_metal-metal[use])
            shape=src.get("height",.65+.7*fb)
            if effect=="finish":shape=src.get("height",src.get("albedo",np.tile(fb[:,None],(1,3))).mean(1))-.5
            relief=alpha*v["reliefMm"]*shape;h[use]+=relief
            if "occlusion" in src:acc[use]*=1+alpha*(src["occlusion"]-1)
            if has_source_normal:
                if "normal" in src:
                    bit=(jac[rows[use],1]-skew[rows[use],None]*tangent[rows[use]])/ortho[rows[use],None]
                    tangent_delta[use]+=alpha[:,None]*np.column_stack(((src["normal"]*tangent[rows[use]]).sum(1),
                                                                      (src["normal"]*bit).sum(1)))
                if "normal" not in src or effect!="finish":normal_h[use]+=relief
            total[use]+=alpha*(1-total[use])
        rgb[y,x]=np.rint(color).clip(0,255);mr[y,x]=np.rint(np.stack((acc,rough,metal),axis=1)*255).clip(0,255)
        if film is not None:film[y,x,:2]=np.rint(coat_values*255).clip(0,255)
        height[y,x]=h;union[y,x]=np.rint(total*255).astype("u1");owner[y,x]=rows
        if has_source_normal:
            normal_height[y,x]=normal_h
            sel=np.flatnonzero(abs(tangent_delta).max(1)>1e-10)
            if len(sel):
                n=normal[y[sel],x[sel]].astype(float)/127.5-1
                out=np.column_stack((n[:,:2]/np.maximum(.05,n[:,2:])+tangent_delta[sel],np.ones(len(sel))))
                out/=np.linalg.norm(out,axis=1,keepdims=True)
                normal[y[sel],x[sel]]=np.rint((out+1)*127.5).clip(0,255)
    for batch in atlas_samples(atlas):shade(*batch)
    # Older assets may contain a very small unsampled island. Preserve its existing base and evaluate its representative.
    seen=np.zeros(atlas["islands"],bool);active=owner>=0;seen[atlas["island"][owner[active]]]=True
    for i in np.flatnonzero(~seen):
        row=np.flatnonzero(atlas["island"]==i)[:1];p=uv[row[0]].mean(0)*size
        shade(np.array([int(size-p[1])]).clip(0,size-1),np.array([int(p[0])]).clip(0,size-1),row,np.array([1/3]),np.array([1/3]))
    _pad(atlas,owner,[rgb,mr,height,union,*masks.values()]+([normal_height] if has_source_normal else [])+([film] if film is not None else []))
    # Add relief to the existing tangent normal; process in strips to bound peak memory at 4K.
    for y0 in range(0,size,160):
        end=min(size,y0+160);lo=max(0,y0-1);hi=min(size,end+1)
        dy,dx=np.gradient(normal_height[lo:hi]);dx=dx[y0-lo:end-lo];dy=dy[y0-lo:end-lo]
        row=owner[y0:end].clip(min=0);gx=dx/du[row];gy=(-dy-skew[row]*gx)/np.maximum(ortho[row],1e-7)
        old=normal[y0:end].astype(np.float32)/127.5-1
        changed=(abs(dx)+abs(dy))>1e-10
        if has_bitmaps:
            changed&=owner[y0:end]>=0
            iy,ix=np.nonzero(changed);rr=row[iy,ix]
            if len(rr):
                st=np.stack(((ix+.5)/size,1-(iy+y0+.5)/size),axis=1)
                ab=np.einsum("ni,nij->nj",st-uv[rr,0],inv_uv[rr])
                weights=np.column_stack((1-ab.sum(1),ab))
                tt,bt,_=interpolated(cn,ct,rr,weights)
                bit=(jac[rr,1]-skew[rr,None]*tangent[rr])/ortho[rr,None]
                obj=(tangent[rr]*gx[iy,ix,None]+bit*gy[iy,ix,None])@geo.axes.T
                gx[iy,ix]=(obj*tt).sum(1);gy[iy,ix]=(obj*bt).sum(1)
        nx=old[:,:,0]/np.maximum(old[:,:,2],.05)-gx;ny=old[:,:,1]/np.maximum(old[:,:,2],.05)-gy
        den=np.sqrt(1+nx*nx+ny*ny)
        new=np.stack((nx/den,ny/den,1/den),axis=2)
        normal[y0:end][changed]=np.rint((new[changed]+1)*127.5).clip(0,255)
    _pad(atlas,owner,[normal])
    limit=max(.001,float(np.max(abs(height))))
    packed=np.rint((height/limit*.5+.5)*65535).clip(0,65535).astype("<u2")
    stats={l.name:{"effect":l.v["effect"],"areaMm2":round(float(l.area),3),"supportMm2":round(float(l.support),3),
                   "weightedCoverage":float(l.area/max(l.support,1e-10)),"fractionAbove20pct":float(l.strong/max(l.support,1e-10)),
                   "peakAlpha":l.max_alpha} for l in layers}
    missed=[l.name for l in layers if l.v["effect"]=="bitmap" and not l.max_alpha and not l.removed]
    require(not missed,"贴图没有落到所选表面，请检查中心、朝向、尺寸或深度："+ "、".join(missed))
    for l in layers:
        if l.removed:stats[l.name]["removedAreaMm2"]=round(float(l.removed),4)
    out={**base,"kind":"prop-paint/2","application":"weathered","cleanApplication":base.get("application","decorated"),
         "basePaint":base_name,"stackLayers":names,"stackDigest":digest,"aoSettings":settings,"skippedLayers":skipped,
         "aoReport":ao.report if ao else {"method":"disabled"},"mapOcclusion":any("occlusion" in t.maps for t in tiles.values()),
         "layerStats":stats,"reliefRangeMm":[-limit,limit],
         "relief":png(Image.fromarray(packed)),"wearMask":png(Image.fromarray(union)),
         "layerMasks":{k:png(Image.fromarray(v)) for k,v in masks.items()},
         "albedo":png(Image.fromarray(rgb)),"metalRough":png(Image.fromarray(mr)),"normal":png(Image.fromarray(normal))}
    if has_bitmaps:
        out["bitmapStack"]=True
        out["mapOcclusion"]=bool(out["mapOcclusion"] or base.get("mapOcclusion") or base.get("aoSettings",{}).get("radiusMm",0)
                                 or any("occlusion" in t.slices for t in bitmap_sources.values()))
        full=height.copy()
        if "relief" in base:
            with Image.open(BytesIO(base["relief"])) as im:
                old=np.asarray(im,np.float32)/65535
            lo,hi=base["reliefRangeMm"];full+=lo+old*(hi-lo)
        bound=max(.001,float(np.max(abs(full))))
        out["totalReliefRangeMm"]=[-bound,bound]
        out["totalRelief"]=png(Image.fromarray(np.rint((full/bound*.5+.5)*65535).clip(0,65535).astype("<u2")))
        if film is not None:out["clearcoat"]=png(Image.fromarray(film))
    return out


def verify_stack(mesh,p):
    from .export import validate_prop_paint
    validate_prop_paint(mesh,p)
    atlas=mesh.records[p["chart"]]["value"];base=mesh.records[p["basePaint"]]["value"]
    m=_image(p["metalRough"],"RGB");orig=_image(base["metalRough"],"RGB")
    rgb=_image(p["albedo"],"RGB");base_rgb=_image(base["albedo"],"RGB")
    union=_image(p["wearMask"],"L");faces=atlas["faces"]
    finish=np.full(len(mesh.triangles),base.get("style",{}).get("default","wood"),dtype=object)
    for v in base["layers"]:finish[mesh.records[v["part"]]["value"]["faces"]]=v["material"]
    inputs=[]
    for name,raw in p["layerMasks"].items():
        v=mesh.records[name]["value"];ok=np.zeros(len(mesh.triangles),bool)
        for k in v["targets"]:
            if k=="*" and v["effect"]=="bitmap":ok[:]=True
            else:ok[mesh.records[k]["value"]["faces"]]=True
        for k in v["exclude"]:ok[mesh.records[k]["value"]["faces"]]=False
        if v["finishes"]:ok&=np.isin(finish,v["finishes"])
        inputs.append((name,_image(raw,"L"),ok))
    leaks={n:0 for n,_,_ in inputs};unexplained=0;changed=0;total=0;ao_min=255;ao_max=0
    for y,x,rows,_,_ in atlas_samples(atlas):
        f=faces[rows];total+=len(rows);sel=union[y,x]>0
        delta=np.max(abs(rgb[y,x].astype(int)-base_rgb[y,x]),axis=1)>1
        delta|=np.max(abs(m[y,x,1:].astype(int)-orig[y,x,1:]),axis=1)>1
        changed+=int(delta.sum());unexplained+=int((~sel&delta).sum())
        ao_min=min(ao_min,int(m[y,x,0].min()));ao_max=max(ao_max,int(m[y,x,0].max()))
        for name,img,scope in inputs:leaks[name]+=int(np.count_nonzero(img[y[~scope[f]],x[~scope[f]]]))
    empty=[k for k,s in p["layerStats"].items() if (s["areaMm2"]<=0 or s["peakAlpha"]<.02) and not s.get("removedAreaMm2")]
    return {"passed":not any(leaks.values()) and unexplained==0 and not empty,"hasVisibleLayers":bool(inputs and changed),
            "offTargetMaskPixels":leaks,"unexplainedBaseOrMRChanges":unexplained,"emptyEnabledLayers":empty,
            "surfaceSamples":total,"visiblyChangedSamples":changed,"aoByteRange":[ao_min,ao_max],"layers":p["layerStats"]}
