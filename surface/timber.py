"""Bake a continuous solid timber field into any full-object prop atlas.

All timber coordinates use model-space millimetres. Each physical piece has one
axis, pith and scan phase, independent of its UV islands and triangle normals.
"""
from io import BytesIO
import json
import copy
import hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from . import asset
from .export import bake_chart, validate_prop_paint
from .material import png
from .model import require
from .prop_geometry import millimetres
from .prop_material import atlas_samples
from .tangents import corner_frames, interpolated, unit
from .topology import Patch
from .timber_layers import LayeredWood, MAP_ROLES, WoodFrame, WoodEdgeFilter, settings


def raster(raw):
    return np.array(Image.open(BytesIO(raw)))


def record(value, source):
    return {"value":value,"source":source}


def part_ids(mesh, bindings):
    groups = np.full(len(mesh.triangles), -1, dtype=np.int32)
    for i, spec in enumerate(bindings):
        part = spec["part"]
        if part == "*":
            faces = np.arange(len(groups))
        else:
            region = mesh.records.get(part, {}).get("value", {})
            require(region.get("kind")=="surface-region/1", "Unknown timber face set: "+part)
            faces = region["faces"]
        require(len(faces) and np.all(groups[faces]<0), "Empty or overlapping timber piece: "+part)
        groups[faces] = i
    return groups


class StockLayout:
    """Optional planar joinery cuts are evaluated per sample, even within a triangle."""
    def __init__(self,pieces):
        self.profiles=[];self.sections={};shared={};self.base=[]
        for i,piece in enumerate(pieces):
            def add(spec):
                material={k:v for k,v in spec.items() if k in ("axis","originMm","widthMm","lengthMm","phase","weather")}
                stock=spec.get("stock")
                if stock in shared:
                    index=shared[stock]
                    require(self.profiles[index]==material,"Conflicting grain frames for timber "+str(stock))
                    return index
                index=len(self.profiles);self.profiles.append(material)
                if stock:shared[stock]=index
                return index
            first=add(piece);self.base.append(first)
            sections=piece.get("sections")
            if sections:
                direction=np.asarray(sections["axis"],float);cuts=np.asarray(sections["cutsMm"],float)
                profiles=sections["profiles"]
                require(direction.shape==(3,) and np.isfinite(direction).all() and np.linalg.norm(direction)>1e-9
                        and cuts.ndim==1 and np.isfinite(cuts).all() and np.all(np.diff(cuts)>0)
                        and len(profiles)==len(cuts),"Invalid timber joint planes")
                self.sections[i]=(unit(direction),cuts,np.array([first,*[add(v) for v in profiles]],int))
        self.base=np.asarray(self.base,int)

    def resolve(self,p,regions):
        ids=np.where(regions<0,-1,self.base[regions])
        for region,(axis,cuts,stocks) in self.sections.items():
            use=regions==region
            if use.any():ids[use]=stocks[np.searchsorted(cuts,p[use]@axis,side="right")]
        return ids


class SolidWood(WoodFrame):
    def __init__(self, source, specs):
        require("albedo" in source.get("maps",{}), "Select a wood scan with Base Color")
        scan = np.asarray(Image.open(BytesIO(source["maps"]["albedo"])).convert("RGB"),np.float32)/255
        self.scan = gaussian_filter(scan, (.60,.60,0))
        luma = self.scan @ np.array([.27,.57,.16],np.float32)
        # Pore height is signed millimetres and is filtered before differentiation.
        self.height = 1.25*(luma-gaussian_filter(luma,(3,8)))+.36*(gaussian_filter(luma,3)-luma.mean())
        super().__init__(specs,source["widthMm"])

    def sample(self,p,ids,height_only=False):
        along,radius,u,v=self.coordinates(p,ids)
        xy=np.stack((v*(self.scan.shape[0]-1),u*(self.scan.shape[1]-1)))
        def read(a):
            return map_coordinates(a,xy,order=1,mode="mirror",prefilter=False)
        ring=(.5+.5*np.cos(radius*1.12+.25*np.sin(along/73)))**7
        h=read(self.height)-.055*ring
        if height_only:return h
        color=np.stack([read(self.scan[:,:,k]) for k in range(3)],axis=1)
        tone=color@np.array([.27,.57,.16])
        color=.77*color+.23*tone[:,None]
        color=color*[.95,.97,1.04]+[.008,.014,.021]
        age=self.age[ids]*(.65+.22*np.sin(radius/33+along/106)+.13*np.cos((p[:,2]-self.origin[ids,2])/27))
        color=color*(1-age[:,None])+(.65*tone[:,None]+[.19,.17,.15])*age[:,None]
        color*=1-.055*ring[:,None]
        return color,np.clip(.66+.15*age-.34*h,.52,.91),h


def _neighbor_table(mesh):
    _,a,b=Patch(mesh).pairs
    other=np.full((len(mesh.triangles),3),-1,np.int32)
    other[a//3,a%3]=b//3;other[b//3,b%3]=a//3
    return other


def inputs_digest(mesh,recipe):
    digest=hashlib.sha256(asset.canonical(recipe))
    base=mesh.records[recipe["base"]]["value"]
    for key in ("albedo","normal","metalRough","relief"):
        if key in base:digest.update(hashlib.sha256(base[key]).digest())
    if "clearcoat" in base:digest.update(hashlib.sha256(base["clearcoat"]).digest())
    for key in ("source","heightSource"):
        if recipe.get(key):
            src=mesh.records[recipe[key]]["value"]
            digest.update(asset.canonical([src["mapHashes"],src["widthMm"],src["provenance"]]))
    for (section,key),role in MAP_ROLES.items():
        name=recipe.get("pbrLayers",{}).get(section,{}).get(key)
        if name:
            src=mesh.records[name]["value"]
            digest.update(asset.canonical([role,src["mapHashes"][role],src.get("coverageFrom")]))
    digest.update(part_ids(mesh,recipe["pieces"]).astype("<i4").tobytes())
    return digest.hexdigest()


def bake(mesh,recipe,name):
    # Commit new charts, substrate and result together after a successful bake.
    draft=copy.copy(mesh);draft.records=mesh.records.copy();recipe=dict(recipe)
    if not recipe.get("source") and "pbrLayers" not in recipe:recipe["pbrLayers"]={}
    if "pbrLayers" in recipe:recipe["pbrLayers"]=settings(recipe["pbrLayers"])
    require("precision" not in recipe or "resolution" not in recipe,"请选择按物理精度分配或按固定尺寸展 UV")
    if not recipe.get("base"):
        previous=draft.records.get(name,{}).get("value",{})
        previous=previous.get("timberRecipe",{}) if isinstance(previous,dict) else {}
        neutral_name=name+"_Substrate"
        if previous.get("base")==neutral_name and draft.records.get(neutral_name,{}).get("source")=="Neutral timber substrate":
            atlas_name=draft.records[neutral_name]["value"]["chart"]
            at=draft.records[atlas_name]["value"]
            require(recipe.get("chart",atlas_name)==atlas_name and recipe.get("resolution",at["resolution"])==at["resolution"],
                    "请为不同的图集使用新的成品名")
            recipe["base"]=neutral_name
    if not recipe.get("base"):
        from .prop_uv import auto_atlas
        chart=recipe.get("chart")
        if not chart:
            chart=name+"_UV"
            require(chart not in draft.records,"Choose a new output name or select the existing chart")
            if "precision" in recipe or ("pbrLayers" in recipe and "resolution" not in recipe):
                from .precision import propose,require_budget
                at,report=propose(draft,recipe.get("precision"));require_budget(report)
            else:
                size=recipe.get("resolution",2048)
                require(isinstance(size,int) and 128<=size<=4096,"Timber atlas resolution must be 128–4096")
                at=auto_atlas(Patch(draft),size,8)
            draft.records[chart]=record(at,"Automatic full-object timber atlas")
        at=draft.records[chart]["value"];size=at["resolution"]
        base_name=name+"_Substrate"
        require(base_name not in draft.records,"Substrate name already exists")
        def solid(color):return png(Image.new("RGB",(size,size),color))
        base=dict(kind="prop-paint/2",application="base",chart=chart,chartDigest=asset.chart_digest(at),
                  size=size,layers=[],part=None,course=None,bindings=asset.prop_binding_digest(draft,None,[]),
                  baseColor="#888888",roughness=.7,metallic=0.,style={},openSeam=True,
                  albedo=solid((136,136,136)),normal=solid((128,128,255)),metalRough=solid((255,179,0)))
        draft.records[base_name]=record(base,"Neutral timber substrate");recipe["base"]=base_name
    result=_bake(draft,recipe,name)
    mesh.records=draft.records
    return result


def _bake(mesh, recipe, name):
    require(isinstance(name,str) and name.strip(),"Choose a material name")
    base_name=recipe["base"];source_name=recipe.get("source");specs=recipe["pieces"]
    require(isinstance(specs,list) and len(specs)>0 and name not in (base_name,source_name),"Select independent base, scan and pieces")
    old=mesh.records.get(name,{}).get("value",{})
    require(not old or "timberRecipe" in old,"Name belongs to another material or record")
    base=mesh.records[base_name]["value"];validate_prop_paint(mesh,base)
    ancestor=base_name
    seen={name}
    while ancestor:
        require(ancestor not in seen,"实木材质不能依赖自己的成品")
        seen.add(ancestor)
        parent=mesh.records[ancestor]["value"]
        ancestor=parent.get("basePaint") or parent.get("timberRecipe",{}).get("base") or parent.get("sampleRecipe",{}).get("base")
    atlas=mesh.records[base["chart"]]["value"];size=atlas["resolution"]
    if "precision" in recipe:
        from .precision import policy
        require(atlas.get("precision")==policy(recipe["precision"]),"选择的基底或图集与要求的精度不符，请使用新的图集")
    if "precision" in atlas:
        from .precision import measure,require_budget
        require_budget(measure(mesh,atlas))
    rendered=bake_chart(mesh,base["chart"])
    require(np.array_equal(rendered.export_parents,atlas["faces"]),"Timber requires a full-object atlas")
    ids=part_ids(mesh,specs)[atlas["faces"]]
    layout=StockLayout(specs)
    layered="pbrLayers" in recipe
    require(layered or source_name,"旧版实木配方需要木色图源")
    field=LayeredWood(mesh,recipe,layout.profiles) if layered else SolidWood(mesh.records[source_name]["value"],layout.profiles)
    pos=rendered.xyz[rendered.triangles]*millimetres(mesh)
    normals,tangents=corner_frames(rendered)
    uv=atlas["cornerUV"];inv_uv=np.linalg.inv(uv[:,1:]-uv[:,:1])
    albedo=raster(base["albedo"]);mr=raster(base["metalRough"])
    normal=raster(base["normal"]) if "normal" in base else np.full_like(mr,(128,128,255))
    coat=raster(base["clearcoat"]) if "clearcoat" in base else (np.zeros_like(mr) if layered else None)
    other=_neighbor_table(rendered)
    if layered:
        from .material_sample import encode
        footprint=(inv_uv @ (pos[:,1:]-pos[:,:1]))/size
        dual=np.linalg.pinv(footprint)
        seams=WoodEdgeFilter(pos,uv,size,atlas["island"],other,ids)
    source_height=recipe.get("heightSource")
    if source_height:
        src=mesh.records[source_height]["value"];height=raster(src["maps"]["height"])
        limits=src.get("provenance",{});limits=limits.get("heightRangeMm") if isinstance(limits,dict) else None
        require(limits is not None,"Aligned height source needs heightRangeMm metadata")
    elif "relief" in base:
        height=raster(base["relief"]);limits=base["reliefRangeMm"]
    else:
        height=np.full((size,size),32768,'<u2');limits=[-2.,2.]
    require(height.shape==(size,size) and height.dtype==np.uint16 and len(limits)==2 and
            np.isfinite(limits).all() and limits[0]<0<limits[1],"Invalid calibrated atlas height")
    owner=np.full((size,size),-1,np.int32);mask=np.zeros((size,size),np.uint8)
    def shade(y,x,row,p,weights):
        t,b,_=interpolated(normals,tangents,row,weights)
        if layered:
            # Four samples of the actual UV footprint filter every channel in its own space.
            # Differencing the same height samples yields dH/d(texel) on both local axes.
            dx,dy=(footprint[row]*.25).transpose(1,0,2)
            c=np.zeros((len(p),3));r=np.zeros(len(p));film=np.zeros((len(p),2))
            h=np.zeros(len(p));dh=np.zeros((len(p),2))
            for sx,sy in ((-1,-1),(1,-1),(-1,1),(1,1)):
                q=p+sx*dx+sy*dy
                cc,rr,hh,ff=field.evaluate(q,layout.resolve(q,ids[row]))
                c+=cc; r+=rr; h+=hh; film+=ff
                dh[:,0]+=sx*hh;dh[:,1]+=sy*hh
            c*=.25;r*=.25;h*=.25;film*=.25
            seams.apply(p,row,layout,field,c,r,film)
            c=encode(np.clip(c,0,1))
            coat[y,x,:2]=np.rint(film*255.)
            grad=np.einsum("nij,nj->ni",dual[row],dh)
            su=(grad*t).sum(1);sv=(grad*b).sum(1)
        else:
            g=layout.resolve(p,ids[row]);c,r,h=field.sample(p,g)
            step=.30
            def slope(direction):
                return (field.sample(p+step*direction,g,True)-field.sample(p-step*direction,g,True))/(2*step)
            su,sv=slope(t),slope(b)
            if coat is not None:coat[y,x]=0
        nm=unit(np.column_stack((-su,-sv,np.ones(len(p)))))
        albedo[y,x]=np.rint(np.clip(c,0,1)*255);mr[y,x,1]=np.rint(r*255);mr[y,x,2]=0
        normal[y,x]=np.rint((nm+1)*127.5);height[y,x]=np.rint(np.clip((h-limits[0])/(limits[1]-limits[0]),0,1)*65535)
        mask[y,x]=255
    for y,x,row,u,v in atlas_samples(atlas):
        _,first=np.unique(y*size+x,return_index=True)
        first=first[owner[y[first],x[first]]<0]
        y,x,row,u,v=(a[first] for a in (y,x,row,u,v));owner[y,x]=row
        use=ids[row]>=0
        if use.any():
            row=row[use];wt=np.column_stack((1-u[use]-v[use],u[use],v[use]))
            shade(y[use],x[use],row,np.einsum("ij,ijk->ik",wt,pos[row]),wt)

    # Extend the material field across atlas cuts. At a shared edge unfold the
    # physical sample onto the neighboring face, retaining this island's TBN.
    centers=pos.mean(1);missing=owner<0
    nearest=distance_transform_edt(missing,return_distances=False,return_indices=True)
    for y0 in range(0,size,24):
        y,x=np.nonzero(missing[y0:y0+24]);y+=y0
        sy,sx=nearest[:,y,x];row=owner[sy,sx]
        for img in (albedo,mr,normal,height,mask):img[y,x]=img[sy,sx]
        if coat is not None:coat[y,x]=coat[sy,sx]
        active=(ids[row]>=0)&((sy-y)**2+(sx-x)**2<=32**2)
        if not active.any():continue
        row=row[active];y=y[active];x=x[active]
        flat=np.column_stack(((x+.5)/size,1-(y+.5)/size))
        w12=np.einsum("ij,ijk->ik",flat-uv[row,0],inv_uv[row])
        w=np.column_stack((1-w12.sum(1),w12));p=np.einsum("ij,ijk->ik",w,pos[row])
        edge=(w.argmin(1)+1)%3;neighbor=other[row,edge]
        across=(w.min(1)<0)&(neighbor>=0)&(ids[neighbor]==ids[row])
        if across.any():
            rr=row[across];e=edge[across];nb=neighbor[across]
            a=pos[rr,e];d=unit(pos[rr,(e+1)%3]-a)
            foot=a+d*((p[across]-a)*d).sum(1)[:,None]
            inside=centers[nb]-a;inside=unit(inside-(inside*d).sum(1)[:,None]*d)
            p[across]=foot+inside*np.linalg.norm(p[across]-foot,axis=1)[:,None]
        clamped=np.maximum(w,0);clamped/=clamped.sum(1)[:,None]
        shade(y,x,row,p,clamped)
    value={"kind":"prop-paint/2","application":"base","chart":base["chart"],"chartDigest":asset.chart_digest(atlas),
           "bindings":asset.prop_binding_digest(mesh,None,[]),"layers":[],"course":None,"part":None,"size":size,
           "baseColor":"#895637","roughness":.7,"metallic":0.,"openSeam":True,
           "mapOcclusion":bool(base.get("mapOcclusion") or base.get("aoSettings",{}).get("radiusMm",0)),
           "timberInputsSHA256":inputs_digest(mesh,recipe),"timberRecipe":json.loads(json.dumps(recipe,allow_nan=False)),"reliefRangeMm":list(limits),
           "style":{"default":"Timber","up":[0,1,0],"front":[0,0,1]}}
    for key,img in [("albedo",albedo),("normal",normal),("metalRough",mr),("relief",height),("mask",mask)]:
        value[key]=png(Image.fromarray(img))
    if coat is not None:value["clearcoat"]=png(Image.fromarray(coat))
    mesh.records[name]=record(value,"Solid timber bindings in physical object space")
    return {"paint":name,"pieces":len(specs),"boundTriangles":int(np.sum(ids>=0)),"chart":base["chart"]}

