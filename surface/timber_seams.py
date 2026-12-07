"""Measure atlas filtering on paired geometric edges; report structural joints separately."""
from io import BytesIO
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from .export import bake_chart
from .model import require
from .topology import Patch
from .timber import part_ids, StockLayout
from .prop_geometry import millimetres
from .tangents import unit,corner_frames,interpolated


def inspect(mesh,paint_name,binding_name=None,levels=None):
    paint=mesh.records[paint_name]["value"];atlas=mesh.records[paint["chart"]]["value"]
    recipe=mesh.records[binding_name or paint_name]["value"].get("timberRecipe")
    rendered=bake_chart(mesh,paint["chart"])
    uv=atlas["cornerUV"];pos=rendered.xyz[rendered.triangles];size=paint["size"]
    levels=sorted(set(levels or [size,max(1,size//4),max(1,size//8),max(1,size//16)]),reverse=True)
    require(all(isinstance(v,int) and 1<=v<=size for v in levels),"Mip sizes must fit the atlas")
    groups=part_ids(mesh,recipe["pieces"])[atlas["faces"]] if recipe else np.zeros(len(pos),int)
    normals,tangents=corner_frames(rendered)
    edge,aa,bb=Patch(rendered).pairs;fa,fb=aa//3,bb//3;ca,cb=aa%3,bb%3
    a1=(ca+1)%3;b1=(cb+1)%3
    flip=rendered.triangles[fa,ca]!=rendered.triangles[fb,cb]
    cb,b1=np.where(flip,b1,cb),np.where(flip,cb,b1)
    cut=np.any(np.abs(uv[fa,ca]-uv[fb,cb])>1e-8,axis=1)|np.any(np.abs(uv[fa,a1]-uv[fb,b1])>1e-8,axis=1)
    ga,gb=groups[fa],groups[fb]
    joint=ga!=gb
    if recipe:
        layout=StockLayout(recipe["pieces"]);physical=millimetres(mesh)
        joint=np.zeros(len(fa),bool)
        for t in (.15,.32,.5,.68,.85):
            point=((1-t)*pos[fa,ca]+t*pos[fa,a1])*physical
            joint |= layout.resolve(point,ga)!=layout.resolve(point,gb)
    include=(groups[fa]>=0)|(groups[fb]>=0)
    edge,fa,fb,ca,cb,a1,b1,cut,joint=(x[include] for x in (edge,fa,fb,ca,cb,a1,b1,cut,joint))
    face_normals=unit(np.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0]))
    smooth=(face_normals[fa]*face_normals[fb]).sum(1)>np.cos(np.deg2rad(15))
    sample_t=np.array([.15,.32,.5,.68,.85]);k=len(sample_t)
    def coords(f,first,last):
        rows=np.repeat(f,k);weights=np.zeros((len(rows),3))
        idx=np.arange(len(rows));weights[idx,np.repeat(first,k)]=np.tile(1-sample_t,len(f))
        weights[idx,np.repeat(last,k)]=np.tile(sample_t,len(f))
        st=np.einsum("ij,ijk->ik",weights,uv[rows]);st[:,1]=1-st[:,1]
        return st,interpolated(normals,tangents,rows,weights)
    sa,ta=coords(fa,ca,a1);sb,tb=coords(fb,cb,b1)
    def sample(img,st):
        xy=(st*img.shape[0]-.5)[:,::-1].T
        return np.stack([map_coordinates(img[:,:,ch],xy,output=np.float32,order=1,mode="nearest",prefilter=False) for ch in range(img.shape[2])],axis=1)
    def object_normal(values,frame):
        vec=values/127.5-1
        return unit(sum(vec[:,i,None]*frame[i] for i in range(3)))
    images=[Image.open(BytesIO(paint[key])).convert(mode) for key,mode in
            (("albedo","RGB"),("normal","RGB"),("metalRough","RGB"))]
    results=[];summary=[]
    for level in levels:
        col,nm,orm=[np.asarray(im.resize((level,level),Image.Resampling.BOX)) for im in images]
        dc=np.abs(sample(col,sa)-sample(col,sb)).mean(1).reshape(-1,k)
        dr=np.abs(sample(orm,sa)[:,1]-sample(orm,sb)[:,1]).reshape(-1,k)
        na=object_normal(sample(nm,sa),ta);nb=object_normal(sample(nm,sb),tb)
        angle=lambda a,b:np.rad2deg(np.arccos(np.clip((a*b).sum(1),-1,1)))
        # Subtract the authored crease angle so a deliberate hard edge is distinguishable.
        dn=np.maximum(0,angle(na,nb)-angle(ta[2],tb[2])).reshape(-1,k)
        sel=cut&~joint&smooth
        summary.append({"size":level,"smoothWoodCuts":int(sel.sum()),"samples":int(sel.sum())*k,
                        "colorP95":float(np.percentile(dc[sel],95)) if sel.any() else None,
                        "normalExcessP95Degrees":float(np.percentile(dn[sel],95)) if sel.any() else None})
        results.append(np.round(np.stack([dc.max(1),dr.max(1),dn.max(1)],axis=1),2))
    edges=[]
    for i,e in enumerate(edge):
        samples=[v[i].tolist() for v in results]
        normal_only=any(c<6 and r<6 and ang>5 for c,r,ang in samples)
        if not (cut[i] or joint[i] or normal_only):continue
        edges.append({"id":int(e),"faces":atlas["faces"][[fa[i],fb[i]]].tolist(),
                      "kind":"joint" if joint[i] else ("normal" if normal_only and not cut[i] else "uv"),
                      "smooth":bool(smooth[i]),"xyz":pos[fa[i],[ca[i],a1[i]]].tolist(),"levels":samples})
    return {"paint":paint_name,"levels":levels,"summary":summary,"edges":edges,
            "channels":["baseColorMeanRGB8","roughnessByte","excessNormalDegrees"]}


def projection(mesh,report,level_index=0,yaw=32,size=540):
    """Depth-ordered orthographic mesh heatmap and a matching pick buffer."""
    theta=np.deg2rad(yaw);eye=unit(np.array([np.sin(theta),.28,np.cos(theta)]))
    right=unit(np.cross([0,1,0],eye));up=np.cross(eye,right)
    center=mesh.xyz.mean(0);frame=np.stack((right,-up,eye),axis=1);verts=(mesh.xyz-center)@frame
    scale=.91*size/max(np.ptp(verts[:,:2],axis=0).max(),1e-12)
    offset=size/2-(verts[:,:2].min(0)+verts[:,:2].max(0))*.5*scale
    xy=verts[:,:2]*scale+offset;img=Image.new("RGB",(size,size),"#262a2b");pick=Image.new("I",(size,size),0)
    draw=ImageDraw.Draw(img);ids=ImageDraw.Draw(pick);by_face={}
    for index,edge in enumerate(report["edges"],1):
        pts=(np.asarray(edge["xyz"])-center)@frame
        line=[tuple(pt) for pt in pts[:,:2]*scale+offset]
        c,r,n=edge["levels"][level_index]
        color=((80,167,205) if edge["kind"]=="joint" else (199,118,241) if n>5 and max(c,r)<6
               else (246,77,46) if c>10 or r>10 else (245,170,62) if c>5 or r>5 else (77,132,104))
        for f in set(edge["faces"]):by_face.setdefault(f,[]).append((line,color,index))
    tri=mesh.triangles
    world=mesh.xyz[tri];normals=unit(np.cross(world[:,1]-world[:,0],world[:,2]-world[:,0]))
    light=unit(eye+up*.9-right*.4)
    tone=np.rint(58+46*np.abs(normals@light)).astype(int)
    for f in np.argsort(verts[tri,2].mean(1)):
        poly=[tuple(p) for p in xy[tri[f]]];draw.polygon(poly,fill=(int(tone[f]),int(tone[f]+2),int(tone[f])));ids.polygon(poly,fill=0)
        for line,color,index in by_face.get(f,()):
            draw.line(line,fill=color,width=2);ids.line(line,fill=index,width=6)
    return img,pick

