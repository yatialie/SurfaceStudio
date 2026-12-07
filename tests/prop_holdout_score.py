"""Independent selection, exported GLB and filtered-texture checks for the 0.3.0 holdout."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from surface import asset
from surface.agent import Session
from surface.prop_material import atlas_samples
from tests.desk_score import glb_geometry, overlaps
from tests.prop_holdout import CASES, CLI, OUT, dump, sha


def triangle_area(points):
    return np.linalg.norm(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),axis=1)/2


def signed_uv_area(uv):
    a,b=(uv[:,1:]-uv[:,:1]).transpose(1,0,2)
    return (a[:,0]*b[:,1]-a[:,1]*b[:,0])/2


def independent_uv(folder):
    output=folder/"uniform-4k.surfasset"
    args=[CLI,"unwrap",folder/"input/anonymous.surfasset",output,"--resolution","4096","--gutter","8","--name","qa_uv"]
    begin=time.perf_counter()
    proc=subprocess.run(args,capture_output=True,env={**os.environ,"PYTHONIOENCODING":"utf-8"})
    elapsed=time.perf_counter()-begin
    assert proc.returncode==0,proc.stderr
    mesh=asset.load(output);atlas=mesh.records["qa_uv"]["value"]
    uv=atlas["cornerUV"].astype(np.float32).astype(float)
    area=signed_uv_area(uv)
    assert np.array_equal(atlas["faces"],np.arange(len(mesh.triangles)))
    n=atlas["islands"];sampled=np.zeros(n,bool)
    for _,_,row,_,_ in atlas_samples(atlas):
        sampled[atlas["island"][row]]=True
    world_area=triangle_area(mesh.xyz[mesh.triangles])
    result={"triangles":len(uv),"islands":n,"islandsWithoutTexelCenter":int((~sampled).sum()),
            "sourceAreaFractionWithoutIslandSample":float(world_area[~sampled[atlas["island"]]].sum()/world_area.sum()),
            "occupied":float(area.sum()),"zeroOrFlipped":int((area<=0).sum()),
            "positiveAreaOverlapPairs":overlaps(uv),"secondsIncludingCLIAndIO":elapsed,
            "resolution":atlas["resolution"],"gutterPx":atlas["gutterPx"]}
    dump(folder/"uniform-uv.json",result)
    return result


def role_of(value):
    """Allow equivalent vocabulary while keeping a parent assembly distinct from its decorative skin."""
    name=str(value.get("role","")).strip().lower()
    token=re.sub(r"[\s_-]+","",name)
    if token in {"tabletop","worktop","desktop","writingsurface","maintop","cabinettop","countertop",
                 "top","柜面","桌面","主台面","台面","柜体顶板","桌板"}:return "top"
    if token in {"drawer","drawerfront","drawerpanel","drawface","drawercandidate","抽屉","抽屉面板","抽屉前板"}:return "drawer"
    if token in {"handle","drawerhandle","drawerknob","knob","pull","drawerpull","把手","拉手","旋钮","抽屉把手"}:return "handle"
    return None


def instances(records,truth,area):
    results={};labels=np.zeros(len(area),np.int8)
    for value,role in enumerate(("top","drawer","handle"),1):
        gold={k:v for k,v in truth.items() if k.startswith(role+"_")}
        pred={k:v["faces"] for k,v in records.items() if role_of(v)==role and "faces" in v}
        iou=np.zeros((len(gold),len(pred)))
        for j,faces in enumerate(pred.values()):
            labels[faces]=value
            for i,ref in enumerate(gold.values()):
                iou[i,j]=area[np.intersect1d(faces,ref)].sum()/area[np.union1d(faces,ref)].sum()
        matched=linear_sum_assignment(-iou);tp=int((iou[matched]>=.9).sum())
        results[role]={"expected":len(gold),"predicted":len(pred),"matchedAt90":tp,
                       "matched":[{"ref":list(gold)[i],"prediction":list(pred)[j],"iou":float(iou[i,j])} for i,j in zip(*matched)],
                       "allMatched":tp==len(gold)==len(pred)}
    return results,labels


def sample_coords(points,tri,tex):
    """Resolve 3D positions directly against the reference triangles exported by glTF."""
    flat=points.reshape(-1,3);bounds_min=tri.min(1)-.04;bounds_max=tri.max(1)+.04
    closest=np.full(len(flat),np.inf);coords=np.zeros((len(flat),2))
    for corners,uv,lo,hi in zip(tri,tex,bounds_min,bounds_max):
        probe=np.flatnonzero(np.all((flat>=lo)&(flat<=hi),axis=1))
        if not len(probe):continue
        base=corners[0];ab=corners[1:]-base
        local=(flat[probe]-base)@np.linalg.pinv(ab.T).T
        distance=np.linalg.norm(flat[probe]-(base+local@ab),axis=1)
        valid=(local.min(1)>=-2e-5)&(local.sum(1)<=1+2e-5)&(distance<closest[probe])
        idx=probe[valid]
        coords[idx]=uv[0]+local[valid]@(uv[1:]-uv[0]);closest[idx]=distance[valid]
    return coords.reshape(*points.shape[:-1],2),closest.reshape(points.shape[:-1])


def bilinear(im,xy):
    h,w=im.shape;xy=np.clip(xy,[0,0],[w-1,h-1])
    low=np.floor(xy).astype(int);dx,dy=np.moveaxis(xy-low,-1,0);x0,y0=np.moveaxis(low,-1,0)
    x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
    return (1-dy)*((1-dx)*im[y0,x0]+dx*im[y0,x1])+dy*((1-dx)*im[y1,x0]+dx*im[y1,x1])


def texture_sample(img,uv):
    return bilinear(img,uv*np.array(img.shape[::-1])-.5)


def strip_audit(tri,uv,metal,paint,course,truth,rot,vertex_ids):
    faces=truth["top_0"];axis=np.asarray(course["axis"]);offsets=np.linspace(-6,6,241)
    centers=[];stations=[];zones=[];max_jump=0.;native_edges=True
    for seq in [course["segments"],*course["sideWitnesses"]]:
        previous=None;previous_ids=None
        for s in seq:
            a,b=(np.asarray(s[k])@tri[s["face"]] for k in ("a","b"))
            ids=vertex_ids[s["face"]]
            if previous is not None:
                max_jump=max(max_jump,float(np.linalg.norm(a-previous)))
                native_edges &= np.array_equal(previous_ids,np.sort(ids[np.asarray(s["a"])>1e-7]))
            previous_ids=np.sort(ids[np.asarray(s["b"])>1e-7])
            previous=b
    surface=set(map(int,faces))
    support_ok=all(s["face"] in surface for seq in [course["segments"],*course["sideWitnesses"]] for s in seq)
    lengths=dict(top=0.,bevel=0.,front=0.)
    for s in course["segments"]:
        a,b=(np.asarray(s[k])@tri[s["face"]] for k in ("a","b"))
        lengths[s["zone"]]+=float(np.linalg.norm(b-a))
        n=max(4,int(np.ceil(np.linalg.norm(b-a)/.35)));t=(np.arange(n)+.5)/n
        centers.extend(a+t[:,None]*(b-a));stations.extend(s["s0"]+(s["s1"]-s["s0"])*t);zones.extend([s["zone"]]*n)
    centers=np.asarray(centers);zones=np.asarray(zones);stations=np.asarray(stations)
    loc,error=sample_coords(centers[:,None]+offsets[None,:,None]*axis,tri[faces],uv[faces])
    a0=course["segments"][0];start=np.asarray(a0["a"])@tri[a0["face"]]
    a1=course["segments"][-1];end=np.asarray(a1["b"])@tri[a1["face"]]
    x=tri[faces].reshape(-1,3)@rot[:,0]
    panel=tri[faces].reshape(-1,3)@rot
    measured={"supportIsTrueTop":support_ok,"nativeEdgeContinuity":bool(native_edges),"maxAnchorGapMm":max_jump,"offSurfaceSamples":int((error>.04).sum()),
              "upAlignment":float(np.asarray(course["up"])@rot[:,1]),"frontAlignment":float(np.asarray(course["front"])@rot[:,2]),
              "rightFraction":float((start@rot[:,0]-x.min())/np.ptp(x)),"topStartFromUpperPlaneMm":float(panel[:,1].max()-start@rot[:,1]),
              "endFromForemostPlaneMm":float(panel[:,2].max()-end@rot[:,2]),"topMm":lengths["top"],"bevelMm":lengths["bevel"],
              "frontMm":lengths["front"],"stations":len(centers),"byZone":{z:int((zones==z).sum()) for z in ("top","bevel","front")}}
    if not support_ok or (error>.04).any():return measured
    brush=np.asarray(Image.open(BytesIO(paint["artwork"])).convert("RGBA"))[:,:,3]/255
    bx=stations/paint["style"]["repeat_mm"]%1*(brush.shape[1]-1);by=(.5-offsets/course["widthMm"])*(brush.shape[0]-1)
    xx,yy=np.broadcast_arrays(bx[:,None],by[None,:]);ideal=.95*bilinear(brush,np.stack((xx,yy),axis=-1))
    inner=abs(offsets)<=2.2;mip={}
    for size in (4096,2048,1024,512,256):
        if size>metal.width:continue
        img=metal if size==metal.width else metal.resize((size,size),Image.Resampling.BOX)
        actual=texture_sample(np.asarray(img,dtype=np.float32)/255,loc)
        details={}
        for zone in ("top","bevel","front"):
            ids=zones==zone;value=actual[ids]
            l=value[:,np.argmin(abs(offsets+3.26))]>.45;r=value[:,np.argmin(abs(offsets-3.26))]>.45
            observed=value[:,inner]>.45;expected=ideal[ids][:,inner]>.45
            union=(observed|expected).sum()
            details[zone]={"bothRails":float((l&r).mean()),"anyGold":float((value.max(1)>.45).mean()),
                           "interiorMotifIoU":float((observed&expected).sum()/union) if union else None,
                           "interiorMeanAbsMetalError":float(np.mean(abs(value[:,inner]-ideal[ids][:,inner])))}
        ink=actual>.45
        widths=[]
        for row in ink:
            if row.any():widths.append(float(np.ptp(offsets[row])+.05))
        mip[str(size)]={"zones":details,"widthP05MedianP95Mm":np.percentile(widths,[5,50,95]).tolist() if widths else None}
    measured["mips"]=mip
    return measured


def binding_mask(paint,atlas,tri,uv,truth):
    alpha=np.asarray(Image.open(BytesIO(paint["mask"])),np.float32)/255;size=paint["size"]
    area=triangle_area(tri);texarea=abs(signed_uv_area(uv));total=np.zeros(len(tri))
    for y,x,row,_,_ in atlas_samples(atlas):
        f=atlas["faces"][row]
        np.add.at(total,f,alpha[y,x]*area[f]/(texarea[f]*size**2))
    outside=np.ones(len(tri),bool);outside[truth["top_0"]]=False
    return float(total[outside].sum()/total.sum()) if total.sum() else None


def delivered(folder,mesh,records,events,truth,rot):
    saved=[e for e in events if e["tool"]=="export_glb" and e["ok"]]
    if not saved:return None
    e=saved[-1];file=folder/"session"/"exports"/Path(e["result"]["file"]).name
    paint=records[e["arguments"]["paint"]];tri,uv,images=glb_geometry(file)
    native=mesh.xyz[mesh.triangles]
    same=len(native)==len(tri) and np.max(abs(native-tri))<.001
    raw=file.read_bytes();n=struct.unpack_from("<I",raw,12)[0];header=json.loads(raw[20:20+n])
    out={"file":file.name,"sha256":sha(file),"triangles":len(tri),"geometryIntact":bool(same),"nodeCount":len(header["nodes"]),
         "meshCount":len(header["meshes"]),"materialCount":len(header.get("materials",[])),
         "mapSizes":{k:list(Image.open(BytesIO(v)).size) for k,v in images.items()},
         "embeddedMapsMatchBake":all(k in paint and hashlib.sha256(v).digest()==hashlib.sha256(paint[k]).digest() for k,v in images.items()),
         "uvOverlapPairs":overlaps(uv),"uvDegenerateCount":int(np.sum(abs(signed_uv_area(uv))==0)),
         "uvOccupied":float(abs(signed_uv_area(uv)).sum())}
    if not same:return out
    atlas=records[paint["chart"]];r=records[paint["course"]];metal=Image.open(BytesIO(images["metalRough"])).getchannel("B")
    out["atlas"]={k:atlas.get(k) for k in ("islands","gutterPx","detailDensityMultiplier","detailIslands")}
    out["islandsWithoutTexelCenter"]=paint["subpixelIslands"];out["inkTexelsByZone"]=paint["zoneInkTexels"]
    out["course"]=strip_audit(tri,uv,metal,paint,r,truth,rot,mesh.triangles)
    out["leakOutsideTopAreaFraction"]=binding_mask(paint,atlas,tri,uv,truth)
    pixels=np.asarray(metal,dtype=np.float32)/255
    probes=np.array([[1/3,1/3,1/3],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
    out["materialMetallicity"]={}
    for key,f in truth.items():
        if key.startswith("top"):continue
        coords=np.einsum("pj,fjk->fpk",probes,uv[f])
        out["materialMetallicity"][key]=float(np.average(texture_sample(pixels,coords).mean(1),weights=triangle_area(tri[f])))
    return out


def audit(name):
    folder=OUT/name;session=Session(folder/"session");state=session.read()
    assert state["status"] in ("completed","needs_input"),state["status"]
    mesh=session.load_mesh(state);records={k:r["value"] for k,r in mesh.records.items() if isinstance(r["value"],dict)}
    sealed=json.loads((folder/"sealed/source.json").read_text(encoding="utf-8"))
    rot=np.asarray(sealed["basis"]);trans=np.asarray(sealed["translationMm"])
    truth=dict(np.load(folder/"sealed/regions.npz"));assert sha(folder/"sealed/regions.npz")==sealed["maskSHA256"]
    regions,label=instances(records,truth,triangle_area(mesh.xyz[mesh.triangles]))
    events=state["events"];glb=delivered(folder,mesh,records,events,truth,rot)
    if glb:
        exp=next(e for e in reversed(events) if e["tool"]=="export_glb" and e["ok"])
        paint=records[exp["arguments"]["paint"]]
        seg=next(s for s in records[paint["course"]]["segments"] if s["zone"]=="bevel")
        point=(np.asarray(seg["a"])@mesh.xyz[mesh.triangles[seg["face"]]]-trans)@rot/1000
        dump(folder/"lip-camera.json",[float(point[0]),float(-point[2]),float(point[1])])
    uv=[v for v in records.values() if v.get("kind")=="surface-atlas/1"]
    out={"case":name,"status":state["status"],"actor":json.loads((folder/"session/transport.json").read_text())["model"],
         "toolCalls":len(events),"failedTools":[{"tool":e["tool"],"error":e["result"].get("error","")} for e in events if not e["ok"]],
         "roles":regions,"allSemanticInstances":all(v["allMatched"] for v in regions.values()),
         "semanticRoleNames":[[k,v["role"]] for k,v in records.items() if "role" in v],
         "atlasRetainedByAgent":bool(uv),"message":state["messages"][-1]["text"],"glb":glb}
    out["meetsDelivery"]=False
    if glb:
        path=glb.get("course",{});mip=path.get("mips",{}).get("4096")
        if mip:
            width=mip["widthP05MedianP95Mm"]
            out["meetsDelivery"]=bool(out["allSemanticInstances"] and glb["geometryIntact"] and glb["embeddedMapsMatchBake"]
                and glb["uvOverlapPairs"]==glb["uvDegenerateCount"]==0 and path["upAlignment"]>.99 and path["frontAlignment"]>.99
                and path["rightFraction"]>.5 and abs(path["topMm"]-120)<.01 and abs(path["frontMm"]-8)<.01
                and path["maxAnchorGapMm"]<.001 and path["nativeEdgeContinuity"] and path["supportIsTrueTop"] and width and abs(width[1]-8)<=1
                and min(z["bothRails"] for z in mip["zones"].values())>=.99 and glb["leakOutsideTopAreaFraction"]<.01
                and len(glb["mapSizes"])==3 and all(v==[4096,4096] for v in glb["mapSizes"].values()))
    # Draw the Agent's selected faces in canonical coordinates for like-for-like visual review.
    points=(mesh.xyz-trans)@rot
    np.savez_compressed(folder/"visual.npz",xyz=points/1000,tri=mesh.triangles,labels=label)
    dump(folder/"audit.json",out)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("uv","score"));p.add_argument("ids",nargs="*");a=p.parse_args()
    for name in a.ids or CASES:
        if a.action=="uv":print(name,independent_uv(OUT/name))
        else:
            r=audit(name);print(name,r["status"],r["allSemanticInstances"],r["meetsDelivery"])
