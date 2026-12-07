"""Independent glTF and physical sampling checks. Native triangles and face masks come from the sealed 0.3.0 inputs."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from surface import asset
from surface.agent import Session
from surface.export import export_model
from surface.prop_material import bake_prop
from surface.prop_uv import auto_atlas
from surface.topology import Patch
from tests.desk_score import overlaps
from tests.prop_holdout import CASES, OUT as OLD, ROOT, dump, sha
from tests.prop_holdout_score import bilinear, instances, sample_coords, texture_sample, triangle_area


OUT=ROOT/"validation/intrinsic-040"


def decode_glb(file):
    raw=file.read_bytes();n=struct.unpack_from("<I",raw,12)[0];doc=json.loads(raw[20:20+n]);blob=raw[28+n:]
    def view(i):
        v=doc["bufferViews"][i];offset=v.get("byteOffset",0);return blob[offset:offset+v["byteLength"]]
    def array(i):
        a=doc["accessors"][i];w={"VEC3":3,"VEC2":2,"SCALAR":1}[a["type"]]
        return np.frombuffer(view(a["bufferView"]),{5126:"<f4",5125:"<u4"}[a["componentType"]]).reshape(-1,w)
    points=[];uv=[];owners=[];nodes=[];parents=[];partmap={}
    def visit(i,parent,pivot):
        node=doc["nodes"][i];world=pivot+np.array(node.get("translation",[0.,0.,0.]))
        name=node["name"];partmap[name]={"parent":parent,"role":node["extras"]["surfaceRole"]}
        if "mesh" in node:
            for pr in doc["meshes"][node["mesh"]]["primitives"]:
                if pr.get("mode",4)!=4:continue
                ids=array(pr["indices"]).reshape(-1,3);attrs=pr["attributes"]
                points.append((array(attrs["POSITION"])[ids].astype(float)+world)*1000)
                uv.append(array(attrs["TEXCOORD_0"])[ids].astype(float))
                parents.append(array(pr["extras"]["surfaceSourceFaceAccessor"]).ravel())
                owners.extend([name]*len(ids))
        nodes.append(i)
        for j in node.get("children",[]):visit(j,name,world)
    for root in doc["scenes"][doc.get("scene",0)]["nodes"]:visit(root,None,np.zeros(3))
    assert len(set(nodes))==len(doc["nodes"])==len(nodes)
    images={im["name"]:view(im["bufferView"]) for im in doc["images"]}
    return np.concatenate(points),np.concatenate(uv),np.concatenate(parents),np.array(owners),partmap,images


def geometry_checks(tri,uv,parents,native,atlas):
    source=native[parents];basis=source[:,1:]-source[:,:1]
    local=(tri-source[:,:1])@np.linalg.pinv(basis)
    projection=source[:,:1]+local@basis
    deviation=np.linalg.norm(tri-projection,axis=2).max()
    fraction=np.bincount(parents,weights=triangle_area(tri),minlength=len(native))/triangle_area(native)
    outside=max(0.,float(-local.min()),float(local.sum(2).max()-1))
    overlap=overlaps(uv)
    order=np.argsort(parents,kind="stable")
    assert np.array_equal(parents[order],atlas["faces"])
    reference=native[atlas["faces"]].copy()
    rows=atlas["refinedRows"];reference[rows]=atlas["cornerBarycentric"]@reference[rows]
    corner_error=np.linalg.norm(tri[order]-reference,axis=2)
    precision=float(corner_error.max())
    # The relative area of a submicron-wide sliver is ill-conditioned in float32.
    # Instead certify *every* exported corner and bound the area error by its measured position error.
    perimeter=np.linalg.norm(reference-np.roll(reference,1,axis=1),axis=2).sum(1)
    error_budget=np.bincount(parents[order],weights=2*precision*(perimeter+3*precision),minlength=len(native))
    abs_area_error=np.abs((fraction-1)*triangle_area(native))
    assert precision<.001 and deviation<.001 and np.all(abs_area_error<=error_budget+1e-7) and overlap==0
    return {"nativeFaces":len(native),"renderTriangles":len(tri),"maxSurfaceDeviationMm":float(deviation),
            "maxCornerErrorMm":precision,
            "maxAreaFractionError":float(np.max(abs(fraction-1))),"maxBarycentricOvershoot":outside,"uvOverlapPairs":overlap}


def mip_audit(mesh,r,paint,tri,uv,parents,metal,truth):
    native=mesh.xyz[mesh.triangles];points=[];station=[];zones=[];lengths={"top":0.,"bevel":0.,"front":0.}
    gap=0.;changes=0
    for seq in [r["segments"],*r["sideWitnesses"]]:
        for l,h in zip(seq,seq[1:]):
            a=np.asarray(l["b"]);b=np.asarray(h["a"])
            gap=max(gap,np.linalg.norm(a@native[l["face"]]-b@native[h["face"]]))
            va=np.sort(mesh.triangles[l["face"]][a>1e-7]);vb=np.sort(mesh.triangles[h["face"]][b>1e-7])
            if not np.array_equal(va,vb):changes+=1
    assert gap<.00011 and (changes==0 or ("contact" in r and changes==3)),(gap,changes)
    for s in r["segments"]:
        a,b=[np.asarray(s[k])@native[s["face"]] for k in ("a","b")];length=np.linalg.norm(b-a);lengths[s["zone"]]+=length
        n=max(4,int(np.ceil(length/.35)));t=(np.arange(n)+.5)/n
        points.extend(a+t[:,None]*(b-a));station.extend(s["s0"]+(s["s1"]-s["s0"])*t);zones.extend([s["zone"]]*n)
    offsets=np.linspace(-6,6,241);probes=np.asarray(points)[:,None]+offsets[None,:,None]*np.asarray(r["axis"])
    selected=np.isin(parents,truth["top_0"]);coords,errors=sample_coords(probes,tri[selected],uv[selected])
    assert errors.max()<.04,(errors.max(),"Outside the reference top")
    tile=np.asarray(Image.open(BytesIO(paint["artwork"])).convert("RGBA"))[:,:,3].astype(float)/255
    xx,yy=np.broadcast_arrays((np.asarray(station)/paint["style"]["repeat_mm"]%1)[:,None]*(tile.shape[1]-1),
                              (.5-offsets/r["widthMm"])[None,:]*(tile.shape[0]-1))
    ideal=.95*bilinear(tile,np.stack((xx,yy),axis=-1));inner=abs(offsets)<=2.2;mips={}
    for size in (4096,2048,1024,512,256):
        img=metal if size==metal.width else metal.resize((size,size),Image.Resampling.BOX)
        val=texture_sample(np.asarray(img).astype(np.float32)/255,coords)
        out={}
        for z in lengths:
            rows=np.asarray(zones)==z;sub=val[rows];inside=sub[:,inner]>.45;expected=ideal[rows][:,inner]>.45
            rails=sub[:,[np.argmin(abs(offsets+3.26)),np.argmin(abs(offsets-3.26))]]
            union=(inside|expected).sum()
            out[z]={"bothRails":float((rails>.45).all(1).mean()),"motifIoU":float((inside&expected).sum()/union) if union else None}
        widths=[np.ptp(offsets[row>.45])+.05 for row in val if (row>.45).any()]
        mips[str(size)]={"zones":out,"widthMedianMm":float(np.median(widths)) if widths else None}
    return {"physicalLengthMm":lengths,"mips":mips,"probes":len(points),"maxGapMm":float(gap),"nativeAddressTransfers":changes}


def evaluate(folder,original,mesh,paint_name,file):
    truth=dict(np.load(OLD/original/"sealed/regions.npz"));records={k:r["value"] for k,r in mesh.records.items() if isinstance(r["value"],dict)}
    paint=records[paint_name];atlas=records[paint["chart"]];native=mesh.xyz[mesh.triangles]
    tri,uv,parents,owners,nodes,images=decode_glb(file);g=geometry_checks(tri,uv,parents,native,atlas)
    assert set(images)=={"albedo","metalRough","normal"} and all(v==paint[k] for k,v in images.items())
    metal=Image.open(BytesIO(images["metalRough"])).getchannel("B");size=metal.width
    recognition,_=instances(records,truth,triangle_area(native))
    # Test that moving a drawer transforms its own handle, via the actual node tree.
    named={}
    for role in ("drawer","handle"):
        for match in recognition[role]["matched"]:
            name=match["prediction"];f=truth[match["ref"]]
            owning=np.unique(owners[np.isin(parents,f)]);assert name in nodes
            for child in owning:
                while child!=name and child is not None:child=nodes[child]["parent"]
                assert child==name,(name,owning)
            named[name]=nodes[name]
    drawers={x["prediction"] for x in recognition["drawer"]["matched"]}
    handles={x["prediction"] for x in recognition["handle"]["matched"]}
    assert all(nodes[k]["parent"] in drawers for k in handles),(nodes,recognition)
    source=json.loads((OLD/original/"sealed/source.json").read_text(encoding="utf-8"))
    rot=np.asarray(source["basis"]);trans=np.asarray(source["translationMm"])
    canonical=(native-trans)@rot
    pairs=[]
    for h in recognition["handle"]["matched"]:
        pts=canonical[truth[h["ref"]]].reshape(-1,3);c=(pts.min(0)+pts.max(0))/2
        def on_panel(d):
            xyz=canonical[truth[d["ref"]]].reshape(-1,3);lo=xyz.min(0)[:2];hi=xyz.max(0)[:2]
            return (np.linalg.norm(np.maximum(0,np.maximum(lo-c[:2],c[:2]-hi))),np.linalg.norm((lo+hi)/2-c[:2]))
        drawer=min(recognition["drawer"]["matched"],key=on_panel)["prediction"]
        assert nodes[h["prediction"]]["parent"]==drawer,(h,drawer,nodes[h["prediction"]])
        pairs.append([drawer,h["prediction"]])
    out={"file":str(file.relative_to(folder)),"sha256":sha(file),"chart":paint["chart"],"paint":paint_name,"application":paint["application"],
         "size":size,"geometry":g,"nodes":nodes,"recognition":recognition,"handlesParented":len(handles),"drawerHandlePairs":pairs,
         "occupancy":atlas["occupancy"],"islands":atlas["islands"],"sampling":atlas.get("sampling"),
         "subpixelIslands":paint["subpixelIslands"]}
    if paint["course"]:
        r=records[paint["course"]];out["detail"]=mip_audit(mesh,r,paint,tri,uv,parents,metal,truth)
        out["contact"]=r.get("contact")
        seg=next(s for s in r["segments"] if s["zone"]=="bevel");point=(np.asarray(seg["a"])@native[seg["face"]]-trans)@rot/1000
        dump(folder/"lip-camera.json",[float(point[0]),float(-point[2]),float(point[1])])
        assert min(z["bothRails"] for z in out["detail"]["mips"]["1024"]["zones"].values())>=.99
        assert abs(out["detail"]["mips"]["4096"]["widthMedianMm"]-8)<1
        from surface.prop_material import atlas_samples
        mask=np.asarray(Image.open(BytesIO(paint["mask"])).convert("L"));leaks=0
        eligible=np.isin(atlas["faces"],truth["top_0"])
        for y,x,rows,_,_ in atlas_samples(atlas):leaks+=int(np.count_nonzero(mask[y[~eligible[rows]],x[~eligible[rows]]]))
        out["outsideInkTexels"]=leaks;assert leaks==0
    # Deliverable used by independent Blender QA, without original author names at inference time.
    _,labels=instances(records,truth,triangle_area(native))
    np.savez_compressed(folder/"visual.npz",xyz=(mesh.xyz-trans)@rot/1000,tri=mesh.triangles,labels=labels)
    (folder/"CREDIT.txt").write_bytes((OLD/original/"CREDIT.txt").read_bytes())
    dump(folder/"review-input.json",{"reference":str(OLD/original/"sealed/source.json"),"glb":str(file.resolve()),
                                      "triangles":len(tri),"movePairs":pairs})
    dump(folder/"audit.json",out);return out


def controlled(name):
    source="A" if name=="upright" else "paired-replay";key="A" if name=="upright" else "D"
    old=Session(OLD/source/"session");mesh=old.load_mesh(old.header())
    records={k:r["value"] for k,r in mesh.records.items()}
    paint=next(v for v in records.values() if v.get("kind")=="prop-paint/1")
    course=records[paint["course"]];target=records[course["part"]]
    mesh.records={k:r for k,r in mesh.records.items() if r["value"].get("kind") in ("surface-region/1","edge-course/1","surface-index/1")}
    atlas=auto_atlas(Patch(mesh),4096,12,course,target_size=1024,feature_mm=1,min_texels=3)
    layers=[(records[l["part"]]["faces"],l["material"],l.get("grain")) for l in paint["layers"]]
    value=bake_prop(mesh,atlas,course,target,layers,paint["artwork"],paint["style"])
    value.update(chart="intrinsicUV",course=paint["course"],layers=paint["layers"],bindings=paint["bindings"])
    mesh.records["intrinsicUV"]={"source":"controlled rigid replay","value":atlas}
    mesh.records["deskPBR"]={"source":"controlled rigid replay","value":value}
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    asset.save(mesh,folder/"desk.surfasset");mesh=asset.load(folder/"desk.surfasset")
    file=folder/"desk.glb";export_model(mesh,file,paint_name="deskPBR")
    result=evaluate(folder,key,mesh,"deskPBR",file)
    print(name,result["geometry"],result["occupancy"])


def cold(name):
    folder=OUT/name;s=Session(folder/"session");state=s.read();mesh=s.load_mesh(state)
    receipt=state["outcome"]["delivery"];assert receipt,(name,state["messages"][-1])
    assert receipt["revision"]==state["revision"]
    file=s.folder/"exports"/receipt["file"];assert receipt["sha256"]==sha(file)
    result=evaluate(folder,name,mesh,receipt["paint"],file)
    print(name,state["status"],result["application"],result["handlesParented"])


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=("controlled","cold"));parser.add_argument("cases",nargs="+")
    args=parser.parse_args()
    for case in args.cases:(controlled if args.mode=="controlled" else cold)(case)
