"""Score the cold session against sealed face masks and sample the actual GLB metallic texture."""
import argparse
import hashlib
from io import BytesIO
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import shapely
from shapely import STRtree

from surface.agent import Session
from tests.desk_fixture import CASE


def glb_geometry(file):
    raw=file.read_bytes();n=struct.unpack_from("<I",raw,12)[0]
    doc=json.loads(raw[20:20+n]);blob=raw[28+n:]
    def view(i):
        x=doc["bufferViews"][i];off=x.get("byteOffset",0);return blob[off:off+x["byteLength"]]
    def array(i):
        a=doc["accessors"][i];width={"VEC3":3,"VEC2":2,"SCALAR":1}[a["type"]]
        return np.frombuffer(view(a["bufferView"]),{5126:"<f4",5125:"<u4"}[a["componentType"]]).reshape(-1,width)
    primitives=doc["meshes"][0]["primitives"];assert len(primitives)==1
    pr=primitives[0];t=array(pr["indices"]).reshape(-1,3);at=pr["attributes"]
    imgs={im["name"]:view(im["bufferView"]) for im in doc["images"]}
    return array(at["POSITION"])[t].astype(float)*1000,array(at["TEXCOORD_0"])[t].astype(float),imgs


def overlaps(uv):
    polys=shapely.polygons(uv);tree=STRtree(polys);count=0
    for i in range(0,len(uv),128):
        a,b=tree.query(polys[i:i+128]);a+=i;k=a<b
        count+=int(shapely.relate_pattern(polys[a[k]],polys[b[k]],"2********").sum())
    return count


def read_strip(points,tri,uv,metal):
    flat=points.reshape(-1,3);best=np.full(len(flat),1e30);coords=np.zeros((len(flat),2))
    for xyz,tex in zip(tri,uv):
        ab=xyz[1]-xyz[0];ac=xyz[2]-xyz[0]
        basis=np.stack((ab,ac),axis=1);local=(flat-xyz[0])@np.linalg.pinv(basis).T
        d=np.linalg.norm(xyz[0]+local@basis.T-flat,axis=1)
        hit=(local.min(1)>=-1e-5)&(local.sum(1)<=1+1e-5)&(d<best)
        coords[hit]=tex[0]+local[hit]@(tex[1:]-tex[0])
        best[hit]=d[hit]
    assert best.max()<.04,("Points off original tabletop",best.max())
    xy=coords*np.array(metal.shape[::-1])-.5
    i=np.floor(xy).astype(int);u,v=(xy-i).T;x,y=i.T
    val=(1-v)*((1-u)*metal[y,x]+u*metal[y,x+1])+v*((1-u)*metal[y+1,x]+u*metal[y+1,x+1])
    return val.reshape(points.shape[:-1])


def score(folder,out):
    session=Session(folder);state=session.read();assert state["status"]=="completed"
    mesh=session.load_mesh(state);record={k:r["value"] for k,r in mesh.records.items()}
    paint=next(p for p in record.values() if p.get("kind")=="prop-paint/1")
    course=record[paint["course"]];atlas=record[paint["chart"]]
    file=next((folder/"exports").glob("*.glb"));tri,uv,images=glb_geometry(file)
    native=mesh.xyz[mesh.triangles];assert len(native)==len(tri) and np.max(abs(tri-native))<.001
    for k,v in images.items():assert hashlib.sha256(v).digest()==hashlib.sha256(paint[k]).digest()
    areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    truth=np.load(CASE/"reference/regions.npz");objects={}
    for role,names in (("tabletop",["tabletop"]),("drawer",["upper_drawer","lower_drawer"]),("handle",["upper_handle","lower_handle"])):
        predicted=[(k,v["faces"]) for k,v in record.items() if v.get("role")==role];a=np.zeros((len(names),len(predicted)))
        for i,name in enumerate(names):
            for j,(_,pred) in enumerate(predicted):
                a[i,j]=areas[np.intersect1d(truth[name],pred)].sum()/areas[np.union1d(truth[name],pred)].sum()
        ri,ci=linear_sum_assignment(-a)
        objects[role]={"referenceInstances":len(names),"predictedInstances":len(predicted),
                       "matches":[{"source":names[i],"predicted":predicted[j][0],"areaIoU":float(a[i,j])} for i,j in zip(ri,ci)]}
    table=truth["tabletop"];seg=course["segments"]
    def xyz(s,k):return np.asarray(s[k])@native[s["face"]]
    jumps=[];bad=[]
    for line in [seg,*course["sideWitnesses"]]:
        for a,b in zip(line,line[1:]):
            jumps.append(np.linalg.norm(xyz(a,"b")-xyz(b,"a")))
            va=mesh.triangles[a["face"]][np.array(a["b"])>1e-7];vb=mesh.triangles[b["face"]][np.array(b["a"])>1e-7]
            if not np.array_equal(np.sort(va),np.sort(vb)):bad.append([a["face"],b["face"]])
    assert not bad and max(jumps,default=0)<1e-6
    metal=np.asarray(Image.open(BytesIO(images["metalRough"])))[:,:,2].astype(np.float32)/255
    axis=np.array(course["axis"]);offsets=np.arange(-6,6.001,.05)
    pos=[];zones=[]
    for s in seg:
        a=xyz(s,"a");b=xyz(s,"b");length=np.linalg.norm(b-a)
        n=max(3,int(np.ceil(length/.35)));t=(np.arange(n)+.5)/n
        pos.extend(a+t[:,None]*(b-a));zones.extend([s["zone"]]*n)
    pos=np.asarray(pos);values=read_strip(pos[:,None,:]+offsets[None,:,None]*axis,tri[table],uv[table],metal)
    widths=[];covered={};rails={}
    for row in values:
        ink=offsets[row>.45]
        if len(ink):widths.append(ink[-1]-ink[0]+.05)
    for zone in ("top","bevel","front"):
        rows=values[np.asarray(zones)==zone]
        covered[zone]=float(np.mean(rows.max(axis=1)>.45))
        rails[zone]=[float(np.mean(rows[:,abs(offsets-sign*3.26)<.04].max(1)>.45)) for sign in (-1,1)]
    # Use all in-surface mask texels. Account for local UV area when integrating in square mm.
    mask=np.asarray(Image.open(BytesIO(paint["mask"])),float)/255
    size=paint["size"];texarea=abs((uv[:,1,0]-uv[:,0,0])*(uv[:,2,1]-uv[:,0,1])-(uv[:,1,1]-uv[:,0,1])*(uv[:,2,0]-uv[:,0,0]))/2
    assert np.all(texarea>0) and np.all((uv>=0)&(uv<=1))
    from surface.prop_material import atlas_samples
    perface=np.zeros(len(tri));mx=0
    drawer=np.union1d(truth["upper_drawer"],truth["lower_drawer"])
    for y,x,r,u,v in atlas_samples(atlas):
        np.add.at(perface,r,mask[y,x]*areas[r]/(texarea[r]*size**2))
        take=np.isin(r,drawer)
        if take.any():mx=max(mx,float(metal[y[take],x[take]].max()))
    output={"glb":str(file),"glbSHA256":hashlib.sha256(file.read_bytes()).hexdigest(),"model":json.loads((folder/"transport.json").read_text())["model"],
            "toolCalls":len(state["events"]),"revision":state["revision"],"objects":objects,"triangles":len(tri),"resolution":size,
            "uv":{"islands":atlas["islands"],"occupied":float(texarea.sum()),"positiveAreaIntersections":overlaps(uv),
                  "subpixelIslands":paint["subpixelIslands"],"gutterPixels":atlas["gutterPx"]},
            "course":{"topMm":course["topMm"],"bevelMm":course["bevelArcMm"],"frontMm":course["frontMm"],
                      "maxJunctionGapMm":max(jumps,default=0),"allThreeProfilesShareNativeEdges":not bad,
                      "testedLongitudinalStations":len(pos),"goldAtEveryStationFractionByZone":covered,"fixedRailFractionsByZone":rails,
                      "widthMmP05MedianP95":np.percentile(widths,[5,50,95]).tolist(),"samplesEveryTransverseMm":.05,
                      "inkAreaOutsideTabletopFraction":float(max(0,1-perface[table].sum()/perface.sum())),
                      "maxDrawerMetallic":mx,"inkTexelsByZone":paint["zoneInkTexels"]}}
    assert output["uv"]["positiveAreaIntersections"]==0
    out.write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding="utf-8");return output


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("session",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args();print(json.dumps(score(args.session,args.out),ensure_ascii=True))
