"""Independent scoring after an agent finishes. The agent process does not receive this data."""
import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from surface import asset
from surface.agent import Session
from surface.material import ink_area_by_face
from tests.kaykit_case import CASE, json_out, permutations
from tests.kaykit_score import curve_support, rig_reference
from surface.importers import read_fbx


@dataclass
class RigTruth:
    upper: np.ndarray
    left: np.ndarray
    shoulder: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray
    height: float


def mage_truth(mesh):
    full=read_fbx(CASE/"Mage.fbx")
    vp,fp,_=permutations(full)
    np.testing.assert_array_equal(vp[mesh.triangles],full.triangles[fp])
    names,joints,skin=rig_reference(CASE/"Mage.fbx")
    w=skin[vp][mesh.triangles].mean(axis=1);dominant=w.argmax(axis=1);dominant[w.sum(1)==0]=-1
    upper=dominant==names.index("upperarm.l")
    group=np.asarray(full.meta["groups"])[full.data["polygon_groups"][full.face_polygons[fp]]]
    return RigTruth(upper,group=="Mage_ArmLeft",joints["upperarm.l"],joints["lowerarm.l"],
                    joints["wrist.l"],float(np.ptp(mesh.xyz[:,1])))


def evaluate(folder,revision=None,fixture="mage"):
    session=Session(folder);state=session.header()
    if revision is None and state["status"] not in ("completed","needs_input"):
        raise ValueError("Freeze the model's result before scoring")
    rev=state["revision"] if revision is None else revision
    path=session.snapshot(rev)
    mesh=asset.load(path)
    if fixture!="mage":
        from tests.seed_holdout import truth
        ref=truth(mesh,fixture)
    else:ref=mage_truth(mesh)
    upper,left,origin,elbow=ref.upper,ref.left,ref.shoulder,ref.elbow
    L=np.linalg.norm(elbow-origin);axis=(elbow-origin)/L
    results={}
    for name,r in mesh.records.items():
        paint=r["value"]
        if not asset.is_paint(paint):continue
        n=paint["winding"];intent=mesh.records[n+"_intent"]["value"]
        ch=mesh.records[paint["chart"]]["value"]
        require_same=asset.chart_digest(ch)==paint["chartDigest"]
        assert require_same
        seg=mesh.records[n+"_path"]["value"]["anchors"]
        a=np.array([p["xyz"] for p,q in seg]);b=np.array([q["xyz"] for p,q in seg])
        faces=np.array([p["face"] for p,q in seg])
        for pair in seg:
            for pt in pair:
                np.testing.assert_allclose(pt["xyz"],np.array(pt["weights"])@mesh.xyz[mesh.triangles[pt["face"]]],atol=1e-6)
        for s,t in zip(seg,seg[1:]):
            assert (s[1]["face"]==t[0]["face"] or curve_support(s[1],mesh)==curve_support(t[0],mesh))
        np.testing.assert_allclose(a[1:],b[:-1],atol=1e-6)
        lengths=np.linalg.norm(b-a,axis=1)
        areas,bounds=ink_area_by_face(mesh,ch,intent,paint)
        chain=np.vstack((a,b[-1]))
        skeleton=np.array([origin,elbow,ref.wrist])
        if fixture=="mage":
            # Identical convention to the frozen v0.2 benchmark.
            ry=chain[:,1]-np.interp(chain[:,0],skeleton[:,0],skeleton[:,1])
            rz=chain[:,2]-np.interp(chain[:,0],skeleton[:,0],skeleton[:,2])
        else:
            side=np.eye(3)[np.argmin(abs(axis))]
            side-=np.dot(side,axis)*axis;side/=np.linalg.norm(side)
            other=np.cross(axis,side)
            ry=(chain-origin)@side;rz=(chain-origin)@other
        theta=np.unwrap(np.arctan2(rz,ry))
        turns=(theta[-1]-theta[0])/(2*np.pi)
        line_share=lengths[upper[faces]].sum()/lengths.sum()
        area_share=areas[upper].sum()/areas.sum()
        coverage=np.dot(b[-1]-a[0],axis)/L
        interval=((chain-origin)@axis)/L
        overlap=float(max(0,min(1.,interval.max())-max(0.,interval.min())))
        start_error=np.linalg.norm(a[0]-origin);h=ref.height
        axial_end_offset=np.dot(b[-1]-elbow,axis)
        inside=intent["limits"][0]<=bounds[0]<=bounds[1]<=intent["limits"][1]
        results[name]={"originalFaceSegments":len(seg),"measuredWindings":float(turns),"axialSpanFractionOfUpperArm":float(coverage),
                       "startToShoulderMm":float(start_error),"endRelativeToElbowAxiallyMm":float(axial_end_offset),
                       "pathOnWholeLeftArm":float(lengths[left[faces]].sum()/lengths.sum()),
                       "pathOnUpperArm":float(line_share),"inkAreaOnUpperArm":float(area_share),
                       "physicalInkAreaMm2":float(areas.sum()),"inkStationsMm":bounds,"insideLimits":inside,
                       "oldRouteGate":bool(line_share>=.90 and abs(abs(turns)-1)<.05 and start_error<=.05*h),
                       "fullInkGate":bool(area_share>=.90),"coverageGate":bool(coverage>=.65),
                       "startErrorFractionOfBone":float(start_error/L),"boneIntervalOverlapFraction":overlap}
    files={}; verified={}
    from surface.export import basis_matrix, METRES
    expected_xyz=mesh.xyz@basis_matrix(mesh.meta).T*METRES[mesh.meta["unit"]]
    for f in session.folder.joinpath("exports").glob("*.glb"):
        raw=f.read_bytes();length=struct.unpack_from("<I",raw,12)[0];doc=json.loads(raw[20:20+length]);pos=28+length
        maps={}; embedded={}
        for im in doc.get("images",[]):
            v=doc["bufferViews"][im["bufferView"]];start=pos+v.get("byteOffset",0)
            png_bytes=raw[start:start+v["byteLength"]]
            img=Image.open(BytesIO(png_bytes))
            img.verify();maps[im["name"]]=list(img.size)
            embedded[im["name"]]=hashlib.sha256(png_bytes).hexdigest()
        assert set(maps)>={"albedo","metalRough"} and doc.get("materials")
        files[f.name]=maps
        prims=[p for piece in doc["meshes"] for p in piece["primitives"]]
        attrs=[doc["accessors"][p["attributes"]["POSITION"]] for p in prims]
        lo=np.min([a["min"] for a in attrs],axis=0);hi=np.max([a["max"] for a in attrs],axis=0)
        complete_bounds=np.allclose([lo,hi],[expected_xyz.min(0),expected_xyz.max(0)],atol=2e-6,rtol=2e-5)
        tris=sum(doc["accessors"][p["indices"]]["count"]//3 for p in prims if p.get("mode",4)==4)
        matching=[k for k in results if all(key in mesh.records[k]["value"] and
                  hashlib.sha256(mesh.records[k]["value"][key]).hexdigest()==value for key,value in embedded.items())]
        verified[f.name]={"completeBounds":bool(complete_bounds),"triangles":int(tris),
                          "matchesMaterial":matching,"sha256":hashlib.sha256(raw).hexdigest(),
                          "samplerWrapT":doc["samplers"][0]["wrapT"]}
    marks={k:{"position":r["value"]["position"],"uncertainty":r["value"]["uncertainty"],
              "toShoulderMm":float(np.linalg.norm(np.array(r["value"]["position"])-origin)),
              "toElbowMm":float(np.linalg.norm(np.array(r["value"]["position"])-elbow))}
           for k,r in mesh.records.items() if isinstance(r["value"],dict) and r["value"].get("kind")=="landmark"}
    answer={"session":state["id"],"scoredRevision":rev,"assetSHA256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "fixture":fixture,"status":state["status"],"task":state["task"],"paint":results,"landmarks":marks,"exportedMaps":files}
    answer["passed"]=bool(results and files and state["status"]=="completed" and
                          all(r["oldRouteGate"] and r["fullInkGate"] and r["coverageGate"] and r["insideLimits"] for r in results.values()))
    answer["verifiedExports"]=verified
    exports=[e for e in session.read()["events"] if e["ok"] and e["tool"]=="export_glb" and
             e["revision"]<=rev and not e["arguments"].get("only_chart")]
    active=exports[-1] if exports else None
    selected=active["arguments"]["paint"] if active else None
    final_name=Path(active["result"]["file"]).name if active else None
    check=verified.get(final_name,{})
    reply=results.get(selected,{})
    answer["finalDelivery"]={"paint":selected,"file":final_name,"passed":bool(
        active and state["status"]=="completed" and check.get("completeBounds") and
        check.get("triangles",0)>=len(mesh.triangles) and selected in check.get("matchesMaterial",[]) and
        all(reply.get(k) for k in ("oldRouteGate","fullInkGate","coverageGate","insideLimits")))}
    json_out(session.folder/f"score-rev-{rev:03}.json",answer)
    return answer


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("session",type=Path);p.add_argument("--revision",type=int)
    p.add_argument("--fixture",choices=("mage","seed","twist"),default="mage")
    a=p.parse_args();print(json.dumps(evaluate(a.session,a.revision,a.fixture),ensure_ascii=True))
