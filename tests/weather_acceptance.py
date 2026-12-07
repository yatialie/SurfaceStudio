"""Audit a real logged-in Agent delivery, its GLB channels, exported masks and original model."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
from zipfile import ZipFile

import numpy as np
from PIL import Image

from surface import asset
from surface.agent import Session
from surface.prop_material import atlas_samples
from tests.intrinsic_acceptance import decode_glb,geometry_checks
from tests.machine_case import OUT as MACHINE
from tests.prop_holdout import ROOT,dump,sha
from tests.prop_holdout_score import texture_sample,triangle_area


OUT=ROOT/"validation/material-studio-060"


def decode(data,mode=None):
    with Image.open(BytesIO(data)) as im:return np.array(im.convert(mode) if mode else im)


def score(session_path,folder):
    folder.mkdir(parents=True,exist_ok=True);s=Session(session_path);state=s.read()
    mesh=s.load_mesh(state);outcome=state["outcome"];receipt=outcome["delivery"];ticket=outcome["textureSet"]
    assert state["status"]=="completed" and receipt["application"]=="weathered"
    glb=s.folder/"exports"/receipt["file"];bundle=s.folder/"exports"/ticket["file"]
    assert sha(glb)==receipt["sha256"] and sha(bundle)==ticket["sha256"]
    records={k:r["value"] for k,r in mesh.records.items() if isinstance(r["value"],dict)}
    p=records[receipt["paint"]];base=records[p["basePaint"]];atlas=records[p["chart"]]
    original=asset.load(ROOT/"examples/Espresso-PBR-050.surfasset").records["Espresso_4K_PBR"]["value"]
    for k in ("albedo","metalRough","normal","mask","artwork"):assert base[k]==original[k]
    tri,uv,parents,owners,nodes,images=decode_glb(glb)
    native=mesh.xyz[mesh.triangles];geometry=geometry_checks(tri,uv,parents,native,atlas)
    assert all(p[k]==v for k,v in images.items())
    raw=glb.read_bytes();n=struct.unpack_from("<I",raw,12)[0];doc=json.loads(raw[20:20+n])
    mat=doc["materials"][0];assert mat["occlusionTexture"]["index"]==mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]
    info=json.loads((MACHINE/"cold/inspection.json").read_text(encoding="utf-8"))
    for a,b in info["pairs"]:assert nodes[b]["parent"]==a
    size=p["size"];assert size==4096
    with ZipFile(bundle) as z:
        assert z.testzip() is None;manifest=json.loads(z.read("material.json"))
        for file,hash_ in manifest["hashes"].items():assert hashlib.sha256(z.read(file)).hexdigest()==hash_
        mr=decode(images["metalRough"],"RGB");old_mr=decode(base["metalRough"],"RGB")
        for col,file in enumerate(("AmbientOcclusion.png","Roughness.png","Metallic.png")):
            assert np.array_equal(mr[:,:,col],decode(z.read(file),"L"))
        ng=decode(images["normal"],"RGB");nx=decode(z.read("NormalDX.png"),"RGB")
        assert np.array_equal(ng[:,:,[0,2]],nx[:,:,[0,2]]) and np.all(ng[:,:,1]==255-nx[:,:,1]);del nx
        order=[v["name"] for v in manifest["layers"]];assert order==p["stackLayers"]
        masks={v["name"]:decode(z.read(v["mask"]),"L") for v in manifest["layers"] if v.get("mask")}
        relief=decode(z.read("Relief16.png"));assert relief.dtype.itemsize>=2
        mm=p["reliefRangeMm"];height=np.asarray(relief,dtype=np.float32)/65535*(mm[1]-mm[0])+mm[0]
        combined=decode(z.read("CombinedWear.png"),"L")
    old_rgb=decode(base["albedo"],"RGB");new_rgb=decode(images["albedo"],"RGB");text=decode(base["mask"],"L")
    faces=atlas["faces"];cells=native[faces].copy();rows=atlas["refinedRows"];cells[rows]=atlas["cornerBarycentric"]@cells[rows]
    world=triangle_area(cells);uvw=atlas["cornerUV"];ab=uvw[:,1]-uvw[:,0];ac=uvw[:,2]-uvw[:,0]
    weight=world/(abs(ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0])*size**2*.5)
    truth=dict(np.load(MACHINE/"sealed/regions.npz"));area_by_role={k:np.isin(faces,t) for k,t in truth.items()}
    scope={};finish=np.full(len(native),base["style"]["default"],object)
    for v in base["layers"]:finish[records[v["part"]]["faces"]]=v["material"]
    for k in masks:
        v=records[k];f=np.unique(np.concatenate([records[t]["faces"] for t in v["targets"]]))
        for t in v["exclude"]:f=np.setdiff1d(f,records[t]["faces"])
        if v["finishes"]:f=f[np.isin(finish[f],v["finishes"])]
        scope[k]=np.isin(faces,f)
    results={k:dict(effect=records[k]["effect"],area=0.,leak=0,topWeight=0.,beforeMetal=0.,afterMetal=0.,
                    beforeRough=0.,afterRough=0.,reliefMm=0.,changedNormalPixels=0,peakAlpha=0) for k in masks}
    protected=0;protected_changed=0;unexplained=0;total_area=0;changed_area=0;ao_samples=[];normal_old=decode(base["normal"],"RGB")
    tooth={k:[] for k in ("chip","stain","mineral","scratch","oil")};stain_moments={}
    rng=np.random.default_rng(6118)
    for yy,xx,row,u,v in atlas_samples(atlas):
        w=weight[row];total_area+=w.sum();co=combined[yy,xx]
        changed=np.max(abs(new_rgb[yy,xx].astype(int)-old_rgb[yy,xx]),axis=1)>2
        changed|=np.max(abs(mr[yy,xx,1:].astype(int)-old_mr[yy,xx,1:]),axis=1)>2
        unexplained+=int(((co==0)&changed).sum());changed_area+=w[changed].sum()
        pr=(text[yy,xx]==255)&area_by_role["right_panel"][row];protected+=int(pr.sum());protected_changed+=int((pr&changed).sum())
        deformed=(np.max(abs(ng[yy,xx].astype(int)-normal_old[yy,xx]),axis=1)>2)
        for name,im in masks.items():
            r=results[name];alpha=im[yy,xx]/255;inside=scope[name][row];r["leak"]+=int(((alpha>0)&~inside).sum())
            r["area"]+=float(w@alpha);r["peakAlpha"]=max(r["peakAlpha"],float(alpha.max(initial=0)))
            high=alpha>=.45
            if not high.any():continue
            dw=w[high];r["topWeight"]+=float(dw.sum())
            for index,k0,k1 in ((1,"beforeRough","afterRough"),(2,"beforeMetal","afterMetal")):
                r[k0]+=float(dw@old_mr[yy[high],xx[high],index])/255;r[k1]+=float(dw@mr[yy[high],xx[high],index])/255
            r["reliefMm"]+=float(dw@height[yy[high],xx[high]]);r["changedNormalPixels"]+=int(deformed[high].sum())
            effect=r["effect"]
            if effect=="stain":
                ids=np.flatnonzero(high);pts=cells[row[ids]]
                positions=pts[:,0]+u[ids,None]*(pts[:,1]-pts[:,0])+v[ids,None]*(pts[:,2]-pts[:,0])
                stain_moments[name]=stain_moments.get(name,np.zeros(3))+dw@positions
            if effect in tooth:
                pick=np.flatnonzero(high)[::max(1,int(high.sum())//12)]
                pts=cells[row[pick]];xyz=pts[:,0]+u[pick,None]*(pts[:,1]-pts[:,0])+v[pick,None]*(pts[:,2]-pts[:,0])
                tooth[effect].extend(xyz.tolist())
        pick=np.flatnonzero(rng.random(len(row))<.0007)
        if len(pick):
            pts=cells[row[pick]];xyz=pts[:,0]+u[pick,None]*(pts[:,1]-pts[:,0])+v[pick,None]*(pts[:,2]-pts[:,0])
            source=faces[row[pick]];norm=np.cross(native[source,1]-native[source,0],native[source,2]-native[source,0]);norm/=np.linalg.norm(norm,axis=1,keepdims=True)
            groups=mesh.data["corner_normal"][mesh.data["triangle_corners"][source]];present=np.all(groups>=0,axis=1)
            if present.any():
                basis=native[source[present],1:]-native[source[present],:1]
                coord=np.einsum("ni,nij->nj",xyz[present]-native[source[present],0],np.linalg.pinv(basis))
                bary=np.column_stack((1-coord.sum(1),coord));smooth=np.einsum("ni,nij->nj",bary,mesh.data["normals"][groups[present]])
                smooth/=np.maximum(np.linalg.norm(smooth,axis=1,keepdims=True),1e-15);norm[present]=np.where(((smooth*norm[present]).sum(1)>.2)[:,None],smooth,norm[present])
            ao_samples.append(np.column_stack((xyz,norm,mr[yy[pick],xx[pick],0]/255)))
    assert not unexplained and protected and not protected_changed
    for k,r in results.items():
        assert r["leak"]==0 and r["area"]>0,(k,r)
        for key in ("afterMetal","beforeMetal","afterRough","beforeRough","reliefMm"):r[key]=r[key]/r["topWeight"] if r["topWeight"] else None
    probes=np.vstack(ao_samples);bins=np.minimum((probes[:,-1]*5).astype(int),4)
    probes=np.concatenate([a[rng.choice(len(a),min(200,len(a)),replace=False)] for b in range(5) if len(a:=probes[bins==b])])
    np.save(folder/"ao-probes.npy",probes,allow_pickle=False)
    np.savez_compressed(folder/"detail-points.npz",**{k:np.asarray(v)[::max(1,len(v)//1800)] for k,v in tooth.items() if v})
    info.update(glb=str(glb.resolve()),weather=True,aoRadius=p["aoSettings"]["radiusMm"],details={k:np.median(v,axis=0).tolist() for k,v in tooth.items() if v},
                credit=str((MACHINE/"CREDIT.txt").resolve()),baseGlb=str(next((MACHINE/"cold/session/exports").glob("*.glb")).resolve()))
    if stain_moments:
        main=max(stain_moments,key=lambda k:results[k]["topWeight"])
        info["stainCenter"]=(stain_moments[main]/results[main]["topWeight"]).tolist()
    dump(folder/"inspection.json",info)
    for dest in (folder,glb.parent):
        shutil.copyfile(MACHINE/"CREDIT.txt",dest/"CREDIT.txt");shutil.copyfile(MACHINE/"source/LICENSE.TXT",dest/"LICENSE.TXT")
    result={"state":state["status"],"paint":receipt["paint"],"glb":str(glb.resolve()),"textureSet":str(bundle.resolve()),
            "glbSHA256":sha(glb),"zipSHA256":sha(bundle),"layerOrder":order,"layerMeasurements":results,"status":state["status"],
            "geometry":geometry,"nodes":len(nodes),"referencePaintUnmodified":True,"atlasSurfaceAreaMm2":total_area,
            "changedAreaFraction":changed_area/total_area,"protectedPrintSamples":protected,"protectedChanged":protected_changed,
            "unexplainedSamples":unexplained,"aoProbeCount":len(probes),"aoGeometry":p["aoReport"],"reliefRangeMm":mm,
            "sources":{k:{"size":v["size"],"hashes":v["mapHashes"],"provenance":v["provenance"]} for k,v in records.items() if v.get("kind")=="texture-source/1"}}
    dump(folder/"score.json",result);return result


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("session");parser.add_argument("result");a=parser.parse_args()
    r=score(OUT/a.session,OUT/a.result);print(r["status"],len(r["layerOrder"]),r["changedAreaFraction"],r["geometry"]["renderTriangles"])
