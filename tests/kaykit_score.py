"""Reveal the FBX only after the geometry-only result has been written and hashed."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import ufbx
from PySide6.QtGui import QImage

from surface import asset
from surface.importers import read_fbx
from surface.sections import section
from surface.topology import Patch
from tests.kaykit_case import CASE, digest, json_out, permutations


def load_texture():
    image = QImage(str(CASE/"mage_texture.png")).convertToFormat(QImage.Format.Format_RGBA8888)
    assert not image.isNull()
    return np.frombuffer(image.bits(),np.uint8).reshape(image.height(), image.bytesPerLine()//4, 4)[:,:image.width(),:3].copy()


def sample_rgb(image, uv):
    h,w = image.shape[:2]
    return image[np.clip(((1-uv[...,1])*h).astype(int),0,h-1),
                 np.clip((uv[...,0]*w).astype(int),0,w-1)]


def rig_reference(source):
    scene = ufbx.load_file(str(source.resolve()),ignore_animation=True,ignore_embedded=True,load_external_files=False)
    settings = scene.settings
    scale = settings.unit_meters*1000
    clusters, meshes = list(scene.skin_clusters), list(scene.meshes)
    keep = [scene,settings,*clusters,*meshes]
    joints = {}
    for cluster in clusters:
        bone = cluster.bone_node
        if bone is not None:
            keep.append(bone)
            joints[bone.name] = np.asarray(cluster.bind_to_world.c3)*scale
    names = sorted(joints)
    blocks = []
    for mesh in meshes:
        weights = np.zeros((mesh.num_vertices,len(names)),dtype=float)
        deformers = list(mesh.skin_deformers)
        keep.extend(deformers)
        assert len(deformers)<=1, "This reference procedure expects at most one skin deformer per mesh"
        for d in deformers:
            parts = list(d.clusters)
            keep.extend(parts)
            for cluster in parts:
                bone = cluster.bone_node
                if bone is None:
                    continue
                keep.append(bone)
                col = names.index(bone.name)
                ids = np.array(list(cluster.vertices),dtype=int)
                np.add.at(weights[:,col],ids,np.array(list(cluster.weights)))
        sums = weights.sum(axis=1,keepdims=True)
        weights /= np.where(sums>0,sums,1.)
        blocks.extend([weights]*len(mesh.instances))
    return names,joints,np.vstack(blocks)


def metrics(pred,ref,area):
    tp = float(area[pred & ref].sum())
    return {"predictedFaces":int(pred.sum()),"referenceFaces":int(ref.sum()),
            "precision":tp/area[pred].sum(),"recall":tp/area[ref].sum(),"iou":tp/area[pred|ref].sum()}


def curve_support(point, mesh):
    face = point["face"]
    w = np.array(point["weights"])
    active = np.flatnonzero(w>1e-7)
    if len(active)==3: return ("f",face)
    if len(active)==1: return ("v",int(mesh.triangles[face,active[0]]))
    missing = int(next(i for i in range(3) if i not in active))
    return ("e",int(mesh.edge_ids[face,(missing+1)%3]))


def arc_colors(part,x,uv,image):
    curves = section(part,[1,0,0],x).curves
    assert len(curves)==1 and curves[0].closed
    dist = Counter()
    for a,b in curves[0].segments:
        n = 8
        dist_step = np.linalg.norm(np.subtract(a["xyz"],b["xyz"]))/n
        for s in (np.arange(n)+0.5)/n:
            weight = (1-s)*np.array(a["weights"])+s*np.array(b["weights"])
            color = sample_rgb(image,weight@uv[a["face"]])
            dist[tuple(color.tolist())]+=dist_step
    return [{"rgb":"#%02x%02x%02x"%key,"fraction":round(length/sum(dist.values()),4)}
            for key,length in dist.most_common(3)]


def score():
    fixed = json.loads((CASE/"prediction.json").read_text(encoding="utf-8"))
    for path,key in [("anonymous.surfasset","anonymousSHA256"),("geometry-only.surf","programSHA256"),
                     ("prediction.surfasset","predictedAssetSHA256")]:
        assert digest(CASE/path)==fixed[key], "Frozen prediction differs"
    predicted = asset.load(CASE/"prediction.surfasset")
    source = CASE/"Mage.fbx"
    full = read_fbx(source)
    vp,fp,_ = permutations(full)
    np.testing.assert_array_equal(vp[predicted.triangles],full.triangles[fp])
    np.testing.assert_array_equal(predicted.xyz,full.xyz[vp])
    joints,origins,weights=rig_reference(source)
    assert len(weights)==len(vp)
    m=predicted
    wp=weights[vp][m.triangles].mean(axis=1)
    dominant=wp.argmax(axis=1)
    dominant[wp.sum(axis=1)==0]=-1
    tc=full.data["triangle_corners"][fp]
    corner_ix=full.data["corner_uv"][tc]
    assert np.all(corner_ix>=0)
    uv=full.data["texcoords"][corner_ix]
    author_group=np.array(full.meta["groups"])[full.data["polygon_groups"][full.face_polygons[fp]]]
    pts=m.xyz[m.triangles]
    area=np.linalg.norm(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]),axis=1)/2
    def mask(key):
        result=np.zeros(len(pts),dtype=bool)
        result[m.records[key]["value"]["faces"]]=True
        return result
    arm,upper=mask("entireLimb"),mask("upperArm")
    real_arm=(author_group=="Mage_ArmLeft")
    real_upper=(dominant==joints.index("upperarm.l"))
    joint=origins["upperarm.l"]
    ant=origins["lowerarm.l"]
    h=np.ptp(m.xyz[:,1])
    shoulder=np.array(fixed["exposedShoulderAnchor"]["xyz"])
    center=np.array(fixed["leftShoulderCenterMm"])
    marker_err=np.linalg.norm(joint-shoulder)
    upper_scores=metrics(upper,real_upper,area)
    route_value=m.records["winding"]["value"]
    seg=route_value["anchors"]
    a=np.array([p["xyz"] for p,q in seg])
    b=np.array([q["xyz"] for p,q in seg])
    fids=np.array([p["face"] for p,q in seg])
    lens=np.linalg.norm(b-a,axis=1)
    np.testing.assert_allclose(a[1:],b[:-1],atol=1e-6)
    for one,two in zip(seg,seg[1:]):
        assert curve_support(one[1],m)==curve_support(two[0],m)
    for ends in seg:
        for point in ends:
            np.testing.assert_allclose(np.asarray(point["weights"])@m.xyz[m.triangles[point["face"]]],
                                       point["xyz"],atol=1e-6)
    # Independent physical winding check about the original rig's upper-arm/forearm centerline.
    skeleton=np.array([joint,ant,origins["wrist.l"]])
    chain=np.vstack([a,b[-1]])
    dy=chain[:,1]-np.interp(chain[:,0],skeleton[:,0],skeleton[:,1])
    dz=chain[:,2]-np.interp(chain[:,0],skeleton[:,0],skeleton[:,2])
    angle=np.unwrap(np.arctan2(dz,dy))
    turns=(angle[-1]-angle[0])/(2*np.pi)
    on_upper=lens[real_upper[fids]].sum()/lens.sum()
    start_err=np.linalg.norm(a[0]-joint)
    dist={}
    for label in np.unique(dominant[fids]):
        dist[joints[label] if label>=0 else "unweighted"]=float(lens[dominant[fids]==label].sum()/lens.sum())
    image=load_texture()
    patch=Patch(m,np.flatnonzero(arm))
    crease=fixed["cuffCandidateXmm"]
    colors={str(round(x,1)):arc_colors(patch,x,uv,image)
            for x in (crease-10,crease-2,crease+2,crease+10,crease+45)}
    baseline=json.loads((CASE/"stock.json").read_text(encoding="utf-8"))
    result={
        "releasePreset":{"passed":baseline["exitCode"]==0,"candidateCount":baseline["candidateCount"],
                         "exitCode":baseline["exitCode"]},
        "bodyAxis":{"bothLeftBonesAtPositiveX":bool(joint[0]>0 and ant[0]>0),
                    "toesAheadOfHeelAlongZ":bool(origins["toes.l"][2]>origins["foot.l"][2])},
        "wholeLeftArm":{"referenceNode":"Mage_ArmLeft",**metrics(arm,real_arm,area)},
        "shoulder":{"jointReference":joint.tolist(),"modelHeightMm":float(h),"toleranceMm":float(.05*h),
                    "surfaceAnchorErrorMm":float(marker_err),"fractionOfHeight":float(marker_err/h),
                    "coarseLocationPassed":bool(marker_err<=.05*h),
                    "centerEstimateErrorMm":float(np.linalg.norm(center-joint))},
        "upperArm":{**upper_scores,"passed":bool(upper_scores["precision"]>=.70 and upper_scores["recall"]>=.70),
                    "referenceElbowXmm":float(ant[0]), "predictedElbowXmm":fixed["upperArmSpanMm"][1]},
        "garment":{"originalMesh":"Mage_ArmLeft","originalMaterial":"mage_texture",
                   "candidateXmm":crease,"originalTextureArcColors":colors,
                   "separateOuterInnerLabels":False},
        "route":{"segments":len(seg),"lengthMm":float(lens.sum()),"turnsMeasured":float(turns),
                 "topologicallyContinuous":True,"largestJoinGapMm":float(np.linalg.norm(a[1:]-b[:-1],axis=1).max()),
                 "wholeLeftArmFraction":float(lens[real_arm[fids]].sum()/lens.sum()),
                 "leftUpperArmFraction":float(on_upper),"lengthFractionByBone":dist,
                 "startJointDistanceMm":float(start_err),
                 "fullTaskPassed":bool(abs(abs(turns)-1)<.05 and on_upper>=.90 and start_err<=.05*h)}}
    json_out(CASE/"score.json",result)
    return result


if __name__=="__main__":
    print(json.dumps(score(),ensure_ascii=True))
