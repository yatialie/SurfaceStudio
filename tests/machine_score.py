"""Read the delivered GLB itself. Score original parts, appearance, artwork, UVs and transforms."""
from io import BytesIO
import json
import shutil

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from surface import asset
from surface.agent import Session
from surface.prop_material import atlas_samples
from tests.intrinsic_acceptance import decode_glb,geometry_checks
from tests.machine_case import OUT
from tests.prop_holdout import dump,sha
from tests.prop_holdout_score import sample_coords,texture_sample,triangle_area,bilinear


ROLES={"housing":("housing",["housing"]),"baskets":("portafilter",["left_basket","right_basket"]),
       "grips":("handle",["left_grip","right_grip"]),"feet":("foot",["foot_fl","foot_fr","foot_rl","foot_rr"]),
       "tray":("drip_tray_top",["tray"]),"wands":("steam_wand",["wand_left","wand_right"])}


def match(records,truth,area):
    groups={};names={}
    for group,(role,targets) in ROLES.items():
        choices={k:r["faces"] for k,r in records.items() if r.get("role")==role}
        iou=np.array([[area[np.intersect1d(truth[t],f)].sum()/area[np.union1d(truth[t],f)].sum()
                       for f in choices.values()] for t in targets]).reshape(len(targets),len(choices))
        ri,ci=linear_sum_assignment(-iou);items=[]
        for i,j in zip(ri,ci):
            k=list(choices)[j];names[targets[i]]=k
            items.append({"source":targets[i],"record":k,"areaIoU":float(iou[i,j])})
        groups[group]={"expected":len(targets),"predicted":len(choices),"matches":items}
    return groups,names


def weighted_percentile(values,weights,q):
    order=np.argsort(values);cum=np.cumsum(weights[order]);return float(values[order[np.searchsorted(cum,cum[-1]*q)]])


def score(folder):
    session=Session(folder/"session");state=session.read();mesh=session.load_mesh(state)
    receipt=state["outcome"]["delivery"];glb=session.folder/"exports"/receipt["file"]
    assert receipt["sha256"]==sha(glb)
    records={k:r["value"] for k,r in mesh.records.items() if isinstance(r["value"],dict)}
    paint=records[receipt["paint"]];atlas=records[paint["chart"]];mark=records[paint["course"]]
    truth=dict(np.load(OUT/"sealed/regions.npz"));meta=json.loads((OUT/"sealed/source.json").read_text(encoding="utf-8"))
    assert sha(OUT/"sealed/regions.npz")==meta["maskSHA256"]
    tri,uv,parents,owners,nodes,images=decode_glb(glb);native=mesh.xyz[mesh.triangles];area=triangle_area(tri)
    geometry=geometry_checks(tri,uv,parents,native,atlas)
    assert set(images)=={"albedo","metalRough","normal"} and all(paint[k]==v for k,v in images.items())
    obs,names=match(records,truth,triangle_area(native))
    roles_ok=all(item["predicted"]==item["expected"] and all(m["areaIoU"]>=.9 for m in item["matches"]) for item in obs.values())
    pairs=[]
    for side in ("left","right"):
        parent=names[side+"_basket"];child=names[side+"_grip"];assert nodes[child]["parent"]==parent
        assert set(owners[np.isin(parents,truth[side+"_basket"])])=={parent}
        assert set(owners[np.isin(parents,truth[side+"_grip"])])=={child}
        pairs.append([parent,child])
    maps={k:Image.open(BytesIO(im)).convert("RGB") for k,im in images.items()}
    assert all(im.size==(4096,4096) for im in maps.values())
    bary=np.array([[1/3]*3,[.2,.2,.6],[.2,.6,.2],[.6,.2,.2]])
    sample_uv=np.einsum("ij,fjk->fik",bary,uv);mr=np.asarray(maps["metalRough"],float)/255
    metallic=texture_sample(mr[:,:,2],sample_uv);rough=texture_sample(mr[:,:,1],sample_uv)
    mm={}
    for name,ref in truth.items():
        chosen=np.isin(parents,ref);weights=np.repeat(area[chosen],len(bary));r=rough[chosen].ravel()
        mm[name]={"meanMetallic":float(np.average(metallic[chosen].ravel(),weights=weights)),
                  "roughnessMedian":weighted_percentile(r,weights,.5),"roughnessRangeP10P90":[weighted_percentile(r,weights,.1),weighted_percentile(r,weights,.9)]}
    surface_ok=(min(mm[k]["meanMetallic"] for k in ("tray","front_panel","left_basket","right_basket"))>.88
                and max(mm[k]["meanMetallic"] for k in ("right_panel","left_grip","right_grip","foot_fl","foot_fr","foot_rl","foot_rr"))<.1
                and min(mm[k]["roughnessMedian"] for k in ("foot_fl","foot_fr","foot_rl","foot_rr"))>
                max(mm[k]["roughnessMedian"] for k in ("left_grip","right_grip"))+.10)
    # Sample physical dimensions and artwork colors from exported triangles, on the sealed right sheet only.
    w,h=mark["widthMm"],mark["heightMm"];assert np.allclose([w,h],[42,24]) and mark["normal"][0]>.995 and mark["vertical"][1]>.995
    ix,iy=np.meshgrid(np.linspace(-w*.56,w*.56,237),np.linspace(-h*.58,h*.58,149))
    world=np.asarray(mark["center"])+ix[:,:,None]*mark["horizontal"]+iy[:,:,None]*mark["vertical"]
    selected=np.isin(parents,truth["right_panel"]);xy,error=sample_coords(world,tri[selected],uv[selected]);assert error.max()<.04
    art=np.asarray(Image.open(BytesIO(paint["artwork"])).convert("RGBA"),float)/255
    ax=(ix/w+.5)*(art.shape[1]-1);ay=(.5-iy/h)*(art.shape[0]-1);art_xy=np.stack((ax,ay),axis=-1)
    inside=(abs(ix)<=w/2)&(abs(iy)<=h/2);expected=bilinear(art[:,:,3],art_xy)*inside
    actual={}
    for size in (4096,2048,1024,512):
        im=maps["albedo"] if size==4096 else maps["albedo"].resize((size,size),Image.Resampling.BOX)
        rgb=np.asarray(im,float)/255;sample=np.stack([texture_sample(rgb[:,:,i],xy) for i in range(3)],axis=-1)
        base=np.median(sample[~inside],axis=0)
        contrast=np.linalg.norm(art[:,:,:3][art[:,:,3]>.9]-base,axis=1)
        assert len(contrast) and np.percentile(contrast,10)>.5
        observed=np.linalg.norm(sample-base,axis=2)>.45*np.percentile(contrast,10)
        gold=expected>.45;union=(observed|gold).sum();iou=float((observed&gold).sum()/max(1,union))
        actual[str(size)]={"exportedAlbedoVsBrushIoU":iou,"detectedInkOutsideFrame":int((observed&~inside).sum()),
                           "detectedInkSamples":int(observed.sum())}
    mask=np.asarray(Image.open(BytesIO(paint["mask"])).convert("L"))
    islands=np.zeros(atlas["islands"],bool);leak=0;outframe=0
    target=np.isin(atlas["faces"],truth["right_panel"]);cell=native[atlas["faces"]].copy();rows=atlas["refinedRows"]
    cell[rows]=atlas["cornerBarycentric"]@cell[rows]
    # Rasterize after the actual glTF float32 UV round trip.
    uv32=atlas["cornerUV"].copy();uv32[:,:,1]=1-uv32[:,:,1];uv32=uv32.astype("<f4").astype(float);uv32[:,:,1]=1-uv32[:,:,1]
    for y,x,row,u,v in atlas_samples({**atlas,"cornerUV":uv32}):
        islands[atlas["island"][row]]=True;ink=mask[y,x]>0
        leak+=int(np.count_nonzero(ink&~target[row]))
        if ink.any():
            n=cell[row[ink]];obj=n[:,0]+u[ink,None]*(n[:,1]-n[:,0])+v[ink,None]*(n[:,2]-n[:,0])-mark["center"]
            outframe+=int(((abs(obj@mark["horizontal"])>w/2+.001)|(abs(obj@mark["vertical"])>h/2+.001)).sum())
    ok=bool(roles_ok and surface_ok and actual["1024"]["exportedAlbedoVsBrushIoU"]>=.80 and islands.all() and not leak and not outframe)
    out={"passed":ok,"status":state["status"],"receipt":receipt,"geometry":geometry,"regions":obs,
         "semanticPartsPassed":bool(roles_ok),"materialChecksPassed":bool(surface_ok),"nodeCount":len(nodes),"pairs":pairs,
         "materials":mm,"finishes":paint["style"]["finishes"],"islands":atlas["islands"],"occupancy":atlas["occupancy"],
         "phaseAlignedIslands":atlas["phaseAlignedIslands"],"islandsWithNativeSamples":int(islands.sum()),
         "representativeFallbacks":paint["subpixelIslands"],"print":{"frameMm":[w,h],"mips":actual,"sampleGrid":[237,149],
            "inkTexelsOffReferencePanel":leak,"inkTexelsOffPhysicalFrame":outframe},"sampling":atlas["sampling"],
         "model":json.loads((session.folder/"transport.json").read_text())["model"],"toolCalls":len(state["events"])}
    dump(folder/"score.json",out)
    f=folder/"blender";f.mkdir(exist_ok=True)
    dump(folder/"inspection.json",{"glb":str(glb),"native":len(native),"triangles":len(tri),"pairs":pairs,
        "centerMm":mark["center"],"outward":mark["normal"],"vertical":mark["vertical"],"rightPanelNode":names["housing"],
        "horizontal":mark["horizontal"],"sizeMm":[w,h]})
    for where in (glb.parent,f):
        shutil.copyfile(OUT/"CREDIT.txt",where/"CREDIT.txt");shutil.copyfile(OUT/"source/LICENSE.TXT",where/"LICENSE.TXT")
    return out


if __name__=="__main__":
    import sys
    r=score(OUT/(sys.argv[1] if len(sys.argv)>1 else "cold"));print(json.dumps({k:r[k] for k in ("passed","geometry","print","phaseAlignedIslands")}))
