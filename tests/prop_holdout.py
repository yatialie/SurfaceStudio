"""Frozen Surface Studio 0.3.0 holdout. Original meshes and answer keys stay outside each session."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from surface import asset
from surface.importers import read_obj
from surface.topology import Patch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"validation"/"prop-holdout-030"
CLI=ROOT/"dist"/"SurfaceStudio-0.3.0"/"surf.exe"
SHA="18b6b473a11e37546cdf65f1c75be12207149d19e19702b11cf78545ef7ff6f7"
COMMIT="bd26a916931c0446623efc32e5a65d0d690a9063"
PACKS={"scopia":("Scopia","d9d3a6c9e81c50551dec29593b46d2488bb041ce"),
       "contrib":("Contributions","51e563f48d231b1bb6a38a12236bc4e39f0e4398"),
       "cc0":("BlendSwap-CC-0","f79378a120f5f0548e71d5150c9ac673341a7af3")}


@dataclass(frozen=True)
class Case:
    pack: str
    entry: str
    top: tuple
    drawers: tuple
    handles: tuple
    seed: int
    rotated: bool=False
    cabinet: bool=False


THREE=Case("scopia","scopia/kids_desk_table/kids_desk_table.obj",(3,),((6,),(7,),(8,)),((2,),(1,),(0,)),9311)
CASES={
    "A":THREE,
    "B":Case("contrib","contributions/secretarysDesk/secretarysDesk.obj",(6,),tuple((i,) for i in range(11,19)),
             tuple((i,) for i in range(21,29)),19733),
    "C":Case("cc0","blendswap-cc-0/lbDesk/lbDesk.obj",(0,),(),(),36106),
    "D":Case(THREE.pack,THREE.entry,THREE.top,THREE.drawers,THREE.handles,THREE.seed,rotated=True),
    "E":Case("cc0","blendswap-cc-0/drawersCabinet/drawersCabinet.obj",(11,22),((10,),(8,),(9,)),
             ((18,19,20),(12,13,14),(15,16,17)),45261,cabinet=True),
}


def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt(spec):
    item="收纳柜" if spec.cabinet else "书桌"
    top="用于置物的柜面" if spec.cabinet else "用于书写的桌面"
    return (f"请仅从这个匿名{item}白模的几何中识别{top}、实际存在的每个抽屉或抽屉前板，以及每个对应的把手。"
            "按实例保存带证据的选区，说明哪些结构只能看到面板。将木部件设计为胡桃木，拉手为黄铜，其余五金按观察着色。"
            "在主台面右侧创作一条8毫米宽的连续金色花纹，在上表面走120毫米，跨过原网格的前沿倒角，"
            "再沿前立面向下8毫米。请自己画纹样、对整件物品展UV、烘焙4K PBR并导出完整GLB。"
            "保留原几何。如图案的几何条件不成立，请保存可确认的部件和整件UV，说明具体原因及最终是否交付了所要求的模型。")


def prepare(case_id,cache):
    spec=CASES[case_id];folder=OUT/case_id
    src=folder/"source";ref=folder/"sealed";blank=folder/"input"
    for d in (src,ref,blank):d.mkdir(parents=True,exist_ok=True)
    packname,blob=PACKS[spec.pack];pack=cache/("ss-api-"+spec.pack+".sh3f")
    raw=pack.read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==blob
    with ZipFile(pack) as z:
        catalog=z.read("PluginFurnitureCatalog.properties").decode("latin1")
        idx=re.search(r"^model#(\d+)=/?"+re.escape(spec.entry)+r"\s*$",catalog,re.M)[1]
        attrs={s.split("#",1)[0]:s.split("=",1)[1].strip() for s in catalog.splitlines() if "#"+idx+"=" in s}
        obj=src/Path(spec.entry).name
        base=spec.entry.rsplit("/",1)[0]+"/"
        for member in z.namelist():
            tail=member.removeprefix(base)
            if member.startswith(base) and tail and "/" not in tail:
                (src/Path(tail).name).write_bytes(z.read(member))
        (src/"source-preview.png").write_bytes(z.read(attrs["icon"].lstrip("/")))
        (src/"LICENSE.TXT").write_bytes(z.read("LICENSE.TXT"))
    mesh=read_obj(obj);domain=Patch(mesh)
    # Uniform physical scale from the author's furniture catalog. Check the other axes.
    size_cm=np.array([float(attrs[k]) for k in ("width","height","depth")])
    extent=np.ptp(mesh.xyz,axis=0);scale=size_cm[0]*10/extent[0]
    np.testing.assert_allclose(extent*scale,size_cm*10,atol=1.5)
    origin=(mesh.xyz.min(0)+mesh.xyz.max(0))*.5;origin[1]=mesh.xyz.min(0)[1]
    rot=Rotation.from_euler("xyz",[37,-53,28],degrees=True).as_matrix() if spec.rotated else np.eye(3)
    trans=np.array([326.,-194.,581.]) if spec.rotated else np.zeros(3)
    rng=np.random.default_rng(spec.seed)
    vp=rng.permutation(len(mesh.xyz));fp=rng.permutation(len(mesh.triangles))
    xyz=(mesh.xyz[vp]-origin)*scale@rot.T+trans
    tri=np.argsort(vp)[mesh.triangles[fp]]
    norm=mesh.data["normals"];nv=rng.permutation(len(norm))
    ni=mesh.data["corner_normal"][mesh.data["triangle_corners"][fp]]
    has=bool(len(norm) and np.all(ni>=0))
    file=blank/"anonymous.obj"
    with file.open("w",encoding="ascii",newline="\n") as f:
        np.savetxt(f,xyz,fmt="v %.15g %.15g %.15g")
        if has:
            np.savetxt(f,norm[nv]@rot.T,fmt="vn %.15g %.15g %.15g")
            indices=np.argsort(nv)[ni]
        for i,vs in enumerate(tri):
            corners=[f"{v+1}//{n+1}" for v,n in zip(vs,indices[i])] if has else [str(v+1) for v in vs]
            f.write("f "+" ".join(corners)+"\n")
    anonymous=read_obj(file,unit="mm")
    assert anonymous.meta["groups"]==["default"] and not len(anonymous.data["texcoords"]) and not anonymous.records
    assert np.array_equal(anonymous.triangles,tri)
    np.testing.assert_allclose(anonymous.xyz[tri],(mesh.xyz[mesh.triangles[fp]]-origin)*scale@rot.T+trans,atol=2e-10)
    asset.save(anonymous,blank/"anonymous.surfasset")
    labels=domain.parts[1][fp]
    groups={"top_0":spec.top}
    for name,sets in (("drawer",spec.drawers),("handle",spec.handles)):
        groups.update({f"{name}_{i}":ids for i,ids in enumerate(sets)})
    np.savez_compressed(ref/"regions.npz",**{k:np.flatnonzero(np.isin(labels,ids)) for k,ids in groups.items()})
    data={"catalog":attrs,"entry":spec.entry,"pack":packname,"commit":COMMIT,"packBlob":blob,"sourceSHA256":sha(obj),
          "basis":rot.tolist(),"translationMm":trans.tolist(),"originSource":origin.tolist(),"unitScaleMm":scale,
          "vertexCount":len(xyz),"triangles":len(tri),"components":int(domain.parts[0]),"sameNativeIndicesAsA":spec.rotated,
          "originalComponentsByRole":groups,"sourceNormalsPreserved":has,"sourceUVCount":len(mesh.data["texcoords"]),
          "inputSHA256":sha(file),"maskSHA256":sha(ref/"regions.npz"),"inputUV":0,"namedInputParts":0,"inputMaterials":0}
    dump(ref/"source.json",data)
    (folder/"brief.txt").write_text(prompt(spec),encoding="utf-8")
    credit=(f"{attrs['name']} by {attrs['creator']}. Source license {attrs['license']}. "
            f"https://github.com/YoannDev90/SweetHome3D-Packs/blob/{COMMIT}/Furnitures/{packname}.sh3f\n"
            "Prepared for testing by removing source labels, materials and UVs, shuffling indices and calibrating scale. "
            "The rotated control also applies a rigid rotation and translation. See source/LICENSE.TXT.\n")
    (folder/"CREDIT.txt").write_text(credit,encoding="utf-8")
    print(case_id,attrs["name"],len(tri),sha(file)[:12])


def run(case_id):
    folder=OUT/case_id;s=folder/"session"
    assert sha(CLI)==SHA and not (s/"session.json").exists()
    env={**os.environ,"PYTHONIOENCODING":"utf-8"}
    subprocess.run([CLI,"agent","new",folder/"input"/"anonymous.surfasset",s,"--task",prompt(CASES[case_id])],
                   env=env,cwd=folder,check=True,capture_output=True)
    start=time.perf_counter()
    with (folder/"run.log").open("wb") as log:
        rc=subprocess.run([CLI,"agent","run",s,"--backend","codex","--model","gpt-6.2-sol"],
                          env=env,cwd=folder,stdout=log,stderr=subprocess.STDOUT).returncode
    dump(folder/"run.json",{"seconds":time.perf_counter()-start,"returnCode":rc,"executableSHA256":SHA})
    state=json.loads((s/"session.json").read_text(encoding="utf-8"))
    print(case_id,rc,state["status"],state["eventCount"],state["revision"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("prepare","run"));p.add_argument("ids",nargs="*",default=[])
    p.add_argument("--cache",type=Path,default=Path(tempfile.gettempdir()));a=p.parse_args()
    if a.action=="prepare":
        assert sha(CLI)==SHA
        for name in a.ids or CASES:prepare(name,a.cache)
        OUT.mkdir(exist_ok=True)
        dump(OUT/"protocol.json",{"release":"0.3.0","exeSha256":SHA,"model":"gpt-6.2-sol","cases":list(CASES),
             "primary":["all individual regions area IoU >= 0.9","correct working face and physical right/front",
             "120 mm upper run, native bevel, 8 mm front run, 8 +/- 1 mm baked width",
             "both metallic rails sampled in >=99% of stations in each zone at 4K",
             "<1% alpha-weighted physical ink area outside independently annotated top",
             "complete GLB, zero positive-area UV intersections, 3 connected packed 4K maps in Blender"],
             "secondary":["absent parts and safe refusal kept separate from delivery",
                          "mipmap simulation with box filtering and metallic threshold 0.45"]})
    else:
        for name in a.ids:run(name)
