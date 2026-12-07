"""Prepare a labeled referee copy and a separate, shuffled, anonymous espresso-machine input."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
from zipfile import ZipFile

import numpy as np

from surface import asset
from surface.agent import Session
from surface.agent_driver import drive
from surface.importers import read_obj
from surface.prop_geometry import geometry
from tests.prop_holdout import COMMIT, PACKS, ROOT, dump, sha


OUT=ROOT/"validation/hard-surface-050"
ENTRY="scopia/coffee_machine/coffee_machine.obj"
BRIEF=("这是一台商用双头意式咖啡机的匿名白模。请依据几何分别保存机壳、左右两只圆形金属粉碗座（不含上方固定头）、"
       "它们各自向前伸出的绝热长手柄、四只独立脚垫，以及接水盘的上表面。两个手柄分别挂在对应的粉碗座下。"
       "机壳外侧用深青色细纹烤漆，正面的工作面、接水盘上面和两只粉碗座用拉丝不锈钢，"
       "长手柄用深色硬塑料，脚垫用更哑光的橡胶。其他可识别的部件按用途着色。"
       "在机器正面朝向观察者时的右侧大外板上印一枚原创的浅奶油色和琥珀色杯子与蒸汽图标，画框 42×24 毫米，"
       "图案朝上且不遮挡。请自己画，不使用现成品牌。给整机展 UV，确保印花的 1 毫米细节在 1024 级仍清楚。"
       "导出可在游戏引擎选择零件的完整 4K PBR GLB，报告真实验证结果。")


def prepare(pack):
    src=OUT/"source";sealed=OUT/"sealed";blank=OUT/"input"
    for d in (src,sealed,blank):d.mkdir(parents=True,exist_ok=True)
    data=pack.read_bytes()
    assert hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==PACKS["scopia"][1]
    with ZipFile(pack) as z:
        prefix=ENTRY.rsplit("/",1)[0]+"/"
        for member in z.namelist():
            tail=member.removeprefix(prefix)
            if member.startswith(prefix) and tail and "/" not in tail:(src/Path(tail).name).write_bytes(z.read(member))
        catalog=z.read("PluginFurnitureCatalog.properties").decode("latin1")
        index=re.search(r"^model#(\d+)=/?"+re.escape(ENTRY)+r"\s*$",catalog,re.M)[1]
        attrs={s.split("#",1)[0]:s.split("=",1)[1].strip() for s in catalog.splitlines() if "#"+index+"=" in s}
        (src/"preview.png").write_bytes(z.read(attrs["icon"].lstrip("/")));(src/"LICENSE.TXT").write_bytes(z.read("LICENSE.TXT"))
    raw=src/Path(ENTRY).name;m=read_obj(raw)
    g=geometry(m);scale=10.
    np.testing.assert_allclose(np.ptp(m.xyz,axis=0)*scale,[float(attrs[k])*10 for k in ("width","height","depth")],atol=1)
    origin=(m.xyz.min(0)+m.xyz.max(0))/2;origin[1]=m.xyz.min(0)[1]
    rng=np.random.default_rng(508317);vp=rng.permutation(len(m.xyz));fp=rng.permutation(len(m.triangles))
    normal=m.data["normals"];perm=rng.permutation(len(normal));ix=m.data["corner_normal"][m.data["triangle_corners"][fp]]
    tri=np.argsort(vp)[m.triangles[fp]]+1;obj=blank/"anonymous.obj";valid=bool(len(normal) and (ix>=0).all())
    with obj.open("w",encoding="ascii",newline="\n") as f:
        np.savetxt(f,(m.xyz[vp]-origin)*scale,fmt="v %.15g %.15g %.15g")
        if valid:
            np.savetxt(f,normal[perm],fmt="vn %.15g %.15g %.15g");idx=np.argsort(perm)[ix]+1
        for i,row in enumerate(tri):
            parts=[f"{v}//{n}" for v,n in zip(row,idx[i])] if valid else list(map(str,row))
            f.write("f "+" ".join(parts)+"\n")
    anonymous=read_obj(obj,"mm");assert not anonymous.records and anonymous.meta["groups"]==["default"] and not len(anonymous.data["texcoords"])
    np.testing.assert_allclose(anonymous.xyz[anonymous.triangles],(m.xyz[m.triangles[fp]]-origin)*scale,atol=1e-10)
    asset.save(anonymous,blank/"anonymous.surfasset")
    comp=g["component"][fp];facet=g["facet"][fp]
    # Source-unit measurements and the author's visual reference locate the parts.
    # The source only names two materials and one object; these are manually annotated face sets.
    refs={k:np.where(comp==i)[0] for k,i in {"housing":16,"left_basket":6,"right_basket":1,
          "left_grip":7,"right_grip":2,"foot_fl":12,"foot_fr":13,"foot_rl":14,"foot_rr":15,
          "wand_left":22,"wand_right":21}.items()}
    refs.update({k:np.where(facet==i)[0] for k,i in {"tray":481,"right_panel":485,"front_panel":478}.items()})
    assert all(len(a)>0 for a in refs.values());np.savez_compressed(sealed/"regions.npz",**refs)
    dump(sealed/"source.json",dict(catalog=attrs,entry=ENTRY,commit=COMMIT,sourceSHA256=sha(raw),inputSHA256=sha(obj),
         maskSHA256=sha(sealed/"regions.npz"),triangles=len(tri),vertices=len(vp),components=int(comp.max()+1),
         sourceUvs=len(m.data["texcoords"]),inputUvs=0,inputMaterials=0,namedParts=0,basis=np.eye(3).tolist(),
         translationMm=[0,0,0],originSource=origin.tolist(),unitScaleMm=scale))
    dump(OUT/"protocol.json",{"prompt":BRIEF,"goals":["native-area IoU >= .90 for housing, both baskets, paired grips, feet and tray",
          "sealed bare metal vs dielectric and relative grip/foot roughness","panel print on true exterior right face only",
          "42x24 mm frame; independent 1024 print IoU >= .80; nonempty original artwork",
          "whole mesh, no positive-area UV overlaps; single-pixel witness per island; correct parent motion; Blender readback"]})
    (OUT/"CREDIT.txt").write_text("Coffee machine by Scopia Visual Interfaces Systems, s.l. and Space Mushrooms. CC BY 3.0.\n"
        f"Source: https://github.com/YoannDev90/SweetHome3D-Packs/blob/{COMMIT}/Furnitures/Scopia.sh3f\n"
        "Changed: anonymization, triangulation, surface UVs, new finishes, original screen print and semantic nodes.\n",encoding="utf-8")
    print(len(tri),len(refs),sha(obj))


def run(name):
    folder=OUT/name;folder.mkdir(exist_ok=True)
    session=Session.create(asset.load(OUT/"input/anonymous.surfasset"),folder/"session",BRIEF)
    start=time.perf_counter();result=drive(session,"codex","gpt-6.2-sol");result["seconds"]=time.perf_counter()-start
    dump(folder/"run.json",result);print(json.dumps(result,ensure_ascii=True))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("prepare","run"));p.add_argument("name",nargs="?",default="cold")
    args=p.parse_args();prepare(Path(tempfile.gettempdir())/"ss-api-scopia.sh3f") if args.action=="prepare" else run(args.name)
