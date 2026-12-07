"""Prepare the published Scopia desk. Keep answer masks outside the inference session."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from surface import asset
from surface.importers import read_obj
from surface.topology import Patch


CASE=Path(__file__).resolve().parents[1]/"validation"/"desk-030"
ENTRY="scopia/kids_wooden_desk/kids_wooden_desk.obj"
COMMIT="bd26a916931c0446623efc32e5a65d0d690a9063"
BLOB="d9d3a6c9e81c50551dec29593b46d2488bb041ce"
BRIEF=("请从这件匿名书桌白模的几何中识别桌板、各个抽屉和各自的把手，分实例保存可复查的选区。"
       "制作为胡桃木书桌、黄铜把手，其他可辨认的导轨等五金保留金属质感。在桌面右侧设计一条宽 8 毫米的"
       "金色连续装饰花纹，从桌面跨过前沿真实倒角延伸到桌板前立面。请自己画纹样、为整件道具展 UV、"
       "烘焙高精度 PBR、复查并导出完整 GLB。")


def prepare(pack):
    src=CASE/"source";blind=CASE/"input";answer=CASE/"reference"
    for directory in (src,blind,answer):directory.mkdir(exist_ok=True,parents=True)
    raw=pack.read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==BLOB
    with ZipFile(pack) as z:
        data=z.read(ENTRY);(src/"desk.obj").write_bytes(data)
        for name in ("kids_wooden_desk.mtl","rojiza_tileable.jpg"):
            (src/name).write_bytes(z.read(ENTRY.rsplit("/",1)[0]+"/"+name))
        (src/"LICENSE.TXT").write_bytes(z.read("LICENSE.TXT"))
        (src/"catalog-preview.png").write_bytes(z.read("scopia/kids_wooden_desk.png"))
        catalog=z.read("PluginFurnitureCatalog.properties").decode("latin1")
        credit=[s for s in catalog.splitlines() if "#84=" in s]
        assert "height#84=74.6" in credit
        (src/"catalog.txt").write_text("\n".join(credit)+"\n",encoding="utf-8")
    source=read_obj(src/"desk.obj","cm")
    rng=np.random.default_rng(88319)
    vertices=rng.permutation(len(source.xyz));inverse=np.argsort(vertices)
    faces=rng.permutation(len(source.triangles));tri=inverse[source.triangles[faces]]+1
    normals=source.data["normals"];normal_ids=rng.permutation(len(normals))
    normal_indices=source.data["corner_normal"][source.data["triangle_corners"][faces]]
    has_normals=len(normals)>0 and np.all(normal_indices>=0)
    obj=blind/"anonymous.obj"
    with obj.open("w",encoding="ascii",newline="\n") as f:
        for p in source.xyz[vertices]*10:f.write("v "+" ".join(format(x,".15g") for x in p)+"\n")
        if has_normals:
            for v in normals[normal_ids]:f.write("vn "+" ".join(format(x,".15g") for x in v)+"\n")
            ni=np.argsort(normal_ids)[normal_indices]+1
        for i,t in enumerate(tri):
            refs=[f"{v}//{k}" for v,k in zip(t,ni[i])] if has_normals else [str(v) for v in t]
            f.write("f "+" ".join(refs)+"\n")
    mesh=read_obj(obj,"mm");asset.save(mesh,blind/"anonymous.surfasset")
    assert len(mesh.meta["groups"])==1 and not len(mesh.data["texcoords"]) and not mesh.records
    np.testing.assert_allclose(mesh.xyz[mesh.triangles],source.xyz[source.triangles[faces]]*10,atol=1e-10)
    # Manually annotated on published unshuffled source. Objects Cube.001 / Cube.002 are
    # complete drawer boxes, Plane / Plane.001 their knobs; the desktop is in the table object.
    ids=Patch(source).parts[1][faces]
    reference={k:np.flatnonzero(ids==v) for k,v in {"tabletop":2,"upper_drawer":23,"lower_drawer":25,
                                                       "upper_handle":24,"lower_handle":26}.items()}
    np.savez_compressed(answer/"regions.npz",**reference)
    meta={"project":"YoannDev90/SweetHome3D-Packs","commit":COMMIT,"packGitBlob":BLOB,"entry":ENTRY,
          "sourceSha256":hashlib.sha256(data).hexdigest(),"author":"Scopia","catalog":credit,
          "inputSha256":hashlib.sha256(obj.read_bytes()).hexdigest(),"vertices":len(mesh.xyz),
          "triangles":len(mesh.triangles),"sourceUV":len(source.data["texcoords"]),"inputUV":0,
          "sourceNamedGroups":len(source.meta["groups"])-1,"inputNamedGroups":0,"inputMaterials":0,
          "inputUnits":"mm","perCornerNormals":bool(has_normals),"permutationSeed":88319}
    (src/"provenance.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    return meta


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("pack",type=Path)
    print(json.dumps(prepare(parser.parse_args().pack),ensure_ascii=True))
