"""Atomic, standalone PBR image set for game engines and offline authoring."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
from PIL import Image

from .material import png
from .model import require


def replay_program(mesh,paint_name):
    from .weathering import layer_args
    p=mesh.records[paint_name]["value"];cfg=p["aoSettings"]
    quote=lambda v:json.dumps(v,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    lines=["surface 5","# Physical layers from bottom to top. Rebuild over the clean material."]
    for name in p["stackLayers"]:
        options=layer_args(mesh.records[name]["value"])
        lines.append("record "+quote(name)+" = material_layer("+quote(options)+")")
    args=[quote(p["basePaint"]),quote(p["stackLayers"]),str(cfg["radiusMm"]),str(cfg["spacingMm"]),str(cfg["directions"]),"model"]
    lines.append("record "+quote(paint_name)+" = material_stack("+", ".join(args)+")")
    lines.append("emit saved("+quote(paint_name)+").layerStats")
    return "\n".join(lines)+"\n"


def export_set(mesh,paint_name,path):
    from .export import validate_prop_paint
    p=mesh.records[paint_name]["value"]
    if "sampleRecipe" in p and p.get("application")=="base":
        from .sample_bundle import export_bundle
        return export_bundle(mesh,paint_name,path)
    if "printRecipe" in p and p.get("application")!="weathered":
        from .print_bundle import save_set
        return save_set(mesh,paint_name,path)
    if "timberRecipe" in p and p.get("application")=="base":
        return export_timber(mesh,paint_name,path)
    require(p.get("application")=="weathered","Choose a baked material stack")
    validate_prop_paint(mesh,p)
    data={"BaseColor.png":p["albedo"],"NormalGL.png":p["normal"],"ORM.png":p["metalRough"],
          "Relief16.png":p["relief"],"CombinedWear.png":p["wearMask"]}
    if "totalRelief" in p:data["TotalHeight16.png"]=p["totalRelief"]
    add_coat_files(data,p)
    with Image.open(BytesIO(p["metalRough"])) as im:
        for channel,name in zip("RGB",("AmbientOcclusion","Roughness","Metallic")):data[name+".png"]=png(im.getchannel(channel))
    normal=np.array(Image.open(BytesIO(p["normal"])).convert("RGB"));normal[:,:,1]=255-normal[:,:,1]
    data["NormalDX.png"]=png(Image.fromarray(normal))
    recipes=[]
    for i,name in enumerate(p["stackLayers"]):
        r={**mesh.records[name]["value"],"name":name}
        if name in p["layerMasks"]:
            leaf=re.sub(r"[^\w-]+","_",name)[:55];r["mask"]=f"masks/{i+1:02d}-{leaf or 'layer'}.png"
            data[r["mask"]]=p["layerMasks"][name]
        recipes.append(r)
    source_names={r["source"] for r in recipes if r["source"]}
    sources={n:{k:v for k,v in mesh.records[n]["value"].items() if k!="maps"} for n in sorted(source_names)}
    for name in sorted(source_names):
        paths={}
        for role,raw in mesh.records[name]["value"]["maps"].items():
            dest="sources/"+hashlib.sha256(raw).hexdigest()+".png";data[dest]=raw;paths[role]=dest
        sources[name]["paths"]=paths
    regions={}
    for name,entry in mesh.records.items():
        v=entry["value"]
        if not isinstance(v,dict) or v.get("kind")!="surface-region/1":continue
        raw=np.asarray(v["faces"],dtype="<u4").tobytes();dest="regions/"+hashlib.sha256(raw).hexdigest()+".u32";data[dest]=raw
        regions[name]={**{k:x for k,x in v.items() if k!="faces"},"facePath":dest}
    data["recipe.surf"]=replay_program(mesh,paint_name).encode("utf-8")
    from . import asset
    manifest={"format":"surface-texture-set/2","paint":paint_name,"base":p["basePaint"],"size":p["size"],"chart":p["chart"],
              "geometry":asset.geometry_id(mesh.meta,asset.descriptors(mesh)),"regions":regions,"program":"recipe.surf",
              "chartSHA256":p["chartDigest"],"stackSHA256":p["stackDigest"],"colorSpace":{"BaseColor":"sRGB","dataMaps":"linear"},
              "ORM":{"R":"occlusion","G":"roughness","B":"metallic"},"reliefMmAtZeroAnd65535":p["reliefRangeMm"],
              "reliefMeaning":"Signed additional relief relative to the clean base. NormalGL includes clean and weathered normals.",
              "layers":recipes,"sources":sources,"aoSettings":p["aoSettings"],"ambientOcclusion":p["aoReport"],"statistics":p["layerStats"],
              "hashes":{k:hashlib.sha256(v).hexdigest() for k,v in data.items()}}
    if "totalRelief" in p:
        manifest["totalHeightMmAtZeroAnd65535"]=p["totalReliefRangeMm"]
        manifest["totalHeightMeaning"]="Original physical relief plus the signed layer stack; scene geometry stays unchanged."
        manifest["geometryWithoutPreview"]=asset.geometry_id(
            {k:v for k,v in mesh.meta.items() if k not in ("previewCamera","inspectionCameras","previewPaint")},asset.descriptors(mesh))
    path=Path(path);fd,tmp=tempfile.mkstemp(dir=path.parent,suffix=".zip.tmp");os.close(fd)
    try:
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=1) as archive:
            for name,raw in data.items():archive.writestr(name,raw)
            archive.writestr("material.json",json.dumps(manifest,ensure_ascii=False,indent=2))
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)
    return {"file":str(path),"maps":sum(k.endswith(".png") and not k.startswith("sources/") for k in data),
            "layers":len(recipes),"embeddedSources":len(sources),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def replay_set(mesh,path):
    """Rebuild from inputs, without trusting/reusing the final images in the archive."""
    from . import asset
    from .texture_source import build_source
    from .weathering import layer,layer_args,bake_stack
    with ZipFile(path) as archive:
        manifest=json.loads(archive.read("material.json"))
        if manifest.get("format")=="surface-sample-pbr/1":
            from .sample_bundle import replay_bundle
            return replay_bundle(mesh,archive,manifest)
        if manifest.get("format")=="surface-registered-prints/1":
            from .print_bundle import replay
            return replay(mesh,archive,manifest)
        require(manifest.get("format")=="surface-texture-set/2","The archive does not contain replay inputs")
        cols=asset.descriptors(mesh)
        same=asset.geometry_id(mesh.meta,cols)==manifest["geometry"]
        if not same and manifest.get("geometryWithoutPreview"):
            same=asset.geometry_id({k:v for k,v in mesh.meta.items() if k not in ("previewCamera","inspectionCameras","previewPaint")},cols)==manifest["geometryWithoutPreview"]
        require(same,"Recipe is bound to different original geometry")
        def read(key):
            raw=archive.read(key)
            require(hashlib.sha256(raw).hexdigest()==manifest["hashes"][key],"Corrupt material recipe input: "+key)
            return raw
        table=mesh.records.copy()
        def record(name,value,kind):
            old=table.get(name,{}).get("value")
            require(old is None or (isinstance(old,dict) and old.get("kind")==kind),"Recipe record collides with "+name)
            table[name]={"source":"portable material recipe","value":value}
        for name,entry in manifest["regions"].items():
            v={k:x for k,x in entry.items() if k!="facePath"}
            v["faces"]=np.frombuffer(read(entry["facePath"]),dtype="<u4")
            asset.check_prop_columns(v,len(mesh.triangles));record(name,v,"surface-region/1")
        for name,entry in manifest["sources"].items():
            source=build_source({k:read(v) for k,v in entry["paths"].items()},entry["widthMm"],entry["provenance"],entry["coverageFrom"])
            require(source["mapHashes"]==entry["mapHashes"],"Source map digest mismatch");record(name,source,"texture-source/1")
        names=[]
        for row in manifest["layers"]:
            value=layer(**layer_args(row));record(row["name"],value,"material-layer/1");names.append(row["name"])
        settings=manifest["aoSettings"]
        result=bake_stack(mesh,table,manifest["base"],names,settings["radiusMm"],settings["spacingMm"],settings["directions"])
        require(result["stackDigest"]==manifest["stackSHA256"] and all(hashlib.sha256(result[k]).hexdigest()==manifest["hashes"][f]
                for k,f in (("albedo","BaseColor.png"),("metalRough","ORM.png"),("normal","NormalGL.png"),("relief","Relief16.png"),("wearMask","CombinedWear.png"))),
                "Replay differs from the baked material")
        if "totalRelief" in result:
            require(hashlib.sha256(result["totalRelief"]).hexdigest()==manifest["hashes"].get("TotalHeight16.png"),"Replayed total height differs")
            extra={};add_coat_files(extra,result)
            require(all(hashlib.sha256(v).hexdigest()==manifest["hashes"].get(n) for n,v in extra.items()),"Replayed coat differs")
        for row in manifest["layers"]:
            if row.get("mask"):
                require(hashlib.sha256(result["layerMasks"][row["name"]]).hexdigest()==manifest["hashes"][row["mask"]],"Replayed layer mask differs")
        require(manifest["paint"]!=manifest["base"],"Recipe cannot overwrite its clean input")
        table[manifest["paint"]]={"source":read(manifest["program"]).decode("utf-8"),"value":result}
        mesh.records=table
        return {"paint":manifest["paint"],"matched":True,"stackSHA256":result["stackDigest"],"layers":len(names)}


def add_coat_files(files,paint):
    if "clearcoat" in paint:
        with Image.open(BytesIO(paint["clearcoat"])) as film:
            files["Clearcoat.png"]=png(film.getchannel("R"))
            files["ClearcoatRoughness.png"]=png(film.getchannel("G"))


def export_timber(mesh,paint_name,path):
    from .export import validate_prop_paint
    p=mesh.records[paint_name]["value"]
    validate_prop_paint(mesh,p)
    files={"BaseColor.png":p["albedo"],"NormalGL.png":p["normal"],"ORM.png":p["metalRough"],
           "Relief16.png":p["relief"],"WoodMask.png":p["mask"]}
    add_coat_files(files,p)
    with Image.open(BytesIO(p["metalRough"])) as orm:
        for ch,k in zip("RGB",("AmbientOcclusion","Roughness","Metallic")):files[k+".png"]=png(orm.getchannel(ch))
    normal=np.array(Image.open(BytesIO(p["normal"])));normal[:,:,1]=255-normal[:,:,1]
    files["NormalDX.png"]=png(Image.fromarray(normal))
    info={"format":"surface-timber-textures/1","paint":paint_name,"recipe":p["timberRecipe"],"chartSHA256":p["chartDigest"],
          "size":p["size"],"reliefMmAtZeroAnd65535":p["reliefRangeMm"],"normalBasis":"MikkTSpace",
          "colorSpace":{"BaseColor":"sRGB","dataMaps":"linear"},"ORM":{"R":"occlusion","G":"roughness","B":"metallic"},
          "hashes":{k:hashlib.sha256(raw).hexdigest() for k,raw in files.items()}}
    path=Path(path);fd,tmp=tempfile.mkstemp(dir=path.parent,suffix=".zip.tmp");os.close(fd)
    try:
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=1) as z:
            for k,raw in files.items():z.writestr(k,raw)
            z.writestr("material.json",json.dumps(info,ensure_ascii=False,indent=2))
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)
    return {"file":str(path),"maps":len(files),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
