"""Portable sample sources and matching game-ready maps packaged with their bindings."""

from dataclasses import replace
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from . import asset
from .export import validate_prop_paint
from .material import png
from .material_sample import KIND, load_package, write_package
from .model import require
from .sample_bake import bake


def export_bundle(mesh, name, path):
    paint = mesh.records[name]["value"]
    validate_prop_paint(mesh,paint)
    recipe = paint["sampleRecipe"]
    files = {"BaseColor.png":paint["albedo"], "ORM.png":paint["metalRough"], "NormalGL.png":paint["normal"]}
    from .texture_set import add_coat_files
    add_coat_files(files,paint)
    normal = np.array(Image.open(BytesIO(paint["normal"])).convert("RGB"))
    normal[:,:,1] = 255-normal[:,:,1]
    files["NormalDX.png"] = png(Image.fromarray(normal))
    sources, regions = {}, {}
    for b in recipe["bindings"]:
        key, region = b["sample"], b["region"]
        if key not in sources:
            buf = BytesIO()
            write_package(mesh.records[key]["value"], buf)
            sources[key] = f"samples/{len(sources)+1}.surfsample"
            files[sources[key]] = buf.getvalue()
    names = {b["region"] for b in recipe["bindings"] if b["region"] != "*"}
    names.update(recipe.get("precision", {}).get("regions", {}))
    for region in sorted(names):
        entry = mesh.records[region]["value"]
        file = f"regions/{len(regions)+1}.u32"
        regions[region] = {**{k:v for k,v in entry.items() if k!="faces"}, "file":file}
        files[file] = np.asarray(entry["faces"],dtype="<u4").tobytes()
    manifest = dict(format="surface-sample-pbr/1", paint=name, size=paint["size"], recipe=recipe,
                    geometry=asset.geometry_id(mesh.meta,asset.descriptors(mesh)), chartSHA256=paint["chartDigest"],
                    samples=sources, regions=regions, inputSHA256=paint["sampleInputsSHA256"],
                    colorSpace={"BaseColor":"sRGB","dataMaps":"linear"}, ORM={"R":"occlusion","G":"roughness","B":"metallic"},
                    hashes={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    if "precision" in recipe:
        from .precision import measure, require_budget, source_density
        chart = mesh.records[recipe["chart"]]["value"]
        manifest["physicalDensity"] = measure(mesh, chart, size=paint["size"])
        require_budget(manifest["physicalDensity"])
        manifest["materialSources"] = source_density(mesh, recipe["precision"], recipe["bindings"])
    fd, temp = tempfile.mkstemp(dir=Path(path).parent, suffix=".zip.tmp")
    os.close(fd)
    try:
        with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=1) as z:
            z.writestr("material.json",asset.canonical(manifest))
            for k,data in files.items():
                z.writestr(k,data)
        os.replace(temp,path)
    finally:
        Path(temp).unlink(missing_ok=True)
    return {"file":str(path),"samples":len(sources),"regions":len(regions),"maps":4,
            "sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def replay_bundle(mesh, archive, manifest):
    require(asset.geometry_id(mesh.meta,asset.descriptors(mesh))==manifest["geometry"],"Different geometry; import the portable samples and choose new regions")
    def read(name):
        raw=archive.read(name)
        require(hashlib.sha256(raw).hexdigest()==manifest["hashes"][name],"Corrupt sample bundle input")
        return raw
    draft=replace(mesh,records=mesh.records.copy())
    for key,path in manifest["samples"].items():
        sample=load_package(BytesIO(read(path)))
        old=draft.records.get(key,{}).get("value",{})
        require(not old or (old.get("kind")==KIND and old["digest"]==sample["digest"]),"Different material sample already uses this name")
        draft.records[key]={"source":"portable sample package","value":sample}
    for key,entry in manifest["regions"].items():
        value={k:v for k,v in entry.items() if k!="file"}
        value["faces"]=np.frombuffer(read(entry["file"]),dtype="<u4")
        asset.check_prop_columns(value,len(mesh.triangles))
        old=draft.records.get(key,{}).get("value",{})
        require(not old or (old.get("kind")=="surface-region/1" and np.array_equal(old["faces"],value["faces"])),"Different target region already uses this name")
        draft.records[key]={"source":"portable sample region","value":value}
    recipe=manifest["recipe"]
    result=bake(draft,manifest["paint"],recipe["bindings"],base=recipe["base"],chart=recipe["chart"],
                resolution=manifest["size"],precision=recipe.get("precision"))
    output=draft.records[manifest["paint"]]["value"]
    require(result["inputSHA256"]==manifest["inputSHA256"] and all(
        hashlib.sha256(output[k]).hexdigest()==manifest["hashes"][leaf]
        for k,leaf in (("albedo","BaseColor.png"),("metalRough","ORM.png"),("normal","NormalGL.png"))),
        "Rebuilt sample material differs from the package")
    mesh.records=draft.records
    return {"paint":manifest["paint"],"matched":True,"inputSHA256":result["inputSHA256"]}
