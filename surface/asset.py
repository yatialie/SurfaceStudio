import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from .model import Mesh, SCHEMA, SurfaceError, require


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def descriptors(mesh):
    return {name: {"dtype": a.dtype.str, "shape": list(a.shape),
                   "sha256": hashlib.sha256(a.reshape(-1).view("u1")).hexdigest()}
            for name, a in mesh.data.items()}


def geometry_id(meta, columns):
    return hashlib.sha256(canonical([meta, columns])).hexdigest()


CHART = {"faces":("<u4",()), "cornerUV":("<f8",(3,2)), "cornerWeightsPattern":("<f8",(3,3))}
PROP_COLUMNS = {
    "surface-region/1": {"faces":("<u4",())},
    "surface-atlas/1": {"faces":("<u4",()), "cornerUV":("<f8",(3,2)), "island":("<u4",())},
    "surface-atlas/2": {"faces":("<u4",()), "cornerUV":("<f8",(3,2)), "island":("<u4",()),
                        "refinedRows":("<u4",()),"cornerBarycentric":("<f8",(3,3))},
    "surface-index/1": {"component":("<u4",()), "facet":("<u4",())},
}


def prop_columns(value):
    return PROP_COLUMNS.get(value.get("kind")) if isinstance(value,dict) else None


def check_prop_columns(value,count):
    adaptive=value["kind"]=="surface-atlas/2"
    if "faces" in value:
        ids=np.asarray(value["faces"])
        require(ids.ndim==1 and ids.dtype.kind in "iu" and (not len(ids) or (ids.min()>=0 and ids.max()<count))
                and np.all(ids[1:]>=ids[:-1] if adaptive else ids[1:]>ids[:-1]),"Invalid original face IDs")
    if value["kind"] in ("surface-atlas/1","surface-atlas/2"):
        uv=np.asarray(value["cornerUV"]);islands=np.asarray(value["island"])
        require(len(ids)>0 and uv.shape==(len(ids),3,2) and np.isfinite(uv).all() and np.all((0<=uv)&(uv<=1))
                and islands.shape==ids.shape and islands.dtype.kind in "iu"
                and islands.min()>=0 and islands.max()<value["islands"],"Invalid atlas islands or UV bounds")
        if adaptive:
            rows=np.asarray(value["refinedRows"]);w=np.asarray(value["cornerBarycentric"])
            require(rows.ndim==1 and rows.dtype.kind in "iu" and np.all(rows[1:]>rows[:-1])
                    and (not len(rows) or 0<=rows.min()<=rows.max()<len(ids)) and w.shape==(len(rows),3,3)
                    and np.isfinite(w).all() and np.all(w>=-1e-11) and np.allclose(w.sum(2),1,rtol=0,atol=1e-10),
                    "Invalid native barycentric addresses")
            size=np.ones(len(ids));size[rows]=np.linalg.det(w)
            starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]
            require((size>0).all() and np.allclose(np.add.reduceat(size,starts),1,rtol=0,atol=2e-9)
                    and len(starts)==value["sourceFaces"],"Incomplete original face coverage")
            if len(rows):
                import shapely
                for pieces in np.split(w,np.flatnonzero(np.diff(ids[rows]))+1):
                    polygons=shapely.polygons(pieces[:,:,1:])
                    require(abs(shapely.union_all(polygons).area-.5)<1e-9,"Overlapping rendering cells in original face")
    if value["kind"]=="surface-index/1":
        for key in ("component","facet"):
            a=np.asarray(value[key])
            require(a.shape==(count,) and a.dtype.kind in "iu" and (not count or 0<=a.min()<=a.max()<count),"Invalid geometry index")


def prop_binding_digest(mesh,course_name,layers,part_name=None,records=None):
    table=mesh.records if records is None else records
    course=table[course_name]["value"] if course_name is not None else None
    names=([part_name or course["part"]] if course is not None else [])+[layer["part"] for layer in layers]
    digest=hashlib.sha256(canonical([course,layers]))
    for name in names:
        digest.update(np.asarray(table[name]["value"]["faces"],dtype="<u4").tobytes())
    return digest.hexdigest()


def is_chart(value):
    return isinstance(value,dict) and (value.keys() == CHART.keys() or value.get("kind") in ("surface-atlas/1","surface-atlas/2"))


PAINT_IMAGES = {"albedo","metalRough","mask","artwork","normal","wearMask","relief","clearcoat","totalRelief"}


def is_paint(value):
    return isinstance(value,dict) and value.get("kind") in ("surface-paint/1","prop-paint/1","prop-paint/2")


def image_roles(value):
    if value.get("application")=="weathered":
        roles={"albedo","metalRough","normal","wearMask","relief"}
        if value.get("bitmapStack"):roles.add("totalRelief")
        return roles
    if "printRecipe" in value:return {"albedo","metalRough","normal","mask"}
    if "timberRecipe" in value and value.get("application")=="base":
        roles={"albedo","metalRough","normal","mask","relief"}
        if "pbrLayers" in value["timberRecipe"]:roles.add("clearcoat")
        return roles
    if value.get("kind")=="prop-paint/2" and value.get("application")=="base":
        return {"albedo","metalRough","normal"}
    return {"albedo","metalRough","mask","artwork"}


def chart_digest(value):
    digest=hashlib.sha256()
    for key,(dtype,_) in (prop_columns(value) or CHART).items():
        a=np.ascontiguousarray(value[key],dtype=dtype)
        digest.update(canonical(list(a.shape)))
        digest.update(memoryview(a.reshape(-1)).cast("B"))
    return digest.hexdigest()


def compression(raw):
    if len(raw) < 8192:
        return ZIP_STORED
    block = 4096
    sample = b"".join(raw[i:i+block] for i in (0, len(raw)//2-block//2, len(raw)-block))
    return ZIP_DEFLATED if len(zlib.compress(sample, 1)) < 0.90*len(sample) else ZIP_STORED


def save(mesh, path, *, compact=True):
    mesh.validate()
    cols = descriptors(mesh)
    identity = geometry_id(mesh.meta, cols)
    programs, records, record_blobs = {}, {}, {}
    for slot,(key, r) in enumerate(mesh.records.items()):
        source = r["source"]
        program_id = hashlib.sha256(source.encode("utf-8")).hexdigest()
        programs[program_id] = source
        entry = dict(program=program_id, geometry=identity)
        value=r["value"]
        layout=prop_columns(value)
        if layout:check_prop_columns(value,len(mesh.triangles))
        def store_media(mapping):
            items={}
            for role,raw in mapping.items():
                require(isinstance(raw,bytes) and raw.startswith(b"\x89PNG\r\n\x1a\n"),"Invalid material PNG")
                digest=hashlib.sha256(raw).hexdigest();label=f"media/{digest}.png"
                record_blobs[label]=raw;items[role]={"path":label,"bytes":len(raw),"sha256":digest}
            return items
        if isinstance(value,dict) and value.get("kind")=="material-sample/1":
            from .material_sample import summary
            entry["materialSample"]=summary(value)
            entry["media"]=store_media(value["media"])
            require(value["hashes"]=={k:v["sha256"] for k,v in entry["media"].items()}, "Stale material sample media")
        elif isinstance(value,dict) and value.get("kind")=="texture-source/1":
            from .texture_source import source_summary
            entry["textureSource"]=source_summary(value);entry["media"]=store_media(value["maps"])
            require(value["mapHashes"]=={k:v["sha256"] for k,v in entry["media"].items()},"Stale texture source hashes")
        elif layout or is_chart(value):
            chunks = {}
            for column,(dtype,tail) in (layout or CHART).items():
                a = np.ascontiguousarray(r["value"][column],dtype=dtype)
                require(a.shape[1:]==tail, "Invalid chart column shape")
                label = f"records/{slot}/{column}.bin"
                data = memoryview(a.reshape(-1)).cast("B")
                chunks[column] = dict(path=label,shape=list(a.shape),sha256=hashlib.sha256(data).hexdigest())
                record_blobs[label] = data
            if layout:
                entry["properties"]={k:v for k,v in value.items() if k not in layout}
                entry["arrays"]=chunks
            else:
                entry["chart"] = chunks
        elif is_paint(r["value"]):
            value=r["value"]
            require(image_roles(value)<=value.keys(),"Incomplete painted material")
            roles=PAINT_IMAGES if value.get("application")=="weathered" or "timberRecipe" in value else PAINT_IMAGES-{"relief","wearMask"}
            entry["paint"]={k:v for k,v in value.items() if k not in roles and k!="layerMasks"}
            if "layerMasks" in value:entry["layerMasks"]=store_media(value["layerMasks"])
            entry["images"]={}
            for image in sorted(roles & value.keys()):
                raw=value[image]
                require(isinstance(raw,bytes) and raw.startswith(b"\x89PNG\r\n\x1a\n"),"Invalid paint PNG")
                label=f"records/{slot}/{image}.png"
                record_blobs[label]=raw
                entry["images"][image]={"path":label,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
        else:
            entry["value"] = r["value"]
        records[key] = entry
    painted=any("paint" in r for r in records.values())
    prop=any("arrays" in r or r.get("paint",{}).get("kind")=="prop-paint/1" for r in records.values())
    intrinsic=any(r.get("properties",{}).get("kind")=="surface-atlas/2" or r.get("paint",{}).get("kind")=="prop-paint/2" for r in records.values())
    surfaces=any("textureSource" in r or "layerMasks" in r or r.get("paint",{}).get("application")=="weathered" for r in records.values())
    samples=any("materialSample" in r for r in records.values())
    coated=any("clearcoat" in r.get("images",{}) for r in records.values())
    overlays=any("totalRelief" in r.get("images",{}) or {"clearcoat","coatRoughness"}.intersection(r.get("media",{}))
                 or r.get("value",{}).get("effect")=="bitmap" for r in records.values() if isinstance(r.get("value",{}),dict))
    manifest = dict(format="surfasset", version=9 if overlays else 8 if coated else 7 if samples else 6 if surfaces else 5 if intrinsic else 4 if prop else 3 if painted else (2 if record_blobs else 1), meta=mesh.meta, columns=cols,
                    geometry_id=identity, programs=programs, records=records)
    path = Path(path)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".surfasset.tmp")
    os.close(fd)
    try:
        with ZipFile(temp, "w", compression=ZIP_STORED) as z:
            z.writestr("manifest.json", canonical(manifest), compress_type=ZIP_DEFLATED, compresslevel=1)
            for name, a in mesh.data.items():
                raw = memoryview(a.reshape(-1)).cast("B")
                codec = compression(raw) if compact else ZIP_STORED
                z.writestr(f"geometry/{name}.bin", raw, compress_type=codec, compresslevel=1)
            for label,raw in record_blobs.items():
                z.writestr(label,raw,compress_type=compression(raw) if compact else ZIP_STORED,compresslevel=1)
        os.replace(temp, path)
        mesh.format_version = manifest["version"]
    finally:
        Path(temp).unlink(missing_ok=True)


def load(path):
    try:
        with ZipFile(path) as z:
            names = z.namelist()
            require(len(names) == len(set(names)), "Duplicate asset entry")
            m = json.loads(z.read("manifest.json"))
            require(m["format"] == "surfasset" and m["version"] in (1,2,3,4,5,6,7,8,9), "Unsupported asset version")
            cols = m["columns"]
            require(set(cols) == set(SCHEMA), "Incorrect geometry columns")
            require(m["geometry_id"] == geometry_id(m["meta"], cols), "Geometry identity mismatch")
            data = {}
            for name, (dtype, width) in SCHEMA.items():
                col = cols[name]
                shape = col["shape"]
                require(col["dtype"] == dtype and isinstance(shape, list) and
                        len(shape) == (2 if width else 1) and type(shape[0]) is int and
                        shape[0] >= 0 and (not width or shape[1] == width), f"Invalid {name} header")
                entry = z.getinfo(f"geometry/{name}.bin")
                require(entry.file_size == shape[0]*(width or 1)*np.dtype(dtype).itemsize,
                        f"Incorrect byte length in {name}")
                raw = z.read(entry)
                require(hashlib.sha256(raw).hexdigest() == col["sha256"], f"Corrupt {name} column")
                data[name] = np.frombuffer(raw, dtype=dtype).reshape(shape)
            programs = m["programs"]
            require(isinstance(programs, dict) and isinstance(m["records"], dict), "Invalid program table")
            for key, source in programs.items():
                require(isinstance(source, str) and hashlib.sha256(source.encode("utf-8")).hexdigest() == key,
                        "Saved program identity mismatch")
            records = {}
            def read_media(items):
                result={}
                for role,info in items.items():
                    require(info["path"]=="media/"+info["sha256"]+".png" and z.getinfo(info["path"]).file_size==info["bytes"],
                            "Invalid material media address")
                    raw=z.read(info["path"])
                    require(hashlib.sha256(raw).hexdigest()==info["sha256"] and raw.startswith(b"\x89PNG\r\n\x1a\n"),"Corrupt material source or mask")
                    result[role]=raw
                return result
            for key, entry in m["records"].items():
                require(entry["geometry"] == m["geometry_id"], "Stale geometry in record")
                if "materialSample" in entry:
                    from .material_sample import assemble
                    require(m["version"]>=7,"Material samples require version 7")
                    value=assemble(entry["materialSample"],read_media(entry["media"]))
                elif "textureSource" in entry:
                    from .texture_source import build_source
                    info=entry["textureSource"];require(m["version"]>=6,"Texture media require version 6")
                    value=build_source(read_media(entry["media"]),info["widthMm"],info["provenance"],info["coverageFrom"])
                    require(value["mapHashes"]==info["mapHashes"] and value["size"]==info["size"],"Invalid texture source metadata")
                elif "chart" in entry or "arrays" in entry:
                    typed="arrays" in entry
                    value=dict(entry["properties"]) if typed else {}
                    layout=prop_columns(value) if typed else CHART
                    chunks=entry["arrays" if typed else "chart"]
                    require(m["version"]>=(4 if typed else 2) and layout and set(chunks)==set(layout), "Invalid binary record")
                    require(value.get("kind")!="surface-atlas/2" or m["version"]>=5,"Intrinsic cells require container version 5")
                    for col,(dtype,tail) in layout.items():
                        info = chunks[col]
                        shape = tuple(info["shape"])
                        require(len(shape)==len(tail)+1 and shape[1:]==tail and type(shape[0]) is int
                                and shape[0]>=0 and info["path"].startswith("records/"), "Invalid chart layout")
                        part = z.getinfo(info["path"])
                        require(part.file_size==shape[0]*int(np.prod(tail))*np.dtype(dtype).itemsize,
                                "Invalid chart length")
                        raw = z.read(part)
                        require(hashlib.sha256(raw).hexdigest()==info["sha256"], "Corrupt chart data")
                        value[col] = np.frombuffer(raw,dtype=dtype).reshape(shape)
                    if is_chart(value):
                        require(len(value["faces"])==len(value["cornerUV"]) and np.isfinite(value["cornerUV"]).all(), "Invalid chart faces or UV")
                    if typed:
                        check_prop_columns(value,len(data["triangle_corners"]))
                elif "paint" in entry:
                    require(m["version"]>=3 and is_paint(entry["paint"]), "Invalid paint record")
                    value=dict(entry["paint"])
                    if "layerMasks" in entry:
                        require(m["version"]>=6 and value.get("application")=="weathered","Unexpected physical layer masks")
                        value["layerMasks"]=read_media(entry["layerMasks"])
                    require(value["kind"]!="prop-paint/2" or m["version"]>=5,"Independent prop materials require container version 5")
                    require(image_roles(value)<=entry["images"].keys()<=PAINT_IMAGES,
                            "Missing or unknown paint image")
                    for role,info in entry["images"].items():
                        require(info["path"].startswith("records/"),"Invalid paint image path")
                        raw=z.read(info["path"])
                        require(len(raw)==info["bytes"] and hashlib.sha256(raw).hexdigest()==info["sha256"]
                                and raw.startswith(b"\x89PNG\r\n\x1a\n"),"Corrupt paint image")
                        value[role]=raw
                else:
                    value = entry["value"]
                records[key] = {"source": programs[entry["program"]], "value": value}
        return Mesh(data, m["meta"], records, m["version"]).validate()
    except (BadZipFile, KeyError, TypeError, IndexError, OverflowError, json.JSONDecodeError) as e:
        raise SurfaceError(f"Invalid surfasset container: {e}") from e
