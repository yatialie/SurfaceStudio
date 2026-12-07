"""Bake a saved local chart onto export triangles, retaining the complete asset by default."""
import json
import hashlib
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .asset import chart_digest, is_paint, is_chart, prop_binding_digest
from .importers import write_obj
from .model import SurfaceError, require, triangle_mesh
from .export_checks import ExportCheckError, check_geometry, check_material, export_frames, finish_report, issue


EYE = np.eye(3)
METRES = {"source":1.0,"mm":0.001,"cm":0.01,"m":1.0}
STENCIL = np.vstack((EYE, (EYE+np.roll(EYE, -1, axis=0))/2, np.full(3, 1/3)))


def source_charts(mesh):
    return sorted(k for k,r in mesh.records.items() if is_chart(r["value"]))


def bake_chart(mesh, name, only=False):
    require(name in source_charts(mesh), f"No saved chart named {name}")
    record = mesh.records[name]["value"]
    if record.get("kind")=="surface-atlas/2":
        from .cell_export import bake_cells
        return bake_cells(mesh,name,only)
    faces = np.asarray(record["faces"], dtype=np.int64)
    uv = np.asarray(record["cornerUV"], dtype=float)
    pattern = np.asarray(record.get("cornerWeightsPattern",EYE[None]), dtype=float)
    require(faces.ndim == 1 and len(faces) and faces.min() >= 0 and faces.max() < len(mesh.triangles)
            and uv.shape == (len(faces),3,2) and np.isfinite(uv).all()
            and pattern.shape in ((1,3,3), (6,3,3)), "Invalid saved chart")
    match = np.all(np.isclose(pattern[:,:,None,:], STENCIL, rtol=0, atol=2e-14), axis=3)
    require(np.all(match.sum(axis=2) == 1), "Unrecognized source-corner stencil")
    codes = match.argmax(axis=2)[np.arange(len(faces)) % len(pattern)]
    mark = np.zeros(len(mesh.triangles), dtype=bool)
    mark[faces] = True
    require(len(faces) == int(mark.sum())*len(pattern)
            and np.all(faces.reshape(-1,len(pattern)) == faces[::len(pattern),None]),
            "Incomplete or overlapping chart face selection")
    count_chart = len(faces)
    rest = np.empty(0, dtype=np.int64) if only else np.flatnonzero(~mark)
    # Match midpoint subdivisions on the other side of a chart boundary; avoid T-junctions.
    if len(rest) and len(pattern) == 6:
        mids = np.unique(mesh.edge_ids[mark])
        divided = np.isin(mesh.edge_ids[rest], mids)
        any_mid = divided.any(axis=1)
        adjacent, sides = rest[any_mid], divided[any_mid]
        rest = rest[~any_mid]
    else:
        adjacent, sides = [], []
    extra_faces, extra_codes = [], []
    for f, split in zip(adjacent, sides):
        boundary = []
        for j in range(3):
            boundary.append(j)
            if split[j]:
                boundary.append(3+j)
        for a, b in zip(boundary, boundary[1:]+boundary[:1]):
            extra_faces.append(f)
            extra_codes.append([a,b,6])
    parents = np.concatenate((faces, rest, np.asarray(extra_faces, dtype=np.int64)))
    codes = np.vstack((codes, np.tile([0,1,2], (len(rest),1)), np.asarray(extra_codes,int).reshape(-1,3)))
    nv, ne = len(mesh.xyz), len(mesh.data["edges"])
    keys = np.empty(codes.shape, dtype=np.int64)
    for c in range(7):
        row, col = np.nonzero(codes == c)
        if c < 3:
            keys[row,col] = mesh.triangles[parents[row],c]
        elif c < 6:
            keys[row,col] = nv+mesh.edge_ids[parents[row],c-3]
        else:
            keys[row,col] = nv+ne+parents[row]
    if only:
        ids, triangles = np.unique(keys.ravel(), return_inverse=True)
        triangles = triangles.reshape(-1,3)
    else:
        ids = np.r_[np.arange(nv), np.unique(keys[keys >= nv])]
        triangles = np.searchsorted(ids, keys)
    src = ids < nv
    mid = (ids >= nv) & (ids < nv+ne)
    center = ids >= nv+ne
    xyz = np.empty((len(ids),3))
    xyz[src] = mesh.xyz[ids[src]]
    xyz[mid] = mesh.xyz[mesh.data["edges"][ids[mid]-nv]].mean(axis=1)
    xyz[center] = mesh.xyz[mesh.triangles[ids[center]-nv-ne]].mean(axis=1)
    d = mesh.data
    source_corners = d["triangle_corners"][parents]

    def attribute(values, corner_indices, chart_uv=False):
        source_ix = corner_indices[source_corners]
        ix = np.take_along_axis(source_ix, np.minimum(codes,2), axis=1).copy()
        blended = codes >= 3
        if chart_uv:
            blended[:count_chart] = False
        row, col = np.nonzero(blended)
        ix[row,col] = -1
        if len(row) and len(values):
            w = STENCIL[codes[row,col]]
            indices = source_ix[row]
            valid = np.all((indices >= 0) | (w == 0), axis=1)
            row, col, w, indices = row[valid], col[valid], w[valid], indices[valid]
            adjusted = np.einsum("ij,ijk->ik", w, values[np.maximum(indices,0)])
            if values.shape[1] == 3:
                lengths = np.linalg.norm(adjusted,axis=1,keepdims=True)
                adjusted /= np.where(lengths==0,1,lengths)
            ix[row,col] = len(values)+np.arange(len(row))
            values = np.vstack((values, adjusted))
        if chart_uv:
            coords, inverse = np.unique(uv.reshape(-1,2), axis=0, return_inverse=True)
            ix[:count_chart] = len(values)+inverse.reshape(-1,3)
            values = np.vstack((values, coords))
        return values, ix.ravel()

    tex, ti = attribute(d["texcoords"], d["corner_uv"], True)
    normals, ni = attribute(d["normals"], d["corner_normal"])
    groups = list(mesh.meta["groups"])+[name]
    g = d["polygon_groups"][mesh.face_polygons[parents]].copy()
    g[:count_chart] = len(groups)-1
    wire = () if only else d["edges"][np.bincount(mesh.edge_ids.ravel(), minlength=ne)==0]
    result=triangle_mesh(xyz, triangles, unit=mesh.meta["unit"], groups=groups, group_ids=g,
                         texcoords=tex, corner_uv=ti, normals=normals, corner_normal=ni, wires=wire,
                         extra={k:mesh.meta[k] for k in ("frame","source_axes") if k in mesh.meta})
    result.export_parents=parents
    return result


def fabric_faces(mesh,paint):
    if not paint or "baseRegion" not in paint:return np.empty(0,dtype=np.uint32)
    region=mesh.records.get(paint["baseRegion"],{}).get("value",{})
    require("faces" in region,"The base fabric region is unavailable")
    ids=np.unique(region["faces"]).astype("<u4")
    require(hashlib.sha256(ids.tobytes()).hexdigest()==paint["baseFacesHash"],"The base fabric region has changed")
    return ids


def basis_matrix(meta):
    axes = meta.get("source_axes")
    if not axes:
        return np.eye(3)
    return np.array([EYE["XYZ".index(a[-1])]*(-1 if a.startswith("NEGATIVE") else 1) for a in axes])


def write_glb(mesh, path, paint=None, paint_group=None, fabric=None, parts=None, frames=None):
    d = mesh.data
    require(len(mesh.xyz), "GLB export needs at least one vertex")
    scale = METRES[mesh.meta["unit"]]
    basis = basis_matrix(mesh.meta)
    ix = d["triangle_corners"].ravel()
    keys = np.column_stack((mesh.triangles.ravel(), d["corner_uv"][ix], d["corner_normal"][ix]))
    corner_normals = corner_tangents = None
    if frames is not None:
        normals, tangents = frames
        packed = np.ascontiguousarray(np.column_stack((normals.reshape(-1,3),tangents.reshape(-1,4))),dtype="<f4")
        # Preserve separate handedness and frames even when position and UV match.
        keys = np.column_stack((keys,packed.view("<u4").astype(np.int64)))
        unique,first,indices = np.unique(keys,axis=0,return_index=True,return_inverse=True)
        corner_normals = packed[first,:3] @ basis.T
        corner_tangents = packed[first,3:].copy()
        corner_tangents[:,:3] = corner_tangents[:,:3] @ basis.T
        corner_tangents[:,3] *= np.sign(np.linalg.det(basis))
    else:
        unique, indices = np.unique(keys, axis=0, return_inverse=True)
    views, access, blob = [], [], bytearray()
    def append(data, dtype, kind, target, bounds=False):
        buf = np.ascontiguousarray(data, dtype=dtype)
        require(np.isfinite(buf).all(), "Values exceed glTF attribute precision")
        blob.extend(b"\0"*((-len(blob))%4))
        views.append(dict(buffer=0,byteOffset=len(blob),byteLength=buf.nbytes))
        if target is not None:views[-1]["target"]=target
        blob.extend(memoryview(buf).cast("B"))
        entry = dict(bufferView=len(views)-1,componentType=5126 if dtype=="<f4" else 5125,
                     count=len(buf),type=kind)
        if bounds:
            entry.update(min=buf.min(axis=0).tolist(),max=buf.max(axis=0).tolist())
        access.append(entry)
        return len(access)-1
    attr, primitives = {}, []
    if len(unique) and parts is None:
        attr["POSITION"] = append(mesh.xyz[unique[:,0]] @ basis.T * scale,"<f4","VEC3",34962,True)
    if parts is None and len(d["texcoords"]) and np.any(unique[:,1]>=0):
        uv = np.zeros((len(unique),2))
        active = unique[:,1] >= 0
        uv[active] = d["texcoords"][unique[active,1]]
        uv[:,1] = 1-uv[:,1]
        attr["TEXCOORD_0"] = append(uv,"<f4","VEC2",34962)
    if corner_tangents is None and parts is None and len(unique) and np.all(unique[:,2] >= 0):
        normals = d["normals"][unique[:,2]] @ basis.T
        lengths = np.linalg.norm(normals,axis=1,keepdims=True)
        if np.all(lengths > 0):
            attr["NORMAL"] = append(normals/lengths,"<f4","VEC3",34962)
    if corner_tangents is not None and parts is None:
        attr["NORMAL"]=append(corner_normals,"<f4","VEC3",34962)
        attr["TANGENT"]=append(corner_tangents,"<f4","VEC4",34962)
    triangles = indices.reshape(-1,3)
    if np.linalg.det(basis) < 0:
        triangles = triangles[:,[0,2,1]]
    if parts is None and len(triangles):
        if paint is None:
            primitives.append(dict(attributes=attr,indices=append(triangles.ravel(),"<u4","SCALAR",34963),mode=4))
        else:
            marked=d["polygon_groups"][mesh.face_polygons]==paint_group
            require(marked.any() and "TEXCOORD_0" in attr,"Painted primitive has no chart UV")
            base=np.zeros(len(marked),bool) if fabric is None else np.isin(mesh.export_parents,fabric)&~marked
            for material,mask in ((0,marked),(1,base),(None,~marked&~base)):
                if mask.any():
                    prim=dict(attributes=attr,indices=append(triangles[mask].ravel(),"<u4","SCALAR",34963),mode=4)
                    if material is not None:prim["material"]=material
                    if paint.get("printRecipe"):
                        prim["extras"]={"surfaceSourceFaceAccessor":append(mesh.export_parents[mask],"<u4","SCALAR",None)}
                    primitives.append(prim)
    wire,points = mesh.loose_primitives
    for ids,mode in ((wire.ravel(),1),(points,0)):
        if len(ids):
            used,local = np.unique(ids,return_inverse=True)
            pos = append(mesh.xyz[used] @ basis.T * scale,"<f4","VEC3",34962,True)
            primitives.append(dict(attributes={"POSITION":pos},indices=append(local,"<u4","SCALAR",34963),mode=mode))
    nodes=[{"mesh":0}];meshes=[{"primitives":primitives}]
    if parts is not None:
        definitions,ownership=parts;nodes=[];meshes=[]
        owners=ownership[mesh.export_parents]
        for i,part in enumerate(definitions):
            parent=part["parent"];pivot=part["pivot"];name=part["name"]
            node={"name":name,"extras":{"surfaceRole":part["role"]}}
            if parent is not None:
                node["translation"]=((pivot-definitions[parent]["pivot"])@basis.T*scale).tolist()
                node["extras"]["parentInferred"]=part.get("inferredParent",False)
            children=[j for j,p in enumerate(definitions) if p["parent"]==i]
            if children:node["children"]=children
            group=primitives.copy() if i==0 else []
            subset=owners==i
            if subset.any():
                used,index=np.unique(triangles[subset],return_inverse=True);v=unique[used]
                attributes={"POSITION":append((mesh.xyz[v[:,0]]-pivot)@basis.T*scale,"<f4","VEC3",34962,True)}
                require((v[:,1]>=0).all(),"A prop node is missing texture coordinates")
                tex=d["texcoords"][v[:,1]].copy();tex[:,1]=1-tex[:,1]
                attributes["TEXCOORD_0"]=append(tex,"<f4","VEC2",34962)
                if corner_tangents is None and np.all(v[:,2]>=0):
                    normal=d["normals"][v[:,2]]@basis.T;length=np.linalg.norm(normal,axis=1,keepdims=True)
                    if np.all(length>0):attributes["NORMAL"]=append(normal/length,"<f4","VEC3",34962)
                if corner_tangents is not None:
                    attributes["NORMAL"]=append(corner_normals[used],"<f4","VEC3",34962)
                    attributes["TANGENT"]=append(corner_tangents[used],"<f4","VEC4",34962)
                source_ids=append(mesh.export_parents[subset],"<u4","SCALAR",None)
                group.append({"attributes":attributes,"indices":append(index.ravel(),"<u4","SCALAR",34963),
                              "material":0,"mode":4,"extras":{"surfaceSourceFaceAccessor":source_ids}})
            if group:
                node["mesh"]=len(meshes);meshes.append({"name":name,"primitives":group})
            nodes.append(node)
    doc = dict(asset={"version":"2.0","generator":"Surface Studio"},scene=0,
               scenes=[{"nodes":[0]}],nodes=nodes,meshes=meshes,
               buffers=[{"byteLength":len(blob)}],bufferViews=views,accessors=access)
    if paint is not None:
        images=[]; textures=[]
        for role in ("albedo","metalRough","normal","clearcoat"):
            if role not in paint:continue
            img=paint[role]
            blob.extend(b"\0"*((-len(blob))%4))
            views.append(dict(buffer=0,byteOffset=len(blob),byteLength=len(img)))
            blob.extend(img)
            textures.append(dict(source=len(images),sampler=0))
            images.append(dict(name=role,bufferView=len(views)-1,mimeType="image/png"))
        mat={"name":paint["chart"],"doubleSided":True,"pbrMetallicRoughness":{
            "baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1},
            "metallicFactor":1.0,"roughnessFactor":1.0}}
        if "normal" in paint:mat["normalTexture"]={"index":2}
        if "clearcoat" in paint:
            index=next(i for i,img in enumerate(images) if img["name"]=="clearcoat")
            mat["extensions"]={"KHR_materials_clearcoat":{"clearcoatFactor":1.0,"clearcoatTexture":{"index":index},
                "clearcoatRoughnessFactor":1.0,"clearcoatRoughnessTexture":{"index":index}}}
            doc["extensionsUsed"]=["KHR_materials_clearcoat"]
        if paint.get("aoSettings",{}).get("radiusMm",0)>0 or paint.get("mapOcclusion"):mat["occlusionTexture"]={"index":1,"strength":1.}
        materials=[mat]
        if fabric is not None and len(fabric):
            from PIL import ImageColor
            colors=np.array(ImageColor.getrgb(paint["baseColor"]),float)/255
            linear=np.where(colors<=.04045,colors/12.92,((colors+.055)/1.055)**2.4)
            materials.append({"name":paint["baseRegion"],"doubleSided":True,"pbrMetallicRoughness":{
                "baseColorFactor":[*linear.tolist(),1.],"metallicFactor":paint["metallic"],"roughnessFactor":paint["roughness"]}})
        doc.update(images=images,textures=textures,samplers=[{"wrapS":33071,"wrapT":33071 if paint.get("openSeam") else 10497}],materials=materials)
        if "printRecipe" in paint:doc["samplers"][0].update(minFilter=9987,magFilter=9729)
        doc["buffers"][0]["byteLength"]=len(blob)
    js = json.dumps(doc,separators=(",",":")).encode()
    js += b" "*((-len(js))%4)
    blob.extend(b"\0"*((-len(blob))%4))
    with open(path,"wb") as fp:
        fp.write(struct.pack("<4sII",b"glTF",2,28+len(js)+len(blob)))
        fp.write(struct.pack("<I4s",len(js),b"JSON"))
        fp.write(js)
        fp.write(struct.pack("<I4s",len(blob),b"BIN\0"))
        fp.write(blob)


def validate_prop_paint(mesh,paint,_ancestors=()):
    require(id(paint) not in _ancestors,"Circular material base dependency")
    if paint.get("application")=="base" and "sampleRecipe" in paint:
        from .sample_bake import sample_digest
        base=paint["sampleRecipe"].get("base")
        policy = paint["sampleRecipe"].get("precision")
        if policy is not None:
            require(mesh.records[paint["chart"]]["value"].get("precision") == policy,
                    "贴图精度设置已改变，请重新烘焙材质")
        if base:
            validate_prop_paint(mesh,mesh.records[base]["value"],(*_ancestors,id(paint)))
        require(paint.get("sampleInputsSHA256")==sample_digest(mesh,paint["sampleRecipe"]),
                "Material sample, parameters, substrate or target changed; rebake the sample material")
    if "printRecipe" in paint:
        from .registered_print import inputs_digest
        require(paint["printDigest"]==inputs_digest(mesh,paint["printRecipe"],paint["printMasters"]),
                "Registered print inputs changed; rebake the material")
    require(paint["chart"] in mesh.records and chart_digest(mesh.records[paint["chart"]]["value"])==paint["chartDigest"],
            "The material's atlas changed; rebake it")
    require(paint["bindings"]==prop_binding_digest(mesh,paint.get("course"),paint["layers"],paint.get("part")),
            "The decoration or part selections changed; rebake before exporting")
    if paint.get("application")=="base" and paint.get("timberInputsSHA256"):
        from .timber import inputs_digest
        base=mesh.records[paint["timberRecipe"]["base"]]["value"]
        validate_prop_paint(mesh,base,(*_ancestors,id(paint)))
        require(paint["timberInputsSHA256"]==inputs_digest(mesh,paint["timberRecipe"]),
                "Timber inputs changed; rebake the saved bindings before export")
    if paint.get("application")=="weathered":
        parent=mesh.records[paint["basePaint"]]["value"]
        if "sampleRecipe" in parent or "timberRecipe" in parent:
            validate_prop_paint(mesh,parent,(*_ancestors,id(paint)))
        from .weathering import stack_digest
        require(paint["stackDigest"]==stack_digest(mesh,paint["basePaint"],paint["stackLayers"],paint["aoSettings"]),
                "Material source, geometry region, layer or base changed; rebake the material stack")


@dataclass
class ExportPlan:
    baked: object
    paint: dict | None
    paint_group: int | None
    fabric: np.ndarray
    parts: tuple | None
    frames: tuple | None


def plan_export(mesh, fmt, chart_name, only, paint_name, flat, report):
    require(fmt in ("obj","glb"), "Choose OBJ or GLB")
    paint=None
    if paint_name is not None:
        require(fmt=="glb","Choose GLB to embed painted PBR textures")
        require(paint_name in mesh.records and is_paint(mesh.records[paint_name]["value"]),"Unknown paint layer")
        paint=mesh.records[paint_name]["value"]
        if paint.get("kind") in ("prop-paint/1","prop-paint/2"):
            validate_prop_paint(mesh,paint)
        require(chart_name is None or chart_name==paint["chart"],"Paint belongs to a different chart")
        chart_name=paint["chart"]
        require(chart_name in mesh.records and chart_digest(mesh.records[chart_name]["value"])==paint["chartDigest"],
                "The paint references a replaced chart; repaint before exporting")
    require(not only or chart_name, "Patch-only export requires a chart")
    if mesh.meta.get("source") == "surface/1":
        edges = np.sort(mesh.data["edges"],axis=1)
        require(len(np.unique(edges,axis=0))==len(edges), "Target cannot encode parallel edge identities")
    baked = bake_chart(mesh,chart_name,only) if chart_name else mesh
    report.update(chart=chart_name, triangles=len(baked.triangles), vertices=len(baked.xyz))
    check_material(paint,report)
    parts=None
    if fmt=="glb" and paint and paint["kind"] in ("prop-paint/1","prop-paint/2") and not flat:
        from .assembly import assembly
        parts=assembly(mesh)
    group = len(baked.meta["groups"])-1 if paint is not None else None
    painted = np.zeros(len(baked.triangles),bool)
    if chart_name:
        chart = mesh.records[chart_name]["value"]
        if "precision" in chart:
            from .precision import measure
            density = measure(mesh, chart, size=paint["size"] if paint else None)
            report["physicalDensity"] = density
            for row in density["surfaces"]:
                if not row["passed"]:
                    issue(report, "error", "texel-density",
                          f'{row["surface"]} 最低 {row["minPxM"]:.1f} px/m，目标 {row["targetPxM"]} px/m。')
            if paint and "sampleRecipe" in paint:
                from .precision import source_density
                report["materialSources"] = source_density(mesh, chart["precision"], paint["sampleRecipe"]["bindings"])
                for row in report["materialSources"]:
                    if row["sourceLimited"]:
                        issue(report, "warning", "sample-density",
                              f'{row["sample"]} 原始取样约 {row["availablePxM"]:.0f} px/m，目标 {row["targetPxM"]} px/m。',
                              sample=row["sample"])
    if paint is not None:
        painted = baked.data["polygon_groups"][baked.face_polygons] == group
        require(painted.any(),"The selected material has no painted faces")
    fabric = fabric_faces(mesh,paint)
    report["paintedTriangles"] = int(painted.sum())
    frames = None
    if check_geometry(baked,report,basis_matrix(baked.meta),METRES[baked.meta["unit"]],parts,painted,fabric) and paint is not None:
        frames = export_frames(baked,report,painted)
    return ExportPlan(baked,paint,group,fabric,parts,frames)


def prepare_export(mesh, fmt, chart_name=None, only=False, *, paint_name=None, flat=False):
    fmt = fmt.lower().lstrip(".")
    report = dict(format=fmt, paint=paint_name, chart=chart_name, sourceUnit=mesh.meta["unit"],
                  unit="m", triangles=0, vertices=0, issues=[])
    plan = None
    try:
        plan = plan_export(mesh,fmt,chart_name,only,paint_name,flat,report)
    except (SurfaceError, KeyError, OSError, np.linalg.LinAlgError) as exc:
        issue(report,"error","export-input",str(exc))
    finish_report(report)
    return plan, report


def inspect_export(mesh, fmt="glb", chart_name=None, only=False, *, paint_name=None, flat=False):
    return prepare_export(mesh,fmt,chart_name,only,paint_name=paint_name,flat=flat)[1]


def export_model(mesh, path, chart_name=None, only=False, *, paint_name=None,flat=False):
    ext=Path(path).suffix.lower()
    plan, report=prepare_export(mesh,ext,chart_name,only,paint_name=paint_name,flat=flat)
    if not report["passed"]:
        raise ExportCheckError(report)
    baked=plan.baked
    fd, tmp = tempfile.mkstemp(dir=Path(path).parent, suffix=ext)
    os.close(fd)
    try:
        if ext == ".obj":
            write_obj(baked,tmp,basis=basis_matrix(baked.meta),scale=METRES[baked.meta["unit"]])
        else:
            write_glb(baked,tmp,plan.paint,plan.paint_group,plan.fabric,plan.parts,plan.frames)
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return {"file":str(path),"vertices":len(baked.xyz),"triangles":len(baked.triangles),
            "chart":report["chart"],"paint":paint_name, "unit":"m", "sourceUnit":baked.meta["unit"],
            "sourceTriangles":len(mesh.triangles),"nodes":len(plan.parts[0]) if plan.parts else 1,"preflight":report}
