from pathlib import Path

import numpy as np

from .model import SurfaceError, build_mesh, require


def obj_index(text, count):
    n = int(text)
    resolved = n-1 if n > 0 else count+n
    require(n != 0 and 0 <= resolved < count, f"OBJ index {text} out of range")
    return resolved


def read_obj(path, unit="source"):
    xyz, uv, norm, corners, tex, normals, wires = [], [], [], [], [], [], []
    offsets, groups, group_ids = [0], ["default"], []
    group = 0
    with open(path, encoding="utf-8-sig", errors="strict") as stream:
        pending = ""
        for number, line in enumerate(stream, 1):
            line = pending + line.partition("#")[0].strip()
            if line.endswith("\\"):
                pending = line[:-1] + " "
                continue
            pending = ""
            fields = line.split()
            if not fields:
                continue
            op, items = fields[0], fields[1:]
            try:
                if op == "v":
                    require(len(items) >= 3, "Vertex needs three coordinates")
                    xyz.append(tuple(map(float, items[:3])))
                elif op == "vt":
                    require(items, "Empty texture coordinate")
                    uv.append((float(items[0]), float(items[1]) if len(items) > 1 else 0.0))
                elif op == "vn":
                    require(len(items) == 3, "Normal needs three coordinates")
                    norm.append(tuple(map(float, items)))
                elif op in ("g", "o"):
                    label = " ".join(items) or "default"
                    if label not in groups:
                        groups.append(label)
                    group = groups.index(label)
                elif op == "f":
                    require(len(items) >= 3, "Face needs three corners")
                    for item in items:
                        parts = item.split("/")
                        require(len(parts) <= 3, "Invalid face corner")
                        corners.append(obj_index(parts[0], len(xyz)))
                        tex.append(obj_index(parts[1], len(uv)) if len(parts)>1 and parts[1] else -1)
                        normals.append(obj_index(parts[2], len(norm)) if len(parts)>2 and parts[2] else -1)
                    offsets.append(len(corners))
                    group_ids.append(group)
                elif op == "l":
                    ids = [obj_index(s.split("/")[0], len(xyz)) for s in items]
                    wires.extend(zip(ids, ids[1:]))
                elif op == "p":
                    for item in items:
                        obj_index(item, len(xyz))
                elif op in ("curv", "curv2", "surf"):
                    raise SurfaceError("Parametric OBJ geometry requires tessellation")
            except (ValueError, IndexError) as e:
                raise SurfaceError(f"{Path(path).name}:{number}: {e}") from e
    require(not pending, "Unfinished OBJ line continuation")
    require(xyz, "OBJ contains no vertices")
    return build_mesh(xyz, offsets, corners, unit=unit, groups=groups, group_ids=group_ids,
                      texcoords=uv, normals=norm, corner_uv=tex, corner_normal=normals, wires=wires,
                      extra={"source": "OBJ", "frame": "source"})


def read_fbx(path):
    import ufbx

    # Hold native owners until all wrapped lists have been copied.
    try:
        scene = ufbx.load_file(str(Path(path).resolve()), ignore_animation=True, ignore_embedded=True,
                               load_external_files=False)
    except ufbx.UfbxError as e:
        raise SurfaceError(f"{Path(path).name}: {e}") from e
    keep = [scene]
    settings = scene.settings
    scale = settings.unit_meters * 1000
    right, up, front = settings.axes
    pos, uv, normals, corners, tex, norm_ix, wires = [], [], [], [], [], [], []
    groups, group_ids, offsets = [], [], [0]
    for mesh in scene.meshes:
        keep.append(mesh)
        vertices = np.array(list(mesh.vertices), dtype=np.float64).reshape(-1, 3)
        indices = np.array(list(mesh.vertex_indices), dtype=np.int64)
        faces = list(mesh.faces)
        attr_t, attr_n = mesh.vertex_uv, mesh.vertex_normal
        keep.extend((attr_t, attr_n))
        has_uv, has_norm = attr_t.exists, attr_n.exists
        uvs = list(attr_t.values) if has_uv else []
        ti = np.array(list(attr_t.indices), dtype=np.int64) if has_uv else None
        nr = np.array(list(attr_n.values), dtype=np.float64).reshape(-1, 3) if has_norm else None
        ni = np.array(list(attr_n.indices), dtype=np.int64) if has_norm else None
        instances = list(mesh.instances)
        keep.extend(instances)
        for node in instances:
            matrix = np.array(node.geometry_to_world, dtype=float)
            linear = matrix[:3]
            base, uvbase, nbase = len(pos), len(uv), len(normals)
            pos.extend((vertices @ linear + matrix[3]) * scale)
            uv.extend(uvs)
            if has_norm:
                transformed = nr @ np.linalg.pinv(linear).T
                lengths = np.linalg.norm(transformed, axis=1, keepdims=True)
                normals.extend(transformed / np.where(lengths == 0, 1, lengths))
            group = len(groups)
            groups.append(node.name or mesh.name or f"mesh{group}")
            reflected = np.linalg.det(linear) < 0
            for face in faces:
                first, count = face
                face_ix = np.arange(first, first+count)
                if reflected:
                    face_ix = face_ix[::-1]
                ids = indices[face_ix]+base
                if count < 3:
                    if count == 2:
                        wires.append(tuple(ids))
                    continue
                corners.extend(ids)
                tex.extend(ti[face_ix]+uvbase if has_uv else [-1]*count)
                norm_ix.extend(ni[face_ix]+nbase if has_norm else [-1]*count)
                offsets.append(len(corners))
                group_ids.append(group)
    require(pos, "FBX contains no polygon-mesh vertices")
    return build_mesh(pos, offsets, corners, unit="mm", groups=groups, group_ids=group_ids,
                      texcoords=uv, normals=normals, corner_uv=tex, corner_normal=norm_ix,
                      wires=wires, extra={"source": "FBX", "frame": "source_world",
                      "source_axes": [right.name, up.name, front.name]})


def write_obj(mesh, path, *, basis=None, scale=1.0):
    d = mesh.data
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        def row(prefix, values):
            out.write(prefix + " " + " ".join(format(x, ".17g") for x in values) + "\n")
        if basis is not None:
            out.write("# Surface Studio game export: metres, Y up\n")
        xyz = mesh.xyz if basis is None else (mesh.xyz @ basis.T)*scale
        for p in xyz:
            row("v", p)
        for v in d["texcoords"]:
            row("vt", v)
        normals = d["normals"] if basis is None else d["normals"] @ basis.T
        for n in normals:
            row("vn", n)
        used = np.bincount(mesh.edge_ids.ravel(), minlength=len(d["edges"]))
        for a, b in d["edges"][used == 0]:
            out.write(f"l {int(a)+1} {int(b)+1}\n")
        group = None
        reversed_winding = basis is not None and np.linalg.det(basis) < 0
        for i, (start, end) in enumerate(zip(d["polygon_offsets"], d["polygon_offsets"][1:])):
            g = int(d["polygon_groups"][i])
            if g != group:
                out.write("g " + mesh.meta["groups"][g].replace("\n", " ") + "\n")
                group = g
            parts = []
            indices = range(int(end)-1,int(start)-1,-1) if reversed_winding else range(start,end)
            for c in indices:
                v, t, n = int(d["corners"][c])+1, int(d["corner_uv"][c])+1, int(d["corner_normal"][c])+1
                parts.append(f"{v}/{t or ''}/{n}" if n else f"{v}/{t}" if t else str(v))
            out.write("f " + " ".join(parts) + "\n")
