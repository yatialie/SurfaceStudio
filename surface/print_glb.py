"""Read geometry, UVs and embedded map bytes of a Surface Studio GLB, independently of the baker."""

import json
from pathlib import Path
import struct
import numpy as np
from .model import require
from .export import basis_matrix, METRES


def read_print_glb(mesh, at, paint, path):
    raw = Path(path).read_bytes()
    require(
        len(raw) >= 28 and raw[:4] == b"glTF" and struct.unpack_from("<I", raw, 8)[0] == len(raw),
        "Invalid GLB",
    )
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + n])
    blob = raw[28 + n :]
    require(doc["asset"].get("generator") == "Surface Studio", "Choose a GLB exported by Surface Studio")

    def view(i):
        v = doc["bufferViews"][i]
        off = v.get("byteOffset", 0)
        return memoryview(blob)[off : off + v["byteLength"]]

    def accessor(i):
        a = doc["accessors"][i]
        w = {"VEC2": 2, "VEC3": 3, "VEC4": 4, "SCALAR": 1}[a["type"]]
        return np.frombuffer(
            view(a["bufferView"]),
            {5125: "<u4", 5126: "<f4"}[a["componentType"]],
            count=a["count"] * w,
            offset=a.get("byteOffset", 0),
        ).reshape(-1, w)

    points = []
    uvs = []
    parents = []
    visited = set()

    def visit(idx, pivot):
        require(idx not in visited, "Invalid repeated GLB node")
        visited.add(idx)
        node = doc["nodes"][idx]
        require(
            not any(k in node for k in ("rotation", "matrix", "scale")),
            "GLB node transformations differ from the authored asset",
        )
        pos = pivot + np.array(node.get("translation", [0.0, 0.0, 0.0]))
        if "mesh" in node:
            for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                if primitive.get("mode", 4) != 4:
                    continue
                attrs = primitive["attributes"]
                require(
                    primitive.get("material") == 0, "A printed GLB primitive uses a different material"
                )
                require("TANGENT" in attrs and "NORMAL" in attrs, "Missing authored print tangent frame")
                tangent = accessor(attrs["TANGENT"])
                normal = accessor(attrs["NORMAL"])
                require(
                    np.isfinite(tangent).all()
                    and np.allclose(np.linalg.norm(tangent[:, :3], axis=1), 1, atol=2e-5)
                    and np.all(np.abs(tangent[:, 3]) == 1)
                    and np.allclose((tangent[:, :3] * normal).sum(1), 0, atol=3e-5),
                    "Invalid GLB tangent frame",
                )
                indices = accessor(primitive["indices"]).reshape(-1, 3)
                p = (
                    (accessor(attrs["POSITION"])[indices] + pos)
                    @ basis_matrix(mesh.meta)
                    / METRES[mesh.meta["unit"]]
                )
                tex = accessor(attrs["TEXCOORD_0"])[indices].astype(float)
                tex[:, :, 1] = 1 - tex[:, :, 1]
                if np.linalg.det(basis_matrix(mesh.meta)) < 0:
                    p = p[:, [0, 2, 1]]
                    tex = tex[:, [0, 2, 1]]
                points.append(p)
                uvs.append(tex)
                parents.append(accessor(primitive["extras"]["surfaceSourceFaceAccessor"]).ravel())
        for child in node.get("children", []):
            visit(child, pos)

    for idx in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        visit(idx, np.zeros(3))
    faces = np.concatenate(parents)
    order = np.argsort(faces, kind="stable")
    p = np.concatenate(points)[order]
    uv = np.concatenate(uvs)[order]
    from .prop_uv import signed_double_area

    require(
        np.all(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) > 0)
        and np.all(signed_double_area(uv) > 0),
        "A rendered triangle collapses in GLB positions or UVs",
    )
    ref = mesh.xyz[mesh.triangles[at["faces"]]].copy()
    ref[at["refinedRows"]] = at["cornerBarycentric"] @ ref[at["refinedRows"]]
    require(
        np.array_equal(faces[order], at["faces"])
        and p.shape == ref.shape
        and np.allclose(p, ref, rtol=1e-6, atol=1e-7 / METRES[mesh.meta["unit"]])
        and np.allclose(uv, at["cornerUV"], atol=1e-7, rtol=0),
        "The GLB positions, source faces or UVs differ from the registered print",
    )
    material = doc["materials"][0]
    pbr = material["pbrMetallicRoughness"]
    slots = {
        "albedo": pbr["baseColorTexture"],
        "metalRough": pbr["metallicRoughnessTexture"],
        "normal": material["normalTexture"],
    }
    images = {}
    for role, slot in slots.items():
        require(
            slot.get("texCoord", 0) == 0 and "KHR_texture_transform" not in slot.get("extensions", {}),
            "The GLB material uses a different texture coordinate frame",
        )
        image = doc["images"][doc["textures"][slot["index"]]["source"]]
        images[role] = bytes(view(image["bufferView"]))
    require(
        all(images.get(k) == paint[k] for k in ("albedo", "normal", "metalRough")),
        "The GLB embeds different print maps",
    )
    return p, uv, images
