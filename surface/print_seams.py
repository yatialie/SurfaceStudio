"""Isolate physically paired UV cuts inside print frames and sample both lips at millimetre spacing."""

from io import BytesIO
import numpy as np
from PIL import Image
from .export import bake_chart
from .print_layout import coordinates
from .prop_geometry import millimetres
from .registered_print import sample
from .tangents import corner_frames, interpolated, unit
from .topology import Patch


def measure(mesh, paint, levels, exported_uv=None):
    atlas = mesh.records[paint["chart"]]["value"]
    render = bake_chart(mesh, paint["chart"])
    uv = atlas["cornerUV"] if exported_uv is None else exported_uv
    pts = render.xyz[render.triangles]
    scale = millimetres(mesh)
    ids, left, right = Patch(render).pairs
    fa, fb = left // 3, right // 3
    ia, ib = left % 3, right % 3
    ja = (ia + 1) % 3
    jb = (ib + 1) % 3
    flip = render.triangles[fa, ia] != render.triangles[fb, ib]
    ib, jb = np.where(flip, jb, ib), np.where(flip, ib, jb)
    cut = (np.abs(uv[fa, ia] - uv[fb, ib]).max(1) > 1e-8) | (
        np.abs(uv[fa, ja] - uv[fb, jb]).max(1) > 1e-8
    )
    ns = unit(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]))
    cut &= (ns[fa] * ns[fb]).sum(1) > np.cos(np.deg2rad(15))
    groups = []
    hit = set()
    in_box = set()
    for frame, source_name in zip(paint["printFrames"], paint["printMasters"]):
        source = mesh.records[source_name]["value"]
        ink = np.asarray(Image.open(BytesIO(source["maps"]["coverage"])).convert("L"))
        allowed = np.isin(atlas["faces"], frame["faces"])
        for k in np.flatnonzero(cut & allowed[fa] & allowed[fb]):
            p0, p1 = pts[fa[k], [ia[k], ja[k]]]
            count = max(5, min(1024, int(np.ceil(np.linalg.norm(p1 - p0) * scale / 0.5))))
            t = (np.arange(count) + 0.5) / count
            q = coordinates(p0 + (p1 - p0) * t[:, None], frame, scale)
            active = (q[:, 1] > 0.0001) & (q[:, 1] < 0.9999)
            if frame["mode"] == "plane":
                active &= (q[:, 0] > 0.0001) & (q[:, 0] < 0.9999)
            if not active.any():
                continue
            t = t[active]
            q = q[active]
            if np.any(sample(ink, q, frame["mode"] == "cylinder") > 127.5):
                hit.add(int(ids[k]))
            for x0, y0, x1, y1 in source["provenance"]["textBoxes"]:
                if np.any((q[:, 0] >= x0) & (q[:, 0] <= x1) & (q[:, 1] >= y0) & (q[:, 1] <= y1)):
                    in_box.add(int(ids[k]))
                    break
            w = np.zeros((len(t), 3))
            v = w.copy()
            w[:, ia[k]] = 1 - t
            w[:, ja[k]] = t
            v[:, ib[k]] = 1 - t
            v[:, jb[k]] = t
            groups.append((int(ids[k]), np.full(len(t), fa[k]), np.full(len(t), fb[k]), w, v))
    out = []
    if groups:
        faces_a, faces_b, wa, wb = [np.concatenate([g[i] for g in groups]) for i in range(1, 5)]

        def lookup(f, w):
            coords = np.einsum("ij,ijk->ik", w, uv[f])
            coords[:, 1] = 1 - coords[:, 1]
            return coords

        a, b = lookup(faces_a, wa), lookup(faces_b, wb)
        n, t = corner_frames(render)
        ta = interpolated(n, t, faces_a, wa)
        tb = interpolated(n, t, faces_b, wb)

        def angle(a, b):
            return np.rad2deg(np.arccos(np.clip((a * b).sum(1), -1, 1)))

        base_angle = angle(ta[2], tb[2])

        def direction(value, frame):
            vec = value / 127.5 - 1
            return unit(sum(vec[:, j, None] * frame[j] for j in range(3)))

        originals = [
            Image.open(BytesIO(paint[key])).convert("RGB") for key in ("albedo", "metalRough", "normal")
        ]
        starts = np.cumsum([0] + [len(g[1]) for g in groups[:-1]])
    for level in levels:
        stats = {
            "size": level,
            "pairedSmoothPrintEdges": len({g[0] for g in groups}),
            "edgeSamples": sum(len(g[1]) for g in groups),
            "edgesCrossingGlyph": len(hit),
            "edgesCrossingTextBox": len(in_box),
            "p95RGB8Roughness8NormalDegrees": None,
            "p95OfEdgeMaxRGB8Roughness8NormalDegrees": None,
        }
        if groups:
            color, mr, normal = [
                np.asarray(im.resize((level, level), Image.Resampling.BOX)) for im in originals
            ]
            diff = np.abs(sample(color, a) - sample(color, b)).mean(1)
            rough = np.abs(sample(mr[:, :, 1], a) - sample(mr[:, :, 1], b))
            deviation = np.maximum(
                0, angle(direction(sample(normal, a), ta), direction(sample(normal, b), tb)) - base_angle
            )
            values = np.column_stack((diff, rough, deviation))
            stats["p95RGB8Roughness8NormalDegrees"] = np.round(
                np.percentile(values, 95, axis=0), 3
            ).tolist()
            stats["p95OfEdgeMaxRGB8Roughness8NormalDegrees"] = np.round(
                np.percentile(np.maximum.reduceat(values, starts, axis=0), 95, axis=0), 3
            ).tolist()
        out.append(stats)
    return out
