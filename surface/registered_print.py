"""Bake a set of physical print masters onto a complete, editable game asset."""

import copy
import hashlib
from io import BytesIO
import json

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from . import asset
from .export import bake_chart
from .industrial import Finishes, recipe as finish_recipe
from .intrinsic_uv import layout
from .material import png
from .model import require
from .print_layout import choose_meridian, coordinates, make_frame, master, region
from .prop_geometry import millimetres
from .prop_material import atlas_samples
from .tangents import corner_frames, interpolated, unit
from .topology import Patch

DEFAULT_FINISH = finish_recipe("Base", "coating", "#45545A", 0.48, "smooth", 1, 0, [0, 1, 0])


def inputs_digest(mesh, recipe, masters):
    digest = hashlib.sha256(asset.canonical(recipe))
    names = {p["part"] for p in recipe["prints"]} | {b["part"] for b in recipe.get("bindings", [])}
    for p in recipe["prints"]:
        for guide in p.get("registration", {}).values():
            if guide.get("ref") == "region":
                names.add(guide["name"])
    for name in sorted(names):
        digest.update(np.asarray(region(mesh, name)["faces"], dtype="<u4").tobytes())
    for name in [p["artSource"] for p in recipe["prints"] if p.get("artSource")] + list(masters):
        source = mesh.records[name]["value"]
        digest.update(
            asset.canonical([name, source["mapHashes"], source["provenance"], source.get("coverageFrom")])
        )
    return digest.hexdigest()


def sample(array, uv, repeat=False):
    h, w = array.shape[:2]
    x = uv[:, 0] * w - 0.5
    y = np.clip(uv[:, 1] * h - 0.5, 0, h - 1)
    x = x % w if repeat else np.clip(x, 0, w - 1)
    ix = np.floor(x).astype(int)
    iy = np.floor(y).astype(int)
    ax = x - ix
    ay = y - iy
    if array.ndim == 3:
        ax = ax[:, None]
        ay = ay[:, None]
    nx = (ix + 1) % w if repeat else np.minimum(ix + 1, w - 1)
    ny = np.minimum(iy + 1, h - 1)
    return (1 - ay) * ((1 - ax) * array[iy, ix] + ax * array[iy, nx]) + ay * (
        (1 - ax) * array[ny, ix] + ax * array[ny, nx]
    )


def bake(mesh, recipe, name, *, replay_masters=()):
    require(
        isinstance(name, str) and name.strip() and isinstance(recipe, dict),
        "Name and print recipe required",
    )
    recipe = json.loads(json.dumps(recipe, allow_nan=False))
    specs = recipe.get("prints")
    size = recipe.get("resolution", 2048)
    gutter = recipe.get("gutter", 12)
    target = recipe.get("targetSize", min(size, 1024))
    feature = float(recipe.get("featureMm", 1))
    min_px = float(recipe.get("minTexels", 3))
    density = float(recipe.get("masterPixelsPerMm", 12))
    require(
        type(size) is int
        and 128 <= size <= 4096
        and type(gutter) is int
        and 1 <= gutter <= 32
        and type(target) is int
        and 32 <= target <= size
        and 0 < feature
        and 0 < min_px <= 32
        and 0 < density <= 64,
        "Invalid print resolution, gutter or sampling budget",
    )
    require(
        isinstance(specs, list)
        and 1 <= len(specs) <= 32
        and all(isinstance(s.get("name"), str) and s["name"].strip() for s in specs)
        and len({s["name"] for s in specs}) == len(specs),
        "Choose distinct names for the print frames",
    )
    old = mesh.records.get(name, {}).get("value", {})
    require(
        not old or (isinstance(old, dict) and "printRecipe" in old),
        "Name belongs to another asset record",
    )
    # A failed placement, layout or bake cannot publish intermediate sources.
    draft = copy.copy(mesh)
    draft.records = mesh.records.copy()
    frames = []
    masters = []
    reserved = {name + " / " + spec["name"] + " / master" for spec in specs}
    require(
        not any(spec.get("artSource") in reserved for spec in specs),
        "A print cannot use its own generated master as input",
    )
    for spec in specs:
        frame = make_frame(draft, spec)
        key = name + " / " + spec["name"] + " / master"
        cached = draft.records.get(key, {}).get("value")
        require(
            cached is None
            or key in old.get("printMasters", [])
            or key in replay_masters
            or draft.records[key].get("source") == "Editable physical print master",
            "Print master name already in use",
        )
        val = master(draft, spec, frame, density, cached)
        draft.records[key] = {"source": "Editable physical print master", "value": val}
        if frame["mode"] == "cylinder":
            choose_meridian(frame, spec, val)
        ink_rough = float(spec.get("inkRoughness", 0.48))
        require(0 <= ink_rough <= 1, "Ink roughness must be in [0,1]")
        frame["inkRoughness"] = ink_rough
        frames.append(frame)
        masters.append(key)
    chart = name + " / UV"
    require(chart not in draft.records or old.get("chart") == chart, "Print atlas name already in use")
    protect = recipe.get("protect", True)
    require(type(protect) is bool, "protect must be true or false")
    req = (
        {
            "kind": "sampling-request/1",
            "prints": frames,
            "targetSize": target,
            "featureMm": feature,
            "minTexels": min_px,
        }
        if protect
        else None
    )
    at = layout(Patch(draft), size, gutter, req, pin_samples=True)
    draft.records[chart] = {"source": "Registered print atlas", "value": at}
    palette = recipe.get("finishes", [DEFAULT_FINISH])
    default = recipe.get("default", palette[0]["name"] if palette else None)
    bindings = recipe.get("bindings", [])
    shader = Finishes(
        palette,
        default,
        [(region(draft, item["part"])["faces"], item["material"]) for item in bindings],
        len(mesh.triangles),
        np.eye(3),
    )
    images = _raster(draft, chart, frames, masters, shader)
    v = dict(
        kind="prop-paint/2",
        application="decorated",
        chart=chart,
        chartDigest=asset.chart_digest(at),
        course=None,
        part=None,
        layers=[],
        bindings=asset.prop_binding_digest(draft, None, []),
        size=size,
        openSeam=True,
        style={"up": [0, 1, 0], "front": [0, 0, 1], "finishes": palette, "default": default},
        baseColor="#FFFFFF",
        roughness=0.5,
        metallic=0.0,
        printRecipe=recipe,
        printFrames=frames,
        printMasters=masters,
        printDigest=inputs_digest(draft, recipe, masters),
        **images,
    )
    draft.records[name] = {"source": "Registered physical prints", "value": v}
    mesh.records = draft.records
    return {
        "paint": name,
        "chart": chart,
        "frames": len(frames),
        "islands": at["islands"],
        "sampling": at.get("sampling"),
        "textRuns": sum(len(s.get("text", [])) for s in specs),
        "seams": [
            {
                "name": f["name"],
                "masterDegrees": f["seamU"] * 360,
                "protectedHits": f["seamProtectedHits"],
            }
            for f in frames
            if "seamU" in f
        ],
    }


def _raster(mesh, chart, frames, master_names, finishes):
    at = mesh.records[chart]["value"]
    size = at["resolution"]
    scale = millimetres(mesh)
    render = bake_chart(mesh, chart)
    pos = render.xyz[render.triangles] * scale
    require(
        np.array_equal(render.export_parents, at["faces"]), "Expected a complete registered-print atlas"
    )
    normals, tangents = corner_frames(render)
    require(
        np.allclose(np.linalg.norm(tangents[:, :, :3], axis=2), 1, atol=2e-5)
        and np.allclose((tangents[:, :, :3] * normals).sum(2), 0, atol=3e-5)
        and np.all(np.abs(tangents[:, :, 3]) == 1),
        "A print tangent frame is degenerate at game precision. Adjust the source surface or print boundaries.",
    )
    sources = []
    supports = []
    for frame, key in zip(frames, master_names):
        source = mesh.records[key]["value"]
        rgba = np.asarray(Image.open(BytesIO(source["maps"]["albedo"])).convert("RGBA"), np.float32)
        rgba[:, :, :3] *= rgba[:, :, 3:4] / 255
        text = np.asarray(Image.open(BytesIO(source["maps"]["coverage"])).convert("L"))
        sources.append((rgba, text))
        supports.append(np.isin(at["faces"], frame["faces"]))
    relief = np.asarray([item["relief_mm"] for item in finishes.items])[finishes.assignment]
    owner = np.full((size, size), -1, np.int32)
    rgb = np.zeros((size, size, 3), np.uint8)
    orm = np.empty_like(rgb)
    orm[:] = [255, 128, 0]
    nm = np.empty_like(rgb)
    nm[:] = [128, 128, 255]
    mask = np.zeros((size, size), np.uint8)

    def shade(rows, point, weights):
        faces = at["faces"][rows]
        color, metal, rough, _ = finishes.shade(faces, point)
        ink = np.zeros(len(rows))
        affected = relief[faces] > 0
        normal = np.tile([128, 128, 255], (len(rows), 1)).astype(np.uint8)
        if affected.any():
            sel = np.flatnonzero(affected)
            t, b, _ = interpolated(normals, tangents, rows[sel], weights[sel])
            f = faces[sel]
            p = point[sel]
            eps = 0.08

            def slope(vec):
                return (finishes.shade(f, p + eps * vec)[3] - finishes.shade(f, p - eps * vec)[3]) / (
                    2 * eps
                )

            normal[sel] = np.rint(
                (unit(np.column_stack((-slope(t), -slope(b), np.ones(len(sel))))) + 1) * 127.5
            )
        for frame, (art, letters), allowed in zip(frames, sources, supports):
            sel = np.flatnonzero(allowed[rows])
            if not len(sel):
                continue
            uv = coordinates(point[sel], frame, 1.0)
            valid = np.all((uv >= -1e-8) & (uv <= 1 + 1e-8), axis=1)
            sel = sel[valid]
            uv = uv[valid]
            if not len(sel):
                continue
            repeat = frame["mode"] == "cylinder"
            pixel = sample(art, uv, repeat)
            alpha = pixel[:, 3] / 255
            color[sel] = color[sel] * (1 - alpha[:, None]) + pixel[:, :3]
            metal[sel] *= 1 - alpha
            rough[sel] = rough[sel] * (1 - alpha) + alpha * frame["inkRoughness"]
            ink[sel] = np.maximum(ink[sel], sample(letters, uv, repeat))
        channels = np.column_stack((np.ones(len(rows)), rough, metal)) * 255
        return [np.rint(np.clip(x, 0, 255)).astype(np.uint8) for x in (color, channels, normal, ink)]

    for y, x, row, u, v in atlas_samples(at):
        _, first = np.unique(y * size + x, return_index=True)
        first = first[owner[y[first], x[first]] < 0]
        y, x, row, u, v = (a[first] for a in (y, x, row, u, v))
        owner[y, x] = row
        w = np.column_stack((1 - u - v, u, v))
        p = np.einsum("ij,ijk->ik", w, pos[row])
        for target, values in zip((rgb, orm, nm, mask), shade(row, p, w)):
            target[y, x] = values
    # Evaluate the same physical material outside print islands, including the
    # periodic field on both lips of a cylinder. Leave structural material joins intact.
    missing = owner < 0
    nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
    uv = at["cornerUV"]
    inverse = np.linalg.inv(uv[:, 1:] - uv[:, :1])
    has_print = np.logical_or.reduce(supports)
    for start in range(0, size, 32):
        y, x = np.nonzero(missing[start : start + 32])
        y += start
        sy, sx = nearest[:, y, x]
        row = owner[sy, sx]
        for buf in (rgb, orm, nm, mask):
            buf[y, x] = buf[sy, sx]
        active = has_print[row] & ((sy - y) ** 2 + (sx - x) ** 2 <= (at["gutterPx"] + 1) ** 2)
        if not active.any():
            continue
        y, x, row = y[active], x[active], row[active]
        xy = np.column_stack(((x + 0.5) / size, 1 - (y + 0.5) / size))
        w12 = np.einsum("ij,ijk->ik", xy - uv[row, 0], inverse[row])
        w = np.column_stack((1 - w12.sum(1), w12))
        p = np.einsum("ij,ijk->ik", w, pos[row])
        safe = np.maximum(0, w)
        safe /= safe.sum(1)[:, None]
        for buf, values in zip((rgb, orm, nm, mask), shade(row, p, safe)):
            buf[y, x] = values
    return {
        k: png(Image.fromarray(arr))
        for k, arr in (("albedo", rgb), ("metalRough", orm), ("normal", nm), ("mask", mask))
    }
