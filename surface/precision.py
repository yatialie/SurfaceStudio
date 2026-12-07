"""Physical dimensions, tiered texel allocation and directional density measurements."""

from dataclasses import replace

import numpy as np

from . import asset
from .model import require
from .prop_geometry import millimetres
from .topology import Patch


DEFAULT_RATES = (4096, 2048, 1024)
ATLAS_SIZES = (128, 256, 512, 1024, 2048, 4096, 8192)
MM = {"mm": 1., "cm": 10., "m": 1000.}


def dimensions(mesh, faces=None):
    points = mesh.xyz if faces is None else mesh.xyz[np.unique(mesh.triangles[faces])]
    require(len(points), "模型没有可测量的顶点")
    extent = np.ptp(points, axis=0)
    unit = mesh.meta["unit"]
    return {"unit": unit, "extent": extent.tolist(),
            "extentMm": (extent * MM[unit]).tolist() if unit in MM else None}


def calibrated(mesh, *, unit=None, length_mm=None, axis=None, vertices=None, span_faces=None):
    """Return a calibrated copy. Topology, source UVs and reusable materials survive resizing."""
    if unit is not None:
        require(unit in MM and length_mm is None and axis is None and vertices is None,
                "指定源单位，或用已知长度校准")
        factor, output_unit = 1., unit
    else:
        require(type(length_mm) in (int, float) and np.isfinite(length_mm) and length_mm > 0,
                "请填写大于零的已知长度（毫米）")
        require((axis is None) != (vertices is None), "请选择一条包围盒轴或两个顶点")
        if vertices is None:
            require(axis in ("x", "y", "z"), "请选择 X、Y 或 Z 轴")
            span = dimensions(mesh, span_faces)["extent"]["xyz".index(axis)]
        else:
            require(len(vertices) == 2 and all(type(v) is int and 0 <= v < len(mesh.xyz) for v in vertices),
                    "顶点编号超出范围")
            a, b = mesh.xyz[list(vertices)]
            span = np.linalg.norm(b - a)
        require(span > 0, "参考长度为零，请选择其他轴或顶点")
        output_unit = mesh.meta["unit"] if mesh.meta["unit"] in MM else "mm"
        factor = length_mm / (span * MM[output_unit])
    if output_unit == mesh.meta["unit"] and abs(factor - 1.) <= 1e-12:
        return replace(mesh, records=mesh.records.copy())
    reusable = {"surface-region/1", "material-sample/1", "texture-source/1", "surface-index/1"}
    records = {k: r for k, r in mesh.records.items()
               if isinstance(r["value"], dict) and r["value"].get("kind") in reusable}
    data = dict(mesh.data, positions=np.ascontiguousarray(mesh.xyz * factor))
    meta=dict(mesh.meta, unit=output_unit)
    if "previewCamera" in meta:
        meta["previewCamera"]={k:(np.asarray(v)*factor).tolist() for k,v in meta["previewCamera"].items()}
    if "inspectionCameras" in meta:
        meta["inspectionCameras"]={n:{k:(np.asarray(v)*factor).tolist() for k,v in camera.items()}
                                   for n,camera in meta["inspectionCameras"].items()}
    return replace(mesh, data=data, meta=meta, records=records).validate()


def policy(options=None):
    p = {} if options is None else options
    require(isinstance(p, dict) and not set(p) - {"rates", "defaultTier", "groups", "components", "regions", "maxSize", "gutter"},
            "未知的精度设置")
    rates = p.get("rates", DEFAULT_RATES)
    require(isinstance(rates, (list, tuple)) and len(rates) == 3
            and all(type(x) is int and 1 <= x <= 65536 for x in rates) and rates[0] > rates[1] > rates[2],
            "请按从高到低的顺序填写三个不同的正整数精度（像素/米，最大 65536）")
    def tier(x):
        return type(x) is int and x in (1, 2, 3)
    default = p.get("defaultTier", 2)
    require(tier(default), "默认等级应为 1、2 或 3")
    result = {"rates": list(rates), "defaultTier": default}
    for key in ("groups", "components", "regions"):
        values = p.get(key, {})
        require(isinstance(values, dict) and all(isinstance(k, str) and tier(v) for k, v in values.items()),
                "表面等级应为 1、2 或 3")
        result[key] = dict(values)
    require(all(k.isascii() and k.isdecimal() and str(int(k)) == k for k in result["components"]),
            "分量编号必须为非负整数")
    size, gutter = p.get("maxSize", 4096), p.get("gutter", 4)
    require(type(size) is int and size in ATLAS_SIZES and type(gutter) is int and 1 <= gutter <= 32,
            "图集上限应为 128–8192 的二次幂，岛边距为 1–32 像素")
    return dict(result, maxSize=size, gutter=gutter)


def assignments(mesh, p):
    """Mesh groups give defaults; explicit face regions take precedence over groups."""
    groups = mesh.meta["groups"]
    missing = p["groups"].keys() - set(groups)
    require(not missing, f"模型中找不到分组 {sorted(missing)}")
    ids = mesh.data["polygon_groups"][mesh.face_polygons].astype(np.intp)
    levels = np.asarray([p["groups"].get(k, p["defaultTier"]) for k in groups], dtype=np.uint8)[ids]
    names = list(groups)
    if p.get("components"):
        components = Patch(mesh).parts[1]
        for key, tier in p["components"].items():
            subset = components == int(key)
            require(subset.any(), f"找不到分量 {key}")
            levels[subset], ids[subset] = tier, len(names)
            names.append("分量 " + key)
    claimed = np.zeros(len(levels), bool)
    for name, tier in sorted(p["regions"].items()):
        value = mesh.records.get(name, {}).get("value")
        require(isinstance(value, dict) and value.get("kind") == "surface-region/1", f"找不到表面选区 {name}")
        faces = value["faces"]
        require(len(faces) and not np.any(claimed[faces] & (levels[faces] != tier)),
                f"选区 {name} 为空或与其他选区的等级冲突")
        levels[faces], ids[faces], claimed[faces] = tier, len(names), True
        names.append(name)
    return levels, ids, names


def directional_rates(points, uv):
    """Singular values in texels per unit, including the most compressed tangent direction."""
    e1, e2 = (points[:, 1:] - points[:, :1]).transpose(1, 0, 2)
    length = np.linalg.norm(e1, axis=1)
    twice_area = np.linalg.norm(np.cross(e1, e2), axis=1)
    require((length > 0).all() and (twice_area > 0).all(), "零面积三角形无法测量贴图精度")
    tangent = e1 / length[:, None]
    u, v = (uv[:, 1:] - uv[:, :1]).transpose(1, 0, 2)
    dx = u / length[:, None]
    dy = (v - dx * np.sum(tangent * e2, axis=1)[:, None]) * (length / twice_area)[:, None]
    return np.linalg.svd(np.stack((dx, dy), axis=1), compute_uv=False), twice_area * .5


def physical_packing(points, uv, islands, radii, sizes, levels, p, unit_mm):
    from .intrinsic_uv import pack_rectangles
    # Curved charts may shorten one tangent direction. Compensate per island.
    singular, _ = directional_rates(points, uv)
    requested = np.array([p["rates"][levels[ids[0]] - 1] / singular[ids, 1].min()
                          for ids in islands]) * (unit_mm / 1000.)
    def place(size, factor):
        rates = requested * factor
        boxes = sizes * rates[:, None] + 2 * (radii * rates < .72)[:, None]
        origins, turns = pack_rectangles(boxes, size, p["gutter"])
        return origins, turns, rates
    for size in ATLAS_SIZES:
        if size > p["maxSize"]:
            break
        origins, turns, rates = place(size, 1.)
        if origins is not None:
            return size, origins, rates, turns
    # Construct a diagnostic layout only. The caller decides whether it can be committed.
    size = p["maxSize"]
    require(place(size, 0.)[0] is not None, f"{size} 图集连 UV 岛边距都放不下，请提高上限或拆分物体")
    lo, hi = 0., 1.
    for _ in range(28):
        mid = (lo + hi) / 2
        if place(size, mid)[0] is None:
            hi = mid
        else:
            lo = mid
    require(lo > 0, "指定图集无法容纳模型，请拆分物体")
    origins, turns, rates = place(size, lo)
    return size, origins, rates, turns


def measure(mesh, chart, options=None, size=None):
    """Audit actual UVs rounded as GLB float32, using the weaker direction of every triangle."""
    p = policy(options if options is not None else (chart or {}).get("precision"))
    unit_m = millimetres(mesh) / 1000.
    levels, owners, names = assignments(mesh, p)
    if chart is None:
        idx = mesh.data["corner_uv"][mesh.data["triangle_corners"]]
        faces = np.flatnonzero((idx >= 0).all(axis=1))
        uv = mesh.data["texcoords"][idx[faces]]
        points = mesh.xyz[mesh.triangles[faces]]
    else:
        require(asset.is_chart(chart), "请选择 UV 图集")
        size = size if size is not None else chart.get("resolution")
        faces, uv = np.asarray(chart["faces"]), np.asarray(chart["cornerUV"])
        points = mesh.xyz[mesh.triangles[faces]].copy()
        refined = chart.get("refinedRows", [])
        if len(refined):
            points[refined] = chart["cornerBarycentric"] @ points[refined]
        if "cornerWeightsPattern" in chart:
            pattern = np.asarray(chart["cornerWeightsPattern"])
            points = pattern[np.arange(len(faces)) % len(pattern)] @ points
    extent = [size, size] if type(size) is int else size
    require(isinstance(extent, (list, tuple)) and len(extent) == 2
            and all(type(s) is int and s > 0 for s in extent), "请填写实际贴图宽高（像素）")
    uv = uv.copy()
    uv[:, :, 1] = 1. - uv[:, :, 1]
    singular, area = directional_rates(points * unit_m, uv.astype("<f4").astype(float) * extent)
    covered = np.zeros(len(levels), bool)
    covered[faces] = True
    rows = []
    # Group once to avoid scanning every face once per part on large assemblies.
    order = np.argsort(owners[faces], kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(owners[faces], minlength=len(names)))]
    missing = np.bincount(owners[~covered], minlength=len(names))
    used, first = np.unique(owners, return_index=True)
    for index, face in zip(used, first):
        ids = order[offsets[index]:offsets[index+1]]
        low = singular[ids, 1]
        tier = int(levels[face])
        target = p["rates"][tier - 1]
        under = low < target * .999
        rows.append(dict(surface=names[index], tier=tier, targetPxM=target,
                         minPxM=float(low.min()) if len(ids) else 0.,
                         meanPxM=float(np.average(low, weights=area[ids])) if len(ids) else 0.,
                         maxPxM=float(singular[ids, 0].max()) if len(ids) else 0.,
                         underAreaM2=float(area[ids][under].sum()), missingFaces=int(missing[index]),
                         passed=bool(not missing[index] and not under.any())))
    return {"size": size, "passed": bool(rows) and all(r["passed"] for r in rows), "surfaces": rows}


def propose(mesh, options=None):
    from .intrinsic_uv import layout
    p = policy(options)
    scale = millimetres(mesh)
    levels = assignments(mesh, p)[0]
    chart = layout(Patch(mesh), p["maxSize"], p["gutter"], pin_samples=True, metric=(p, levels, scale))
    chart["precision"] = p
    return chart, measure(mesh, chart)


def source_density(mesh, p, bindings):
    levels = assignments(mesh, p)[0]
    rows = []
    for b in bindings:
        sample = mesh.records[b["sample"]]["value"]
        tiers = levels if b["region"] == "*" else levels[mesh.records[b["region"]]["value"]["faces"]]
        available = np.minimum(sample["observedPixels"], sample["size"]) * 1000. / np.asarray(sample["sizeMm"])
        target = max(p["rates"][tier-1] for tier in np.unique(tiers))
        rows.append(dict(sample=b["sample"], region=b["region"], mode=b.get("mode", "surface"),
                         sizeMm=sample["sizeMm"], availablePxM=float(available.min()),
                         targetPxM=target, sourceLimited=bool(available.min() < target * .999)))
    return rows


def require_budget(report):
    failures = [f'{r["surface"]} {r["minPxM"]:.0f}/{r["targetPxM"]} px/m'
                for r in report["surfaces"] if not r["passed"]]
    require(report["passed"], f'{report["size"]} 图集精度不足。' + "，".join(failures[:12])
            + "。请提高图集上限、拆分资产或调整等级。")


def install(mesh, name, options=None):
    require(isinstance(name, str) and name.strip() and name not in mesh.records, "请使用尚未使用的图集名称")
    chart, report = propose(mesh, options)
    require_budget(report)
    mesh.records = {**mesh.records, name: {"source": "physical texel density", "value": chart}}
    return report
