"""Apply photographic sample layers to a native UV atlas in physical object space."""

import hashlib
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from . import asset
from .material import png
from .material_sample import KIND, channels
from .model import require
from .prop_geometry import millimetres
from .prop_material import atlas_samples
from .prop_uv import auto_atlas
from .topology import Patch


def vector(value, n, label):
    a = np.asarray(value, dtype=float)
    require(a.shape == (n,) and np.isfinite(a).all(), f"Invalid {label}")
    return a


def axis(value):
    v = vector(value, 3, "material axis")
    length = np.linalg.norm(v)
    require(length > 1e-9, "A material axis must have a direction")
    return v / length


def binding(spec):
    allowed = {"sample", "region", "u_axis", "v_axis", "origin_mm", "phase_mm", "seed", "wear_mode",
               "wear_positions", "height_band_mm", "height_axis", "feather_mm","mode","strength"}
    require(isinstance(spec, dict) and "sample" in spec and set(spec) <= allowed, "Unknown sample binding field")
    u = axis(spec.get("u_axis", [1,0,0]))
    v = axis(spec.get("v_axis", [0,1,0]))
    v = axis(v - u*np.dot(u,v))
    mode = spec.get("wear_mode", "placed")
    require(mode in ("placed", "repeat", "none"), "Unknown wear placement")
    operation, strength = spec.get("mode","surface"), spec.get("strength",1.)
    require(operation in ("surface","detail") and type(strength) in (int,float)
            and np.isfinite(strength) and 0 < strength <= 1,"Invalid sample layer mode or strength")
    centers = np.asarray(spec.get("wear_positions", [[.5,.5]]), dtype=float)
    require(centers.ndim == 2 and centers.shape[1] == 2 and 1 <= len(centers) <= 64
            and np.isfinite(centers).all() and np.all((centers >= 0) & (centers <= 1)), "Invalid wear positions")
    seed = spec.get("seed", 0)
    require(type(seed) is int and 0 <= seed < 2**31, "Choose a nonnegative seed")
    region = spec.get("region", "*")
    require(all(isinstance(k, str) and k.strip() for k in (spec["sample"], region)), "Name a sample and region")
    out = dict(sample=spec["sample"], region=region, u_axis=u.tolist(), v_axis=v.tolist(),
               phase_mm=vector(spec.get("phase_mm", [0,0]), 2, "phase in mm").tolist(),
               seed=seed, wear_mode=mode, wear_positions=centers.tolist(),mode=operation,strength=float(strength))
    if spec.get("origin_mm") is not None:
        out["origin_mm"] = vector(spec["origin_mm"], 3, "origin in mm").tolist()
    if spec.get("height_band_mm") is not None:
        band = vector(spec["height_band_mm"], 2, "height band")
        feather = spec.get("feather_mm", 0.)
        require(band[1] > band[0] and type(feather) in (float,int) and np.isfinite(feather)
                and 0 <= feather <= (band[1]-band[0])/2, "Invalid height band or transition")
        out.update(height_band_mm=band.tolist(), height_axis=axis(spec.get("height_axis", [0,1,0])).tolist(),
                   feather_mm=float(feather))
    else:
        require("height_axis" not in spec and "feather_mm" not in spec, "Supply a height band for these controls")
    return out


def lookup(image, uv, repeat):
    coords = 1-np.abs(np.remainder(uv,2.)-1) if repeat else np.clip(uv,0,1)
    h, w = image.shape[:2]
    xy = coords * [w-1,h-1]
    lo = np.floor(xy).astype(np.intp)
    x,y = lo.T
    tx,ty = (xy-lo).T
    tx,ty = tx[:,None],ty[:,None]
    right, down = np.minimum(x+1,w-1), np.minimum(y+1,h-1)
    return (1-ty)*((1-tx)*image[y,x]+tx*image[y,right]) + ty*((1-tx)*image[down,x]+tx*image[down,right])


def mip_chain(image):
    chain = [image]
    while max(image.shape[:2]) > 1:
        h, w = image.shape[:2]
        padded = np.pad(image, ((0,h%2),(0,w%2),(0,0)), mode="edge")
        image = (padded[::2,::2] + padded[1::2,::2] + padded[::2,1::2] + padded[1::2,1::2]) * .25
        chain.append(image)
    return chain


def filtered_lookup(chain, uv, lod, repeat):
    lod = np.minimum(lod, len(chain)-1)
    lower = lod.astype(np.intp)
    out = np.empty((len(uv), chain[0].shape[2]))
    for i in np.unique(lower):
        mask = lower == i
        sampled = lookup(chain[i], uv[mask], repeat)
        if i + 1 < len(chain):
            sampled += (lod[mask] - i)[:,None] * (lookup(chain[i+1], uv[mask], repeat) - sampled)
        out[mask] = sampled
    return out


def sample_digest(mesh, recipe):
    table = mesh.records
    chart = table[recipe["chart"]]["value"]
    digest = hashlib.sha256(asset.canonical([recipe, asset.chart_digest(chart)]))
    if recipe.get("base"):
        base = table[recipe["base"]]["value"]
        for key in ("albedo", "metalRough", "normal"):
            digest.update(hashlib.sha256(base.get(key, b"")).digest())
        if "clearcoat" in base:digest.update(hashlib.sha256(base["clearcoat"]).digest())
    for b in recipe["bindings"]:
        source = table[b["sample"]]["value"]
        require(source.get("kind") == KIND, "Expected material sample " + b["sample"])
        digest.update(source["digest"].encode("ascii"))
        if b["region"] != "*":
            region = table[b["region"]]["value"]
            require(region.get("kind") == "surface-region/1", "Expected a named surface region")
            digest.update(np.asarray(region["faces"], dtype="<u4").tobytes())
    return digest.hexdigest()


class SurfaceLayer:
    def __init__(self, mesh, b, fields, points):
        self.b = b
        self.frame = np.array([b["u_axis"], b["v_axis"], np.cross(b["u_axis"], b["v_axis"])])
        self.active = np.ones(len(mesh.triangles), dtype=bool)
        if b["region"] != "*":
            self.active[:] = False
            self.active[mesh.records[b["region"]]["value"]["faces"]] = True
        require(self.active.any(), "Empty sample target")
        self.clean, self.worn = fields
        if b["mode"]=="detail":
            self.mean = self.clean.mean((0,1))
        triangles = mesh.triangles[self.active]
        if "height_band_mm" in b:
            tri = points[triangles]
            height = tri @ b["height_axis"]
            lo, hi = b["height_band_mm"]
            pieces = [tri[(height>=lo)&(height<=hi)]]
            for edge in range(3):
                a,c = edge,(edge+1)%3
                for cut in (lo,hi):
                    cross = ((height[:,a]<cut)&(height[:,c]>cut)) | ((height[:,c]<cut)&(height[:,a]>cut))
                    t = (cut-height[cross,a])/(height[cross,c]-height[cross,a])
                    pieces.append(tri[cross,a]+t[:,None]*(tri[cross,c]-tri[cross,a]))
            bounds_points = np.concatenate(pieces)
            require(len(bounds_points)>0,"Height band does not intersect the selected geometry")
        else:
            bounds_points = points[np.unique(triangles)]
        projected = bounds_points @ self.frame.T
        self.low, self.high = projected.min(0), projected.max(0)
        sample = mesh.records[b["sample"]]["value"]
        self.size = np.array(sample["sizeMm"])
        labels = np.asarray(Image.open(BytesIO(sample["media"]["zones"])))
        ys,xs = np.nonzero(labels==1)
        self.wear_center = np.array([(xs.mean()+.5)/labels.shape[1],(ys.mean()+.5)/labels.shape[0]]) if len(xs) else np.array([.5,.5])
        self.has_wear = bool(len(xs))
        self.phase = np.array(b["phase_mm"]) / self.size
        if b["seed"]:
            self.phase += np.random.default_rng(b["seed"]).uniform(0,2,2)
        self.origin = np.asarray(b.get("origin_mm", [0,0,0])) @ self.frame.T
        self.pixels = 0
        self.lod = None

    def filter_footprints(self, basis_mm_per_pixel, normals, chains):
        """Project each output texel into the physical sample before reducing fine print or grain."""
        self.chains = chains
        h,w = self.clean.shape[:2]
        dominant = np.abs(normals @ self.frame.T).argmax(1)
        self.lod = np.zeros(len(normals))
        for plane, axes in enumerate(((2,1), (0,2), (0,1))):
            keep = dominant == plane
            if keep.any():
                jac = basis_mm_per_pixel[keep] @ self.frame[list(axes)].T * (np.array([w-1,h-1])/self.size)
                footprint = np.linalg.svd(jac,compute_uv=False)[:,0]
                self.lod[keep] = np.log2(np.maximum(footprint, 1.))

    def evaluate(self, points, face_normal, rows):
        b = self.b
        frame = self.frame
        p = points @ frame.T
        dominant = np.abs(face_normal @ frame.T).argmax(1)
        values = np.empty((len(p), 5))
        normal_delta = np.empty((len(p), 3))
        for plane, axes in enumerate(((2,1), (0,2), (0,1))):
            selection = dominant == plane
            if not selection.any():
                continue
            ij = list(axes)
            pos = p[selection][:,ij]
            uv = ((pos-self.origin[ij])/self.size + self.phase) * [1,-1]
            signs = np.where(np.remainder(uv, 2.) < 1., 1., -1.)
            source = self.worn if b["wear_mode"] == "repeat" else self.clean
            lod = self.lod[rows[selection]] if self.lod is not None else None
            def read(image, coords, repeat, where=None):
                if lod is None:
                    return lookup(image, coords, repeat)
                return filtered_lookup(self.chains[id(image)], coords, lod if where is None else lod[where], repeat)
            out = read(source, uv, True)
            out[:,5:7] *= signs
            if b["wear_mode"] == "placed" and self.has_wear:
                for fraction in b["wear_positions"]:
                    center = self.low[ij] + (self.high[ij]-self.low[ij])*fraction
                    suv = (pos-center)/self.size * [1,-1] + self.wear_center
                    inside = ((suv >= 0) & (suv <= 1)).all(1)
                    if not inside.any():
                        continue
                    clean = read(self.clean, suv[inside], False, inside)
                    marked = read(self.worn, suv[inside], False, inside)
                    # Transfer the registered change only. Intact donor colour can still tile independently.
                    out[inside] += marked-clean
            values[selection] = np.clip(out[:,:5], 0, 1)
            normal_delta[selection] = out[:,5:7] @ frame[ij]
        weight = np.ones(len(p))
        if "height_band_mm" in b:
            h = points @ b["height_axis"]
            lo,hi = b["height_band_mm"]
            if b["feather_mm"]:
                weight = np.clip(np.minimum(h-lo, hi-h)/b["feather_mm"], 0, 1)
            else:
                weight = ((h >= lo) & (h < hi)).astype(float)
        self.pixels += int(np.count_nonzero(weight))
        return values, normal_delta, weight*b["strength"]


def _pad_updates(atlas, owner, updated, images):
    """Fill only true gutters around modified surfaces; retain adjacent untouched UV islands."""
    size, radius = atlas["resolution"], atlas["gutterPx"]
    if not radius:
        return
    uv = atlas["cornerUV"].copy()
    uv[:,:,1] = 1-uv[:,:,1]
    uv *= size
    best = np.full(owner.shape, np.inf, dtype="f4")
    order = np.argsort(atlas["island"], kind="stable")
    for rows in np.split(order, np.cumsum(np.bincount(atlas["island"]))[:-1]):
        lo = np.maximum(0, np.floor(uv[rows].min((0,1))).astype(int)-radius)
        hi = np.minimum(size, np.ceil(uv[rows].max((0,1))).astype(int)+radius)
        bounds = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        ids = owner[bounds]
        inside = (ids >= 0) & (atlas["island"][ids.clip(min=0)] == atlas["island"][rows[0]])
        if not np.any(inside):
            continue
        distance, nearest = distance_transform_edt(~inside, return_indices=True)
        take = (ids < 0) & (distance <= radius+1) & (distance < best[bounds])
        best[bounds][take] = distance[take]
        sy,sx = nearest
        for image, original in images:
            tile = image[bounds]
            fresh = take & updated[bounds][sy,sx]
            tile[fresh] = tile[sy[fresh],sx[fresh]]
            previous = take & ~fresh
            tile[previous] = original[bounds][previous]


def bake(mesh, name, bindings, *, base=None, chart=None, resolution=1024, precision=None):
    from .export import validate_prop_paint
    require(isinstance(name,str) and name.strip() and isinstance(bindings,list) and 1 <= len(bindings) <= 64,
            "Name an output and supply 1–64 sample bindings")
    prior = mesh.records.get(name,{}).get("value",{})
    require(isinstance(prior,dict) and (not prior or "sampleRecipe" in prior), "Output name belongs to a different record")
    binds = [binding(b) for b in bindings]
    table = mesh.records.copy()
    substrate = None
    if base:
        substrate = table[base]["value"]
        require(asset.is_paint(substrate) and substrate.get("kind","").startswith("prop-paint/"),
                "Select a full-object PBR base")
        ancestor, seen = base, {name}
        while ancestor:
            require(ancestor not in seen, "A material cannot depend on its own output")
            seen.add(ancestor)
            ancestor = table[ancestor]["value"].get("sampleRecipe",{}).get("base")
        validate_prop_paint(mesh, substrate)
        require(chart is None or chart == substrate["chart"], "Base and target atlas differ")
        chart = substrate["chart"]
    chart = chart or name+"_UV"
    require(chart != name and chart not in {b["sample"] for b in binds}, "Choose distinct chart and sample names")
    if chart not in table and precision is not None:
        from .precision import propose, require_budget
        at, report = propose(mesh, precision)
        require_budget(report)
        table[chart] = {"source":"physical texel density", "value":at}
    elif chart not in table:
        require(type(resolution) is int and resolution in (128,256,512,1024,2048,4096), "Choose a supported atlas size")
        at = auto_atlas(Patch(mesh), resolution, 4)
        table[chart] = {"source":"physical material sample atlas", "value":at}
    else:
        at = table[chart]["value"]
        require(at.get("kind") in ("surface-atlas/1","surface-atlas/2"), "Choose a full-object UV atlas")
    from dataclasses import replace
    draft = replace(mesh, records=table)
    recipe = {"chart":chart, "base":base, "bindings":binds}
    if precision is not None:
        from .precision import policy
        require(at.get("precision") == policy(precision), "已有图集使用另一套精度设置，请选择新图集名称")
    if "precision" in at:
        from .precision import measure, require_budget
        require_budget(measure(draft, at))
        recipe["precision"] = at["precision"]
    signature = sample_digest(draft, recipe)
    points = mesh.xyz * millimetres(mesh)
    fields = {n:channels(table[n]["value"]) for n in dict.fromkeys(b["sample"] for b in binds)}
    layers = [SurfaceLayer(draft,b,fields[b["sample"]],points) for b in binds]
    faces = at["faces"]
    cells = points[mesh.triangles[faces]].copy()
    subs = at.get("refinedRows", [])
    if len(subs):
        cells[subs] = at["cornerBarycentric"] @ cells[subs]
    edges = cells[:,1:]-cells[:,:1]
    face_n = np.cross(edges[:,0],edges[:,1])
    face_n /= np.maximum(np.linalg.norm(face_n,axis=1,keepdims=True),1e-15)
    basis = np.linalg.solve(at["cornerUV"][:,1:]-at["cornerUV"][:,:1], edges)
    tu = basis[:,0]/np.maximum(np.linalg.norm(basis[:,0],axis=1,keepdims=True),1e-15)
    tv = basis[:,1]-tu*np.sum(tu*basis[:,1],axis=1,keepdims=True)
    tv /= np.maximum(np.linalg.norm(tv,axis=1,keepdims=True),1e-15)
    size = at["resolution"]
    if "precision" in recipe:
        chains = {}
        for layer in layers:
            for image in (layer.clean, layer.worn):
                if id(image) not in chains:
                    chains[id(image)] = mip_chain(image)
            layer.filter_footprints(basis / size, face_n, chains)
    originals = []
    for role, neutral in (("albedo",[150,150,150]),("metalRough",[255,165,0]),("normal",[128,128,255])):
        if substrate and role in substrate:
            originals.append(np.asarray(Image.open(BytesIO(substrate[role])).convert("RGB")))
        else:
            originals.append(np.broadcast_to(np.uint8(neutral),(size,size,3)))
    rgb,orm,norm = [a.copy() for a in originals]
    original_film=np.asarray(Image.open(BytesIO(substrate["clearcoat"])).convert("RGB")) if substrate and "clearcoat" in substrate else None
    film=original_film.copy() if original_film is not None else None
    owner = np.full((size,size), -1, "i4")
    updated = np.zeros((size,size),bool)

    def shade(y,x,rows,u,v):
        _, unique = np.unique(y*size+x, return_index=True)
        use = unique[owner[y[unique],x[unique]] < 0]
        if not len(use):
            return
        y,x,rows,u,v = (a[use] for a in (y,x,rows,u,v))
        owner[y,x] = rows
        xyz = np.einsum("ni,nij->nj",np.column_stack((1-u-v,u,v)),cells[rows])
        for layer in layers:
            on = layer.active[faces[rows]]
            if not on.any():
                continue
            paint, delta, strength = layer.evaluate(xyz[on], face_n[rows[on]], rows[on])
            iy, ix, rr = y[on], x[on], rows[on]
            weight = strength[:,None]
            if film is not None and layer.b["mode"]=="surface":
                film[iy,ix,0]=np.rint(film[iy,ix,0]*(1-strength))
            target_n = np.column_stack((np.sum(delta*tu[rr],axis=1), np.sum(delta*tv[rr],axis=1), np.ones(len(rr))))
            old_n = norm[iy,ix].astype(float)/127.5-1
            target_color = paint[:,:3]*255
            target_orm = paint[:,3:]*255
            if layer.b["mode"]=="detail":
                relative = paint[:,:3]/np.maximum(layer.mean[:3],.01)
                target_color = np.clip(rgb[iy,ix]*relative.clip(.4,2.),0,255)
                target_orm[:,0] = np.clip(orm[iy,ix,1]+255*(paint[:,3]-layer.mean[3]),0,255)
                target_orm[:,1] = orm[iy,ix,2]
                target_n[:,:2] += old_n[:,:2]/np.maximum(.05,old_n[:,2:])
            target_n /= np.linalg.norm(target_n, axis=1, keepdims=True)
            blended = old_n+weight*(target_n-old_n)
            blended /= np.maximum(np.linalg.norm(blended,axis=1,keepdims=True),1e-8)
            changed = strength > 0
            norm[iy[changed],ix[changed]] = np.rint((blended[changed]+1)*127.5).clip(0,255)
            for arr, target in ((rgb,target_color), (orm[:,:,1:],target_orm)):
                old = arr[iy,ix].astype(float)
                arr[iy,ix] = np.rint(old + weight*(target-old)).clip(0,255)
            updated[iy,ix] |= strength > 0

    for batch in atlas_samples(at):
        shade(*batch)
    seen = np.zeros(at["islands"],bool)
    seen[at["island"][owner[owner>=0]]] = True
    for i in np.flatnonzero(~seen):
        row = np.flatnonzero(at["island"]==i)[:1]
        p = at["cornerUV"][row[0]].mean(0)*size
        shade(np.array([int(size-p[1])]).clip(0,size-1), np.array([int(p[0])]).clip(0,size-1), row,
              np.array([1/3]), np.array([1/3]))
    counts = [l.pixels for l in layers]
    require(all(counts), f"Sample binding has no covered texels. Check the region, height band and atlas: {counts}")
    images=list(zip((rgb,orm,norm),originals))
    if film is not None:images.append((film,original_film))
    _pad_updates(at,owner,updated,images)
    regions = [dict(part=b["region"],material=b["sample"]) for b in binds if b["region"] != "*"]
    value = dict(kind="prop-paint/2", application="base", baseColor="#969696", roughness=.65, metallic=0.,
                 openSeam=True, chart=chart, chartDigest=asset.chart_digest(at), course=None, part=None,
                 layers=regions, style={"default":"material sample","up":[0,1,0],"front":[0,0,1]},
                 bindings=asset.prop_binding_digest(draft,None,regions), sampleRecipe=recipe,
                 sampleInputsSHA256=signature, sampleTexels=counts,
                 albedo=png(Image.fromarray(rgb)), metalRough=png(Image.fromarray(orm)), normal=png(Image.fromarray(norm)),
                 size=size)
    if film is not None:value["clearcoat"]=png(Image.fromarray(film))
    table[name] = {"source":"metric reference material bake", "value":value}
    mesh.records = table
    return {"paint":name, "chart":chart, "size":size, "texelsPerBinding":counts, "inputSHA256":signature}
