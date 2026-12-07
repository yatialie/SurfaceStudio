"""Geometry-independent, metrically calibrated photographic material samples."""

from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .asset import canonical
from .material import png
from .model import SurfaceError, require


KIND = "material-sample/1"
ZONES = {"intact": 0, "wear": 1, "shadow": 2, "highlight": 3, "protect": 4}
CHANNELS = ("roughness", "metallic", "height", "normal")
FULL = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
# Intact roughness, exposed roughness, exposed metalness, grain height and loss of coating (mm).
PRESETS = {
    "plaster": (.87, .94, 0., .24, .36),
    "painted_wall": (.52, .88, 0., .10, .28),
    "varnished_wood": (.34, .71, 0., .07, .14),
    "painted_metal": (.53, .35, .90, .045, .09),
    "terrazzo": (.49, .71, 0., .065, .22),
    "chalkboard": (.68, .87, 0., .035, .025),
    "custom": (.55, .74, 0., .08, .12),
}
RANGES = {"roughness": (0., 1.), "wear_roughness": (0., 1.), "metallic": (0., 1.),
          "wear_metallic": (0., 1.), "detail_mm": (0., 5.), "wear_depth_mm": (0., 8.),
          "delight": (0., 1.), "wear_amount": (0., 1.), "tint_amount": (0., 1.)}


def settings(preset, overrides=None):
    require(preset in PRESETS, "Unknown material sample preset")
    rough, worn, metal, detail, depth = PRESETS[preset]
    values = dict(roughness=rough, wear_roughness=worn, metallic=0., wear_metallic=metal,
                  detail_mm=detail, wear_depth_mm=depth, delight=.55, wear_amount=1.,
                  tint="#ffffff", tint_amount=0.)
    require(isinstance(overrides or {}, dict) and set(overrides or {}) <= values.keys(),
            "Unknown material sample parameter")
    values.update(overrides or {})
    for key, (low, high) in RANGES.items():
        val = values[key]
        require(type(val) in (float, int) and np.isfinite(val) and low <= val <= high, f"Invalid {key}")
        values[key] = float(val)
    color = values["tint"]
    require(isinstance(color, str) and len(color) == 7 and color.startswith("#")
            and all(c in "0123456789abcdefABCDEF" for c in color[1:]), "Expected a six-digit sRGB tint")
    values["tint"] = color.lower()
    return values


def physical_size(value):
    a = np.asarray(value, dtype=float)
    require(a.shape == (2,) and np.isfinite(a).all() and np.all((a >= .1) & (a <= 100000)),
            "Provide material width and height in mm (0.1–100000)")
    return a


def image_from(raw):
    with Image.open(BytesIO(raw)) as source:
        require(max(source.size) <= 16384 and source.width * source.height <= 64_000_000,
                "Reference image is too large")
        return ImageOps.exif_transpose(source).copy()


def coordinates(points, minimum=3):
    a = np.asarray(points, dtype=float)
    require(a.ndim == 2 and a.shape[1] == 2 and minimum <= len(a) <= 256 and np.isfinite(a).all()
            and np.all((a >= 0) & (a <= 1)), "Supply normalized image coordinates in the range 0–1")
    return a


def quad_transform(quad, image_size, output_size):
    q = coordinates(quad, 4)
    require(len(q) == 4, "Choose four corners in order: top left, top right, bottom right, bottom left")
    sides = np.roll(q, -1, axis=0) - q
    turns = sides[:, 0] * np.roll(sides[:, 1], -1) - sides[:, 1] * np.roll(sides[:, 0], -1)
    require(np.all(turns > 1e-9), "The four corners must form a convex clockwise image region")
    src = q * image_size
    edges = np.linalg.norm(np.roll(src, -1, axis=0) - src, axis=1)
    require(min(edges) >= 2., "Sample region is too small")
    dst = np.array(FULL) * output_size
    matrix, target = [], []
    for (x, y), (u, v) in zip(dst, src):
        matrix.extend(([x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]))
        target.extend((u, v))
    coeff = np.linalg.solve(matrix, target)
    return tuple(coeff), edges


def rectify(image, quad, size, nearest=False):
    coeff, _ = quad_transform(quad, image.size, size)
    return image.transform(size, Image.Transform.PERSPECTIVE, coeff,
                           Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)


def create(raw, quad, size_mm, preset, *, zones=(), params=None, evidence="scene", description="",
           maps=None, max_size=1024):
    mm = physical_size(size_mm)
    require(type(max_size) is int and 32 <= max_size <= 2048, "Sample limit must be 32–2048 px")
    require(evidence in ("scene", "closeup", "scan", "inferred"), "Unknown sample evidence type")
    require(isinstance(description, str) and len(description) <= 2000, "Invalid sample description")
    require(isinstance(zones, (list, tuple)) and len(zones) <= 256, "Too many sample annotations")
    require(isinstance(maps or {}, dict) and set(maps or {}) <= set(CHANNELS), "Unknown aligned PBR input")
    original = image_from(raw)
    photo = original.convert("RGB")
    _, edges = quad_transform(quad, photo.size, (1, 1))
    native = np.array([(edges[0]+edges[2])/2, (edges[1]+edges[3])/2])
    density = min(max_size / max(mm), max(native / mm))
    extent = (mm * density).round().astype(int)
    require(min(extent) >= 4, "Choose a less narrow sample or a larger sample limit")
    size = tuple(map(int, extent))
    zone_image = Image.new("L", photo.size)
    draw = ImageDraw.Draw(zone_image)
    for item in zones:
        require(isinstance(item, dict) and set(item) == {"role", "points"} and item["role"] in ZONES,
                "Unknown annotation")
        poly = (coordinates(item["points"]) * photo.size).tolist()
        draw.polygon([tuple(p) for p in poly], fill=ZONES[item["role"]])
    if "A" in original.getbands():
        zone_image.paste(ZONES["shadow"],(0,0,*photo.size),original.getchannel("A").point(lambda a:255 if a<128 else 0))
    zones_rect = rectify(zone_image, quad, size, nearest=True)
    mask = np.asarray(zones_rect)
    require(np.count_nonzero((mask == 0) | (mask == 4)) >= max(8, mask.size * .02),
            "Leave some intact material as a donor for lighting and repairs")
    media = {"reference": png(rectify(photo, quad, size)), "zones": png(zones_rect)}
    origins = {"reference": hashlib.sha256(raw).hexdigest()}
    for role, data in (maps or {}).items():
        channel = image_from(data)
        require(channel.size == photo.size, f"Aligned {role} input must match the photo dimensions")
        if role!="normal" and (channel.mode.startswith("I;16") or channel.mode=="I"):
            channel=Image.fromarray(np.rint(np.asarray(channel).clip(0,65535)/257.).astype("u1"))
        media[role] = png(rectify(channel.convert("RGB" if role == "normal" else "L"), quad, size))
        origins[role] = hashlib.sha256(data).hexdigest()
    return assemble(dict(kind=KIND, sizeMm=mm.tolist(), size=list(size), preset=preset,
                         params=settings(preset, params), evidence=evidence, description=description,
                         inputs=origins, originalSize=list(photo.size), quad=np.asarray(quad).tolist(),
                         annotations=list(zones), observedPixels=native.round(1).tolist()), media)


def assemble(info, media):
    require(info.get("kind") == KIND and {"reference", "zones"} <= media.keys()
            and media.keys() <= {"reference", "zones", *CHANNELS}, "Invalid material sample")
    size = info["size"]
    require(isinstance(size, list) and len(size) == 2 and all(type(n) is int and 4 <= n <= 2048 for n in size),
            "Invalid sample resolution")
    physical_size(info["sizeMm"])
    require(set(info["params"])==set(settings(info["preset"], info["params"])), "Incomplete material sample parameters")
    require(info.get("evidence") in ("scene","closeup","scan","inferred") and isinstance(info.get("description"),str),
            "Invalid material sample provenance")
    original=info["originalSize"]
    require(isinstance(original,list) and len(original)==2 and all(type(x) is int and x>=2 for x in original),
            "Invalid reference dimensions")
    quad_transform(info["quad"],original,size)
    observed=np.asarray(info["observedPixels"],float)
    require(observed.shape==(2,) and np.isfinite(observed).all() and min(observed)>=2,"Invalid reference footprint")
    hashes = {}
    for key, data in media.items():
        with Image.open(BytesIO(data)) as image:
            mode = "RGB" if key in ("reference", "normal") else "L"
            require(image.format == "PNG" and image.size == tuple(size) and image.mode == mode,
                    f"Invalid {key} sample image")
            if key == "zones":
                ids = np.asarray(image)
                require(ids.max() <= 4 and np.count_nonzero((ids == 0) | (ids == 4)) >= max(8, ids.size*.02),
                        "Invalid material annotation map")
        hashes[key] = hashlib.sha256(data).hexdigest()
    metadata = {k:v for k,v in info.items() if k not in ("media", "hashes", "digest")}
    digest = hashlib.sha256(canonical([metadata, hashes])).hexdigest()
    require(info.get("hashes", hashes) == hashes and info.get("digest", digest) == digest, "Material sample checksum mismatch")
    return {**metadata, "hashes":hashes, "digest":digest, "media":dict(media)}


def summary(sample):
    return {k:v for k,v in sample.items() if k != "media"}


def tune(sample, changes, *, size_mm=None):
    updated = {k:v for k,v in summary(sample).items() if k not in ("hashes", "digest")}
    updated["params"] = settings(updated["preset"], {**updated["params"], **changes})
    if size_mm is not None:
        updated["sizeMm"] = physical_size(size_mm).tolist()
    if updated["params"]!=sample["params"] or updated["sizeMm"] != sample["sizeMm"]:
        updated.pop("selection",None)
    return assemble(updated, sample["media"])


def write_package(sample, file):
    with ZipFile(file, "w") as archive:
        archive.writestr("sample.json", canonical(summary(sample)), compress_type=ZIP_DEFLATED)
        for key, data in sample["media"].items():
            archive.writestr(key + ".png", data, compress_type=ZIP_STORED)


def save_package(sample, path):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".surfsample.tmp")
    os.close(fd)
    try:
        write_package(sample, tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load_package(file):
    try:
        with ZipFile(file) as archive:
            entries = archive.infolist()
            require(len(entries) <= 7 and len({e.filename for e in entries}) == len(entries)
                    and all(e.file_size <= 18*1024**2 for e in entries), "Invalid material sample package")
            require(archive.getinfo("sample.json").file_size <= 2*1024**2, "Sample description is too large")
            info = json.loads(archive.read("sample.json"))
            require(set(info["hashes"]) <= {"reference", "zones", *CHANNELS}
                    and set(archive.namelist()) == {"sample.json", *(k+".png" for k in info["hashes"])},
                    "Unexpected material sample entries")
            return assemble(info, {k:archive.read(k+".png") for k in info["hashes"]})
    except (KeyError, BadZipFile, TypeError) as error:
        raise SurfaceError(f"Invalid material sample package: {error}") from error


def _replace(values, bad):
    if not np.any(bad):
        return values.copy()
    y, x = np.indices(bad.shape)
    near_y, near_x = distance_transform_edt(bad, return_distances=False, return_indices=True)
    sy = np.clip(2*near_y-y, 0, bad.shape[0]-1)
    sx = np.clip(2*near_x-x, 0, bad.shape[1]-1)
    use = bad[sy, sx]
    dst = values.copy()
    dst[bad] = values[np.where(use, near_y, sy)[bad], np.where(use, near_x, sx)[bad]]
    return dst


def luminance(rgb):
    return rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)


def decode(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)


def encode(linear):
    return np.where(linear <= .0031308, 12.92*linear, 1.055*np.maximum(linear, 0)**(1/2.4)-.055)


def channels(sample):
    """Build aligned intact and worn fields. XY slopes are in the physical image frame, Y up."""
    p = sample["params"]
    images = {k:np.asarray(Image.open(BytesIO(b))).copy() for k,b in sample["media"].items()}
    zones = images["zones"]
    ignore = (zones == ZONES["shadow"]) | (zones == ZONES["highlight"])
    worn = zones == ZONES["wear"]
    intact = ~(ignore | worn)
    rgb = decode(images["reference"].astype(np.float32)/255.)
    levels = np.log(np.maximum(luminance(rgb), .001))
    # Estimate broad illumination only over intact observations. True wear retains its own colour.
    ratio = min(1., 192/max(zones.shape))
    small = tuple(max(2,round(n*ratio)) for n in zones.shape[::-1])
    def area_average(a):
        return np.asarray(Image.fromarray(a.astype(np.float32)).resize(small,Image.Resampling.BOX))
    sigma = max(.5, min(small)*.15)
    weight = gaussian_filter(area_average(intact), sigma)
    mid = float(np.median(levels[intact]))
    coarse = gaussian_filter(area_average(np.where(intact, levels-mid, 0.)), sigma) / np.maximum(weight, 1e-5)
    field = np.asarray(Image.fromarray(coarse).resize(zones.shape[::-1],Image.Resampling.BILINEAR))
    gain = np.exp(-p["delight"] * np.clip(field, -1.2, 1.2))
    gain[zones == ZONES["protect"]] = 1.
    rgb = rgb * gain[:,:,None]
    if p["tint_amount"]:
        target = decode(np.array(ImageColor.getrgb(p["tint"]), dtype=np.float32)/255)
        gain = target / np.maximum(np.median(rgb[intact], axis=0), .003)
        rgb *= 1. + (gain-1.) * p["tint_amount"]
    rgb = encode(rgb.clip(0, 1)).clip(0, 1)
    alpha = gaussian_filter(worn.astype(np.float32), .55)
    physical = np.array(sample["sizeMm"]) / sample["size"]

    def surface(remove_wear):
        bad = ignore | worn if remove_wear else ignore
        base = _replace(rgb, bad)
        exposure = np.zeros_like(alpha) if remove_wear else alpha
        def scalar(role, clean, exposed):
            if role in images:
                measured = _replace(images[role].astype(np.float32) / 255, bad)
                nominal = PRESETS[sample["preset"]]
                defaults = (nominal[0],nominal[1]) if role=="roughness" else (0.,nominal[2])
                offset = (1-exposure)*(clean-defaults[0])+exposure*(exposed-defaults[1])
                return np.clip(measured+offset,0,1)
            return clean + exposure*(exposed-clean)
        rough = scalar("roughness", p["roughness"], p["wear_roughness"])
        metal = scalar("metallic", p["metallic"], p["wear_metallic"])
        if "height" in images:
            detail = _replace(images["height"].astype(np.float32)/255-.5, bad)
        else:
            gray = luminance(base)
            detail = gray - gaussian_filter(gray, max(1., min(zones.shape)*.025))
        height = detail*p["detail_mm"] - exposure*p["wear_depth_mm"]
        dy, dx = np.gradient(height, physical[1], physical[0])
        slope = np.dstack((-dx, dy))
        if "normal" in images:
            n = _replace(images["normal"].astype(np.float32)/127.5-1, bad)
            slope += n[:,:,:2] / np.maximum(n[:,:,2:], .1)
        return np.dstack((base, rough, metal, slope.clip(-4, 4))).astype(np.float32)

    clean = surface(True)
    damaged = surface(False)
    # Apply intensity once to observed colour, too. Roughness and signed relief used it above.
    mix = alpha[:,:,None]
    damaged[:,:,:3] = clean[:,:,:3] + mix*(damaged[:,:,:3]-clean[:,:,:3])
    if "roughness" in images or "metallic" in images or "normal" in images:
        for key, indices in (("roughness", slice(3,4)), ("metallic", slice(4,5)), ("normal", slice(5,7))):
            if key in images:
                damaged[:,:,indices] = clean[:,:,indices] + mix*(damaged[:,:,indices]-clean[:,:,indices])
    return clean, clean + p["wear_amount"]*(damaged-clean)


def map_images(fields):
    rgb = np.rint(fields[:,:,:3]*255).clip(0,255).astype("u1")
    orm = np.dstack((np.ones(fields.shape[:2]), fields[:,:,3:5]))
    n = np.dstack((fields[:,:,5:7], np.ones(fields.shape[:2])))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return {"albedo": Image.fromarray(rgb),
            "metalRough": Image.fromarray(np.rint(orm*255).astype("u1")),
            "normal": Image.fromarray(np.rint((n+1)*127.5).astype("u1"))}
