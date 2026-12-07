"""Physical print masters, upright plane/cylinder coordinates and protected seam placement."""

from io import BytesIO
from pathlib import Path
import hashlib
import os

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from . import asset
from .material import png
from .model import require
from .panel import panel_print
from .prop_geometry import geometry, millimetres
from .sections import direction
from .topology import Patch

FONTS = {"sans": "msyh.ttc", "bold": "msyhbd.ttc", "serif": "simsun.ttc", "mono": "consolab.ttf"}


def region(mesh, name):
    if name == "*":
        return {"kind": "surface-region/1", "faces": np.arange(len(mesh.triangles), dtype="<u4")}
    value = mesh.records.get(name, {}).get("value", {})
    require(
        isinstance(value, dict) and value.get("kind") == "surface-region/1" and len(value["faces"]),
        "Unknown print region: " + str(name),
    )
    return value


def make_frame(mesh, spec):
    part = region(mesh, spec["part"])
    scale = millimetres(mesh)
    if spec["mode"] == "plane":
        w, h = spec["sizeMm"]
        f = panel_print(
            Patch(mesh),
            part,
            spec["outward"],
            spec["up"],
            spec.get("placement", [0.5, 0.5]),
            w,
            h,
            spec.get("registration"),
        )
        f.update(mode="plane", name=spec["name"], part=spec["part"])
        return f
    require(spec["mode"] == "cylinder", "Choose plane or cylinder")
    up = direction(spec["up"])
    front = direction(spec["front"])
    front = direction(front - (front @ up) * up)
    o = np.asarray(spec["originMm"], float)
    radius = float(spec["radiusMm"])
    bottom = float(spec["bottomMm"])
    height = float(spec["heightMm"])
    tol = float(spec.get("radiusToleranceMm", max(0.5, 0.035 * radius)))
    require(
        o.shape == (3,)
        and np.isfinite([*o, radius, bottom, height, tol]).all()
        and min(radius, height, tol) > 0,
        "Invalid cylinder dimensions",
    )
    g = geometry(mesh)
    ids = np.asarray(part["faces"])
    corners = g["corners"][ids] * scale - o
    z = corners @ up
    radial = corners - z[:, :, None] * up
    r = np.linalg.norm(radial, axis=2)
    center = radial.mean(1)
    out = (center * g["normals"][ids]).sum(1) / np.maximum(np.linalg.norm(center, axis=1), 1e-12)
    active = (
        (z.max(1) > bottom + 1e-7)
        & (z.min(1) < bottom + height - 1e-7)
        & (out > 0.65)
        & (np.max(abs(r - radius), axis=1) <= tol)
    )
    require(active.any(), "No outward cylinder wall fits the chosen radius and height")
    return dict(
        mode="cylinder",
        name=spec["name"],
        part=spec["part"],
        faces=ids[active].tolist(),
        originMm=o.tolist(),
        vertical=up.tolist(),
        front=front.tolist(),
        horizontal=np.cross(up, front).tolist(),
        bottomMm=bottom,
        heightMm=height,
        radiusMm=radius,
        widthMm=float(2 * np.pi * radius),
        toleranceMm=tol,
    )


def coordinates(points, frame, scale):
    if frame["mode"] == "plane":
        relative = (points - np.asarray(frame["center"])) * scale
        return np.stack(
            (
                0.5 + relative @ frame["horizontal"] / frame["widthMm"],
                0.5 - relative @ frame["vertical"] / frame["heightMm"],
            ),
            axis=-1,
        )
    local = points * scale - frame["originMm"]
    u = np.arctan2(local @ frame["horizontal"], local @ frame["front"]) / (2 * np.pi) + 0.5
    return np.stack(
        (u % 1, 1 - (local @ frame["vertical"] - frame["bottomMm"]) / frame["heightMm"]), axis=-1
    )


def master(mesh, spec, frame, density, cached=None):
    w, h = frame["widthMm"], frame["heightMm"]
    nx, ny = max(8, round(w * density)), max(8, round(h * density))
    require(
        max(nx, ny) <= 8192 and nx * ny <= 24_000_000,
        "Print master exceeds 8192 pixels or 24 million samples. Reduce masterPixelsPerMm.",
    )
    src = None
    raw = None
    if spec.get("artSource"):
        src = mesh.records.get(spec["artSource"], {}).get("value", {})
        require(
            src.get("kind") == "texture-source/1" and "albedo" in src["maps"],
            "Select an embedded colour artwork source",
        )
        raw = src["maps"]["albedo"]
    texts = spec.get("text", [])
    require(
        isinstance(texts, list) and (texts or raw or spec.get("fill")),
        "Add artwork, a fill colour or some text",
    )
    signature = hashlib.sha256(
        asset.canonical([w, h, nx, ny, texts, spec.get("fill"), src["mapHashes"] if src else None])
    ).hexdigest()
    if cached and cached.get("provenance", {}).get("layoutSHA256") == signature:
        return cached
    ink = Image.new(
        "RGBA", (nx, ny), ImageColor.getrgb(spec["fill"]) + (255,) if spec.get("fill") else (0, 0, 0, 0)
    )
    if raw:
        art = Image.open(BytesIO(raw)).convert("RGBA")
        if "coverage" in src["maps"]:
            cov = Image.open(BytesIO(src["maps"]["coverage"]))
            alpha = cov.getchannel("A") if src["coverageFrom"] == "alpha" else cov.convert("L")
            if src["coverageFrom"] == "inverted":
                alpha = alpha.point(lambda x: 255 - x)
            art.putalpha(alpha)
        ink.alpha_composite(art.resize((nx, ny), Image.Resampling.LANCZOS))
    mask = Image.new("L", (nx, ny))
    draw = ImageDraw.Draw(ink)
    proof = ImageDraw.Draw(mask)
    boxes = []
    for item in texts:
        text = item["text"]
        family = item.get("font", "sans")
        size = float(item["sizeMm"])
        require(
            isinstance(text, str)
            and text.strip()
            and len(text) <= 1500
            and family in FONTS
            and np.isfinite(size)
            and 0 < size <= h,
            "Invalid lettering content, font or size",
        )
        font = ImageFont.truetype(
            str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / FONTS[family]),
            max(1, round(size * ny / h)),
        )
        missing = font.getmask(chr(0x10FFFF))
        signature_missing = (missing.size, bytes(missing))
        for char in set(text):
            if char.isspace():
                continue
            glyph = font.getmask(char)
            require(
                (glyph.size, bytes(glyph)) != signature_missing and glyph.getbbox() is not None,
                f"Font {family} has no glyph for {char}; choose another font",
            )
        # Align the visible ink bounds rather than the typeface's hidden ascent.
        stroke_mm = float(item.get("strokeMm", 0))
        require(
            np.isfinite(stroke_mm) and 0 <= stroke_mm <= size / 4, "Invalid lettering stroke allowance"
        )
        stroke = round(stroke_mm * ny / h)
        bounds = draw.multiline_textbbox(
            (0, 0), text, font=font, spacing=max(1, round(size * ny / h * 0.2)), stroke_width=stroke
        )
        bw, bh = bounds[2] - bounds[0], bounds[3] - bounds[1]
        align = item.get("align", "left")
        require(
            align in ("left", "center", "right") and bw > 0 and bh > 0,
            "Invalid text alignment or empty ink",
        )
        x = round(float(item["xMm"]) * nx / w - {"left": 0, "center": bw / 2, "right": bw}[align])
        y = round(float(item["topMm"]) * ny / h)
        require(
            y >= 0 and y + bh <= ny and bw <= nx and (frame["mode"] == "cylinder" or 0 <= x <= nx - bw),
            "Text extends beyond its print frame: " + text[:32],
        )
        positions = [x]
        if frame["mode"] == "cylinder":
            x = x % nx
            positions = [x, x - nx] if x + bw > nx else [x]
        for left in positions:
            pos = (left - bounds[0], y - bounds[1])
            spacing = max(1, round(size * ny / h * 0.2))
            draw.multiline_text(
                pos,
                text,
                font=font,
                spacing=spacing,
                stroke_width=stroke,
                fill=ImageColor.getrgb(item.get("color", "#FFFFFF")) + (255,),
            )
            proof.multiline_text(pos, text, font=font, spacing=spacing, stroke_width=stroke, fill=255)
            boxes.append([max(0, left) / nx, y / ny, min(nx, left + bw) / nx, (y + bh) / ny])
    from .texture_source import build_source

    return build_source(
        {"albedo": png(ink), "coverage": png(mask)},
        w,
        {"layoutSHA256": signature, "textBoxes": boxes, "textRuns": len(texts)},
    )


def choose_meridian(frame, spec, master_value):
    # u=0 is the back; prefer a clear column of the flattened lettering. A
    # user-specified protected horizontal interval may wrap through u=0.
    width = frame["widthMm"]
    samples = np.arange(360) / 360
    distance = np.minimum(samples, 1 - samples)
    guards = list(master_value["provenance"]["textBoxes"])
    for pair in spec.get("protectMm", []):
        require(len(pair) == 2 and np.isfinite(pair).all(), "Invalid protected interval")
        a, b = np.asarray(pair) / width
        require(0 <= a <= 1 and 0 <= b <= 1, "Protected intervals are in master millimetres")
        guards.extend([[a, 0, b, 1]] if a <= b else [[a, 0, 1, 1], [0, 0, b, 1]])
    hits = np.zeros(len(samples), int)
    for a, _, b, _ in guards:
        delta = (samples - (a + b) / 2 + 0.5) % 1 - 0.5
        hits += abs(delta) <= (b - a) / 2 + min(0.02, 1.2 / width)
    if "seamDegrees" in spec:
        degrees = float(spec["seamDegrees"])
        require(np.isfinite(degrees), "Invalid seam direction")
        k = int(round(degrees)) % 360
    else:
        k = int(np.argmin(hits * 1000 + distance))
    frame.update(seamU=float(samples[k]), seamProtectedHits=int(hits[k]))


def planes_for(frame, scale):
    if frame["mode"] == "plane":
        return [
            (np.asarray(axis), np.dot(frame["center"], axis) + s * size / (2 * scale))
            for axis, size in (
                (frame["horizontal"], frame["widthMm"]),
                (frame["vertical"], frame["heightMm"]),
            )
            for s in (-1, 1)
        ]
    up = np.array(frame["vertical"])
    o = np.array(frame["originMm"]) / scale
    theta = 2 * np.pi * (frame["seamU"] - 0.5)
    normal = np.cos(theta) * np.asarray(frame["horizontal"]) - np.sin(theta) * np.asarray(frame["front"])
    return [(up, o @ up + (frame["bottomMm"] + z) / scale) for z in (0, frame["heightMm"])] + [
        (normal, float(o @ normal))
    ]


def protected_cells(points, faces, frames, scale):
    assignment = np.full(len(faces), -1, int)
    coords = np.zeros((len(faces), 3, 2))
    for i, f in enumerate(frames):
        at = coordinates(points, f, scale)
        center = coordinates(points.mean(1), f, scale)
        active = np.isin(faces, f["faces"]) & (center[:, 1] >= -1e-8) & (center[:, 1] <= 1 + 1e-8)
        if f["mode"] == "plane":
            active &= (center[:, 0] >= -1e-8) & (center[:, 0] <= 1 + 1e-8)
        else:
            phase = (center[:, 0] - f["seamU"]) % 1
            at[:, :, 0] = phase[:, None] + ((at[:, :, 0] - center[:, None, 0] + 0.5) % 1 - 0.5)
        require(
            active.any() and np.all(assignment[active] < 0),
            "Print frames overlap or have no printable surface",
        )
        assignment[active] = i
        # Coordinates used by the packer are in model units, with y pointing up.
        coords[active] = at[active] * [f["widthMm"] / scale, -f["heightMm"] / scale]
    return assignment, coords
