"""Evaluate the baked print at registered physical positions after atlas filtering."""

from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image, ImageColor
from .export import validate_prop_paint
from .model import require
from .print_layout import coordinates
from .prop_geometry import millimetres
from .registered_print import sample
from .print_seams import measure as measure_edges


def background_and_ink(mesh, spec, coords, repeat):
    """Reference colours before letter ink; transparent areas have no known substrate here."""
    fill = spec.get("fill")
    background = (
        np.broadcast_to(ImageColor.getrgb(fill) if fill else (0, 0, 0), (len(coords), 3))
        .astype(float)
        .copy()
    )
    known = np.full(len(coords), bool(fill))
    if spec.get("artSource"):
        src = mesh.records[spec["artSource"]]["value"]
        img = Image.open(BytesIO(src["maps"]["albedo"])).convert("RGBA")
        if "coverage" in src["maps"]:
            cov = Image.open(BytesIO(src["maps"]["coverage"]))
            alpha = cov.getchannel("A") if src["coverageFrom"] == "alpha" else cov.convert("L")
            if src["coverageFrom"] == "inverted":
                alpha = alpha.point(lambda x: 255 - x)
            img.putalpha(alpha)
        rgba = sample(np.asarray(img), coords, repeat)
        a = rgba[:, 3:4] / 255
        background = background * (1 - a) + rgba[:, :3] * a
        known |= a[:, 0] > 0.995
    inks = np.array(
        [ImageColor.getrgb(c) for c in sorted({t.get("color", "#FFFFFF") for t in spec.get("text", [])})]
    )
    return background, known, inks


def color_letter_iou(actual, reference, roi, background, known, inks):
    valid = roi & known
    if not valid.any() or not len(inks):
        return None
    bg = background[valid]
    pixels = actual[valid]
    ref = reference[valid]
    ink_dist = np.minimum.reduce([np.linalg.norm(pixels - c, axis=1) for c in inks])
    bg_dist = np.linalg.norm(pixels - bg, axis=1)
    detected = (ink_dist < bg_dist) & (bg_dist > 12)
    union = (detected | ref).sum()
    return float((detected & ref).sum() / union) if union else None


def sampling_grid(mesh, atlas, frame, exported_points=None):
    width, height = frame["widthMm"], frame["heightMm"]
    nx = int(np.clip(np.ceil(width * 6), 80, 1800))
    ny = int(np.clip(np.ceil(height * 6), 44, 650))
    xx, yy = np.meshgrid((np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny)
    master_uv = np.stack((xx, yy), axis=2)
    mapped = np.zeros((ny, nx, 2))
    seen = np.zeros((ny, nx), bool)
    if exported_points is None:
        points = mesh.xyz[mesh.triangles[atlas["faces"]]] * millimetres(mesh)
        refined = atlas["refinedRows"]
        if len(refined):
            points[refined] = atlas["cornerBarycentric"] @ points[refined]
    else:
        points = exported_points * millimetres(mesh)
    is_cyl = frame["mode"] == "cylinder"
    up = np.asarray(frame["vertical"])
    right = np.asarray(frame["horizontal"])
    if is_cyl:
        theta = (xx[0] - 0.5) * 2 * np.pi
        rad = np.cos(theta)[:, None] * frame["front"] + np.sin(theta)[:, None] * right
    for row in np.flatnonzero(np.isin(atlas["faces"], frame["faces"])):
        tri = points[row]
        q = coordinates(tri, frame, 1.0)
        if is_cyl:
            q[:, 0] = q[0, 0] + (q[:, 0] - q[0, 0] + 0.5) % 1 - 0.5
        lo = np.floor(q.min(0) * [nx, ny] - 0.5).astype(int)
        hi = np.ceil(q.max(0) * [nx, ny] + 0.5).astype(int)
        if hi[1] < 0 or lo[1] >= ny:
            continue
        cols = np.arange(lo[0], hi[0] + 1)
        cols = np.unique(cols % nx) if is_cyl else cols[(cols >= 0) & (cols < nx)]
        rows = np.arange(max(lo[1], 0), min(hi[1] + 1, ny))
        if not len(cols) or not len(rows):
            continue
        j, i = np.meshgrid(cols, rows)
        uu = xx[i, j]
        vv = yy[i, j]
        if is_cyl:
            start = (
                np.asarray(frame["originMm"]) + (frame["bottomMm"] + (1 - vv) * height)[:, :, None] * up
            )
            direction = rad[j]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            den = direction @ n
            valid = den > 1e-10
            k = ((tri[0] - start) @ n) / np.where(valid, den, 1.0)
            p = start + k[:, :, None] * direction
            valid &= abs(k - frame["radiusMm"]) <= frame["toleranceMm"] + 0.05
        else:
            p = (
                np.asarray(frame["center"]) * millimetres(mesh)
                + (uu - 0.5)[:, :, None] * width * right
                + (0.5 - vv)[:, :, None] * height * up
            )
            valid = np.ones(uu.shape, bool)
        uvw = (p - tri[0]) @ np.linalg.pinv(tri[1:] - tri[0])
        valid &= (uvw.min(2) >= -2e-6) & (uvw.sum(2) <= 1 + 2e-6)
        uv = atlas["cornerUV"][row]
        mapped[i[valid], j[valid]] = uv[0] + uvw[valid] @ (uv[1:] - uv[0])
        seen[i[valid], j[valid]] = True
    mapped[:, :, 1] = 1 - mapped[:, :, 1]
    return master_uv, mapped, seen


def audit(mesh, name, levels=None, preview_dir=None, glb=None):
    paint = mesh.records[name]["value"]
    require("printRecipe" in paint, "Select a registered print")
    validate_prop_paint(mesh, paint)
    recipe = paint["printRecipe"]
    at = mesh.records[paint["chart"]]["value"]
    size = paint["size"]
    target = recipe.get("targetSize", min(size, 1024))
    levels = sorted(
        set(levels or [size, min(size, 1024), min(size, 512), min(size, 256)]) | {target}, reverse=True
    )
    require(
        all(type(n) is int and 1 <= n <= size for n in levels), "Mip levels must be within the atlas size"
    )
    min_iou = float(recipe.get("minTextIoU", 0.80))
    max_color = float(recipe.get("maxColorMAE", 12))
    require(0 <= min_iou <= 1 and 0 <= max_color <= 255, "Invalid print acceptance tolerances")
    dest = Path(preview_dir) if preview_dir else None
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
    exported = None
    maps = paint
    if glb:
        from .print_glb import read_print_glb

        exported, uv, maps = read_print_glb(mesh, at, paint, glb)
        at = {**at, "cornerUV": uv}
    actual = Image.open(BytesIO(maps["albedo"])).convert("RGB")
    glyph = Image.open(BytesIO(paint["mask"])).convert("L")
    output = []
    all_pass = True
    for idx, (frame, spec, key) in enumerate(
        zip(paint["printFrames"], recipe["prints"], paint["printMasters"])
    ):
        master = mesh.records[key]["value"]
        uv, mapped, seen = sampling_grid(mesh, at, frame, exported)
        coords = uv.reshape(-1, 2)
        loc = mapped.reshape(-1, 2)
        ok = seen.ravel()
        repeat = frame["mode"] == "cylinder"
        ink = np.asarray(Image.open(BytesIO(master["maps"]["coverage"])).convert("L"))
        reference = sample(ink, coords, repeat) >= 127.5
        rgba = np.asarray(Image.open(BytesIO(master["maps"]["albedo"])).convert("RGBA"))
        ref = sample(rgba, coords, repeat)
        opaque = ok & (ref[:, 3] > 250)
        boxes = master["provenance"]["textBoxes"]
        roi = np.zeros(len(coords), bool)
        for x0, y0, x1, y1 in boxes:
            roi |= (
                (coords[:, 0] >= x0 - 0.5 / frame["widthMm"])
                & (coords[:, 0] <= x1 + 0.5 / frame["widthMm"])
                & (coords[:, 1] >= y0 - 0.5 / frame["heightMm"])
                & (coords[:, 1] <= y1 + 0.5 / frame["heightMm"])
            )
        bg, known, ink_colors = background_and_ink(mesh, spec, coords, repeat)
        checks = []
        for n in levels:
            im = np.asarray(actual.resize((n, n), Image.Resampling.BOX))
            mask = np.asarray(glyph.resize((n, n), Image.Resampling.BOX))
            color = sample(im, loc)
            observed = (sample(mask, loc) >= 127.5) & ok
            union = (reference | observed).sum()
            iou = float((reference & observed).sum() / union) if union else None
            err = np.abs(color - ref[:, :3]).mean(1)
            mae = float(err[opaque].mean()) if opaque.any() else None
            if dest:
                view = np.rint(color).astype("uint8").reshape(*seen.shape, 3)
                view[~seen] = [100, 100, 100]
                Image.fromarray(view).save(dest / f"frame-{idx + 1}-{n}.png")
            # Inspect literal ink colours from the baked albedo as a separate check from the diagnostic mask.
            core = reference & roi & opaque
            ink_error = float(err[core].mean()) if core.any() else None
            seam_error = None
            if repeat and recipe.get("protect", True):
                ny, nx = seen.shape
                k = int(np.floor(frame["seamU"] * nx - 0.5)) % nx
                j = (k + 1) % nx
                # Remove the intended change in colour (e.g. diagonal lines) at the two adjacent physical columns.
                ref_img = Image.fromarray(rgba).resize(
                    (
                        max(2, round(frame["widthMm"] * at["sampling"]["detailPixelsPerMm"] * n / size)),
                        max(2, round(frame["heightMm"] * at["sampling"]["detailPixelsPerMm"] * n / size)),
                    ),
                    Image.Resampling.BOX,
                )
                ref_cols = sample(np.asarray(ref_img), uv[:, [k, j]].reshape(-1, 2), True).reshape(
                    ny, 2, 4
                )
                use = seen[:, k] & seen[:, j] & (ref_cols[:, :, 3].min(1) > 250)
                if use.any():
                    difference = color.reshape(ny, nx, 3)[:, j] - color.reshape(ny, nx, 3)[:, k]
                    residual = np.abs(difference - (ref_cols[:, 1, :3] - ref_cols[:, 0, :3])).mean(1)
                    seam_error = float(np.percentile(residual[use], 95))
            color_iou = color_letter_iou(color, reference, roi & ok, bg, known, ink_colors)
            checks.append(
                {
                    "size": n,
                    "textIoU": iou,
                    "colorTextIoU": color_iou,
                    "inkColorMAE": ink_error,
                    "colorMAE": mae,
                    "wrapSeamExcessP95RGB8": seam_error,
                }
            )
        selected = next(v for v in checks if v["size"] == target)
        text_ok = not spec.get("text") or (
            selected["textIoU"] is not None
            and selected["textIoU"] >= min_iou
            and (selected["colorTextIoU"] is None or selected["colorTextIoU"] >= min_iou)
        )
        passed = bool(
            seen.mean() >= 0.999
            and text_ok
            and (selected["colorMAE"] is None or selected["colorMAE"] <= max_color)
            and (
                selected["inkColorMAE"] is None
                or selected["inkColorMAE"] <= recipe.get("maxInkColorMAE", 65)
            )
            and (
                selected["wrapSeamExcessP95RGB8"] is None
                or selected["wrapSeamExcessP95RGB8"] <= recipe.get("maxSeamError", 18)
            )
            and (not recipe.get("protect", True) or not frame.get("seamProtectedHits", 0))
        )
        all_pass &= passed
        output.append(
            {
                "name": frame["name"],
                "mode": frame["mode"],
                "coverage": float(seen.mean()),
                "textRuns": len(spec.get("text", [])),
                "seamDegreesFromBack": frame.get("seamU", 0) * 360 if repeat else None,
                "protectedHits": frame.get("seamProtectedHits", 0),
                "frameCenter": frame.get("center"),
                "widthMm": frame["widthMm"],
                "heightMm": frame["heightMm"],
                "levels": checks,
                "passed": passed,
            }
        )
    edges = measure_edges(mesh, paint, levels, at["cornerUV"])
    if recipe.get("protect", True) and any(e["edgesCrossingTextBox"] for e in edges):
        all_pass = False
    return {
        "paint": name,
        "source": "exported-glb" if glb else "project",
        "levels": levels,
        "targetSize": target,
        "frames": output,
        "sampling": at.get("sampling"),
        "passed": bool(all_pass and (at.get("sampling") or {}).get("budgetMet", True)),
        "seamChecks": edges,
        "measurement": "BOX mip and bilinear sampling. textIoU uses the baked ink mask. Colour errors use actual base colour, RGB8.",
    }
