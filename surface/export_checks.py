"""Inspect the buffers and image inputs that the current export will use."""
from io import BytesIO

import numpy as np
from PIL import Image

from .model import SurfaceError
from .tangents import corner_frames


class ExportCheckError(SurfaceError):
    def __init__(self, report):
        self.report = report
        first = next(item for item in report["issues"] if item["severity"] == "error")
        super().__init__(first["message"])


def issue(report, severity, code, message, **evidence):
    report["issues"].append(dict(severity=severity, code=code, message=message, **evidence))


def finish_report(report):
    issues = report["issues"]
    errors = sum(item["severity"] == "error" for item in issues)
    warnings = sum(item["severity"] == "warning" for item in issues)
    report.update(passed=not errors, errors=errors, warnings=warnings)


def check_material(paint, report):
    names = {"albedo":"base color", "metalRough":"packed metallic/roughness", "normal":"normal"}
    if paint and ("clearcoat" in paint or "pbrLayers" in paint.get("timberRecipe",{})):
        names["clearcoat"]="clearcoat intensity and roughness"
    maps = {}
    report["textures"] = maps
    if paint is None:
        if report["format"] == "glb" and report["triangles"]:
            issue(report,"warning","geometry-only","No material selected. This GLB will contain geometry and any available UVs.")
        return
    for role, label in names.items():
        raw = paint.get(role)
        if not raw:
            severity = "warning" if role == "normal" else "error"
            issue(report,severity,"texture-missing",f"No {label} map was baked.", channel=role)
            continue
        try:
            with Image.open(BytesIO(raw)) as image:
                if image.format != "PNG" or image.mode not in ("RGB","RGBA"):
                    raise ValueError("expected a color PNG")
                maps[role] = list(image.size)
                image.verify()
        except (OSError, TypeError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            issue(report,"error","texture-invalid",f"The {label} map cannot be embedded: {exc}",channel=role)
    size = paint.get("size")
    if any(extent != [size,size] for extent in maps.values()):
        issue(report,"error","texture-size","The baked map dimensions disagree with the recorded atlas size. Rebake the material.")


def check_geometry(mesh, report, basis, unit_scale, parts, painted, fabric):
    source = mesh.xyz[mesh.triangles]
    if parts is not None:
        definitions, ownership = parts
        pivots = np.array([p["pivot"] for p in definitions])
        source = source - pivots[ownership[mesh.export_parents],None,:]
    points = (source @ basis.T) * unit_scale
    wire,loose = mesh.loose_primitives
    outside_faces = mesh.xyz[np.unique(np.concatenate((wire.ravel(),loose)))] @ basis.T * unit_scale
    if report["format"] == "glb":
        # The check must see points at the same precision as the GLB writer.
        with np.errstate(over="ignore"):
            points = points.astype("<f4").astype(np.float64)
            outside_faces = outside_faces.astype("<f4")
    if not np.isfinite(points).all() or not np.isfinite(outside_faces).all():
        issue(report,"error","position-overflow","Geometry exceeds the numeric precision of the selected format.")
        return False
    geometric = np.any(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]) != 0, axis=1)
    if not geometric.all():
        n = int((~geometric).sum())
        issue(report,"error" if np.any(~geometric & painted) else "warning","geometry-degenerate",
              f"{n} exported triangle(s) have zero area.", count=n)
    if not painted.any():
        return not any(item["severity"] == "error" for item in report["issues"])
    raw_uv = mesh.data["corner_uv"][mesh.data["triangle_corners"][painted]]
    if (raw_uv < 0).any():
        issue(report,"error","uv-missing","Painted faces are missing UV coordinates. Rebuild the atlas.")
        return False
    uv = mesh.data["texcoords"][raw_uv].copy()
    uv[:,:,1] = 1-uv[:,:,1]
    uv = uv.astype("<f4").astype(np.float64)
    a,b = (uv[:,1:]-uv[:,:1]).transpose(1,0,2)
    n = int(np.count_nonzero(a[:,0]*b[:,1] == a[:,1]*b[:,0]))
    if n:
        issue(report,"error","uv-degenerate",f"{n} painted UV triangle(s) collapse at GLB precision. Rebuild the atlas.",count=n)
    if np.any((uv < 0) | (uv > 1)):
        issue(report,"warning","uv-outside","Some painted UVs extend beyond the atlas. Check for unintended texture repeats.")
    uncovered = int(len(painted)-painted.sum())
    if len(fabric):
        uncovered -= int(np.count_nonzero(~painted & np.isin(mesh.export_parents,fabric)))
    if uncovered:
        issue(report,"warning","material-partial",f"{uncovered} triangle(s) will export without the selected material.",count=uncovered)
    return not any(item["severity"] == "error" for item in report["issues"])


def export_frames(mesh, report, painted):
    indices = mesh.data["corner_normal"][mesh.data["triangle_corners"][painted]]
    present = indices >= 0
    if present.any():
        present[present] = np.linalg.norm(mesh.data["normals"][indices[present]],axis=1) > 1e-12
    fallback = int(present.size - present.sum())
    if fallback:
        issue(report,"warning","normals-generated",f"Generating geometry-based normals for {fallback} missing or zero corner normals.",
              count=fallback)
    normals, tangents = corner_frames(mesh, painted)
    n,t = normals[painted],tangents[painted]
    if (not np.allclose(np.linalg.norm(n,axis=2),1,atol=5e-5)
        or not np.allclose(np.linalg.norm(t[:,:,:3],axis=2),1,atol=5e-5)
        or not np.allclose(np.sum(n*t[:,:,:3],axis=2),0,atol=5e-5)
        or not np.all(abs(t[:,:,3]) == 1)):
        issue(report,"error","tangent-frame","Some textured corners do not have a usable normal/tangent frame. Check the surface and UVs.")
    report["lightingData"] = {"normals":True,"generatedNormalCorners":fallback,"tangents":"MikkTSpace"}
    return normals,tangents
