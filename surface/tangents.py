"""Per-corner MikkTSpace frames shared by the timber baker, inspector and GLB writer."""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np
from .model import require


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


@lru_cache(maxsize=1)
def _library():
    lib = ctypes.CDLL(str(Path(__file__).with_name("native") / "surface_mikk.dll"))
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lib.surface_mikk.argtypes = [ctypes.c_int, floats, floats, floats, floats]
    lib.surface_mikk.restype = ctypes.c_int
    return lib


def solve_tangents(positions, normals, uv):
    arrays = [np.ascontiguousarray(v, dtype=np.float32) for v in (positions, normals, uv)]
    solved = np.empty((len(positions),3,4), dtype=np.float32)
    require(not len(solved) or (_library().surface_mikk(len(solved), *arrays, solved) and np.isfinite(solved).all()),
            "MikkTSpace failed to generate finite tangents")
    return solved


def corner_frames(mesh, textured=None):
    d = mesh.data
    corners = d["triangle_corners"]
    positions = mesh.xyz[mesh.triangles]
    face_normal = unit(np.cross(positions[:, 1]-positions[:, 0], positions[:, 2]-positions[:, 0]))
    if textured is not None:
        face_normal[np.linalg.norm(face_normal, axis=1) < .5] = [0, 1, 0]
    normals = np.broadcast_to(face_normal[:, None], positions.shape).copy()
    ni = d["corner_normal"][corners]
    ok = ni >= 0
    if np.any(ok):
        authored = d["normals"][ni[ok]]
        normals[ok] = np.where(np.linalg.norm(authored,axis=1)[:,None]>1e-12, unit(authored), normals[ok])
    ui = d["corner_uv"][corners]
    active = np.ones(len(ui), bool) if textured is None else textured
    require(np.all(ui[active] >= 0), "Tangents require UVs on every textured triangle")
    uv = d["texcoords"][ui[active]]
    solved = solve_tangents(positions[active], normals[active], uv)
    if active.all():
        return normals, solved
    # Untextured backing faces can share a vertex layout without sharing the mapped tangent basis.
    tangents = np.ones((*ui.shape,4), dtype=np.float32)
    plain = normals[~active]
    tangents[~active,:,:3] = unit(np.cross(np.eye(3)[np.argmin(abs(plain),axis=2)],plain))
    tangents[active] = solved
    return normals, tangents


def interpolated(normals, tangents, rows, weights):
    n = unit(np.einsum("ij,ijk->ik",weights,normals[rows]))
    t = np.einsum("ij,ijk->ik",weights,tangents[rows,:,:3])
    t = unit(t - (t*n).sum(1)[:,None]*n)
    b = np.cross(n,t) * tangents[rows,0,3,None]
    return t,b,n

