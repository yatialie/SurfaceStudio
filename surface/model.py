from dataclasses import dataclass, field
from functools import cached_property

import numpy as np


class SurfaceError(ValueError):
    pass


# dtype and number of values per row; 0 denotes a one-dimensional column.
SCHEMA = {
    "positions": ("<f8", 3), "edges": ("<u4", 2), "uses": ("<i4", 3),
    "polygon_offsets": ("<u4", 0), "corners": ("<u4", 0),
    "triangle_corners": ("<u4", 3), "polygon_groups": ("<u4", 0),
    "texcoords": ("<f8", 2), "normals": ("<f8", 3),
    "corner_uv": ("<i4", 0), "corner_normal": ("<i4", 0),
}


def array(values, dtype, width=0):
    return np.ascontiguousarray(values, dtype=dtype).reshape((-1, width) if width else -1)


def require(condition, message):
    if not condition:
        raise SurfaceError(message)


def indices_in(values, length, missing=False):
    return not values.size or (values.min() >= (-1 if missing else 0) and values.max() < length)


def indexed_edges(triangles, internal=None, wires=()):
    """Only equal vertex IDs can share an edge. Polygon diagonals are face-private."""
    sides = np.stack((triangles, np.roll(triangles, -1, axis=1)), axis=-1).reshape(-1, 2)
    nfaceuses = len(sides)
    wires = array(wires, "<u4", 2)
    if len(wires):
        sides = np.concatenate((sides, wires))
    if not len(sides):
        return array([], "<u4", 2), array([], "<i4", 3)
    low = np.minimum(sides[:, 0], sides[:, 1])
    high = np.maximum(sides[:, 0], sides[:, 1])
    # One sortable 64-bit key per side for the common all-triangle case.
    keys = (low.astype(np.uint64) << 32) | high
    if internal is not None:
        owners = np.zeros(len(keys), dtype="<u4")
        owners[:nfaceuses] = internal
        order = np.lexsort((keys, owners))
        changed = (np.diff(keys[order]) != 0) | (np.diff(owners[order]) != 0)
    else:
        order = np.argsort(keys, kind="stable")
        changed = np.diff(keys[order]) != 0
    first = np.r_[True, changed]
    unique = order[first]
    require(len(unique) < 2**31, "Too many edges for surface/1")
    ids = np.empty(len(keys), dtype="<i4")
    ids[order] = np.cumsum(first, dtype="<i4")
    ids[sides[:, 0] > sides[:, 1]] *= -1
    return np.column_stack((low[unique], high[unique])), ids[:nfaceuses].reshape(-1, 3)


@dataclass
class Mesh:
    data: dict
    meta: dict
    records: dict = field(default_factory=dict)
    format_version: int = 1

    @property
    def xyz(self):
        return self.data["positions"]

    @cached_property
    def triangles(self):
        return self.data["corners"][self.data["triangle_corners"]]

    @cached_property
    def edge_ids(self):
        return np.abs(self.data["uses"]) - 1

    @cached_property
    def loose_primitives(self):
        edges = self.data["edges"]
        wire = edges[np.bincount(self.edge_ids.ravel(),minlength=len(edges)) == 0]
        attached = np.zeros(len(self.xyz),dtype=bool)
        attached[edges.ravel()] = True
        return wire,np.flatnonzero(~attached).astype(np.uint32)

    @cached_property
    def face_polygons(self):
        return np.searchsorted(self.data["polygon_offsets"], self.data["triangle_corners"][:, 0],
                               side="right") - 1

    def validate(self):
        d = self.data
        require(set(d) == set(SCHEMA), "Geometry column set differs from surface/1")
        for name, (dtype, width) in SCHEMA.items():
            a = d[name]
            require(a.dtype == np.dtype(dtype) and a.ndim == (2 if width else 1)
                    and (not width or a.shape[1] == width), f"Invalid column {name}")
            if a.dtype.kind == "f":
                require(np.isfinite(a).all(), f"Non-finite value in {name}")
        require(isinstance(self.meta, dict) and isinstance(self.meta.get("unit"), str)
                and self.meta["unit"] in ("source", "mm", "cm", "m"), "Invalid length unit")
        groups = self.meta.get("groups")
        require(isinstance(groups, list) and all(isinstance(g, str) for g in groups), "Invalid groups")
        require(isinstance(self.records, dict), "Invalid record dictionary")
        offsets = d["polygon_offsets"].astype(np.int64)
        require(len(offsets) and offsets[0] == 0 and offsets[-1] == len(d["corners"])
                and np.all(np.diff(offsets) >= 3), "Invalid polygon boundary offsets")
        require(len(d["polygon_groups"]) == len(offsets)-1
                and indices_in(d["polygon_groups"], len(groups)), "Invalid polygon group")
        require(indices_in(d["corners"], len(self.xyz)) and indices_in(d["edges"], len(self.xyz)),
                "Vertex reference out of range")
        tc = d["triangle_corners"]
        require(indices_in(tc, len(d["corners"])), "Polygon corner out of range")
        if len(tc):
            owners = self.face_polygons
            require(np.all((tc >= offsets[owners, None]) & (tc < offsets[owners+1, None])),
                    "Triangle mixes corners from different polygons")
        for ix, attr in [("corner_uv", "texcoords"), ("corner_normal", "normals")]:
            require(len(d[ix]) == len(d["corners"]) and indices_in(d[ix], len(d[attr]), True),
                    f"Invalid corner attribute {ix}")
        uses = d["uses"]
        require(len(uses) == len(tc) and np.all(uses != 0) and
                indices_in(self.edge_ids, len(d["edges"])), "Invalid signed edge reference")
        for side in range(3):
            e = d["edges"][self.edge_ids[:, side]]
            reverse = (uses[:, side] < 0).astype(np.intp)
            row = np.arange(len(tc))
            require(np.array_equal(e[row, reverse], self.triangles[:, side]) and
                    np.array_equal(e[row, 1-reverse], self.triangles[:, (side+1) % 3]),
                    "Oriented face boundary does not close")
        return self


def build_mesh(positions, offsets, corners, *, unit="source", groups=None, group_ids=None,
               texcoords=(), normals=(), corner_uv=None, corner_normal=None, wires=(),
               explicit=None, extra=None):
    from mapbox_earcut import triangulate_float64

    xyz = array(positions, "<f8", 3)
    offsets = array(offsets, "<u4")
    corners = array(corners, "<u4")
    lens = np.diff(offsets.astype(np.int64))
    require(len(offsets) and offsets[0] == 0 and offsets[-1] == len(corners) and
            np.all(lens >= 3) and indices_in(corners, len(xyz)), "Invalid source polygons")
    interior = None
    if np.all(lens == 3):
        tc = np.arange(len(corners), dtype="<u4").reshape(-1, 3)
    else:
        starts = np.r_[0, np.cumsum((lens-2)*3)]
        tc = np.empty((starts[-1]//3, 3), dtype="<u4")
        sides = np.arange(3, dtype="<u4")
        plain = lens == 3
        tc[starts[:-1][plain]//3] = offsets[:-1][plain, None] + sides
        interior = np.zeros(tc.shape, dtype="<u4")
        for poly in np.flatnonzero(~plain):
            a, b = map(int, offsets[poly:poly+2])
            points = xyz[corners[a:b]]
            centered = points - points[0]
            normal = np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)
            plane = np.delete(centered, np.argmax(np.abs(normal)), axis=1)
            tri = triangulate_float64(plane, np.array([b-a], dtype="<u4")).reshape(-1, 3)
            require(len(tri) == b-a-2, f"Cannot triangulate polygon {poly} without losing corners")
            # Earcut establishes its own winding; restore the source polygon winding.
            signed_area = (plane[:, 0]*np.roll(plane[:, 1], -1) -
                           plane[:, 1]*np.roll(plane[:, 0], -1)).sum()
            require(signed_area != 0, f"Degenerate source polygon {poly}")
            if signed_area < 0:
                tri = tri[:, [0, 2, 1]]
            target = slice(starts[poly]//3, starts[poly+1]//3)
            tc[target] = tri + a
            delta = np.abs(tri.astype(np.int64) - np.roll(tri, -1, axis=1))
            interior[target] = np.where((delta == 1) | (delta == b-a-1), 0, poly+1)
        interior = interior.ravel()
    edges, uses = explicit if explicit is not None else indexed_edges(corners[tc], interior, wires)
    columns = dict(positions=xyz, polygon_offsets=offsets, corners=corners, triangle_corners=tc,
                   edges=array(edges, "<u4", 2), uses=array(uses, "<i4", 3),
                   polygon_groups=array(group_ids if group_ids is not None else np.zeros(len(lens)), "<u4"),
                   texcoords=array(texcoords, "<f8", 2), normals=array(normals, "<f8", 3),
                   corner_uv=array(corner_uv if corner_uv is not None else np.full(len(corners), -1), "<i4"),
                   corner_normal=array(corner_normal if corner_normal is not None else np.full(len(corners), -1), "<i4"))
    meta = dict(unit=unit, groups=groups if groups is not None else ["surface"])
    meta.update(extra or {})
    return Mesh(columns, meta).validate()


def triangle_mesh(positions, triangles, **kwargs):
    tri = array(triangles, "<u4", 3)
    return build_mesh(positions, np.arange(0, tri.size+1, 3, dtype="<u4"), tri.ravel(), **kwargs)
