from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .model import require


def direction(axis):
    n = np.asarray(axis, dtype=float)
    require(n.shape == (3,) and np.isfinite(n).all(), "Expected a finite 3D direction")
    length = np.linalg.norm(n)
    require(0 < length < np.inf, "Direction must be nonzero")
    return n/length


def anchor(mesh, face, weights):
    w = np.asarray(weights, dtype=float)
    require(0 <= face < len(mesh.triangles) and w.shape == (3,) and np.isfinite(w).all()
            and np.all(w >= 0) and abs(w.sum()-1) <= 1e-10, "Invalid surface anchor")
    return {"face": int(face), "weights": w.tolist(), "xyz": (w @ mesh.xyz[mesh.triangles[face]]).tolist()}


@dataclass
class Curve:
    closed: bool
    segments: list
    endpoints: list

    @cached_property
    def length(self):
        a = np.asarray([s[0]["xyz"] for s in self.segments])
        b = np.asarray([s[1]["xyz"] for s in self.segments])
        return float(np.linalg.norm(b-a, axis=1).sum())

    def brief(self):
        return {"closed": self.closed, "segments": len(self.segments), "seedFace": self.segments[0][0]["face"],
                "length": self.length,
                "endpoints": self.endpoints}

    def full(self):
        return {**self.brief(), "anchors": self.segments}


@dataclass
class Section:
    curves: list
    branches: list
    coplanar: list
    isolated: list
    plane_normal: object = None

    def brief(self):
        return dict(curves=[curve.brief() for curve in self.curves], branches=self.branches,
                    coplanarFaces=self.coplanar, isolatedVertices=self.isolated)


def level(patch, values, height, tol=None):
    """PL level set. Node keys identify vertices/edges, never rounded XYZ positions."""
    mesh = patch.mesh
    values = np.asarray(values, dtype=float)
    require(values.shape == (len(mesh.xyz),) and np.isfinite(values).all() and np.isfinite(height),
            "Invalid scalar field")
    delta = values-height
    if tol is None:
        magnitude = max(abs(height), float(np.max(np.abs(values), initial=0)))
        tol = 8*np.finfo(float).eps*magnitude
    delta[np.abs(delta) <= tol] = 0
    crossed = delta[patch.tri]
    hit = np.flatnonzero((crossed.min(axis=1) <= 0) & (crossed.max(axis=1) >= 0))
    graph = defaultdict(list)
    pieces, coincident_edges, isolated, coplanar = [], set(), set(), []
    eids = mesh.edge_ids
    for local in hit:
        face = int(patch.faces[local])
        tri, signs = patch.tri[local], crossed[local]
        zeros = np.flatnonzero(signs == 0)
        if len(zeros) == 3:
            coplanar.append(face)
            continue
        if len(zeros) == 2:
            a, b = zeros
            side = a if (a+1)%3 == b else b
            edge = int(eids[face, side])
            if edge in coincident_edges:
                continue
            coincident_edges.add(edge)
        hits = {}
        for i in zeros:
            weights = np.zeros(3)
            weights[i] = 1.0
            hits[("vertex", int(tri[i]))] = weights
        for i in range(3):
            j = (i+1)%3
            if (signs[i] < 0 < signs[j]) or (signs[j] < 0 < signs[i]):
                t = signs[i]/(signs[i]-signs[j])
                weights = np.zeros(3)
                weights[i], weights[j] = 1-t, t
                hits[("edge", int(eids[face, i]))] = weights
        if len(hits) == 1:
            isolated.update(hits)
        elif len(hits) == 2:
            (p, wa), (q, wb) = hits.items()
            slot = len(pieces)
            pieces.append((p, q, anchor(mesh, face, wa), anchor(mesh, face, wb)))
            graph[p].append(slot)
            graph[q].append(slot)
    boundary = patch.boundary_edges

    def witness(key, point):
        kind, index = key
        if kind == "edge":
            blocked = [index] if index in boundary else []
        else:
            ends = mesh.data["edges"][boundary]
            blocked = boundary[np.any(ends == index, axis=1)].tolist()
        return {"kind": kind, "id": index, "boundaryEdges": blocked, "point": point}

    curves, visited = [], set()

    def trace(start, piece):
        key, segments = start, []
        while piece not in visited:
            visited.add(piece)
            p, q, a, b = pieces[piece]
            if key == q:
                p, q, a, b = q, p, b, a
            segments.append([a, b])
            key = q
            if key == start or len(graph[key]) != 2:
                break
            piece = next((i for i in graph[key] if i not in visited), piece)
        closed = key == start
        ends = [] if closed else [witness(start, segments[0][0]), witness(key, segments[-1][1])]
        curves.append(Curve(closed, segments, ends))

    for key, incident in graph.items():
        if len(incident) != 2:
            for piece in incident:
                if piece not in visited:
                    trace(key, piece)
    for i, (key, _, _, _) in enumerate(pieces):
        if i not in visited:
            trace(key, i)
    branches = [{"kind": k, "id": v, "degree": len(incident)}
                for (k, v), incident in graph.items() if len(incident) > 2]
    return Section(curves, branches, coplanar, sorted(v for k, v in isolated-set(graph)))


def section(patch, axis, height):
    normal = direction(axis)
    result = level(patch, patch.mesh.xyz @ normal, height)
    result.plane_normal = normal
    return result


def nesting(section_result):
    """Classify geometric enclosure separately from topological connectivity."""
    from shapely import Polygon, STRtree

    require(section_result.plane_normal is not None, "Nesting requires a plane section")
    drop = int(np.argmax(np.abs(section_result.plane_normal)))
    polygons, ids, ambiguous, relations = [], [], [], []
    for i, curve in enumerate(section_result.curves):
        if not curve.closed:
            continue
        points = np.asarray([a["xyz"] for a, b in curve.segments])
        if len(points) < 3:
            ambiguous.append(i)
            continue
        shape = Polygon(np.delete(points, drop, axis=1))
        if not shape.is_valid or shape.area == 0:
            ambiguous.append(i)
            continue
        polygons.append(shape)
        ids.append(i)
    tree = STRtree(polygons)
    for i, p in enumerate(polygons):
        for j in sorted(tree.query(p, predicate="intersects")):
            if i >= j:
                continue
            q = polygons[j]
            if p.equals(q):
                relation = {"coincident": [ids[i], ids[j]]}
            elif p.boundary.intersects(q.boundary):
                relation = {"touchOrCross": [ids[i], ids[j]]}
            elif p.contains(q):
                relation = {"outer": ids[i], "inner": ids[j]}
            else:
                relation = {"outer": ids[j], "inner": ids[i]}
            relations.append(relation)
    return {"relations": relations, "ambiguousCurves": ambiguous,
            "coplanarFaces": section_result.coplanar}
