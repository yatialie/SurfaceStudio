import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .model import require
from .sections import direction, level
from .topology import Patch, labels


def components(patch):
    return [patch.component(i) for i in range(patch.parts[0])]


def rims(patch):
    vertices, degree, n, group = patch.boundary_graph
    require(not np.any(degree != 2), "Boundary branches; see topology for vertex witnesses")
    result = []
    for i in range(n):
        ids = vertices[group == i]
        points = patch.mesh.xyz[ids]
        result.append(dict(vertices=ids.tolist(), center=points.mean(axis=0).tolist(),
                           firstVertex=int(ids[0]), count=len(ids)))
    return result


def face_info(patch, face):
    check = np.searchsorted(patch.faces, face)
    require(check < len(patch.faces) and patch.faces[check] == face, "Face outside selection")
    m = patch.mesh
    polygon = int(m.face_polygons[face])
    return dict(face=face, vertices=m.triangles[face].tolist(), signedEdges=m.data["uses"][face].tolist(),
                xyz=m.xyz[m.triangles[face]].tolist(), polygon=polygon,
                group=int(m.data["polygon_groups"][polygon]))


def component_at(patch, face):
    i = np.searchsorted(patch.faces, face)
    require(i < len(patch.faces) and patch.faces[i] == face, "Face outside selection")
    return patch.component(int(patch.parts[1][i]))


def extent(patch, axis):
    points = patch.mesh.xyz if patch.whole else patch.mesh.xyz[patch.vertices]
    require(len(points), "Empty geometry has no extent")
    distances = points @ direction(axis)
    return [float(distances.min()), float(distances.max())]


def edge_info(patch, edge):
    edges, starts, counts, order = patch.incidence
    i = np.searchsorted(edges, edge)
    require(0 <= edge < len(patch.mesh.data["edges"]), "Edge out of range")
    if i < len(edges) and edges[i] == edge:
        uses = order[starts[i]:starts[i]+counts[i]]
    else:
        require(patch.whole, "Edge is not used by this patch")
        uses = []
    return dict(edge=edge, vertices=patch.mesh.data["edges"][edge].tolist(),
                uses=[dict(face=int(patch.faces[q//3]), side=int(q%3),
                           direction=int(np.sign(patch.uses.ravel()[q]))) for q in uses])


def band(patch, axis, lo, hi):
    require(lo < hi, "Band needs increasing bounds")
    values = patch.mesh.xyz @ direction(axis)
    centers = values[patch.tri].mean(axis=1)
    return Patch(patch.mesh, patch.faces[(centers >= lo) & (centers <= hi)])


def edge_field(patch, start):
    require(start in patch.vertices, "Vertex outside selection")
    pairs = patch.mesh.data["edges"][patch.incidence[0]]
    p = patch.mesh.xyz
    lens = np.linalg.norm(p[pairs[:, 0]]-p[pairs[:, 1]], axis=1)
    # Parallel edges have identical endpoint positions and length.
    keys, ix = np.unique(np.sort(pairs, axis=1), axis=0, return_index=True)
    graph = coo_matrix((lens[ix], (keys[:, 0], keys[:, 1])), shape=(len(p), len(p))).tocsr()
    return dijkstra(graph, directed=False, indices=start)


def edge_distance(patch, start, end):
    require(end in patch.vertices, "Vertex outside selection")
    dist = edge_field(patch, start)[end]
    return {"reachable": bool(np.isfinite(dist)), "length": float(dist) if np.isfinite(dist) else None}


def scan(patch, axis, heights):
    require(len(heights) >= 2 and all(type(v) in (int, float) and np.isfinite(v) for v in heights)
            and np.all(np.diff(heights) > 0), "Scan needs increasing finite levels")
    values = patch.mesh.xyz @ direction(axis)
    slices = [level(patch, values, h) for h in heights]
    levels = []
    for h, s in zip(heights, slices):
        levels.append({"height": h, "curves": [
            {"seedFace": c.segments[0][0]["face"], "closed": c.closed} for c in s.curves],
            "branches": s.branches, "coplanarFaces": s.coplanar, "isolatedVertices": s.isolated})
    tri_values = values[patch.tri]
    low, high = tri_values.min(axis=1), tri_values.max(axis=1)
    ids, starts, counts, order = patch.incidence
    ends = values[patch.mesh.data["edges"][ids]]
    edge_lo, edge_hi = ends.min(axis=1), ends.max(axis=1)
    slabs = []
    for i, (lo, hi) in enumerate(zip(heights, heights[1:])):
        active = (high >= lo) & (low <= hi)
        link = (edge_hi >= lo) & (edge_lo <= hi)
        # Join faces only across the portion of their shared edge inside this slab.
        adjacent = np.repeat(link, counts)[:-1]
        adjacent[starts[1:]-1] = False
        _, ids_face = labels(len(patch.faces), order[:-1][adjacent]//3, order[1:][adjacent]//3)
        active_ids, first = np.unique(ids_face[active], return_index=True)
        seeds = patch.faces[active][first]
        regions = {int(k): {"seedFace": int(f), "lower": [], "upper": []}
                   for k, f in zip(active_ids, seeds)}
        for end, s in [("lower", slices[i]), ("upper", slices[i+1])]:
            for j, curve in enumerate(s.curves):
                f = np.searchsorted(patch.faces, curve.segments[0][0]["face"])
                key = int(ids_face[f])
                if key in regions:
                    regions[key][end].append(j)
        slabs.append({"between": [lo, hi], "regions": list(regions.values())})
    return {"levels": levels, "slabs": slabs, "mode": "sampled_slabs"}
