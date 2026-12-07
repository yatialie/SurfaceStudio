from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
import warnings

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from scipy.spatial import cKDTree

from .model import SurfaceError, require, triangle_mesh
from .sections import anchor, direction, level
from .queries import rims
from .topology import Patch


@dataclass
class Wrap:
    status: str
    info: dict
    curve: object = None
    uv: object = None
    faces: object = None
    mesh: object = None
    bases: object = None

    def brief(self):
        return dict(status=self.status, **self.info,
                    route=self.curve.brief() if self.curve is not None else None)

    @cached_property
    def uv_index(self):
        centers = self.uv.mean(axis=1)
        radius = np.sqrt(np.max(np.sum((self.uv-centers[:,None,:])**2,axis=2),axis=1))
        # A containing triangle's centroid is within its circumscribing radius.
        # Separate size classes so that one long triangle does not make every query global.
        _, exponents = np.frexp(radius)
        groups = []
        for exp in np.unique(exponents):
            indices = np.flatnonzero(exponents==exp)
            groups.append((cKDTree(centers[indices]),indices,float(radius[indices].max())))
        return groups

    def at_uv(self, u, v):
        require(self.uv is not None and 0 <= u <= 1 and 0 <= v <= 1, "Expected a valid chart and UV in [0,1]")
        nqueries = getattr(self,"_uv_queries",0)
        self._uv_queries = nqueries+1
        subset = None
        if nqueries and len(self.uv)>4096:
            point = [u,v]
            subset = np.sort(np.concatenate([ids[tree.query_ball_point(point,r+2e-11)]
                                             for tree,ids,r in self.uv_index]))
        coords = self.uv if subset is None else self.uv[subset]
        a, b, c = np.moveaxis(coords, 1, 0)
        ab, ac, aq = b-a, c-a, np.array([u, v])-a
        def det(i, j):
            return i[:, 0]*j[:, 1] - i[:, 1]*j[:, 0]
        scale = det(ab, ac)
        wb, wc = det(aq, ac)/scale, det(ab, aq)/scale
        weights = np.column_stack((1-wb-wc, wb, wc))
        hits = np.flatnonzero(np.all(weights >= -1e-11, axis=1))
        require(len(hits), "Chart lookup found no covering triangle")
        k = int(hits[0])
        w = np.clip(weights[k], 0, 1)
        if subset is not None:
            k = int(subset[k])
        return anchor(self.mesh, int(self.faces[k]), (w/w.sum()) @ self.bases[k % len(self.bases)])


def meridian(patch, start, end):
    vertices, _, _, components = patch.boundary_graph
    rims = dict(zip(vertices.tolist(), components.tolist()))
    require(start in rims and end in rims and rims[start] != rims[end],
            "Wrap anchors must be vertices on different boundary loops")
    ids = patch.incidence[0]
    pairs = patch.mesh.data["edges"][ids]
    allowed = np.ones(len(patch.mesh.xyz), dtype=bool)
    allowed[vertices] = False
    allowed[[start, end]] = True
    valid = allowed[pairs[:, 0]] & allowed[pairs[:, 1]]
    edges = pairs[valid]
    lengths = np.linalg.norm(patch.mesh.xyz[edges[:, 0]]-patch.mesh.xyz[edges[:, 1]], axis=1)
    graph = coo_matrix((lengths, (edges[:, 0], edges[:, 1])),
                       shape=(len(allowed), len(allowed))).tocsr()
    distance, previous = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    require(np.isfinite(distance[end]), "No interior edge meridian joins these boundary anchors")
    path = [end]
    while path[-1] != start:
        path.append(int(previous[path[-1]]))
    def pair_keys(a,b):
        return (np.minimum(a,b).astype(np.uint64)<<32) | np.maximum(a,b).astype(np.uint64)
    path = np.asarray(path,dtype=np.int64)
    steps = pair_keys(path[:-1],path[1:])
    # Foreign parallel edge IDs at the same endpoints would make this cut ambiguous.
    seam = ids[valid][np.isin(pair_keys(edges[:,0],edges[:,1]),steps)]
    require(len(seam) == len(steps), "Meridian has ambiguous parallel edges")
    return seam, rims


def chain(adjacency, start):
    path, seen = [start], {start}
    while True:
        choices = [v for v in adjacency[path[-1]] if v not in seen]
        if not choices:
            break
        require(len(choices) == 1, "Ambiguous boundary of the cut chart")
        path.append(choices[0])
        seen.add(path[-1])
    return np.asarray(path, dtype=np.intp)


def annular_chart(patch, start, end):
    seam, rims = meridian(patch, start, end)
    cut_tri = patch.corner_classes(seam).reshape(-1, 3)
    vertex = np.empty(int(cut_tri.max())+1, dtype=np.intp)
    vertex[cut_tri.ravel()] = patch.tri.ravel()
    cut_xyz = patch.mesh.xyz[vertex]
    edges, starts, counts, order = patch.incidence
    rim_a, rim_b, cut = defaultdict(list), defaultdict(list), defaultdict(list)
    for i in np.flatnonzero((counts == 1) | np.isin(edges, seam)):
        for h in order[starts[i]:starts[i]+counts[i]]:
            f, s = divmod(int(h), 3)
            a, b = int(cut_tri[f, s]), int(cut_tri[f, (s+1)%3])
            graph = cut if counts[i] == 2 else (rim_a if rims[vertex[a]] == rims[start] else rim_b)
            graph[a].append(b)
            graph[b].append(a)
    copies = np.flatnonzero(vertex == start)
    require(len(copies) == 2, "Cut did not split its start anchor")
    lower = chain(rim_a, int(copies[0]))
    left = chain(cut, int(copies[0]))
    right = chain(cut, int(copies[1]))
    upper = chain(rim_b, int(left[-1]))
    require(lower[-1] == copies[1] and upper[-1] == right[-1] and
            vertex[left[-1]] == vertex[right[-1]] == end, "Cut chart has inconsistent boundaries")
    uv,positive=rectangle_parameters(cut_xyz,cut_tri,lower,upper,left,right,patch.orientation[1])
    return cut_xyz,cut_tri,uv,positive


def rectangle_parameters(cut_xyz,cut_tri,lower,upper,left,right,signs):
    uv = np.full((len(cut_xyz), 2), np.nan)
    for path, dimension, fixed in [(lower, 1, 0), (upper, 1, 1), (left, 0, 0), (right, 0, 1)]:
        distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cut_xyz[path], axis=0), axis=1))]
        require(distances[-1] > 0, "Zero-length chart boundary")
        uv[path, dimension] = distances/distances[-1]
        uv[path, 1-dimension] = fixed
    # Uniform positive weights give a discrete harmonic map with rectangular boundary.
    # Each face adds both orientations of each side; interior edges all get weight two.
    a = cut_tri.ravel()
    b = np.roll(cut_tri, -1, axis=1).ravel()
    adj = coo_matrix((np.ones(2*len(a)), (np.r_[a, b], np.r_[b, a])),
                     shape=(len(cut_xyz), len(cut_xyz))).tocsr()
    interior = np.isnan(uv[:, 0])
    if np.any(interior):
        laplace = diags(np.asarray(adj.sum(axis=1)).ravel()) - adj
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            uv[interior] = spsolve(laplace[interior][:, interior],
                                   adj[interior][:, ~interior] @ uv[~interior],
                                   permc_spec="MMD_AT_PLUS_A")
    x, y = np.moveaxis(uv[cut_tri], 1, 0)[1:] - uv[cut_tri[:, 0]]
    area = (x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0])*signs
    require(np.isfinite(uv).all() and (np.all(area > 0) or np.all(area < 0)) and
            abs(abs(area.sum())-2) < 1e-7, "Folded or collapsed triangle in the annular chart")
    base = cut_xyz[lower[:-1]]
    center = base.mean(axis=0)
    offsets = base-center
    normal = np.cross(offsets, np.roll(offsets, -1, axis=0)).sum(axis=0)
    axial = cut_xyz[upper[:-1]].mean(axis=0)-center
    orientation = float(np.dot(normal, axial))
    handed = abs(orientation) > 1e-12*np.linalg.norm(normal)*np.linalg.norm(axial)
    if handed and orientation < 0:
        uv[:, 1] = 1-uv[:, 1]
    return uv, ("right_hand_start_to_end" if handed else "chart_order")


def refined_patch(patch):
    """Barycentric subdivision gives internal chords and ear triangles free interior samples."""
    vertices = patch.vertices
    edges = patch.incidence[0]
    edge_xyz = patch.mesh.xyz[patch.mesh.data["edges"][edges]].mean(axis=1)
    xyz = np.concatenate((patch.mesh.xyz[vertices], edge_xyz, patch.mesh.xyz[patch.tri].mean(axis=1)))
    corner = np.searchsorted(vertices, patch.tri)
    middle = len(vertices) + np.searchsorted(edges, patch.mesh.edge_ids[patch.faces])
    center = len(vertices) + len(edges) + np.arange(len(patch.faces))
    triangles = np.empty((len(center), 6, 3), dtype=np.uint32)
    bases = np.empty((6, 3, 3))
    basis = np.eye(3)
    for i in range(3):
        j = (i+1) % 3
        triangles[:, 2*i] = np.column_stack((corner[:, i], middle[:, i], center))
        triangles[:, 2*i+1] = np.column_stack((middle[:, i], corner[:, j], center))
        mid = (basis[i]+basis[j])/2
        bases[2*i] = [basis[i], mid, [1/3]*3]
        bases[2*i+1] = [mid, basis[j], [1/3]*3]
    return Patch(triangle_mesh(xyz, triangles.reshape(-1, 3))), np.repeat(patch.faces, 6), bases


def spiral(patch, start, end, turns):
    require(turns in (-1, 1), "Supported winding is +1 or -1")
    info = patch.report
    if not info["annulus"] or info["zeroAreaFaces"]:
        return Wrap("invalid_surface", {"topology": info})
    try:
        verts, _, _, rings = patch.boundary_graph
        ids = np.searchsorted(verts, [start, end])
        require(np.all(ids < len(verts)) and np.array_equal(verts[ids], [start, end])
                and rings[ids[0]] != rings[ids[1]],
                "Wrap anchors must be vertices on different boundary loops")
        try:
            xyz, tris, uv, positive = annular_chart(patch, start, end)
            parents, bases = patch.faces, np.eye(3)[None]
        except (SurfaceError, MatrixRankWarning):
            refined, parents, bases = refined_patch(patch)
            a, b = np.searchsorted(patch.vertices, [start, end])
            xyz, tris, uv, positive = annular_chart(refined, int(a), int(b))
        v = uv[:, 1] if turns == 1 else 1-uv[:, 1]
        field = v-uv[:, 0]
        tolerance = 4e-13
        # A linear triangle intersects zero only when its vertex values straddle it.
        # Build traversal adjacency only for triangles meeting the requested stroke.
        samples = field[tris]
        crossed = np.flatnonzero((samples.min(axis=1)<=tolerance) & (samples.max(axis=1)>=-tolerance))
        local_vertices,small = np.unique(tris[crossed].ravel(),return_inverse=True)
        cut_mesh = triangle_mesh(xyz[local_vertices], small.reshape(-1,3))
        trace = level(Patch(cut_mesh), field[local_vertices], 0, tol=tolerance)
        require(not trace.branches and not trace.coplanar and len(trace.curves) == 1
                and not trace.curves[0].closed, "Diagonal does not give a single open route")
        curve = trace.curves[0]
        # Orient by parameter u; coincident XYZ anchors still have distinct surface identities.
        first = curve.segments[0][0]
        if np.dot(first["weights"], uv[tris[crossed[first["face"]]], 0]) > 0.5:
            curve.segments = [[b, a] for a, b in reversed(curve.segments)]
        for segment in curve.segments:
            for point in segment:
                local = crossed[point["face"]]
                face = int(parents[local])
                weights = np.asarray(point["weights"]) @ bases[local % len(bases)]
                point.update(anchor(patch.mesh, face, weights))
        curve.endpoints = [{"vertex": start, "point": curve.segments[0][0]},
                           {"vertex": end, "point": curve.segments[-1][1]}]
        info = {"turns": turns, "start": start, "end": end, "positive": positive,
                "chartSubdivision": int(len(bases) > 1)}
        return Wrap("ok", info, curve, uv[tris], parents, patch.mesh, bases)
    except (SurfaceError, MatrixRankWarning) as e:
        return Wrap("no_chart", {"reason": str(e)})


def auto_spiral(patch, axis, outward, turns):
    if not patch.report["annulus"]:
        return Wrap("invalid_surface", {"topology": patch.report})
    axis = direction(axis)
    outward = direction(outward)
    radial = outward-axis*np.dot(axis, outward)
    require(np.linalg.norm(radial) > 1e-10, "Outward reference must differ from longitudinal axis")
    boundaries = sorted(rims(patch), key=lambda r: np.dot(axis, r["center"]))
    centers = np.array([r["center"] for r in boundaries])
    delta = centers[1]-centers[0]
    if np.dot(delta, axis) <= 1e-10*np.linalg.norm(delta):
        return Wrap("ambiguous_axis", {"reason": "Axis does not distinguish boundary loops"})
    anchors = []
    for rim in boundaries:
        ids = np.array(rim["vertices"])
        scores = (patch.mesh.xyz[ids]-rim["center"]) @ radial
        anchors.append(int(ids[np.argmax(scores)]))
    return spiral(patch, *anchors, turns)
