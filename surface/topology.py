from functools import cached_property

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .model import require


def labels(count, a, b):
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(count, count)).tocsr()
    return connected_components(graph, directed=False)


class Patch:
    """A selection of whole source triangles, glued by edge identity."""

    def __init__(self, mesh, faces=None):
        self.mesh = mesh
        self.whole = faces is None
        self._recent_component = None
        self.faces = (np.arange(len(mesh.triangles), dtype=np.int32) if faces is None
                      else np.unique(np.asarray(faces, dtype=np.int64)))
        require(not len(self.faces) or (self.faces.min() >= 0 and self.faces.max() < len(mesh.triangles)),
                "Face selection out of range")

    @cached_property
    def tri(self):
        return self.mesh.triangles if self.whole else self.mesh.triangles[self.faces]

    @cached_property
    def vertices(self):
        return np.unique(self.tri)

    @cached_property
    def uses(self):
        return self.mesh.data["uses"] if self.whole else self.mesh.data["uses"][self.faces]

    @cached_property
    def incidence(self):
        ids = (np.abs(self.uses)-1).ravel()
        order = np.argsort(ids, kind="stable").astype(np.int32)
        edges, starts, counts = np.unique(ids[order], return_index=True, return_counts=True)
        return edges, starts, counts, order

    @cached_property
    def parts(self):
        edges, starts, counts, order = self.incidence
        same = np.ones(max(0, len(order)-1), dtype=bool)
        same[starts[1:]-1] = False
        return labels(len(self.faces), order[:-1][same]//3, order[1:][same]//3)

    def component(self, index):
        n, ids = self.parts
        require(0 <= index < n, f"Component {index} unavailable ({n} components)")
        if n == 1 and (not self.whole or (len(self.vertices) == len(self.mesh.xyz)
                                          and len(self.incidence[0]) == len(self.mesh.data["edges"]))):
            return self
        if self._recent_component is None or self._recent_component[0] != index:
            order,offsets = self.component_index
            self._recent_component = (index, Patch(self.mesh, self.faces[order[offsets[index]:offsets[index+1]]]))
        return self._recent_component[1]

    @cached_property
    def component_index(self):
        n,ids = self.parts
        return np.argsort(ids,kind="stable"),np.r_[0,np.cumsum(np.bincount(ids,minlength=n))]

    @cached_property
    def pairs(self):
        edges, starts, counts, order = self.incidence
        paired = counts == 2
        return edges[paired], order[starts[paired]], order[starts[paired]+1]

    @staticmethod
    def next_corner(h):
        return h-h%3+(h+1)%3

    def corner_classes(self, cut_edges=()):
        edges, a, b = self.pairs
        if len(cut_edges):
            keep = ~np.isin(edges, cut_edges)
            a, b = a[keep], b[keep]
        an, bn = self.next_corner(a), self.next_corner(b)
        same = (self.uses.ravel()[a] > 0) == (self.uses.ravel()[b] > 0)
        return labels(self.tri.size, np.r_[a, an], np.r_[np.where(same, b, bn), np.where(same, bn, b)])[1]

    @cached_property
    def boundary_edges(self):
        edges, _, counts, _ = self.incidence
        return edges[counts == 1]

    @cached_property
    def boundary_graph(self):
        pairs = self.mesh.data["edges"][self.boundary_edges]
        verts, inv = np.unique(pairs.ravel(), return_inverse=True)
        ij = inv.reshape(-1, 2)
        degree = np.bincount(inv, minlength=len(verts))
        n, component = labels(len(verts), ij[:, 0], ij[:, 1])
        return verts, degree, n, component

    @cached_property
    def orientation(self):
        _, ha, hb = self.pairs
        bit = (np.sign(self.uses.ravel()[ha]) == np.sign(self.uses.ravel()[hb])).astype(np.int32)
        a, b = 2*(ha//3), 2*(hb//3)
        _, orientations = labels(2*len(self.tri), np.r_[a, a+1], np.r_[b+bit, b+1-bit])
        even, odd = orientations[::2], orientations[1::2]
        return not np.any(even == odd), np.where(even < odd, 1, -1)

    @cached_property
    def report(self):
        edges, _, counts, _ = self.incidence
        vertices = self.vertices
        bv, bd, boundary_count, _ = self.boundary_graph
        # Each triangle corner lies in exactly one link fan about its vertex.
        # Multiple labels at one vertex expose pinches even when every edge has valence two.
        corners = self.corner_classes()
        first = np.full(len(self.mesh.xyz), np.iinfo(np.int32).max, dtype=np.int32)
        last = np.full(len(self.mesh.xyz), -1, dtype=np.int32)
        np.minimum.at(first, self.tri.ravel(), corners)
        np.maximum.at(last, self.tri.ravel(), corners)
        pinched = vertices[first[vertices] != last[vertices]]
        bad_edges = edges[counts > 2]
        repeated = ((self.tri[:, 0] == self.tri[:, 1]) | (self.tri[:, 1] == self.tri[:, 2])
                    | (self.tri[:, 2] == self.tri[:, 0]))
        manifold = bool(len(self.faces) and not len(bad_edges) and not len(pinched)
                        and not np.any(bd != 2) and not np.any(repeated))
        orientable = self.orientation[0] if manifold else None
        chi = len(vertices)-len(edges)+len(self.faces)
        num = self.parts[0]
        p = self.mesh.xyz
        area_vectors = np.cross(p[self.tri[:, 1]]-p[self.tri[:, 0]], p[self.tri[:, 2]]-p[self.tri[:, 0]])
        zero_area = np.all(area_vectors == 0, axis=1)
        return dict(faces=len(self.faces), vertices=len(vertices), edges=len(edges), components=int(num),
                    chi=chi, boundaryEdges=len(self.boundary_edges),
                    boundaryLoops=int(boundary_count) if not np.any(bd != 2) else None,
                    manifold=manifold, orientable=orientable,
                    annulus=bool(manifold and orientable and num == 1 and boundary_count == 2 and chi == 0),
                    nonManifoldEdges=bad_edges[:12].tolist(), splitFanVertices=pinched[:12].tolist(),
                    irregularBoundaryVertices=bv[bd != 2][:12].tolist(),
                    zeroAreaFaces=int(np.count_nonzero(zero_area)))

    def across(self, face, side):
        require(0 <= side < 3 and 0 <= face < len(self.mesh.triangles), "Invalid face or side")
        at = np.searchsorted(self.faces, face)
        require(at < len(self.faces) and self.faces[at] == face, "Face outside selection")
        edge = int(self.mesh.edge_ids[face, side])
        edges, starts, counts, order = self.incidence
        i = np.searchsorted(edges, edge)
        group = order[starts[i]:starts[i]+counts[i]]//3
        return dict(edge=edge, faces=self.faces[group[group != at]].tolist())

    @cached_property
    def _summary(self):
        p = self.mesh.xyz if self.whole else self.mesh.xyz[self.vertices]
        return dict(faces=len(self.faces), components=int(self.parts[0]),
                    bounds=[p.min(axis=0).tolist(), p.max(axis=0).tolist()] if len(p) else None,
                    firstFace=int(self.faces[0]) if len(self.faces) else None)

    def summary(self):
        return self._summary
