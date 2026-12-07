"""Reference Reeb graph of a piecewise-linear scalar function on a triangle patch."""
import numpy as np

from .sections import direction
from .topology import labels
from .model import require
from .queries import edge_field


def fibre(tri, edge_ids, rank, faces, threshold):
    """One triangle contributes one connected set, including a plateau triangle or single vertex."""
    values = rank[tri[faces]]
    vertex_face, vertex_side = np.nonzero(values == threshold)
    end = np.roll(values, -1, axis=1)
    edge_face, edge_side = np.nonzero((np.minimum(values, end) < threshold) &
                                      (threshold < np.maximum(values, end)))
    # Negative keys identify original vertices; nonnegative keys identify original edges.
    keys = np.r_[-1-tri[faces[vertex_face], vertex_side].astype(np.int64),
                 edge_ids[faces[edge_face], edge_side]]
    owners = np.r_[vertex_face, edge_face]
    order = np.argsort(keys, kind="stable")
    match = np.diff(keys[order]) == 0
    _, group = labels(len(faces), owners[order[:-1][match]], owners[order[1:][match]])
    _, representatives = np.unique(group, return_index=True)
    return group, faces[representatives]


def reeb_field(patch, values, field):
    if not len(patch.faces):
        return {"field": field, "levelCount": 0, "nodes": [], "arcs": [], "cycles": 0}
    verts = patch.vertices
    heights, inverse = np.unique(values[verts], return_inverse=True)
    rank = np.empty(len(values), dtype=np.int64)
    rank[verts] = 2*inverse
    vertex_rank = rank[patch.tri]//2
    low, high = vertex_rank.min(axis=1), vertex_rank.max(axis=1)
    edge_ids = patch.mesh.edge_ids[patch.faces]
    starts, ends = np.argsort(low, kind="stable"), np.argsort(high, kind="stable")
    lo = np.r_[0, np.cumsum(np.bincount(low, minlength=len(heights)))]
    hi = np.r_[0, np.cumsum(np.bincount(high, minlength=len(heights)))]
    active, pending = set(), []
    nodes, incoming, outgoing, arcs = [], [], [], []
    for k, h in enumerate(heights):
        active.update(starts[lo[k]:lo[k+1]].tolist())
        exact = np.array(sorted(active), dtype=np.intp)
        component, representatives = fibre(patch.tri, edge_ids, rank, exact, 2*k)
        offset = len(nodes)
        for f in representatives:
            nodes.append({"height": float(h), "seedFace": int(patch.faces[f])})
            incoming.append([])
            outgoing.append([])
        # A triangle spanning an open slab intersects both of its boundary levels.
        for origin, seed, slab in pending:
            target = int(offset+component[np.searchsorted(exact, seed)])
            i = len(arcs)
            arcs.append((origin, target, seed, slab))
            incoming[target].append(i)
            outgoing[origin].append(i)
        pending = []
        active.difference_update(ends[hi[k]:hi[k+1]].tolist())
        if active:
            between = np.array(sorted(active), dtype=np.intp)
            _, reps = fibre(patch.tri, edge_ids, rank, between, 2*k+1)
            origins = offset+component[np.searchsorted(exact, reps)]
            pending = [(int(origin), int(seed), k) for origin, seed in zip(origins, reps)]
    # Suppress regular, degree-two levels while preserving parallel arcs and cycles.
    critical = [i for i in range(len(nodes)) if len(incoming[i]) != 1 or len(outgoing[i]) != 1]
    renumber = {old: new for new, old in enumerate(critical)}
    kept_nodes = [{**nodes[i], "id": renumber[i], "in": len(incoming[i]), "out": len(outgoing[i])}
                  for i in critical]
    kept_arcs = []
    for i in critical:
        for edge in outgoing[i]:
            _, target, seed, k = arcs[edge]
            while target not in renumber:
                target = arcs[outgoing[target][0]][1]
            kept_arcs.append({"from": renumber[i], "to": renumber[target], "seedFace": int(patch.faces[seed]),
                              "seedHeightInterval": [float(heights[k]), float(heights[k+1])]})
    a = np.array([e["from"] for e in kept_arcs], dtype=int)
    b = np.array([e["to"] for e in kept_arcs], dtype=int)
    n, _ = labels(len(critical), a, b)
    return {"field": field, "levelCount": len(heights), "nodes": kept_nodes, "arcs": kept_arcs,
            "cycles": int(len(kept_arcs)-len(critical)+n)}


def reeb(patch, axis):
    n = direction(axis)
    return reeb_field(patch, patch.mesh.xyz @ n, {"kind": "height", "axis": n.tolist()})


def reeb_distance(patch, start):
    distances = edge_field(patch, start)
    require(np.isfinite(distances[patch.vertices]).all(), "Select a connected patch for a distance field")
    return reeb_field(patch, distances, {"kind": "edge_graph_distance", "startVertex": start})
