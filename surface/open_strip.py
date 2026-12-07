"""A single open stroke on a disk with two coincident boundary lips. No source gluing."""
from collections import defaultdict

import numpy as np
from scipy.sparse.linalg import MatrixRankWarning

from .model import SurfaceError, require
from .wrap import Wrap, chain, rectangle_parameters, refined_patch


def boundary_paths(patch,stations):
    r=patch.report
    require(r["components"]==1 and r["manifold"] and r["orientable"] and r["chi"]==1 and
            r["boundaryLoops"]==1 and not r["zeroAreaFaces"],"The candidate is not one regular topological disk")
    by_position=defaultdict(list)
    edges,starts,counts,order=patch.incidence
    source=patch.mesh
    for i in np.flatnonzero(counts==1):
        edge=int(edges[i])
        u,v=map(int,source.data["edges"][edge])
        h=int(order[starts[i]])
        if np.sign(patch.uses.ravel()[h])*patch.orientation[1][h//3]<0:u,v=v,u
        a,b=tuple(source.xyz[u]),tuple(source.xyz[v])
        by_position[tuple(sorted((a,b)))].append((edge,u,v,a,b))
    side,rim=defaultdict(list),defaultdict(list)
    pairs=[]
    for incident in by_position.values():
        require(len(incident)<=2,"More than two boundary uses have the same geometric edge")
        if len(incident)==2:
            p,q=incident
            require(p[3]==q[4] and p[4]==q[3] and not set(p[1:3])&set(q[1:3]),
                    "Coincident boundary edges do not have independent, opposite uses")
            pairs.append((p[0],q[0]));graph=side
        else:graph=rim
        for e,u,v,a,b in incident:graph[u].append(v);graph[v].append(u)
    require(pairs and all(len(v) in (1,2) for v in side.values()),"No unique pair of longitudinal boundary paths")
    ends=sorted(i for i,neighbours in side.items() if len(neighbours)==1)
    require(len(ends)==4,"Expected two separate longitudinal paths on the boundary")
    p=chain(side,ends[0])
    q=chain(side,next(i for i in ends if i not in (p[0],p[-1])))
    require(len(p)+len(q)==len(side) and len(p)==len(q),"Ambiguous longitudinal boundary chains")
    if stations[p[0]]>stations[p[-1]]:p=p[::-1]
    if stations[q[0]]>stations[q[-1]]:q=q[::-1]
    require(np.array_equal(source.xyz[p],source.xyz[q]) and np.all(np.diff(stations[p])>0),
            "Boundary sides do not coincide in monotone station order")
    lower=chain(rim,int(p[0]));upper=chain(rim,int(p[-1]))
    require(lower[-1]==q[0] and upper[-1]==q[-1] and len(lower)+len(upper)==len(rim),
            "Ends of the boundary are not two separate cross-section arcs")
    return lower,upper,p,q,pairs


def strip_chart(patch,stations,limits,station_fn):
    low,high,left,right,pairs=boundary_paths(patch,stations)
    require(stations[left[0]]<=limits[0] and stations[left[-1]]>=limits[1],
            "The two original lips do not span the requested interval")
    def solve(part,paths):
        vertices=part.vertices
        sides=[np.searchsorted(vertices,v) for v in paths]
        tri=np.searchsorted(vertices,part.tri)
        uv,orientation=rectangle_parameters(part.mesh.xyz[vertices],tri,*sides,part.orientation[1])
        return uv[tri],orientation
    try:
        uv,positive=solve(patch,(low,high,left,right));parents=patch.faces;bases=np.eye(3)[None]
    except (SurfaceError,MatrixRankWarning):
        finer,parents,bases=refined_patch(patch)
        finer_paths=boundary_paths(finer,station_fn(finer.mesh.xyz))
        uv,positive=solve(finer,finer_paths[:4])
    mesh=patch.mesh
    edge_pairs=np.asarray(pairs,int)
    left_edges=set()
    left_v=set(map(int,left))
    for pair in pairs:
        for e in pair:
            if set(map(int,mesh.data["edges"][e]))<=left_v:left_edges.add(e)
    right_edges=set(edge_pairs.ravel().tolist())-left_edges
    sides=({("edge",e) for e in left_edges}|{("vertex",int(v)) for v in left},
           {("edge",e) for e in right_edges}|{("vertex",int(v)) for v in right})
    receipt={"pairedBoundaryEdges":len(pairs),"sampleBoundaryPairs":edge_pairs[:6].tolist(),
             "lipsShareVertexIDs":False,"sourceEdgesWelded":0,"chartOrientation":positive}
    return Wrap("ok",{},uv=uv,faces=parents,mesh=mesh,bases=bases),sides,receipt
