"""Virtual rendering triangles. Every corner is an affine address on one original face."""
import numpy as np

from .model import require


IDENTITY=np.eye(3)


def bases(chart):
    if chart.get("kind")!="surface-atlas/2":
        return np.asarray(chart.get("cornerWeightsPattern",IDENTITY[None]))
    rows=chart["refinedRows"]
    if not len(rows):return IDENTITY[None]
    weights=np.tile(IDENTITY,(len(chart["faces"]),1,1))
    weights[rows]=chart["cornerBarycentric"]
    return weights


def cut_polygon(poly,dist):
    """Split a convex polygon in the barycentric plane; retain both sides and winding."""
    values=poly@dist
    if not (values.min() < -1e-10 and values.max() > 1e-10):return [poly]
    left=[];right=[]
    for i,p in enumerate(poly):
        j=(i+1)%len(poly);a,b=values[i],values[j]
        if a<=1e-10:left.append(p)
        if a>=-1e-10:right.append(p)
        if (a < -1e-10 and b > 1e-10) or (a > 1e-10 and b < -1e-10):
            crossing=p+(poly[j]-p)*(a/(a-b))
            left.append(crossing);right.append(crossing)
    return [np.asarray(side) for side in (left,right) if len(side)>=3]


def partition(patch,affected,planes,snap_distance=0.):
    mesh=patch.mesh;faces=patch.faces
    if not len(planes):return faces.copy(),np.empty(0,"<u4"),np.empty((0,3,3))
    # Each scalar is in physical source units; consistent values on shared vertices
    # make neighboring faces insert exactly the same cut on their common edge.
    origin=mesh.xyz[int(mesh.triangles[faces[0],0])]
    fields=np.array([(mesh.xyz-origin)@axis-(at-origin@axis) for axis,at in planes]).T
    if snap_distance:
        # An almost coincident original vertex must not spawn a new sliver that
        # collapses when the game exporter writes float32 positions or UVs.
        fields[np.abs(fields)<=snap_distance]=0.
    local=fields[mesh.triangles[faces]]
    crosses=((local.min(1)<-1e-10)&(local.max(1)>1e-10)).any(1)&affected
    splits={}
    for row in np.flatnonzero(crosses):
        polys=[IDENTITY]
        for field in local[row].T:
            polys=[piece for poly in polys for piece in cut_polygon(poly,field)]
        cells=np.array([[p[0],p[i],p[i+1]] for p in polys for i in range(1,len(p)-1)])
        area=np.linalg.det(cells)
        cells=cells[area>2e-13]
        require(abs(np.linalg.det(cells).sum()-1)<1e-9,"Intrinsic cell partition lost original area")
        splits[row]=cells
    counts=np.ones(len(faces),int)
    for row,cells in splits.items():counts[row]=len(cells)
    starts=np.cumsum(counts)-counts
    if not splits:return faces.copy(),np.empty(0,"<u4"),np.empty((0,3,3))
    rows=np.concatenate([starts[i]+np.arange(len(c)) for i,c in splits.items()])
    return np.repeat(faces,counts),rows.astype("<u4"),np.concatenate(list(splits.values()))


def indexed_cells(mesh,faces,rows,weights):
    """Identify cut vertices by native edge identity and fraction, or by native face and weights."""
    triangles=mesh.triangles[faces].astype(np.int64)
    points=[];known={};edge_points={}
    for row,cell in zip(rows,weights):
        f=int(faces[row]);src=mesh.triangles[f]
        for corner,w in enumerate(cell):
            nonzero=np.flatnonzero(w>1e-11)
            if len(nonzero)==1:
                triangles[row,corner]=src[nonzero[0]];continue
            if len(nonzero)==2:
                opposite=int(np.argmin(w));side=(opposite+1)%3;edge=int(mesh.edge_ids[f,side])
                higher=nonzero[np.argmax(src[nonzero])]
                t=round(float(w[higher]),12)
                key=("edge",edge,t)
            else:
                key=("face",f,round(float(w[0]),12),round(float(w[1]),12))
            if key not in known:
                index=len(mesh.xyz)+len(points);known[key]=index
                points.append(w@mesh.xyz[src])
                if key[0]=="edge":edge_points.setdefault(edge,[]).append((t,index))
            triangles[row,corner]=known[key]
    xyz=np.vstack((mesh.xyz,np.asarray(points).reshape(-1,3))) if points else mesh.xyz
    return xyz,triangles,edge_points
