"""Give semantic face sets one nonduplicated render owner and a movable glTF hierarchy."""
import numpy as np

from .model import require
from .topology import Patch


def assembly(mesh):
    parts={k:r["value"] for k,r in mesh.records.items() if isinstance(r["value"],dict)
           and r["value"].get("kind")=="surface-region/1" and r["value"].get("role") and r["value"].get("exportNode",True)}
    keys=sorted(parts);numbers={k:i+1 for i,k in enumerate(keys)}
    ownership=np.zeros(len(mesh.triangles),int);parent={};center={};radii={}
    for name in sorted(keys,key=lambda k:(-len(parts[k]["faces"]),k)):
        r=parts[name];faces=np.asarray(r["faces"]);require(len(faces),"Empty semantic node")
        previous_owners=np.unique(ownership[faces])
        for previous in previous_owners:
            if previous:
                require(np.isin(faces,parts[keys[previous-1]]["faces"]).all(),
                        f"Overlapping semantic nodes {name} and {keys[previous-1]}; refine selections or export flat")
        ownership[faces]=numbers[name]
        points=mesh.xyz[np.unique(mesh.triangles[faces])]
        center[name]=points.mean(0);radii[name]=np.linalg.norm(points-center[name],axis=1).max()
        if r.get("nodeParent"):
            require(r["nodeParent"] in parts,"Unknown parent of "+name)
            parent[name]=r["nodeParent"]
        elif len(previous_owners)==1 and previous_owners[0]:
            parent[name]=keys[previous_owners[0]-1]
    drawers=[k for k in keys if parts[k]["role"].lower() in ("drawer","drawer_front","drawerfront","抽屉","抽屉前板")]
    handles=[k for k in keys if parts[k]["role"].lower() in ("handle","knob","pull","drawer_handle","把手","拉手")]
    inferred=[]
    from .agent_geometry import nearest_surface
    for name in handles:
        if name in parent or not drawers:continue
        distances=[]
        for other in drawers:
            hit=nearest_surface(Patch(mesh,parts[other]["faces"]),center[name])
            distances.append((np.linalg.norm(np.asarray(hit["xyz"])-center[name]),other))
        distances.sort();d,p=distances[0];rad=radii[name]
        if d<=2.25*rad and (len(distances)==1 or distances[1][0]-d>max(.08*rad,d*.2)):
            parent[name]=p;inferred.append(name)
    for name in keys:
        seen=set();p=name
        while p in parent:
            require(p not in seen,"Cyclic semantic node parent");seen.add(p);p=parent[p]
    # Node zero is a scene root and owns any unidentified source faces.
    nodes=[{"name":"Surface model","role":"root","pivot":np.zeros(3),"parent":None}]
    for name in keys:
        nodes.append({"name":name,"role":parts[name]["role"],"pivot":center[name],
                      "parent":numbers.get(parent.get(name),0),"inferredParent":name in inferred})
    return nodes,ownership
