"""Static glTF/VRM test fixture reader. Preparation uses positions and indices only."""
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class RigMesh:
    def __init__(self, path):
        raw=Path(path).read_bytes()
        assert raw[:4]==b"glTF" and struct.unpack_from("<I",raw,4)[0]==2
        end=20+struct.unpack_from("<I",raw,12)[0]
        self.doc=json.loads(raw[20:end]);self.binary=memoryview(raw)[end+8:]
        self.nodes=self.doc["nodes"]
        self.world={}
        def visit(idx,parent):
            node=self.nodes[idx]
            if "matrix" in node:local=np.array(node["matrix"],float).reshape(4,4).T
            else:
                local=np.eye(4)
                local[:3,:3]=Rotation.from_quat(node.get("rotation",[0,0,0,1])).as_matrix()@np.diag(node.get("scale",[1,1,1]))
                local[:3,3]=node.get("translation",[0,0,0])
            self.world[idx]=parent@local
            for child in node.get("children",[]):visit(child,self.world[idx])
        for root in self.doc["scenes"][self.doc.get("scene",0)]["nodes"]:visit(root,np.eye(4))

    def accessor(self,idx):
        a=self.doc["accessors"][idx]
        dt=np.dtype({5120:"i1",5121:"u1",5122:"<i2",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]])
        dim={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4,"MAT4":16}[a["type"]]
        assert "sparse" not in a
        b=self.doc["bufferViews"][a["bufferView"]]
        assert b.get("buffer",0)==0
        data=np.ndarray((a["count"],dim),dt,self.binary,b.get("byteOffset",0)+a.get("byteOffset",0),
                        (b.get("byteStride",dim*dt.itemsize),dt.itemsize))
        if a.get("normalized"):
            data=np.maximum(data.astype(float)/np.iinfo(dt).max,-1)
        return data

    def blocks(self):
        """Return referenced geometry; coincident positions in different accessors stay distinct."""
        positions=[];faces=[];info=[];seen={};offset=0
        for node_id,matrix in self.world.items():
            node=self.nodes[node_id]
            if "mesh" not in node:continue
            for prim in self.doc["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode",4)!=4:continue
                attrs=prim["attributes"];key=(node_id,attrs["POSITION"])
                if key not in seen:
                    p=self.accessor(attrs["POSITION"]).astype(float)
                    xyz=p@matrix[:3,:3].T+matrix[:3,3]
                    seen[key]=offset
                    info.append((node_id,attrs,offset,len(p)))
                    positions.append(xyz);offset+=len(p)
                tri=(self.accessor(prim["indices"]).ravel() if "indices" in prim
                     else np.arange(self.doc["accessors"][attrs["POSITION"]]["count"])).reshape(-1,3).astype(int)
                if np.linalg.det(matrix[:3,:3])<0:tri=tri[:,[0,2,1]]
                faces.append(tri+seen[key])
        return np.vstack(positions),np.vstack(faces),info

    def skin_reference(self,groups):
        """Independent scoring/calibration. groups maps selected joint IDs to small semantic categories."""
        xyz,tri,info=self.blocks()
        n=max(groups.values())+2
        weights=np.zeros((len(xyz),n))
        bone_positions={}
        influence_mass={}
        for idx,attrs,start,count in info:
            node=self.nodes[idx];world=self.world[idx]
            if "skin" not in node:
                weights[start:start+count,groups.get(idx,n-1)]=1
                continue
            skin=self.doc["skins"][node["skin"]];joints=np.array(skin["joints"])
            if "inverseBindMatrices" in skin:
                ib=self.accessor(skin["inverseBindMatrices"]).astype(float).reshape(-1,4,4).transpose(0,2,1)
                positions=(world@np.linalg.inv(ib))[:,:3,3]
            else:positions=np.array([self.world[int(j)][:3,3] for j in joints])
            mass=np.zeros(len(joints))
            lut=np.array([groups.get(int(j),n-1) for j in joints])
            for set_id in (0,1):
                if f"JOINTS_{set_id}" not in attrs:continue
                indices=self.accessor(attrs[f"JOINTS_{set_id}"]).astype(int)
                js=lut[indices]
                ws=self.accessor(attrs[f"WEIGHTS_{set_id}"])
                mass+=np.bincount(indices.ravel(),weights=ws.ravel(),minlength=len(joints))
                np.add.at(weights,(np.arange(start,start+count)[:,None],js),ws)
            for j,p,w in zip(joints,positions,mass):
                j=int(j)
                # VRM skins may include the entire skeleton even for a face/hair-only mesh.
                # Unused inverse binds from that mesh are not reference positions for the arm.
                if j in groups and w>influence_mass.get(j,-1):
                    if w>0 and influence_mass.get(j,0)>0:
                        np.testing.assert_allclose(p,bone_positions[j],atol=.0005)
                    influence_mass[j]=float(w);bone_positions[j]=p
        return xyz,tri,weights,bone_positions

    def descendants(self,idx):
        result={idx}
        for child in self.nodes[idx].get("children",[]):result.update(self.descendants(child))
        return result
