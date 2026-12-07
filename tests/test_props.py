import tempfile
import unittest
from pathlib import Path

import numpy as np

from surface import asset
from surface.edge_course import course
from surface.export import export_model
from surface.language import execute
from surface.model import SurfaceError, build_mesh
from surface.prop_geometry import facing_region, region, relationship
from surface.prop_uv import auto_atlas, overlapped, signed_double_area
from surface.topology import Patch


def board(bevel=True,split=False):
    ring=[(0,-40),(20,-40),(20,37),(17,40),(0,40)] if bevel else [(0,-40),(20,-40),(20,40),(0,40)]
    n=len(ring);verts=[[x,y,z] for x in (-50,50) for y,z in ring]
    faces=[list(reversed(range(n))),list(range(n,n*2))]
    for i in range(n):
        j=(i+1)%n
        faces.append([i,j,n+j,n+i])
    if split:
        # Keep the shape exactly the same but detach each face topologically.
        verts=[verts[v] for f in faces for v in f]
        offsets=np.r_[0,np.cumsum(list(map(len,faces)))]
        return build_mesh(verts,offsets,np.arange(len(verts)),unit="mm")
    return build_mesh(verts,np.r_[0,np.cumsum(list(map(len,faces)))],np.concatenate(faces),unit="mm")


class PropTests(unittest.TestCase):
    def test_uv_coverage_overlap_and_density(self):
        p=Patch(board());r=region(p,"component",[0])
        c=course(p,r,[0,1,0],[0,0,1],.71,8,23,7)
        a=auto_atlas(p,256,3,c,2.7)
        self.assertTrue(a["detailIslands"]);self.assertFalse(overlapped(a["cornerUV"]))
        self.assertTrue((signed_double_area(a["cornerUV"])>0).all())
        np.testing.assert_array_equal(np.unique(a["faces"]),p.faces)
        self.assertAlmostEqual(c["bevelArcMm"],np.sqrt(18))
        self.assertLess(c["edgeProfileMismatchMm"],1e-7)

    def test_hard_edges_and_detached_faces_refused(self):
        for m in (board(bevel=False),board(split=True)):
            p=Patch(m);r=region(p,"component",list(range(p.parts[0])))
            with self.assertRaises(SurfaceError):course(p,r,[0,1,0],[0,0,1],.62,8,25,5)

    def test_projected_overlap_predicate(self):
        triangle=np.array([[0,0],[2,0],[0,2]],float)
        self.assertTrue(overlapped(np.array([triangle,triangle+.1])))
        self.assertFalse(overlapped(np.array([triangle,[[2,0],[2,2],[0,2]]])))

    def test_gap_witness_and_atomic_invalid_region(self):
        p=Patch(board());r=region(p,"component",[0]);a=facing_region(p,r,[0,1,0],2,16)
        b=facing_region(p,r,[0,-1,0],2,16);gap=relationship(p,a,b)
        np.testing.assert_allclose(gap["surfaceGapInterval"],[20,20],atol=1e-9)
        self.assertEqual(gap["sharedManifoldEdges"],0)
        with tempfile.TemporaryDirectory() as folder:
            dest=Path(folder)/"model.surfasset";asset.save(p.mesh,dest);old=dest.read_bytes()
            p.mesh.records["bad"]={"source":"test","value":{"kind":"surface-region/1","faces":np.array([90000])}}
            with self.assertRaises(SurfaceError):asset.save(p.mesh,dest)
            self.assertEqual(dest.read_bytes(),old)

    def test_surface_program_roundtrip_and_stale_binding(self):
        m=board()
        code="""surface 2
record graph = assembly_index(model)
record top = part_region(model, "component", [0])
record front = facing_region(model, top, [0,0,1], 4, 15)
record path = edge_course(model, top, [0,1,0], [0,0,1], 0.67, 8, 22, 6)
record atlas = unwrap_detail(model, 256, 3, path, 2)
let brush = pen_tile([[[0,0.5],[0.5,0.1],[1,0.5]]], ["#d7aa50"], [0.2])
record material = bake_object("atlas", "path", "top", [["front","wood",[1,0,0]]], brush, ["#795438","#b19047","#d5b45c"], 15, 0.45, model)
emit saved("material").zoneInkTexels
"""
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/"board.surfasset";glb=file.with_suffix(".glb")
            m,out=execute(code,m);self.assertTrue(all(x>0 for x in out[0]))
            asset.save(m,file);reopened=asset.load(file);self.assertEqual(reopened.format_version,4)
            export_model(reopened,glb,paint_name="material");self.assertEqual(glb.read_bytes()[:4],b"glTF")
            reopened.records["front"]["value"]=facing_region(Patch(reopened),reopened.records["top"]["value"],[0,1,0],2,12)
            with self.assertRaises(SurfaceError):export_model(reopened,glb,paint_name="material")
