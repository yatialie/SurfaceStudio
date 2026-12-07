import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from surface import asset
from surface.agent import Session
from surface.edge_course import course
from surface.export import bake_chart,export_model
from surface.language import execute
from surface.model import SurfaceError,build_mesh
from surface.prop_geometry import region
from surface.prop_uv import auto_atlas,overlapped
from surface.topology import Patch
from tests.test_props import board


def joint(gap=0):
    vertices=[];polys=[]
    for outline in ([(0,-60),(20,-60),(20,0),(0,0)],[(0,gap),(20,gap),(20,4+gap),(17,7+gap),(0,7+gap)]):
        start=len(vertices);n=len(outline)
        vertices.extend([[x,y,z] for x in (-50,50) for y,z in outline])
        pieces=[list(reversed(range(n))),list(range(n,2*n))]
        for i in range(n):
            j=(i+1)%n;pieces.append([i,j,n+j,n+i])
        polys.extend([np.array(q)+start for q in pieces])
    return build_mesh(vertices,np.r_[0,np.cumsum(list(map(len,polys)))],np.concatenate(polys),unit="mm")


class IntrinsicTests(unittest.TestCase):
    def test_rigid_layout_and_native_coverage(self):
        outputs=[]
        for rot in (np.eye(3),Rotation.from_euler("xyz",[37,-53,28],degrees=True).as_matrix()):
            mesh=board();mesh.data["positions"]=mesh.xyz@rot.T+np.array([53,-26,81])
            p=Patch(mesh);r=region(p,"component",[0]);c=course(p,r,rot[:,1],rot[:,2],.67,8,22,6)
            a=auto_atlas(p,512,4,c,target_size=256,feature_mm=1,min_texels=2);outputs.append(a)
            self.assertTrue(a["sampling"]["budgetMet"]);self.assertFalse(overlapped(a["cornerUV"]))
            self.assertGreater(len(a["faces"]),len(mesh.triangles))
            mesh.records["uv"]={"source":"test","value":a};b=bake_chart(mesh,"uv")
            self.assertEqual(Patch(b).report["boundaryEdges"],0)
            asset.check_prop_columns(a,len(mesh.triangles))
        for key in ("faces","island","refinedRows"):np.testing.assert_array_equal(outputs[0][key],outputs[1][key])
        np.testing.assert_allclose(outputs[0]["cornerUV"],outputs[1]["cornerUV"],atol=1e-8)

    def test_contact_is_full_width_and_does_not_weld(self):
        for gap in (0,.02):
            mesh=joint(gap);p=Patch(mesh);r=region(p,"component",[0,1])
            args=(p,r,[0,1,0],[0,0,1],.68,8,25,6)
            with self.assertRaises(SurfaceError):course(*args)
            if gap:
                with self.assertRaises(SurfaceError):course(*args,contact=True)
            else:
                c=course(*args,contact=True);self.assertEqual(c["contact"]["weldedVertices"],0)
                mesh.records["uv"]={"source":"test","value":auto_atlas(p,256,3,c)}
                self.assertEqual(Patch(bake_chart(mesh,"uv")).parts[0],2)

    def test_capacity_and_incomplete_partition(self):
        m=board();p=Patch(m);c=course(p,region(p,"component",[0]),[0,1,0],[0,0,1],.7,8,25,6)
        a=auto_atlas(p,128,2,c,target_size=64,feature_mm=.01,min_texels=16)
        self.assertFalse(a["sampling"]["budgetMet"])
        a["cornerBarycentric"][0]=a["cornerBarycentric"][0]*.5
        with self.assertRaises(SurfaceError):asset.check_prop_columns(a,len(m.triangles))

    def test_base_delivery_receipt_and_missing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            s=Session.create(board(False),Path(temp)/"session","Make a decorated prop")
            def call(tool,args):
                e=s.call(tool,args);self.assertTrue(e["ok"],e["result"]);return e["result"]
            call("plan_prop_output",{"product":"decorated"})
            call("unwrap_prop",{"name":"uv","resolution":256,"gutter":3})
            call("paint_prop_base",dict(name="base",atlas="uv",wood="#815c42",brass="#ac8a4c",roughness=.45,
                                        layers=[],up=[0,1,0],front=[0,0,1]))
            call("verify_prop",{"paint":"base"})
            end=dict(message="Actual result",status="completed")
            self.assertEqual(call("finish",end)["status"],"delivery_required")
            result=call("export_glb",{"name":"desk","paint":"base"})
            self.assertEqual(result["application"],"base")
            Path(result["file"]).unlink()
            self.assertEqual(call("finish",end)["status"],"delivery_required")
            call("export_glb",{"name":"desk","paint":"base"})
            call("run_surface",{"source":"surface 3\nrecord later_measure = overview(model).faces"})
            self.assertEqual(call("finish",end)["status"],"partial")

    def test_surface_three_recipe_and_backward_read(self):
        code="""surface 3
record top = label_region(part_region(model, "component", [0]), "tabletop", "independent board")
record uv = intrinsic_atlas(model, 256, 3)
record base = bake_base("uv", [], ["#765538","#ae924f"], 0.42, [0,1,0], [0,0,1], model)
record path = edge_course(model, top, [0,1,0], [0,0,1], 0.67, 8, 22, 6)
let need = sampling_request(path, 128, 1, 2)
record detailUV = sampled_atlas(model, 256, 3, need)
let ink = pen_tile([[[0,0.5],[1,0.5]]], ["#eec052"], [0.2])
record finish = decorate_base("detailUV", "path", "top", "base", ink, "#e2b458", 18, model)
"""
        with tempfile.TemporaryDirectory() as temp:
            m,_=execute(code,board());file=Path(temp)/"prop.surfasset";asset.save(m,file)
            saved=asset.load(file);self.assertEqual(saved.format_version,5)
            for name in ("base","finish"):
                export_model(saved,Path(temp)/(name+".glb"),paint_name=name)
            self.assertNotIn("mask",saved.records["base"]["value"])
            self.assertEqual(saved.records["finish"]["value"]["style"]["up"],[0,1,0])
