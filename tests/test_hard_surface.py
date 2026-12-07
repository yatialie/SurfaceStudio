from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from surface import asset
from surface.industrial import Finishes,recipe
from surface.language import execute
from surface.model import SurfaceError,triangle_mesh
from surface.panel import panel_print,print_evidence
from surface.prop_geometry import region
from surface.prop_material import atlas_samples
from surface.prop_uv import auto_atlas
from surface.topology import Patch
from tests.test_props import board


class HardSurfaceTests(unittest.TestCase):
    def test_named_finishes_are_physical_and_directional(self):
        specs=[recipe("steel","metal","#afb6bc",.32,"brushed",.6,.04,[1,0,0]),
               recipe("seal","rubber","#211e20",.78,"pebbled",1.1,.09,[0,1,0])]
        palette=Finishes(specs,"steel",[(np.array([1]),"seal")],2,np.eye(3))
        x=np.arange(96)/12
        xyz=np.column_stack((x,x*.4,x*.8));faces=np.arange(96)%2
        color,metal,rough,height=palette.shade(faces,xyz)
        self.assertTrue((metal[::2]==1).all() and (metal[1::2]==0).all())
        self.assertGreater(rough[1::2].min(),rough[::2].max())
        self.assertGreater(np.ptp(height),.005)
        self.assertGreater(color[::2].mean(),color[1::2].mean()+100)
        with self.assertRaises(SurfaceError):Finishes(specs,"wood",[],2,np.eye(3))

    def test_rectangular_print_rejects_occlusion_and_overhang(self):
        original=board();n=len(original.xyz)
        # Small opaque plate directly in front of the requested footprint.
        points=np.vstack((original.xyz,[[-2,23,-2],[2,23,-2],[0,23,2]]))
        m=triangle_mesh(points,np.vstack((original.triangles,[n,n+1,n+2])),unit="mm")
        p=Patch(m);r=region(p,"component",[0])
        with self.assertRaises(SurfaceError):panel_print(p,r,[0,1,0],[0,0,-1],[.5,.5],16,12)
        with self.assertRaises(SurfaceError):panel_print(p,r,[0,1,0],[0,0,-1],[.96,.5],24,12)
        result=panel_print(p,r,[0,1,0],[0,0,-1],[.25,.55],12,8)
        self.assertAlmostEqual(result["visibleAreaMm2"],96)

    def test_phased_islands_retain_samples_in_float32(self):
        vertex=[];indices=[]
        for i,s in enumerate([100,3,.14,.035,.008]):
            start=len(vertex);vertex.extend([[0,i,s],[s,i,s],[0,i,0]]);indices.append([start,start+1,start+2])
        m=triangle_mesh(vertex,indices,unit="mm");a=auto_atlas(Patch(m),128,3)
        self.assertGreater(a["phaseAlignedIslands"],0)
        uv=a["cornerUV"].copy();uv[:,:,1]=1-uv[:,:,1];uv=uv.astype("f4").astype(float);uv[:,:,1]=1-uv[:,:,1]
        observed=set()
        for _,_,rows,_,_ in atlas_samples({**a,"cornerUV":uv}):observed.update(a["island"][rows])
        self.assertEqual(len(observed),len(indices))

    def test_surface_program_print_and_base(self):
        src="""surface 4
record shell = label_region(part_region(model, "component", [0]), "housing", "wide manufactured piece")
record printFrame = panel_print(model, shell, [0,1,0], [0,0,-1], [0.5,0.5], 28, 18)
let budget = sampling_request(printFrame, 192, 1, 2)
record uv = texel_atlas(model, 512, 4, budget)
let green = finish_recipe("enamel","coating","#205955",0.36,"pebbled",0.7,0.03,[1,0,0])
let art = pen_tile([[[0.1,0.3],[0.8,0.3],[0.65,0.75],[0.23,0.75],[0.1,0.3]]],["#e8be76"],[0.12])
record base = bake_finishes("uv",null,null,[green],"enamel",[],null,[0,1,0],[0,0,1],0.45,model)
record printable = bake_finishes("uv","printFrame","shell",[green],"enamel",[],art,[0,1,0],[0,0,1],0.45,model)
"""
        m,_=execute(src,board())
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"piece.surfasset";asset.save(m,f);m=asset.load(f)
        r={k:v["value"] for k,v in m.records.items()}
        self.assertEqual(r["base"]["application"],"base")
        self.assertTrue(print_evidence(m,r["uv"],r["printable"],r["printFrame"])["passed"])
        self.assertEqual(np.asarray(Image.open(BytesIO(r["base"]["metalRough"])))[:,:,2].max(),0)
