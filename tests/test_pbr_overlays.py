from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from surface import asset
from surface.agent import Session
from surface.export import export_model
from surface.material import png
from surface.material_sample import decode,encode
from surface.model import triangle_mesh,SurfaceError
from surface.overlay import bitmap_layer,load_package,save_package
from surface.overlay_art import generate
from surface.overlay_cli import bake_records
from surface.texture_set import export_set,replay_set
from surface.texture_source import build_source


def blank(unit="mm"):
    points=np.array([[-40,0,-30],[-40,0,30],[40,0,30],[40,0,-30]],float)/({"mm":1,"cm":10,"m":1000}[unit])
    return triangle_mesh(points,[[0,1,2],[0,2,3]],unit=unit)


def plane(x=0):
    return dict(originMm=[x,0,0],uAxis=[1,0,0],vAxis=[0,0,1],sizeMm=[45,30],depthMm=1.)


def solid_data(height=.6):
    im=Image.new("RGBA",(90,60),(36,80,108,128))
    yy,xx=np.mgrid[:60,:90]
    signed=np.clip((xx-16)/48,0,1)
    return build_source({"albedo":png(im),"coverage":png(Image.new("L",im.size,128)),
        "roughness":png(Image.new("L",im.size,210)), "clearcoat":png(Image.new("L",im.size,0)),
        "height":png(Image.fromarray(np.rint(signed*65535).astype("<u2")))},45,
        {"heightRangeMm":[min(0,height),max(0,height)]})


class BitmapLayers(unittest.TestCase):
    def apply(self,m,src,name="Decal",**kwargs):
        m.records["art"]={"source":"fixture","value":src}
        rec=bitmap_layer(["*"],"art",[plane()],**kwargs)
        bake_records(m,name,None,[("applied",rec)])
        return m.records[name]["value"]

    def test_linear_composition_alpha_once_signed_relief_and_normal(self):
        m=blank();p=self.apply(m,solid_data(-.6))
        mask=np.asarray(Image.open(BytesIO(p["layerMasks"]["applied"])))
        inside=mask==128;self.assertTrue(inside.any())
        a=128/255.
        expected=np.rint(255*encode((1-a)*decode(np.array([173]*3)/255.)+a*decode(np.array([36,80,108])/255.)))
        rgb=np.asarray(Image.open(BytesIO(p["albedo"])))
        self.assertLess(abs(rgb[inside]-expected).max(),1.1)
        r=np.asarray(Image.open(BytesIO(p["metalRough"])))[:,:,1]
        self.assertEqual(np.median(r[inside]),round(140*(1-a)+210*a))
        h=np.asarray(Image.open(BytesIO(p["totalRelief"])),float)/65535*np.ptp(p["totalReliefRangeMm"])+p["totalReliefRangeMm"][0]
        self.assertAlmostEqual(h.min(),-.6*a,places=4)
        normal=np.asarray(Image.open(BytesIO(p["normal"])))
        self.assertGreater(np.count_nonzero(np.abs(normal[inside,:2].astype(float)-128)>.5),10)
        no=self.apply(m,solid_data(-.6),height_gain=0.)
        self.assertTrue(np.all(np.asarray(Image.open(BytesIO(no["normal"])))==[128,128,255]))
        self.assertEqual(p["albedo"],no["albedo"])

    def test_package_roundtrip_unit_invariance_and_will_not_commit_missed_layers(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)
            src=generate("tea",45,30,128,92);save_package(src,f/"tea.surfoverlay")
            m=blank();p=self.apply(m,load_package(f/"tea.surfoverlay"))
            other=blank("cm");q=self.apply(other,src)
            self.assertEqual(p["albedo"],q["albedo"])
            prior=m.records
            with self.assertRaises(SurfaceError):
                bake_records(m,"Miss",p["basePaint"],[("misplaced",bitmap_layer(["*"],"art",[plane(800)]))])
            self.assertIs(m.records,prior)
            m.meta=dict(m.meta,previewPaint="Decal")
            asset.save(m,f/"ready.surfasset");m=asset.load(f/"ready.surfasset");self.assertEqual(m.format_version,9)
            export_set(m,"Decal",f/"PBR.zip")
            with ZipFile(f/"PBR.zip") as z:
                self.assertTrue({"TotalHeight16.png","Relief16.png","NormalGL.png","NormalDX.png","Clearcoat.png"}<=set(z.namelist()))
            m.records.pop("Decal");m.meta.pop("previewPaint")
            self.assertTrue(replay_set(m,f/"PBR.zip")["matched"])
            self.assertEqual(m.records["Decal"]["value"]["totalRelief"],p["totalRelief"])
            self.assertTrue(export_model(m,f/"decal.glb",paint_name="Decal")["preflight"]["passed"])

    def test_order_projection_and_source_validation(self):
        m=blank();self.apply(m,solid_data())
        base=m.records["Decal"]["value"]["basePaint"]
        m.records["blue"]={"source":"test","value":build_source({"albedo":png(Image.new("RGB",(32,32),(11,24,158)))},45,"test")}
        blue=bitmap_layer(["*"],"blue",[plane()],opacity=.7)
        first=m.records["applied"]["value"]
        bake_records(m,"Ordered",base,[("light",first),("dark",blue)])
        before=m.records["Ordered"]["value"]
        bake_records(m,"Ordered",base,[("dark",blue),("light",first)])
        after=m.records["Ordered"]["value"]
        self.assertNotEqual(before["albedo"],after["albedo"])
        self.assertEqual(before["totalRelief"],after["totalRelief"])
        with self.assertRaises(SurfaceError):bitmap_layer(["*"],"blue",[dict(plane(),uAxis=[0,0,1])])

    def test_agent_generates_real_channels_and_places_layer(self):
        with tempfile.TemporaryDirectory() as td:
            session=Session.create(blank(),Path(td)/"session","paint a material overlay")
            for tool,args in (("generate_pbr_overlay",{"name":"Scratch","kind":"scratch","size_mm":[45,30],"pixels":96}),
                              ("place_pbr_overlay",{"name":"Lines","source":"Scratch","targets":["*"],"placements":[plane()]})):
                event=session.call(tool,args,"test")
                self.assertTrue(event["ok"],event)
            self.assertIn("height",session.mesh.records["Scratch"]["value"]["maps"])

    def test_editing_a_second_stack_does_not_invalidate_the_first(self):
        m=blank();first=self.apply(m,solid_data())
        weaker=bitmap_layer(["*"],"art",[plane()],opacity=.3)
        bake_records(m,"Alternate",first["basePaint"],[("applied",weaker)])
        self.assertNotEqual(m.records["Alternate"]["value"]["stackLayers"],first["stackLayers"])
        with tempfile.TemporaryDirectory() as td:
            self.assertTrue(export_model(m,Path(td)/"first.glb",paint_name="Decal")["preflight"]["passed"])
