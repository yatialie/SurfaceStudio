import base64
import json
from io import BytesIO
from pathlib import Path
from threading import Event
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from surface import asset
from surface.agent import Session
from surface.export import export_model
from surface.language import execute
from surface.material import png
from surface.material_fields import AmbientField,GeometryFields
from surface.model import SurfaceError,triangle_mesh
from surface.texture_jobs import generate
from surface.texture_set import export_set,replay_set
from surface.texture_source import build_source,TextureTile
from surface.weathering import bake_stack,layer,verify_stack
from tests.test_props import board


def clean():
    code="""surface 5
record shell = label_region(part_region(model,"component",[0]),"housing","solid sheet")
record face = facing_region(model,shell,[0,1,0],1,15)
record uv = texel_atlas(model,256,3)
let green = finish_recipe("enamel","coating","#214e4a",0.4,"smooth",1,0,[1,0,0])
record factory = bake_finishes("uv",null,null,[green],"enamel",[],null,[0,1,0],[0,0,1],0.5,model)
"""
    return execute(code,board())[0]


class MaterialStackTests(unittest.TestCase):
    def test_finite_radius_ray_field(self):
        x=np.array([[-25,0,-25],[-25,0,25],[25,0,-25],[25,0,25]],float)
        m=triangle_mesh(np.vstack((x,x+[0,2,0])),[[0,1,2],[2,1,3],[4,5,6],[6,5,7]],unit="mm")
        geom=GeometryFields(m,[0,1,0],[0,0,1]);f=np.array([0,2]);w=np.tile([.2,.4,.4],(2,1))
        nearby=AmbientField(geom,12,10,48).sample(f,w)
        self.assertLess(nearby[0],.22);self.assertGreater(nearby[1],.98)
        self.assertTrue(np.allclose(AmbientField(geom,1,10,24).sample(f,w),1))

    def test_layer_order_channels_and_portable_sources(self):
        m=clean();pattern=np.tile(np.arange(32,dtype=np.uint8)*8,(32,1))
        raw=png(Image.fromarray(pattern));v=build_source({"coverage":raw},15.,{"origin":"fixture"})
        m.records["grunge"]={"source":"fixture","value":v}
        code="""surface 5
record deposit = material_layer({"effect":"mineral","targets":["face"],"distribution":"surface","source":"grunge","color":"#d5cbb4","opacity":0.9,"coverage":0.8,"period":15,"radius":3,"roughness":0.85,"metallic":0,"relief":0.12,"seed":12})
record glaze = material_layer({"effect":"oil","targets":["shell"],"distribution":"surface","mask_from":"deposit","color":"#453222","opacity":0.6,"coverage":0.7,"period":9,"radius":3,"roughness":0.16,"metallic":-1,"relief":0.01,"seed":4})
record used = material_stack("factory",["deposit","glaze"],10,12,16,model)
"""
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"project.surfasset";m,_=execute(code,m);p=m.records["used"]["value"]
            self.assertTrue(verify_stack(m,p)["passed"]);asset.save(m,f);s=asset.load(f)
            self.assertEqual(s.format_version,6);self.assertEqual(s.records["grunge"]["value"]["maps"]["coverage"],raw)
            p=s.records["used"]["value"];original=s.records["factory"]["value"]["albedo"]
            self.assertNotEqual(original,p["albedo"])
            a=np.asarray(Image.open(BytesIO(p["layerMasks"]["deposit"])))
            b=np.asarray(Image.open(BytesIO(p["layerMasks"]["glaze"])))
            self.assertTrue(np.all(b<=a+np.zeros_like(a,dtype=int)+1))
            self.assertEqual(p["reliefRangeMm"][0],-p["reliefRangeMm"][1])
            z=Path(d)/"maps.zip";export_set(s,"used",z)
            with ZipFile(z) as pack:
                self.assertIsNone(pack.testzip());self.assertEqual(pack.read("ORM.png"),p["metalRough"])
                self.assertIn("masks/01-deposit.png",pack.namelist())
                self.assertIn("recipe.surf",pack.namelist())
            rebuilt=clean();self.assertTrue(replay_set(rebuilt,z)["matched"])
            self.assertEqual(rebuilt.records["used"]["value"]["normal"],p["normal"])
            export_model(s,Path(d)/"p.glb",paint_name="used")
            with self.assertRaises(SurfaceError):bake_stack(s,s.records,"factory",["glaze","deposit"],0,12,16)
            s.records["deposit"]["value"]={**s.records["deposit"]["value"],"enabled":False}
            with self.assertRaises(SurfaceError):export_set(s,"used",z)
            clean_again=bake_stack(s,s.records,"factory",["deposit","glaze"],0,12,16)
            self.assertEqual(clean_again["skippedLayers"],["deposit","glaze"]);self.assertFalse(clean_again["layerMasks"])
            self.assertEqual(s.records["factory"]["value"]["albedo"],original)

    def test_image_job_capture_retry_and_no_regeneration(self):
        rgb=png(Image.new("RGB",(32,32),"#8a887d"));calls=[]
        def provider(body):
            calls.append(body)
            return {"output":[{"type":"image_generation_call","result":base64.b64encode(rgb).decode(),"revised_prompt":"neutral steel"}]}
        with tempfile.TemporaryDirectory() as d:
            s=Session.create(clean(),Path(d)/"session","Material source test")
            event=s.call("generate_texture_source",{"name":"steel","role":"albedo","brief":"neutral worn steel","width_mm":40})
            job=event["result"]["job"]
            def fail(_):raise ValueError("no bitmap available")
            with self.assertRaises(ValueError):generate(s,job,"responses","test",Event(),fail)
            self.assertEqual(s.header()["textureJobs"][job]["status"],"failed")
            r=generate(s,job,"responses","test",Event(),provider);self.assertEqual(r["status"],"ready")
            generate(s,job,"responses","test",Event(),provider);self.assertEqual(len(calls),1)
            self.assertEqual(calls[0]["tool_choice"],{"type":"image_generation"})

    def test_sources_and_nonlocal_masks_fail_clearly(self):
        with self.assertRaises(SurfaceError):build_source({"coverage":png(Image.new("RGB",(16,16)))},20,{},"alpha")
        with self.assertRaises(SurfaceError):
            layer("chip",["x"],"beneath",[],None,"#888888",1,.3,10,3,.4,1,-.1,5)

    def test_aligned_normal_roughness_and_occlusion_sources(self):
        im=lambda mode,c:png(Image.new(mode,(24,24),c))
        src=build_source({"albedo":im("RGB","#708080"),"roughness":im("L",211),"metallic":im("L",255),
                          "occlusion":im("L",104),"normal":im("RGB",(197,128,235))},20,{"origin":"test"})
        tile=TextureTile(src);n=np.tile([0.,0.,1.],(2,1));q=np.array([[5.,5.,0.],[25.,5.,0.]])
        normal=tile.sample(q,n,20,0,["normal"])["normal"]
        self.assertGreater(normal[0,0],.3);self.assertLess(normal[1,0],-.3)
        m=clean();m.records["source"]={"source":"test","value":src}
        v=layer("finish",["shell"],"surface",[],"source","#aaaaaa",1,1,20,2,.4,-1,0,1)
        m.records["finish"]={"source":"test","value":v};p=bake_stack(m,m.records,"factory",["finish"],0,8,12)
        self.assertTrue(p["mapOcclusion"])
        mr=np.asarray(Image.open(BytesIO(p["metalRough"])))
        self.assertTrue(np.any(np.all(mr==[104,211,255],axis=2)))
        self.assertNotEqual(p["normal"],m.records["factory"]["value"]["normal"])

    def test_new_weathering_references_preserve_the_clean_assembly(self):
        with tempfile.TemporaryDirectory() as temp:
            s=Session.create(clean(),Path(temp)/"session","Wear only")
            s.call("plan_prop_output",{"product":"weathered"})
            e=s.call("run_surface",{"source":'surface 5\nrecord support = label_region(part_region(model,"component",[0]),"anchor","wear location")'})
            self.assertTrue(e["ok"]);m=s.load_mesh(s.header());self.assertFalse(m.records["support"]["value"]["exportNode"])
            e=s.call("bind_prop_part",{"name":"explicit","role":"part","basis":"component","ids":[0],"evidence":"separate object requested","export_node":True})
            self.assertTrue(e["ok"]);self.assertTrue(s.load_mesh(s.header()).records["explicit"]["value"]["exportNode"])
