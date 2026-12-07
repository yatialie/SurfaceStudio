import json
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
from PIL import Image
from surface import asset
from surface.export import export_model
from surface.material import png
from surface.model import SurfaceError
from surface.texture_source import build_source
from surface.timber import bake,record,StockLayout
from surface.timber_seams import inspect,projection
from tests.test_props import board


class TimberTests(unittest.TestCase):
    def test_roundtrip_and_glb_tangent_handedness(self):
        m=board()
        pixels=np.tile(np.arange(80,144,dtype="u1"),(64,1))
        source=build_source({"albedo":png(Image.fromarray(pixels).convert("RGB"))},60,"test")
        m.records["scan"]=record(source,"fixture")
        rail={"axis":[1,0,0],"originMm":[3,2,1]}
        post={"axis":[0,1,0],"originMm":[3,2,1]}
        piece=dict(rail,part="*",sections={"axis":[0,1,0],"cutsMm":[4],"profiles":[post]})
        recipe={"resolution":128,"source":"scan","pieces":[piece]}
        bake(m,recipe,"Timber")
        report=inspect(m,"Timber",levels=[128,32])
        self.assertEqual(projection(m,report,size=96)[0].size,(96,96))
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/"wood.surfasset";asset.save(m,file);m=asset.load(file)
            paint=m.records["Timber"]["value"]
            self.assertEqual(paint["timberRecipe"]["pieces"],[piece])
            for flat in (True,False):
                glb=file.with_suffix(".glb");export_model(m,glb,paint_name="Timber",flat=flat)
                raw=glb.read_bytes();n=struct.unpack_from("<I",raw,12)[0];doc=json.loads(raw[20:20+n]);buf=raw[28+n:]
                for mesh in doc["meshes"]:
                    for primitive in mesh["primitives"]:
                        attrs=primitive["attributes"];self.assertIn("TANGENT",attrs)
                        a=doc["accessors"][attrs["TANGENT"]];v=doc["bufferViews"][a["bufferView"]]
                        t=np.frombuffer(buf,dtype="<f4",count=a["count"]*4,offset=v["byteOffset"]).reshape(-1,4)
                        np.testing.assert_allclose(np.linalg.norm(t[:,:3],axis=1),1,atol=1e-5)
                        self.assertTrue(np.all(np.abs(t[:,3])==1))
            base=paint["timberRecipe"]["base"]
            m.records["scan"]["value"]["widthMm"]=80
            with self.assertRaisesRegex(SurfaceError,"inputs changed"):export_model(m,file.with_suffix(".glb"),paint_name="Timber")
            bake(m,dict(recipe,base=base),"Timber")
        old=m.records
        with self.assertRaises(SurfaceError):bake(m,dict(recipe,pieces=[piece,piece]),"bad")
        self.assertIs(m.records,old)

    def test_agent_can_bake_inspect_and_deliver_timber(self):
        from surface.agent import Session
        m=board()
        src=build_source({"albedo":png(Image.new("RGB",(32,32),(126,88,52)))},32,"agent fixture")
        m.records["Wood"]=record(src,"test")
        with tempfile.TemporaryDirectory() as folder:
            session=Session.create(m,Path(folder)/"session","Bake a timber part")
            def call(tool,args):
                event=session.call(tool,args,"test")
                self.assertTrue(event["ok"],event["result"])
                return event["result"]
            call("bake_solid_timber",{"name":"Timber","resolution":128,"source":"Wood",
                 "pieces":[{"part":"*","axis":[1,0,0],"originMm":[0,5,5]}]})
            self.assertTrue(call("inspect_timber_seams",{"paint":"Timber","mip":32})["summary"])
            call("verify_prop",{"paint":"Timber"})
            call("export_texture_set",{"paint":"Timber","name":"WoodTextures"})
            call("export_glb",{"name":"WoodProp","paint":"Timber"})
            receipt=call("finish",{"status":"completed","message":"Timber exported"})
            self.assertEqual(receipt["status"],"completed")

    def test_planar_cut_is_per_point(self):
        params={"axis":[0,1,0],"originMm":[0,0,0]}
        stock=StockLayout([dict(params,sections={"axis":[1,0,0],"cutsMm":[.25],"profiles":[dict(params,stock="beam")]})])
        pts=np.array([[.249,0,0],[.250,0,0],[.251,0,0]])
        np.testing.assert_equal(stock.resolve(pts,np.array([0,0,0])),[0,1,1])

