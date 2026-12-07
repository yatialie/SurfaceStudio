import copy
import json
from io import BytesIO
from pathlib import Path
import struct
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from surface import asset
from surface.export import export_model
from surface.material import png
from surface.model import SurfaceError
from surface.texture_set import export_set
from surface.texture_source import build_source
from surface.timber import bake
from tests.test_props import board


class LayeredTimber(unittest.TestCase):
    def setUp(self):
        self.mesh=board()
        self.recipe={"resolution":128,"pieces":[{"part":"*","originMm":[-70,-35,-48],"axis":[1,0,0]}],"pbrLayers":{}}
        bake(self.mesh,self.recipe,"PBR")
        self.paint=self.mesh.records["PBR"]["value"]

    def test_layers_are_independent_at_the_exported_pixel_level(self):
        channels={"albedo","metalRough","normal","relief","clearcoat"}
        for section,params,changed in (("color",{"tint":"#845039"},{"albedo"}),
                ("pores",{"depthMm":0},{"normal","relief"}),("surface",{"roughness":.29},{"metalRough"}),
                ("coat",{"amount":0},{"clearcoat"})):
            with self.subTest(layer=section):
                recipe=dict(self.recipe,base=self.paint["timberRecipe"]["base"],pbrLayers={section:params})
                bake(self.mesh,recipe,"variant")
                p=self.mesh.records["variant"]["value"]
                self.assertEqual({k for k in channels if p[k]!=self.paint[k]},changed)
                if section=="coat":
                    self.assertEqual(Image.open(BytesIO(p["clearcoat"])).getchannel("R").getextrema(),(0,0))

    def test_save_import_material_extension_and_exported_pbr_channels(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);file=folder/"wood.surfasset"
            asset.save(self.mesh,file)
            m=asset.load(file)
            self.assertEqual(m.format_version,8)
            for flat in (True,False):
                glb=folder/"wood.glb"
                check=export_model(m,glb,paint_name="PBR",flat=flat)["preflight"]
                self.assertEqual(check["textures"]["clearcoat"],[128,128])
                raw=glb.read_bytes();n=struct.unpack_from("<I",raw,12)[0];doc=json.loads(raw[20:20+n])
                ext=doc["materials"][0]["extensions"]["KHR_materials_clearcoat"]
                self.assertEqual(doc["extensionsUsed"],["KHR_materials_clearcoat"])
                idx=ext["clearcoatTexture"]["index"]
                self.assertEqual(ext["clearcoatRoughnessTexture"]["index"],idx)
                view=doc["bufferViews"][doc["images"][doc["textures"][idx]["source"]]["bufferView"]]
                pos=28+n+view["byteOffset"]
                self.assertEqual(raw[pos:pos+view["byteLength"]],self.paint["clearcoat"])
            export_set(m,"PBR",folder/"wood.zip")
            with ZipFile(folder/"wood.zip") as z:
                packed=Image.open(BytesIO(self.paint["clearcoat"]))
                for file,ch in (("Clearcoat.png","R"),("ClearcoatRoughness.png","G")):
                    self.assertEqual(Image.open(BytesIO(z.read(file))).tobytes(),packed.getchannel(ch).tobytes())

    def test_external_maps_inputs_and_atomic_failure(self):
        m=self.mesh
        def source(value):
            im=png(Image.new("L",(32,32),value))
            return {"source":"test","value":build_source({"height":im,"coverage":im,"roughness":im},40,"test")}
        m.records["data"]=source(51)
        layers={"pores":{"map":"data"},"surface":{"map":"data","roughness":.5},
                "coat":{"coverage":"data","amount":1.,"map":"data","roughness":.5}}
        recipe=dict(self.recipe,base=self.paint["timberRecipe"]["base"],pbrLayers=layers)
        bake(m,recipe,"measured")
        p=m.records["measured"]["value"]
        coat=np.array(Image.open(BytesIO(p["clearcoat"])))
        self.assertEqual(set(np.unique(coat[:,:,:2])),{51})
        mr=np.array(Image.open(BytesIO(p["metalRough"])))
        self.assertEqual(set(np.unique(mr[:,:,1])),{51})
        old=m.records
        broken=copy.deepcopy(recipe);broken["pbrLayers"]["pores"]["map"]="missing"
        with self.assertRaises(SurfaceError):bake(m,broken,"measured")
        self.assertIs(m.records,old)
        m.records["data"]=source(133)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SurfaceError):export_model(m,Path(td)/"wood.glb",paint_name="measured")

    def test_metric_default_and_retry_preserve_neutral_atlas(self):
        m=board()
        recipe={"pieces":self.recipe["pieces"],"precision":{"defaultTier":2,"rates":[800,400,200]}}
        bake(m,recipe,"Default")
        prior=m.records["Default"]["value"]
        self.assertEqual(m.records[prior["chart"]]["value"]["precision"]["rates"],[800,400,200])
        bake(m,recipe,"Default")
        self.assertEqual(prior["albedo"],m.records["Default"]["value"]["albedo"])
        with self.assertRaises(SurfaceError):
            bake(m,dict(recipe,precision={"defaultTier":1}),"Default")
