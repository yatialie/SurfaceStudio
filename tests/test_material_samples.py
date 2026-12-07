from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from surface import asset
from surface.agent import Session
from surface.agent_cli import stdio
from surface.export import export_model
from surface.material import png
from surface.material_sample import FULL, channels, create, load_package, save_package, tune
from surface.model import SurfaceError, triangle_mesh
from surface.prop_material import atlas_samples
from surface.sample_bake import bake
from surface.texture_set import export_set, replay_set


def wall(unit="mm"):
    points=np.array([[0,0,0],[1000,0,0],[1000,800,0],[0,800,0]],float)
    points /= {"mm":1,"cm":10,"m":1000}[unit]
    return triangle_mesh(points,[[0,1,2],[0,2,3]],unit=unit)


def swatch():
    im=Image.new("RGB",(80,64),(87,124,102))
    draw=ImageDraw.Draw(im)
    draw.rectangle((23,21,39,40),fill=(175,145,105))
    draw.rectangle((48,0,55,63),fill=(27,34,28))
    zones=[{"role":"wear","points":[[.275,.30],[.51,.30],[.51,.66],[.275,.66]]},
           {"role":"shadow","points":[[.59,0],[.71,0],[.71,1],[.59,1]]}]
    raw=png(im)
    return raw, create(raw,FULL,[160,128],"painted_wall",zones=zones,params={"wear_roughness":.85,"wear_metallic":.78})


def record(mesh,name,value):
    mesh.records[name]={"source":"test material sample","value":value}


class SampleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)

    def test_rectification_donors_and_coupled_physical_channels(self):
        raw,s=swatch()
        clean,marked=channels(s)
        self.assertTrue(np.allclose(clean[32,30,:3],clean[32,59,:3],atol=.008))
        self.assertTrue(np.allclose(marked[32,51,:3],marked[32,59,:3],atol=.008))
        self.assertGreater(marked[32,30,0]-clean[32,30,0],.25)
        self.assertAlmostEqual(float(marked[32,30,3]),.85,places=3)
        self.assertAlmostEqual(float(marked[32,30,4]),.78,places=3)
        self.assertGreater(abs(marked[:,:,5:]).max(),.005)
        self.assertTrue(np.allclose(channels(tune(s,{"wear_amount":0}))[1],clean,atol=1e-6))
        q=[[.1,.08],[.9,.17],[.82,.94],[.14,.84]]
        patch=create(raw,q,[200,100],"plaster")
        self.assertAlmostEqual(patch["size"][0]/patch["size"][1],2,delta=.04)
        for invalid in (q[::-1],q[:3],[[0,0],[1,0],[0,1],[1,1]]):
            with self.assertRaises(SurfaceError):create(raw,invalid,[100,100],"plaster")
        with self.assertRaises(SurfaceError):
            create(raw,FULL,[100,100],"plaster",zones=[{"role":"highlight","points":FULL}])

    def test_portable_corruption_and_measured_inputs(self):
        raw,s=swatch()
        p=self.path/"sample.surfsample"
        save_package(s,p)
        self.assertEqual(load_package(p)["digest"],s["digest"])
        with ZipFile(p) as z:data={n:z.read(n) for n in z.namelist()}
        doc=json.loads(data["sample.json"]);doc["sizeMm"]=[1.,1.]
        with ZipFile(p,"w") as z:
            for k,v in data.items():z.writestr(k,json.dumps(doc) if k=="sample.json" else v)
        with self.assertRaises(SurfaceError):load_package(p)
        values=np.linspace(0,65535,80,dtype="<u2")[None,:].repeat(64,0)
        material=create(raw,FULL,[80,64],"custom",maps={"roughness":png(Image.fromarray(values))})
        a=channels(material)[0][32,:,3]
        self.assertLess(a[8],.16);self.assertGreater(a[-8],.82)
        b=channels(tune(material,{"roughness":.75}))[0][32,:,3]
        self.assertAlmostEqual(float(b[20]-a[20]),.2,places=2)

    def test_wall_bands_scale_transfer_replay_and_stale_export(self):
        _,green=swatch()
        white=create(png(Image.new("RGB",(32,32),(201,198,192))),FULL,[200,200],"plaster")
        layers=[{"sample":"Plaster"},{"sample":"Dado","height_band_mm":[0,415],"wear_positions":[[.25,.4]]}]
        maps=[]
        for unit in ("mm","cm"):
            m=wall(unit)
            record(m,"Plaster",white);record(m,"Dado",green)
            bake(m,"Wall",layers,resolution=256)
            p=m.records["Wall"]["value"]
            atlas=m.records[p["chart"]]["value"]
            rgb=np.asarray(Image.open(BytesIO(p["albedo"])))
            for yy,xx,rows,u,v in atlas_samples(atlas):
                xyz=np.einsum("ni,nij->nj",np.column_stack((1-u-v,u,v)),m.xyz[m.triangles[atlas["faces"][rows]]])
                if unit=="cm":xyz*=10
                self.assertTrue(np.all(rgb[yy[xyz[:,1]>435],xx[xyz[:,1]>435]]==[201,198,192]))
                lower=(xyz[:,1]<395)&(xyz[:,0]>600)
                self.assertTrue(np.all(rgb[yy[lower],xx[lower],1]>rgb[yy[lower],xx[lower],0]))
            maps.append(p["albedo"])
        self.assertEqual(maps[0],maps[1])
        path=self.path/"wall.surfasset";asset.save(m,path);m=asset.load(path)
        self.assertEqual(m.format_version,7)
        zip_path=self.path/"set.zip"
        export_set(m,"Wall",zip_path)
        fresh=wall("cm")
        self.assertTrue(replay_set(fresh,zip_path)["matched"])
        self.assertEqual(fresh.records["Wall"]["value"]["normal"],p["normal"])
        glb=self.path/"wall.glb"
        export_model(m,glb,paint_name="Wall")
        digest=glb.read_bytes()
        record(m,"Dado",tune(green,{"roughness":.22}))
        with self.assertRaises(SurfaceError):export_model(m,glb,paint_name="Wall")
        self.assertEqual(glb.read_bytes(),digest)
        bake(m,"Wall",layers,resolution=256)
        export_model(m,glb,paint_name="Wall")
        self.assertNotEqual(glb.read_bytes(),digest)

    def test_detail_preserves_substrate_and_empty_band_is_atomic(self):
        raw,s=swatch()
        metal=create(png(Image.new("RGB",(32,32),(100,130,120))),FULL,[80,80],"custom",params={"metallic":.75})
        fine=create(raw,FULL,[100,80],"plaster",params={"detail_mm":.8})
        m=wall()
        record(m,"Metal",metal);record(m,"Fine",fine)
        bake(m,"Original",[{"sample":"Metal"}],resolution=128)
        bake(m,"Textured",[{"sample":"Fine","mode":"detail","strength":.65}],base="Original")
        original=m.records["Original"]["value"];new=m.records["Textured"]["value"]
        before=np.asarray(Image.open(BytesIO(original["metalRough"])))
        after=np.asarray(Image.open(BytesIO(new["metalRough"])))
        self.assertTrue(np.array_equal(before[:,:,2],after[:,:,2]))
        self.assertNotEqual(original["albedo"],new["albedo"])
        self.assertNotEqual(original["normal"],new["normal"])
        table=m.records
        with self.assertRaises(SurfaceError):
            bake(m,"Outside",[{"sample":"Metal","height_band_mm":[900,1000]}],resolution=128)
        self.assertIs(table,m.records)
        with self.assertRaises(SurfaceError):bake(m,"Original",[{"sample":"Metal"}],base="Textured")

    def test_mcp_history_candidate_commit_and_display_metrics(self):
        raw,s=swatch(); session=Session.create(wall(),self.path/"session","test wall materials")
        art=session.add_image_bytes(raw,"wall","fixture")["art"]
        def call(key,args):
            state=session.call(key,args)
            self.assertTrue(state["ok"],state)
            return state["result"]
        call("register_material_sample",dict(name="Wall",reference=art,quad=FULL,size_mm=[160,128],preset="painted_wall"))
        first=call("review_material_sample",{"sample":"Wall","candidates":[.28,.63]})
        current=session.header()["revision"]
        msg={"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"compare_material_capture",
             "arguments":{"sample":"Wall","quad":FULL,"candidate":art}}}
        from io import StringIO
        response=StringIO()
        stdio(session,StringIO(json.dumps(msg)+"\n"),response)
        content=json.loads(response.getvalue())["result"]["content"]
        self.assertEqual(content[1]["type"],"image")
        self.assertEqual(json.loads(content[0]["text"])["regions"]["intact"]["medianColorDeltaE76"],0)
        chosen=call("choose_material_trial",{"sample":"Wall","review":first["review"],"roughness":.28})
        self.assertEqual(chosen["params"]["roughness"],.28)
        self.assertFalse(session.call("choose_material_trial",{"sample":"Wall","review":first["review"],"roughness":.63})["ok"])
        history=call("review_material_sample",{"revision":current,"sample":"Wall","candidates":[.28,.63]})
        self.assertEqual(first["sha256"],history["sha256"])
        result=call("bake_sample_material",{"name":"Finish","resolution":128,"bindings":[{"sample":"Wall"}]})
        self.assertGreater(result["texelsPerBinding"][0],0)
        self.assertTrue(call("check_model_export",{"paint":"Finish"})["passed"])
        call("verify_prop",{"paint":"Finish"})
        self.assertTrue(Path(call("export_texture_set",{"name":"finish","paint":"Finish"})["file"]).exists())


if __name__ == "__main__":
    unittest.main()
