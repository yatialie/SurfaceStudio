import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
from PIL import Image

from surface import asset
from surface.agent import Session
from surface.agent_cli import stdio
from surface.agent_driver import api_model
from surface.agent_geometry import fit_sphere, trace_band
from surface.model import triangle_mesh
from surface.material import ink_area_by_face
from surface.model import SurfaceError
from surface.topology import Patch
from tests.controls import sleeves


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.mesh=sleeves(((18,False),),n=20,rows=8)
        self.session=Session.create(self.mesh,Path(self.temp.name)/"session","Inspect and paint the surface")
        self.trace={"name":"pathA","component":0,"axis":[0,0,1],"support":[0,60],"limits":[9.4,48.6],
                    "outward":[1,0,0],"turns":1,"evidence":"Synthetic control with known boundaries"}

    def call(self,key,args,request=None):
        e=self.session.call(key,args,"test",request)
        self.assertTrue(e["ok"],e["result"])
        return e["result"]

    def test_continuous_station_path_both_windings(self):
        root=Patch(self.mesh)
        for sign in (1,-1):
            w,r=trace_band(root,[0,0,1],[0,60],[9.4,48.6],[1,0,0],sign)
            self.assertEqual(r["status"],"ok",r)
            a=np.array([s[0]["xyz"] for s in w.curve.segments]+[w.curve.segments[-1][1]["xyz"]])
            np.testing.assert_allclose(a[[0,-1],2],[9.4,48.6],atol=1e-9)
            cx=np.interp(a[:,2],np.linspace(0,60,9),7*np.sin(np.linspace(0,np.pi,9)))
            theta=np.unwrap(np.arctan2(a[:,1]/.82,a[:,0]-cx))
            self.assertAlmostEqual((theta[-1]-theta[0])/(2*np.pi),sign,places=3)
            self.assertLess(r["maxJoinGap"],1e-9)

    def test_guard_and_layer_binding(self):
        self.call("mark_landmark",{"name":"terminal","position":[0,0,50],"component":0,"uncertainty":3,
                                   "evidence":"example uncertain joint"})
        result=self.call("trace_band",{**self.trace,"terminal_landmark":"terminal"})
        self.assertEqual(result["status"],"outside_terminal_envelope")
        self.assertEqual(result["maximumStation"],47)
        self.assertNotIn("pathA_chart",self.session.mesh.records)

    def test_physical_angle_on_twisted_mesh_with_guide(self):
        m=self.mesh;points=m.xyz.copy();z=points[:,2]
        centers=np.interp(z,np.linspace(0,60,9),7*np.sin(np.linspace(0,np.pi,9)))
        angle=z/60*1.3;x=points[:,0]-centers;y=points[:,1]
        points[:,0]=centers+x*np.cos(angle)-y*np.sin(angle)
        points[:,1]=x*np.sin(angle)+y*np.cos(angle)
        patch=Patch(triangle_mesh(points,m.triangles))
        guide=np.c_[7*np.sin(np.linspace(0,np.pi,9)),np.zeros(9),np.linspace(0,60,9)].tolist()
        w,r=trace_band(patch,[0,0,1],[0,63],[10,49],[1,0,0],-1,guide)
        self.assertEqual(r["status"],"ok",r)
        coords=np.array([v["xyz"] for v,_ in w.curve.segments]+[w.curve.segments[-1][1]["xyz"]])
        center=np.interp(coords[:,2],np.linspace(0,60,9),7*np.sin(np.linspace(0,np.pi,9)))
        phase=np.unwrap(np.arctan2(coords[:,1],coords[:,0]-center))
        self.assertAlmostEqual((phase[-1]-phase[0])/(2*np.pi),-1,delta=.02)

    def test_spherical_fit_is_a_measurement(self):
        pole=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float)
        m=triangle_mesh(pole*7+[4,9,-3],[[i,j,k] for i in (0,1) for j in (2,3) for k in (4,5)])
        result=fit_sphere(Patch(m),[1,0,0],[-4,12])
        np.testing.assert_allclose(result["center"],[4,9,-3],atol=1e-10)
        self.assertAlmostEqual(result["radius"],7)

    def test_paint_roundtrip_verify_and_export(self):
        self.assertEqual(self.call("trace_band",self.trace)["status"],"ok")
        brush=self.call("draw_brush",{"name":"ink","width":96,"height":48,"strokes":[
            {"points":[[.04,.5],[.35,.18],[.7,.86],[.96,.46]],"color":"#e4e9eb","width":.13}]})
        params={"name":"silver","art":brush["art"],"winding":"pathA","size":128,"width_fraction":.38,
                "base":"#303350","metal":0,"roughness":.87,"ink_metal":.85,"ink_roughness":.31,"relief":.3}
        self.assertTrue(self.call("paint_surface",params)["inkPixels"]>60)
        self.assertTrue(self.call("verify_paint",{"paint":"silver"})["insideStationLimits"])
        state=self.session.header(); m=asset.load(self.session.snapshot(state["revision"]))
        self.assertEqual(m.format_version,3)
        p=m.records["silver"]["value"]
        self.assertEqual(Image.open(io.BytesIO(p["normal"])).size,(128,128))
        self.assertGreater(ink_area_by_face(m,m.records["pathA_chart"]["value"],m.records["pathA_intent"]["value"],p)[0].sum(),0)
        result=self.call("export_glb",{"name":"demo","paint":"silver"})
        self.assertEqual(Path(result["file"]).read_bytes()[:4],b"glTF")
        self.call("trace_band",{**self.trace,"limits":[10,42]})
        self.assertNotIn("silver",self.session.mesh.records)

    def test_base_material_and_mask_are_distinct(self):
        self.call("run_surface",{"source":"surface 1\nrecord fabric = model"})
        self.call("trace_band",{**self.trace,"support":[6,54],"limits":[15,45]})
        brush=self.call("draw_brush",{"name":"pen","width":32,"height":16,"strokes":[
            {"points":[[0,.5],[1,.5]],"color":"#e6dda8","width":.3}]})
        self.call("paint_surface",{"name":"painted","art":brush["art"],"winding":"pathA","size":96,
                  "width_fraction":.3,"base":"#23223f","base_region":"fabric","metal":0,
                  "roughness":.85,"ink_metal":.7,"ink_roughness":.3})
        out=self.call("export_glb",{"name":"basecloth","paint":"painted"})
        raw=Path(out["file"]).read_bytes()
        doc=json.loads(raw[20:20+int.from_bytes(raw[12:16],"little")])
        self.assertEqual([m["name"] for m in doc["materials"]],["pathA_chart","fabric"])
        self.assertEqual({p["material"] for p in doc["meshes"][0]["primitives"]},{0,1})

    def test_errors_retry_concurrency_and_idempotence(self):
        bad=self.session.call("run_surface",{"source":"surface 1\nrecord bad = 1\nassert false"},"test","bad")
        self.assertFalse(bad["ok"]);self.assertEqual(self.session.header()["revision"],0)
        def change(i):
            return Session(self.session.folder).call("run_surface",{"source":f"surface 1\nrecord n{i} = {i}"},"a",str(i))
        with ThreadPoolExecutor(max_workers=3) as executor:
            result=list(executor.map(change,range(3)))
        self.assertTrue(all(r["ok"] for r in result))
        self.assertEqual(change(0)["step"],result[0]["step"])
        state=self.session.read()
        self.assertEqual(len(state["events"]),4)
        self.assertEqual(set(asset.load(self.session.snapshot(3)).records),{"n0","n1","n2"})
        self.call("finish",{"status":"completed","message":"done"})
        with self.assertRaises(SurfaceError):self.call("inspect_mesh",{})
        self.session.followup("continue");self.assertIn("overview",self.call("inspect_mesh",{}))

    def test_mcp_and_api_function_calls(self):
        msgs=[{"id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}},
              {"method":"notifications/initialized"},{"id":2,"method":"tools/list"},
              {"id":3,"method":"tools/call","params":{"name":"sample_geometry","arguments":{"component":0,"count":4}}}]
        out=io.StringIO()
        stdio(self.session,io.StringIO("\n".join(json.dumps(m) for m in msgs)),out)
        replies=list(map(json.loads,out.getvalue().splitlines()))
        self.assertEqual(len(replies),3)
        self.assertEqual(len(json.loads(replies[2]["result"]["content"][0]["text"])["samples"]),4)
        calls=[]
        def transport(body):
            calls.append(body)
            if len(calls)==1:
                return {"id":"r1","output":[{"type":"function_call","name":"inspect_mesh","arguments":"{}","call_id":"c1"}]}
            self.assertEqual(body["previous_response_id"],"r1")
            self.assertEqual(body["input"][0]["call_id"],"c1")
            return {"id":"r2","output":[{"type":"function_call","name":"finish","call_id":"c2",
                    "arguments":json.dumps({"status":"completed","message":"observed"})}]}
        api_model(self.session,"test",Event(),transport)
        self.assertEqual(self.session.header()["messages"][-1]["text"],"observed")
