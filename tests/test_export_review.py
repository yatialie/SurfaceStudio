import base64
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from PIL import Image

from surface import asset
from surface.agent import Session
from surface.agent_cli import stdio
from surface.export import ExportCheckError, export_model, inspect_export
from surface.material import png
from surface.material_preview import render
from surface.model import SurfaceError, triangle_mesh
from surface.reference_compare import comparison


class ExportReviewTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder=Path(temp.name)
        self.square=triangle_mesh([[-1,-.7,0],[1,-.7,0],[1,.7,0],[-1,.7,0]],[[0,1,2],[0,2,3]],unit="m")
        self.front=(0,0,1)
        self.up=(0,1,0)

    def material(self):
        path=Path(__file__).resolve().parents[1]/"examples"/"Desk-PBR-030.surfasset"
        return asset.load(path),"walnut_desk_pbr"

    def test_model_export_preflight_and_embedded_tangents(self):
        mesh,paint=self.material()
        check=inspect_export(mesh,paint_name=paint)
        self.assertTrue(check["passed"],check)
        self.assertEqual(check["lightingData"]["tangents"],"MikkTSpace")
        path=self.folder/"desk.glb"
        result=export_model(mesh,path,paint_name=paint)
        self.assertEqual(result["preflight"],check)
        data=path.read_bytes()
        doc=json.loads(data[20:20+struct.unpack_from("<I",data,12)[0]])
        self.assertEqual({x["name"] for x in doc["images"]},{"albedo","metalRough","normal"})
        for mesh in doc["meshes"]:
            for primitive in mesh["primitives"]:
                self.assertTrue({"NORMAL","TANGENT"}<=primitive["attributes"].keys())

    def test_bad_map_blocks_replacing_an_existing_export(self):
        mesh,paint=self.material()
        record=mesh.records[paint]
        changed=replace(mesh,records={**mesh.records,paint:{**record,"value":{**record["value"],"albedo":b"bad PNG"}}})
        check=inspect_export(changed,paint_name=paint)
        self.assertFalse(check["passed"])
        self.assertIn("texture-invalid",[item["code"] for item in check["issues"]])
        path=self.folder/"desk.glb"
        path.write_bytes(b"previous")
        with self.assertRaises(ExportCheckError):
            export_model(changed,path,paint_name=paint)
        self.assertEqual(path.read_bytes(),b"previous")

    def test_empty_authored_normals_can_still_export(self):
        mesh,paint=self.material()
        data={**mesh.data,"corner_normal":np.full_like(mesh.data["corner_normal"],-1)}
        mesh=replace(mesh,data=data)
        path=self.folder/"repaired.glb"
        report=export_model(mesh,path,paint_name=paint)["preflight"]
        self.assertTrue(report["passed"],report)
        self.assertGreater(report["lightingData"]["generatedNormalCorners"],0)
        self.assertIn("normals-generated",[entry["code"] for entry in report["issues"]])
        self.assertEqual(path.read_bytes()[:4],b"glTF")

    def test_reference_metrics_match_identity_pose_and_check_pan(self):
        source=png(render(self.square,None,self.front,self.up,192,"clay",alpha=True))
        options=dict(eye=self.front,up=self.up,size=192,layout="silhouette")
        img,report=comparison(self.square,source,**options)
        self.assertEqual(img.size,(192,192))
        self.assertEqual(report["silhouette"]["intersectionOverUnion"],1.)
        _,moved=comparison(self.square,source,**options,offset=(.21,0),projection="perspective")
        self.assertLess(moved["silhouette"]["intersectionOverUnion"],.84)
        self.assertTrue(moved["modelClippedAtCanvas"])
        opaque=png(Image.new("RGB",(192,100),"white"))
        with self.assertRaisesRegex(SurfaceError,"transparent reference"):
            comparison(self.square,opaque,**options)
        options["layout"]="overlay"
        _,photo=comparison(self.square,opaque,**options)
        self.assertNotIn("silhouette",photo)

    def test_agent_comparison_is_repeatable_with_pixels_in_mcp(self):
        session=Session.create(self.square,self.folder/"session","Compare my reference")
        raw=png(render(self.square,None,self.front,self.up,192,"clay",alpha=True))
        art=session.add_image_bytes(raw,"front photo","test")
        args={"reference":art["art"],"eye":list(self.front),"up":list(self.up),"size":192}
        first=session.call("compare_reference",args,request_id="same")
        self.assertTrue(first["ok"],first)
        self.assertEqual(first,session.call("compare_reference",args,request_id="same"))
        self.assertEqual(session.header()["revision"],0)
        payload={"jsonrpc":"2.0","id":1,"method":"tools/call",
                 "params":{"name":"compare_reference","arguments":{**args,"revision":0,"layout":"overlay",
                            "projection":"perspective","eye":[1,.3,2],"opacity":.40}}}
        output=StringIO()
        stdio(session,StringIO(json.dumps(payload)+"\n"),output)
        response=json.loads(output.getvalue())["result"]
        self.assertFalse(response["isError"],response)
        self.assertEqual(response["content"][1]["type"],"image")
        self.assertTrue(base64.b64decode(response["content"][1]["data"]).startswith(b"\x89PNG"))
        self.assertNotEqual(first["result"]["sha256"],session.header()["lastReferenceComparison"]["sha256"])
        checks=session.call("check_model_export",{})
        self.assertTrue(checks["result"]["passed"])
        self.assertEqual(session.header()["revision"],0)
