import json
import struct
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from surface import asset
from surface.export import bake_chart, export_model
from surface.importers import read_obj
from surface.language import chart, execute
from surface.model import SurfaceError
from surface.topology import Patch
from surface.wrap import Wrap, spiral
from tests.controls import sleeves


class ExportTests(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)

    def test_binary_record_and_compatibility(self):
        mesh=sleeves(((10,False),))
        first=self.root/"original.surfasset"
        asset.save(mesh,first)
        self.assertEqual(asset.load(first).format_version,1)
        execute('surface 1\nlet w=auto_spiral(model,[0,0,1],[1,0,0],1)\nrecord atlas=chart(w)',mesh)
        p=self.root/"saved.surfasset"
        asset.save(mesh,p)
        m=asset.load(p)
        self.assertEqual(m.format_version,2)
        for col,data in mesh.records["atlas"]["value"].items():
            np.testing.assert_array_equal(data,m.records["atlas"]["value"][col])
        _,out=execute('surface 1\nemit count(saved("atlas").faces)\nemit saved("atlas").faces[0]',m)
        self.assertEqual(out,[len(mesh.triangles),0])
        with ZipFile(p) as z:
            entries={name:z.read(name) for name in z.namelist()}
        manifest=json.loads(entries["manifest.json"])
        self.assertNotIn("value",manifest["records"]["atlas"])
        key=manifest["records"]["atlas"]["chart"]["cornerUV"]["path"]
        b=bytearray(entries[key]); b[0]^=1; entries[key]=bytes(b)
        with ZipFile(p,"w") as z:
            for k,b in entries.items(): z.writestr(k,b)
        with self.assertRaisesRegex(SurfaceError,"Corrupt chart"):
            asset.load(p)

    def test_refined_band_conforms_to_neighbour_faces(self):
        m=sleeves(((21,False),),n=12,rows=3)
        patch=Patch(m,np.arange(24,48))
        w=spiral(patch,12,30,1)
        self.assertEqual(w.status,"ok",w.info)
        self.assertEqual(w.info["chartSubdivision"],1)
        m.records["band"]={"source":"surface 1","value":chart(w)}
        full=bake_chart(m,"band")
        self.assertTrue(Patch(full).report["annulus"],Patch(full).report)
        self.assertEqual(Patch(full).report["boundaryEdges"],24)
        local=bake_chart(m,"band",True)
        self.assertTrue(Patch(local).report["annulus"])
        self.assertEqual(len(local.triangles),144)
        ix=local.data["corner_uv"][local.data["triangle_corners"]]
        uv=local.data["texcoords"][ix]
        a,b=(uv[:,1:]-uv[:,:1]).transpose(1,0,2)
        self.assertAlmostEqual(float(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()/2),1)

    def test_glb_preserves_loose_points_lines_and_scale(self):
        obj=self.root/"wire.obj"
        obj.write_text("v 0 0 0\nv 1000 0 0\nv 0 1000 0\nl 1 2\np 3\n")
        p=self.root/"wire.glb"
        export_model(read_obj(obj,"mm"),p)
        raw=p.read_bytes()
        self.assertEqual(struct.unpack_from("<I",raw,8)[0],len(raw))
        length=struct.unpack_from("<I",raw,12)[0]
        doc=json.loads(raw[20:20+length])
        prim=doc["meshes"][0]["primitives"]
        self.assertEqual([v["mode"] for v in prim],[1,0])
        self.assertEqual(doc["accessors"][prim[0]["attributes"]["POSITION"]]["max"],[1,0,0])

    def test_indexed_uv_sampling_matches_full_search(self):
        m=asset.load(Path(__file__).resolve().parents[1]/"examples/pleated.surfasset")
        rec=m.records["sleeveUV"]["value"]
        def make():
            return Wrap("ok",{},uv=rec["cornerUV"],faces=rec["faces"],mesh=m,bases=rec["cornerWeightsPattern"])
        indexed=make()
        indexed.at_uv(.2,.3)
        for u,v in [(.45,.6),(.1,.99),(.2,0),(1,1)]:
            direct=make().at_uv(u,v)
            accelerated=indexed.at_uv(u,v)
            self.assertEqual(direct["face"],accelerated["face"])
            np.testing.assert_allclose(direct["weights"],accelerated["weights"],atol=1e-12)
