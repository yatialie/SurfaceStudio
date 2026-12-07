import tempfile
import unittest
from pathlib import Path

import numpy as np

from surface import asset
from surface.agent import Session
from surface.export import export_model
from surface.model import SurfaceError, triangle_mesh
from surface.precision import calibrated, dimensions, install, measure, propose
from surface.sample_bake import bake
from surface.texture_set import export_set, replay_set
from tests.test_material_samples import swatch


def panels(unit="mm"):
    s = {"mm":100., "cm":10., "m":.1, "source":1.}[unit]
    xyz = np.asarray([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float)
    p = np.vstack([xyz+[i*1.5,0,0] for i in range(3)])*s
    return triangle_mesh(p, np.vstack([np.array([[0,1,2],[0,2,3]])+4*i for i in range(3)]),
                         unit=unit, groups=["front","rest"],group_ids=[0,0,1,1,1,1])


class PhysicalPrecision(unittest.TestCase):
    def test_tiers_across_units_and_geometry_scale(self):
        policy={"groups":{"front":1},"components":{"2":3}}
        for unit in ("mm","cm","m"):
            m=panels(unit)
            chart,r=propose(m,policy)
            self.assertTrue(r["passed"])
            self.assertEqual(sorted(round(row["minPxM"]) for row in r["surfaces"]),[1024,2048,4096])
            self.assertEqual(measure(m,chart,size=chart["resolution"]//2)["passed"],False)
        src=panels("source")
        with self.assertRaises(SurfaceError):
            propose(src)
        cal=calibrated(src,length_mm=100,vertices=[0,1])
        self.assertEqual(dimensions(cal)["extentMm"],[400,100,0])
        self.assertEqual(dimensions(src)["extentMm"],None)
        self.assertEqual(dimensions(calibrated(src,unit="cm"))["extentMm"],[40,10,0])
        with self.assertRaises(SurfaceError):
            calibrated(src,axis="z",length_mm=100)

    def test_nested_scopes_capacity_and_missing_uv(self):
        m=panels()
        value={"kind":"surface-region/1","faces":np.array([4,5],dtype="<u4")}
        m.records["Printed corner"]={"source":"test","value":value}
        p={"defaultTier":3,"components":{"2":2},"regions":{"Printed corner":1},"maxSize":128}
        chart,r=propose(m,p)
        self.assertFalse(r["passed"])
        self.assertEqual(next(row for row in r["surfaces"] if row["surface"]=="Printed corner")["tier"],1)
        with self.assertRaises(SurfaceError):
            install(m,"too small",p)
        self.assertNotIn("too small",m.records)
        r=measure(m,None,size=[1024,512])
        self.assertFalse(r["passed"])
        self.assertEqual(sum(v["missingFaces"] for v in r["surfaces"]),6)
        # Anisotropy: preserving area alone would conceal a compression on the Y axis.
        at,_=propose(m,{"defaultTier":1})
        at["cornerUV"][:,:,1]*=.5
        r=measure(m,at)
        self.assertAlmostEqual(r["surfaces"][0]["minPxM"],2048,places=2)

    def test_budget_is_preserved_by_bake_save_export_and_standalone_replay(self):
        m=panels()
        p={"defaultTier":2,"rates":[512,256,128],"regions":{"Sample face":1}}
        m.records["Sample face"]={"source":"test","value":{"kind":"surface-region/1","faces":np.array([0,1],"<u4")}}
        _,s=swatch()
        m.records["Ink"]={"source":"test","value":s}
        bake(m,"Coating",[{"sample":"Ink"}],precision=p)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            asset.save(m,path/"native.surfasset")
            restored=asset.load(path/"native.surfasset")
            r=export_model(restored,path/"check.glb",paint_name="Coating")
            self.assertTrue(r["preflight"]["physicalDensity"]["passed"])
            bundle=path/"maps.zip"
            export_set(restored,"Coating",bundle)
            self.assertTrue(replay_set(panels(),bundle)["matched"])
            changed=calibrated(restored,axis="x",length_mm=800)
            self.assertIn("Ink",changed.records)
            self.assertIn("Sample face",changed.records)
            self.assertNotIn("Coating",changed.records)
            self.assertEqual(dimensions(restored)["extentMm"],[400,100,0])

    def test_large_wall_uses_optional_8k_without_reducing_density(self):
        m=triangle_mesh([[0,0,0],[6,0,0],[6,1,0],[0,1,0]],[[0,1,2],[0,2,3]],unit="m")
        self.assertFalse(propose(m,{"defaultTier":3})[1]["passed"])
        at,report=propose(m,{"defaultTier":3,"maxSize":8192})
        self.assertTrue(report["passed"])
        self.assertEqual(at["resolution"],8192)

    def test_agent_tier_assignment_and_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            session=Session.create(panels(),Path(folder)/"session","inspect physical resolution")
            p={"components":{"0":1},"groups":{"rest":3}}
            edit=session.call("build_metric_atlas",{"name":"Metric","precision":p},request_id="p1")
            self.assertTrue(edit["ok"],edit)
            read=session.call("inspect_texel_density",{"chart":"Metric"},request_id="p2")
            self.assertTrue(read["ok"],read)
